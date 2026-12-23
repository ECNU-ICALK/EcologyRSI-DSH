"""Regression tests for P0-P2 code review fixes in Mode B runtime (worker_main, broker, client_shim) and search."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import search as search_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import worker_main as wm
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import BROKER_TOKEN_ENV, BROKER_URL_ENV, ModelBroker
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.client_shim import JUDGE_RPC_ENV, generate_client_shim_source, install_pyshim
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext


class _FakeSeries:
    """Minimal duck-typed Series (supports .to_numpy()) without requiring pandas in the host venv."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        return np.array(self._arr, dtype=dtype, copy=copy) if dtype is not None else self._arr


class _FakeDataFrame:
    """Minimal duck-typed DataFrame (supports .columns and .to_numpy()) without requiring pandas."""

    def __init__(self, data: dict[str, list[float]]) -> None:
        self._data = data
        self.columns = list(data.keys())

    def __getitem__(self, cols: list[str]) -> _FakeDataFrame:
        return _FakeDataFrame({c: self._data[c] for c in cols})

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        mat = np.column_stack([np.asarray(self._data[c], dtype=dtype or np.float64) for c in self.columns])
        return mat.copy() if copy else mat


class NAType:
    """Sentinel mimicking pandas.NA (type(x).__name__ == 'NAType')."""


_FAKE_NA = NAType()


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class WorkerMainAbsentSegmentIdTests(unittest.TestCase):
    """P0 #2: Absent segment_id splits ONLY on >=2 consecutive all-target-NaN gap barriers."""

    def test_single_step_all_target_nan_does_not_shatter_runs_or_truncate_tail(self) -> None:
        arr = (10.0 + np.arange(100, dtype=np.float64))[:, None]
        arr[50, 0] = np.nan
        arr[96, 0] = np.nan  # t - 3 when origin t = 99

        runs = wm._extract_segment_runs(arr, n_targets=1)
        self.assertEqual(runs, [(0, 99)])

        tail = wm._slice_segment_history_tail(arr, n_targets=1)
        self.assertEqual(tail.shape, (100, 1))
        self.assertEqual(float(tail[0, 0]), 10.0)
        self.assertEqual(float(tail[-1, 0]), 109.0)

        # Multi-target 1-step all-target NaNs at indices 50 and 96 also preserve full continuous segment
        mt = np.column_stack([10.0 + np.arange(100, dtype=np.float64), 200.0 + np.arange(100, dtype=np.float64)])
        mt[50, :] = np.nan
        mt[96, :] = np.nan
        self.assertEqual(wm._extract_segment_runs(mt, n_targets=2), [(0, 99)])
        mt_tail = wm._slice_segment_history_tail(mt, n_targets=2)
        self.assertEqual(mt_tail.shape, (100, 2))
        self.assertEqual(float(mt_tail[0, 0]), 10.0)

    def test_periodic_single_step_nan_every_20_rows_preserves_h24_training_samples(self) -> None:
        n = 140
        t = np.arange(n, dtype=np.float64)
        arr = np.column_stack([20.0 + 3.0 * np.sin(t / 6.0) + 0.05 * t, np.cos(t / 8.0)])
        for idx in range(20, n, 20):
            arr[idx, 0] = np.nan  # sporadic 1-step all-target NaN every 20 rows

        # Must stay 1 continuous run instead of shattering into 19-row pieces (which wiped h=24 samples!)
        self.assertEqual(wm._extract_segment_runs(arr, n_targets=1), [(0, n - 1)])

        horizons = [1, 6, 24]
        x, y, _med, _fws = wm._build_sequence_samples(arr, n_targets=1, horizons=horizons, lookback=24)
        self.assertGreater(x.shape[0], 40)
        self.assertEqual(y.shape, (x.shape[0], len(horizons)))
        self.assertTrue(np.all(np.isfinite(y)))

        ds = wm._prepare_torch_sequence_dataset(arr, n_targets=1, horizons=horizons, config={"lookback": 24})
        self.assertEqual(ds["eff_lb"], 24)
        self.assertGreater(int(ds["yw"].shape[0]), 40)
        self.assertEqual(ds["yf"].shape[1:], (len(horizons), 1))

        model = wm.BuiltinSequenceModel(targets=["y"], horizons=horizons, lookback=24, seed=0)
        model.fit(arr)
        tail = arr[-100:].copy()
        tail[-4, 0] = np.nan  # 1-step NaN at t - 3
        pred = model.predict(tail)
        self.assertEqual(pred.shape, (1, len(horizons)))
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_consecutive_two_or_more_all_target_nans_split_segments_cleanly(self) -> None:
        seg0 = (100.0 + np.arange(40, dtype=np.float64))[:, None]
        seg1 = (900.0 + np.arange(40, dtype=np.float64))[:, None]
        seg1[15, 0] = np.nan  # interior 1-step NaN inside seg1 must NOT re-split seg1
        joined_2 = np.vstack([seg0, np.full((2, 1), np.nan), seg1])
        self.assertEqual(wm._extract_segment_runs(joined_2, n_targets=1), [(0, 39), (42, 81)])

        sliced_2 = wm._slice_segment_history_tail(joined_2, n_targets=1)
        self.assertEqual(sliced_2.shape, (40, 1))
        self.assertEqual(float(sliced_2[0, 0]), 900.0)
        self.assertTrue(np.isnan(sliced_2[15, 0]))
        self.assertEqual(float(sliced_2[-1, 0]), 939.0)

        # 3-step NaN barrier with trailing NaN at origin t keeps origin pinned and excludes seg0
        seg1_trailing = np.vstack([seg1, np.full((1, 1), np.nan)])
        joined_3 = np.vstack([seg0, np.full((3, 1), np.nan), seg1_trailing])
        self.assertEqual(wm._extract_segment_runs(joined_3, n_targets=1), [(0, 39), (43, 82)])
        sliced_3 = wm._slice_segment_history_tail(joined_3, n_targets=1)
        self.assertEqual(sliced_3.shape, (41, 1))
        self.assertEqual(float(sliced_3[0, 0]), 900.0)
        self.assertTrue(np.isnan(sliced_3[-1, 0]))

        # Zero cross-segment leakage across 2-step NaN barrier in torch dataset builder
        ds = wm._prepare_torch_sequence_dataset(joined_2, n_targets=1, horizons=[1, 3], config={"lookback": 8})
        yw = ds["yw"][:, :, 0]
        self.assertLess(float(np.max(yw.max(axis=1) - yw.min(axis=1))), 50.0)

    def test_leading_trailing_and_all_nan_edge_cases(self) -> None:
        # Leading 1-step NaN: runs trim leading NaN; tail keeps full window
        lead1 = np.array([[np.nan], [10.0], [20.0], [30.0]], dtype=np.float64)
        self.assertEqual(wm._extract_segment_runs(lead1, n_targets=1), [(1, 3)])
        self.assertEqual(wm._slice_segment_history_tail(lead1, n_targets=1).shape, (4, 1))

        # Leading 2-step NaN barrier: both runs and tail start after barrier
        lead2 = np.array([[np.nan], [np.nan], [10.0], [20.0], [30.0]], dtype=np.float64)
        self.assertEqual(wm._extract_segment_runs(lead2, n_targets=1), [(2, 4)])
        sliced_lead2 = wm._slice_segment_history_tail(lead2, n_targets=1)
        self.assertEqual(sliced_lead2.shape, (3, 1))
        self.assertEqual(float(sliced_lead2[0, 0]), 10.0)

        # V26 strict segment isolation: trailing >=2 all-target-NaN barrier never leaks prior segment forward
        trail2 = np.array([[9999.0], [9999.0], [np.nan], [np.nan], [100.0], [200.0], [np.nan], [np.nan]])
        sliced_trail2 = wm._slice_segment_history_tail(trail2, n_targets=1)
        self.assertEqual(sliced_trail2.shape, (2, 1))
        self.assertTrue(np.all(np.isnan(sliced_trail2)))

        # All-NaN array
        all_nan = np.full((5, 2), np.nan, dtype=np.float64)
        self.assertEqual(wm._extract_segment_runs(all_nan, n_targets=2), [])
        self.assertEqual(wm._slice_segment_history_tail(all_nan, n_targets=2).shape, (5, 2))

    def test_worker_main_standalone_runpy_without_pythonpath(self) -> None:
        worker_path = Path(wm.__file__).resolve()
        env = dict(os.environ)
        env["PYTHONPATH"] = ""
        code = (
            "import numpy as np, runpy\n"
            f"ns = runpy.run_path({str(worker_path)!r}, run_name='test_standalone')\n"
            "arr = np.arange(100, dtype=np.float64)[:, None]\n"
            "arr[50, 0] = np.nan; arr[96, 0] = np.nan\n"
            "assert ns['_extract_segment_runs'](arr, 1) == [(0, 99)]\n"
            "assert ns['_slice_segment_history_tail'](arr, 1).shape == (100, 1)\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertEqual(proc.stdout.strip(), "OK")


class BrokerPredictArtifactCacheAndSegmentIdTests(unittest.TestCase):
    """P1 #4 & P1 #6 (broker side): predict_artifact cache key separation and safe segment_id coercion."""

    def test_predict_artifact_cache_key_separates_step_season_steps_and_arbitrary_spec_keys(self) -> None:
        model_def_src = """
from __future__ import annotations
import hashlib, json
import numpy as np

def predict(weights_path, arrays, manifest, spec=None):
    sp = dict(spec or {})
    # Encode ALL spec properties (step, season_steps, columns, future_columns, bounds, baselines, task, custom keys)
    # Keep values strictly inside [0, 50] bounds so Track-2 physical postprocessing never clips distinct outputs.
    canon = json.dumps(sp, sort_keys=True, separators=(",", ":"))
    h_val = float(int(hashlib.sha256(canon.encode("utf-8")).hexdigest()[:8], 16) % 30000) / 1000.0
    tail = np.asarray(arrays.get("history_tail", arrays.get("payload")), dtype=np.float64)
    base = float(tail[-1, 0]) if tail.ndim == 2 else float(tail[-1])
    horizons = list(sp.get("horizons") or [1])
    tgt = (sp.get("targets") or ["y"])[0]
    return {tgt: [base + h_val + float(i) for i in range(len(horizons))]}
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = ArtifactStore(root / "arts")
            art = store.save(
                name="spec_sensitive_art",
                kind="sequence_forecaster",
                trainer="custom:spec_sensitive.py",
                weights={"dummy": np.array([1.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                train_tasks=["t1"],
            )
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                tail = np.array([[10.0], [11.0], [12.0]], dtype=np.float64)
                base_spec: dict[str, Any] = {
                    "targets": ["y"],
                    "horizons": [1, 6],
                    "step": "1h",
                    "season_steps": 24,
                    "columns": ["y", "x_a"],
                    "future_columns": ["f_a"],
                    "bounds": {"y": [0.0, 100.0]},
                    "baselines": {"y": "persistence"},
                    "task": "task_alpha",
                    "custom_mode": "v1",
                }
                out_base, hit_base = broker.predict_artifact(art["digest"], {"history_tail": tail}, spec=base_spec)
                self.assertFalse(hit_base)

                # Equivalent spec with reordered keys & tuple horizons MUST still hit the LRU cache
                reordered_spec: dict[str, Any] = {
                    "custom_mode": "v1",
                    "task": "task_alpha",
                    "baselines": {"y": "persistence"},
                    "bounds": {"y": (0.0, 100.0)},
                    "future_columns": ("f_a",),
                    "columns": ("y", "x_a"),
                    "season_steps": 24,
                    "step": "1h",
                    "horizons": (1, 6),
                    "targets": ("y",),
                }
                out_repeat, hit_repeat = broker.predict_artifact(
                    art["digest"], {"history_tail": tail}, spec=reordered_spec
                )
                self.assertTrue(hit_repeat)
                self.assertEqual(out_repeat, out_base)

                # Every single spec dimension change MUST miss cache and return its own distinct output!
                mutations: list[tuple[str, dict[str, Any]]] = [
                    ("step", {"step": "1d"}),
                    ("season_steps", {"season_steps": 168}),
                    ("columns", {"columns": ["y", "x_b"]}),
                    ("future_columns", {"future_columns": ["f_b"]}),
                    ("bounds", {"bounds": {"y": [0.0, 50.0]}}),
                    ("baselines", {"baselines": {"y": "seasonal"}}),
                    ("task", {"task": "task_beta"}),
                    ("custom_mode", {"custom_mode": "v2"}),
                ]
                seen_outputs: set[tuple[float, ...]] = {tuple(out_base["y"])}
                for label, patch_kv in mutations:
                    mut_spec = dict(base_spec)
                    mut_spec.update(patch_kv)
                    out_mut, hit_mut = broker.predict_artifact(art["digest"], {"history_tail": tail}, spec=mut_spec)
                    self.assertFalse(hit_mut, msg=f"cache collision when mutating spec.{label}")
                    self.assertNotIn(
                        tuple(out_mut["y"]),
                        seen_outputs,
                        msg=f"stale output returned when mutating spec.{label}",
                    )
                    seen_outputs.add(tuple(out_mut["y"]))

                # Non-finite float inside spec (e.g. inf bound) MUST normalize cleanly without crashing allow_nan=False
                inf_spec = dict(base_spec)
                inf_spec["bounds"] = {"y": [0.0, float("inf")]}
                out_inf, hit_inf = broker.predict_artifact(art["digest"], {"history_tail": tail}, spec=inf_spec)
                self.assertFalse(hit_inf)
                self.assertEqual(len(out_inf["y"]), 2)
            finally:
                broker.close()

    def test_predict_artifact_cache_hashes_segment_id_and_coerces_nonfinite_safely(self) -> None:
        seg0 = np.column_stack([10.0 + 0.5 * np.arange(20), np.zeros(20)])
        seg1 = np.column_stack([1000.0 + 0.5 * np.arange(20), np.ones(20)])
        hist = np.vstack([seg0, seg1])
        seg_train = np.array([0] * 20 + [1] * 20, dtype=np.int64)
        spec = {"targets": ["y"], "horizons": [1, 2], "step": "1h", "season_steps": 24}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                art = broker.train_standalone(
                    name="seg_cache_art",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data={"history": hist, "segment_id": seg_train, "spec": spec},
                    config={"lookback": 6},
                    seed=0,
                )
                tail = np.vstack([seg0[-6:], seg1[:2]])
                seg_split = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int64)
                seg_merged = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)

                fc_split, hit1 = broker.predict_artifact(
                    art["digest"], {"history_tail": tail, "segment_id": seg_split}, spec=spec
                )
                self.assertFalse(hit1)
                self.assertGreater(fc_split["y"][0], 500.0)

                # Same history_tail + spec, different segment_id MUST NOT collide in LRU cache!
                fc_merged, hit2 = broker.predict_artifact(
                    art["digest"], {"history_tail": tail, "segment_id": seg_merged}, spec=spec
                )
                self.assertFalse(hit2)
                self.assertNotAlmostEqual(fc_merged["y"][0], fc_split["y"][0], places=3)

                # Float segment_id containing NaN/Inf must coerce non-finite -> -1 with ZERO RuntimeWarning
                seg_float_nan = np.array([0.0, 0.0, 0.0, 0.0, np.inf, np.nan, 1.0, 1.0], dtype=np.float64)
                seg_int_equiv = np.array([0, 0, 0, 0, -1, -1, 1, 1], dtype=np.int64)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fc_nan, hit_nan = broker.predict_artifact(
                        art["digest"], {"history_tail": tail, "segment_id": seg_float_nan}, spec=spec
                    )
                runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
                self.assertEqual(runtime_warns, [])
                self.assertFalse(hit_nan)
                self.assertGreater(fc_nan["y"][0], 500.0)

                # Exact int64 equivalent hits the LRU cache entry produced by the float+NaN call
                fc_int, hit_int = broker.predict_artifact(
                    art["digest"], {"history_tail": tail, "segment_id": seg_int_equiv}, spec=spec
                )
                self.assertTrue(hit_int)
                self.assertEqual(fc_int, fc_nan)
            finally:
                broker.close()


class ClientShimSegmentIdTests(unittest.TestCase):
    """P1 #6 (client_shim + broker side): segment_id passthrough and safe int64 coercion."""

    def test_generated_client_shim_parses_cleanly_and_coerces_segment_id_safely(self) -> None:
        src = generate_client_shim_source()
        ast.parse(src)

        with tempfile.TemporaryDirectory() as tmp:
            shim_path = install_pyshim(Path(tmp))
            client = _load_module_from_path("_test_shim_seg_coerce", shim_path)

        for label, coerce_fn in (
            ("broker._coerce_segment_id_array", broker_mod._coerce_segment_id_array),
            ("client_shim._to_segment_id_array", client._to_segment_id_array),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                f_in = np.array([0.0, 1.0, np.nan, np.inf, -np.inf, 1e30, -1e30, 5.0], dtype=np.float64)
                res_f = coerce_fn(f_in)
            runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(runtime_warns, [], msg=label)
            self.assertEqual(res_f.dtype, np.int64, msg=label)
            np.testing.assert_array_equal(res_f, np.array([0, 1, -1, -1, -1, -1, -1, 5], dtype=np.int64))

            # Large int64 values > 2**53 MUST preserve exact integer precision (never routed through float64!)
            big_in = np.array([2**60, 2**60 + 1, -1], dtype=np.int64)
            res_big = coerce_fn(big_in)
            self.assertEqual(res_big.dtype, np.int64, msg=label)
            np.testing.assert_array_equal(res_big, big_in)

            # Python list with None, 2D column vector, empty array, and duck-typed Series (nullable NA + float)
            np.testing.assert_array_equal(coerce_fn([0, None, 2]), np.array([0, -1, 2], dtype=np.int64))
            np.testing.assert_array_equal(
                coerce_fn(np.array([[0], [1], [1]], dtype=np.int32)),
                np.array([0, 1, 1], dtype=np.int64),
            )
            self.assertEqual(coerce_fn([]).shape, (0,))
            self.assertEqual(coerce_fn([]).dtype, np.int64)
            np.testing.assert_array_equal(
                coerce_fn(_FakeSeries(np.array([0, 1, _FAKE_NA, 2], dtype=object))),
                np.array([0, 1, -1, 2], dtype=np.int64),
            )
            np.testing.assert_array_equal(
                coerce_fn(_FakeSeries(np.array([0.0, np.nan, 3.0], dtype=np.float64))),
                np.array([0, -1, 3], dtype=np.int64),
            )

    def test_client_shim_forwards_segment_id_as_int64_in_sequence_and_artifact_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shim_path = install_pyshim(Path(tmp))
            client = _load_module_from_path("_test_shim_dispatch", shim_path)

        calls: list[tuple[str, dict[str, Any], dict[str, np.ndarray] | None]] = []

        def _fake_dispatch(
            method: str,
            payload: dict[str, Any],
            arrays: dict[str, np.ndarray] | None = None,
        ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
            calls.append((method, dict(payload), dict(arrays) if arrays is not None else None))
            if method == "fit_sequence":
                return {"handle": "seq_h1"}, {}
            if method == "predict_sequence":
                return {"forecasts": {"y": [1.0, 2.0]}}, {}
            return {"output_kind": "forecasts", "forecasts": {"y": [3.0, 4.0]}}, {}

        spec = {"targets": ["y"], "horizons": [1, 2]}
        hist = np.arange(20, dtype=np.float64)[:, None]
        seg_float_nan = np.array([0.0] * 10 + [np.nan] + [1.0] * 9, dtype=np.float64)
        seg_big = np.array([2**60, 2**60 + 1, 2**60 + 2], dtype=np.int64)

        with mock.patch.object(client, "_dispatch", side_effect=_fake_dispatch):
            h = client.fit_sequence("builtin_ridge_mlp", hist, spec, segment_id=seg_float_nan)
            self.assertEqual(h, "seq_h1")
            client.predict_sequence(h, hist[-5:], spec=spec, segment_id=np.array([0.0, np.nan, 1.0, 1.0, 1.0]))
            client.predict_artifact(
                "deadbeef1234",
                {"history_tail": hist[-3:], "segment_id": seg_big, "segment_id_0": np.array([0.0, np.inf, 1.0])},
                spec=spec,
            )
            client.predict_artifact(
                "deadbeef1234",
                {"history_tail": hist[-3:], "segment_id": None},
                spec=spec,
            )
            client.predict_artifact(
                "deadbeef1234",
                _FakeDataFrame({"y": [1.0, 2.0, 3.0]}),
                segment_id=seg_big,
                spec=spec,
            )

        self.assertEqual(len(calls), 5)
        # 1. fit_sequence
        arr_fit = calls[0][2]
        assert arr_fit is not None
        self.assertEqual(arr_fit["segment_id"].dtype, np.int64)
        self.assertEqual(int(arr_fit["segment_id"][10]), -1)
        # 2. predict_sequence
        arr_pred = calls[1][2]
        assert arr_pred is not None
        self.assertEqual(arr_pred["segment_id"].dtype, np.int64)
        np.testing.assert_array_equal(arr_pred["segment_id"], np.array([0, -1, 1, 1, 1], dtype=np.int64))
        # 3. predict_artifact dict with segment_id & segment_id_0 (integer-preserving, no float64 roundtrip!)
        arr_art1 = calls[2][2]
        assert arr_art1 is not None
        self.assertEqual(arr_art1["segment_id"].dtype, np.int64)
        np.testing.assert_array_equal(arr_art1["segment_id"], seg_big)
        self.assertEqual(arr_art1["segment_id_0"].dtype, np.int64)
        np.testing.assert_array_equal(arr_art1["segment_id_0"], np.array([0, -1, 1], dtype=np.int64))
        # 4. predict_artifact dict with segment_id=None omits segment_id cleanly
        arr_art2 = calls[3][2]
        assert arr_art2 is not None
        self.assertNotIn("segment_id", arr_art2)
        # 5. predict_artifact DataFrame + segment_id kwarg
        arr_art3 = calls[4][2]
        assert arr_art3 is not None
        self.assertEqual(arr_art3["segment_id"].dtype, np.int64)
        np.testing.assert_array_equal(arr_art3["segment_id"], seg_big)

    def test_end_to_end_http_shim_to_broker_sequence_and_artifact_with_segment_id(self) -> None:
        seg0 = np.column_stack([10.0 + 0.5 * np.arange(20), np.zeros(20)])
        seg1 = np.column_stack([1000.0 + 0.5 * np.arange(20), np.ones(20)])
        hist = np.vstack([seg0, seg1])
        seg_train = np.array([0.0] * 20 + [1.0] * 20, dtype=np.float64)
        tail = np.vstack([seg0[-6:], seg1[:2]])
        tail_seg_nan = np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 1.0, 1.0], dtype=np.float64)
        spec = {"targets": ["y"], "horizons": [1, 2], "step": "1h", "season_steps": 24}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shim_path = install_pyshim(root / "ep")
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                cancel = threading.Event()
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    broker=broker,
                )
                assert ctx is not None
                sess = broker.register_http_session(context=ctx, cancel=cancel)
                env = {BROKER_URL_ENV: sess["url"], BROKER_TOKEN_ENV: sess["token"], JUDGE_RPC_ENV: "0"}
                with mock.patch.dict(os.environ, env, clear=False):
                    client = _load_module_from_path("_test_http_shim_seg", shim_path)
                    handle = client.fit_sequence(
                        "builtin_ridge_mlp",
                        hist,
                        spec,
                        segment_id=seg_train,
                        config={"lookback": 6},
                        seed=0,
                    )
                    fc_seq = client.predict_sequence(handle, tail, spec=spec, segment_id=tail_seg_nan)
                    self.assertIn("y", fc_seq)
                    self.assertEqual(len(fc_seq["y"]), 2)
                    self.assertGreater(fc_seq["y"][0], 500.0)

                    art = broker.train_standalone(
                        name="http_seg_seq_art",
                        kind="sequence_forecaster",
                        trainer="builtin_ridge_mlp",
                        train_data={"history": hist, "segment_id": seg_train, "spec": spec},
                        train_tasks=["t1"],
                        config={"lookback": 6},
                        seed=0,
                    )
                    fc_art = client.predict_artifact(
                        art["digest"],
                        {"history_tail": tail, "segment_id": tail_seg_nan},
                        spec=spec,
                    )
                    self.assertIn("y", fc_art)
                    self.assertGreater(fc_art["y"][0], 500.0)
            finally:
                broker.close()


class SearchDisableEnforcementTests(unittest.TestCase):
    """P2 #9 (search.py side): ECOGYM_DISABLE_WEB_SEARCH=1 & ECOGYM_SEARCH_MODE=off disable HF Hub & PyPI."""

    def test_search_hf_hub_pypi_and_wrappers_return_empty_with_zero_http_when_disabled(self) -> None:
        env_variants = [
            {"ECOGYM_DISABLE_WEB_SEARCH": "1"},
            {"ECOGYM_DISABLE_WEB_SEARCH": "true"},
            {"ECOGYM_DISABLE_WEB_SEARCH": "yes"},
            {"ECOGYM_DISABLE_WEB_SEARCH": "on"},
            {"ECOGYM_DISABLE_WEB_SEARCH": "", "ECOGYM_SEARCH_MODE": "off"},
        ]
        for env_patch in env_variants:
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch("ecogym.episodes.search._http_fetch") as mock_http,
            ):
                self.assertEqual(
                    search_mod.search_hf_hub("chronos", pipeline_tag="time-series-forecasting"),
                    [],
                    msg=f"search_hf_hub query leaked under {env_patch}",
                )
                self.assertEqual(
                    search_mod.search_hf_hub(repo_id="amazon/chronos-t5-small"),
                    [],
                    msg=f"search_hf_hub repo_id leaked under {env_patch}",
                )
                self.assertEqual(
                    search_mod.search_pypi("lightgbm"),
                    [],
                    msg=f"search_pypi exact leaked under {env_patch}",
                )
                self.assertEqual(
                    search_mod.search_pypi(query="lightgbm xgboost"),
                    [],
                    msg=f"search_pypi query leaked under {env_patch}",
                )
                self.assertEqual(
                    search_mod._search_huggingface("chronos"),
                    [],
                    msg=f"_search_huggingface leaked under {env_patch}",
                )
                self.assertEqual(
                    search_mod._search_pypi("lightgbm"),
                    [],
                    msg=f"_search_pypi leaked under {env_patch}",
                )
                mock_http.assert_not_called()

    def test_search_hf_hub_and_pypi_still_work_when_enabled(self) -> None:
        hf_payload = json.dumps(
            [{"id": "org/ts-model", "downloads": 500, "pipeline_tag": "time-series-forecasting"}]
        ).encode("utf-8")
        pypi_payload = json.dumps({"info": {"name": "acme-ts", "version": "1.2.3", "summary": "TS lib"}}).encode(
            "utf-8"
        )
        with (
            mock.patch.dict(
                os.environ,
                {"ECOGYM_DISABLE_WEB_SEARCH": "0", "ECOGYM_SEARCH_MODE": "hybrid"},
                clear=False,
            ),
            mock.patch("ecogym.episodes.search._http_fetch", return_value=(200, hf_payload)),
        ):
            res_hf = search_mod.search_hf_hub("ts-model")
        self.assertEqual(len(res_hf), 1)
        self.assertEqual(res_hf[0].title, "org/ts-model (HuggingFace)")

        with (
            mock.patch.dict(
                os.environ,
                {"ECOGYM_DISABLE_WEB_SEARCH": "0", "ECOGYM_SEARCH_MODE": "hybrid"},
                clear=False,
            ),
            mock.patch("ecogym.episodes.search._http_fetch", return_value=(200, pypi_payload)),
        ):
            res_py = search_mod.search_pypi("acme-ts")
        self.assertEqual(len(res_py), 1)
        self.assertEqual(res_py[0].title, "acme-ts 1.2.3 (PyPI)")


if __name__ == "__main__":
    unittest.main()
