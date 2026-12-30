"""V19 Episodes/Models Whole-Repo Audit Regression Test Suite.

Covers all 16 confirmed real bugs from the V19 `src/ecogym/episodes/models/` audit:
1.  [P0] Non-finite floats in TSFM `guard_info` / training metrics / `worker_main.send()`.
2.  [P1] Causal imputation (`_causal_impute_1d`) leading-NaN future leakage.
3.  [P1] Cross-batch independence guard finite-vs-NaN leakage and `bs=2` OOM fallback.
4.  [P1] `predict_sequence` column alignment when `spec=None`.
5.  [P1] `predict_artifact` DataFrame/dict inputs and `history_columns`/`future_columns` alignment.
6.  [P1] `fit_custom_model` & `predict_custom_model` post-alignment `_history_columns`.
7.  [P1] `_SANDBOX_CUSTOM_PREDICT_RUNNER._call_predict` positional `meta`/`future` binding.
8.  [P1] `train_standalone` `action_monotonicity`/`kept_cols` masking on tabm/realmlp/builtin_ridge_mlp/GBDT.
9.  [P1] GBDT early-stopping probe for `1 <= best_it < 10` and `_cb_probe` `None -> 0`.
10. [P1] `validate_model_tools_manifest` whitespace-padded `model_id` and pretrained IDs in `trainers`.
11. [P2] Deterministic SHA-256 suffix in `_target_dir_name`, mirrored in `client_shim.py`.
12. [P2] Zero-file `download_model_weights` fails before swapping weights or updating `registry.json`.
13. [P2] Compute-slot wait expiration excluded from `warmup_stage_tsfm` circuit breaker.
14. [P2] `ModelToolsContext.ensure_broker(start_http=True)` revokes prior HTTP token under `_lock`.
15. [P2] Empty batch (`n_items == 0`) short-circuit in `_run_tsfm_batch`.
16. [P2] Localized model fixes: `RevIN.denormalize`, `nsm_ude_pulse`, `tirex2` covariates, `tabicl_v2`.
"""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import config as config_mod
from ecogym.episodes.models import worker_main

try:
    import pandas as pd  # type: ignore[import-not-found]

    _HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore[assignment]
    _HAS_PANDAS = False

try:
    import torch  # type: ignore[import-not-found]

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _load_shim_module() -> types.ModuleType:
    mod = types.ModuleType("ecogym_models_v19_test")
    exec(compile(shim_mod.generate_client_shim_source(), "<ecogym_models_shim>", "exec"), mod.__dict__)
    return mod


def _load_custom_predict_call_fn() -> Any:
    ns: dict[str, Any] = {}
    exec(
        compile(broker_mod._SANDBOX_CUSTOM_PREDICT_RUNNER, "<sandbox_custom_predict>", "exec"),
        ns,
    )
    return ns["_call_predict"]


class _MiniDataFrame:
    """Minimal pandas-like DataFrame for testing without requiring pandas."""

    def __init__(self, data: dict[str, list[Any]]) -> None:
        self._data = {str(k): list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())

    def select_dtypes(self, include: Any = None) -> _MiniDataFrame:
        out: dict[str, list[Any]] = {}
        for k, vals in self._data.items():
            if vals and all(isinstance(x, (int, float, bool, np.number, np.bool_)) for x in vals):
                out[k] = vals
        return _MiniDataFrame(out)

    def __getitem__(self, cols: list[str]) -> _MiniDataFrame:
        return _MiniDataFrame({c: self._data[c] for c in cols})

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        arr = np.column_stack([np.asarray(self._data[c], dtype=dtype) for c in self.columns])
        return arr.copy() if copy else arr


class _FakeTensor:
    """Minimal tensor wrapper for exercising worker_main torch code paths when PyTorch is absent."""

    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def numpy(self) -> np.ndarray:
        return self._arr

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self._arr.copy())

    def to(self, _dev: Any) -> _FakeTensor:
        return self

    def mean(self, dim: int | None = None, keepdim: bool = False) -> _FakeTensor:
        return _FakeTensor(np.mean(self._arr, axis=dim, keepdims=keepdim))

    def clamp_min(self, lo: float) -> _FakeTensor:
        return _FakeTensor(np.maximum(self._arr, lo))

    def clamp_max(self, hi: float) -> _FakeTensor:
        return _FakeTensor(np.minimum(self._arr, hi))

    def __getitem__(self, item: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[item])

    def __add__(self, other: Any) -> _FakeTensor:
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + o)

    def __radd__(self, other: Any) -> _FakeTensor:
        return self.__add__(other)

    def __sub__(self, other: Any) -> _FakeTensor:
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - o)

    def __mul__(self, other: Any) -> _FakeTensor:
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * o)

    def __rmul__(self, other: Any) -> _FakeTensor:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> _FakeTensor:
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr / o)

    def __ge__(self, other: Any) -> _FakeTensor:
        o = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr >= o)


def _make_fake_torch_module() -> tuple[types.ModuleType, types.ModuleType]:
    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_torch.float32 = np.float32
    fake_torch.nn = fake_nn

    class _Module:
        def __init__(self) -> None:
            self._buffers: dict[str, Any] = {}

        def register_buffer(self, name: str, tensor: Any) -> None:
            self._buffers[name] = tensor
            setattr(self, name, tensor)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self.forward(*args, **kwargs)

    class _Linear(_Module):
        def __init__(self, in_f: int, out_f: int) -> None:
            super().__init__()
            rng = np.random.default_rng(in_f * 131 + out_f)
            self.w = rng.normal(0.0, 0.2, size=(in_f, out_f)).astype(np.float32)
            self.b = np.zeros((out_f,), dtype=np.float32)

        def forward(self, x: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(x._arr @ self.w + self.b)

    class _Tanh(_Module):
        def forward(self, x: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.tanh(x._arr))

    class _Sequential(_Module):
        def __init__(self, *layers: Any) -> None:
            super().__init__()
            self.layers = layers

        def forward(self, x: _FakeTensor) -> _FakeTensor:
            cur = x
            for layer in self.layers:
                cur = layer(cur)
            return cur

    class _GRU(_Module):
        def __init__(self, in_f: int, hid: int, num_layers: int = 1, batch_first: bool = True) -> None:
            super().__init__()
            self.proj = _Linear(in_f, hid)

        def forward(self, x: _FakeTensor) -> tuple[_FakeTensor, _FakeTensor]:
            out = self.proj(x)
            return out, out[:, -1:, :]

    fake_nn.Module = _Module
    fake_nn.Parameter = lambda t: t
    fake_nn.Linear = _Linear
    fake_nn.Tanh = _Tanh
    fake_nn.Sequential = _Sequential
    fake_nn.GRU = _GRU

    fake_torch.ones = lambda *shape, dtype=None: _FakeTensor(np.ones(shape, dtype=np.float32))
    fake_torch.zeros = lambda *shape, dtype=None: _FakeTensor(np.zeros(shape, dtype=np.float32))
    fake_torch.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
    fake_torch.sqrt = lambda x: _FakeTensor(np.sqrt(x._arr))
    fake_torch.tanh = lambda x: _FakeTensor(np.tanh(x._arr))
    fake_torch.maximum = lambda a, b: _FakeTensor(
        np.maximum(a._arr if isinstance(a, _FakeTensor) else a, b._arr if isinstance(b, _FakeTensor) else b)
    )
    fake_torch.where = lambda cond, a, b: _FakeTensor(
        np.where(
            cond._arr.astype(bool),
            a._arr if isinstance(a, _FakeTensor) else a,
            b._arr if isinstance(b, _FakeTensor) else b,
        )
    )
    fake_torch.cat = lambda seq, dim=0: _FakeTensor(np.concatenate([t._arr for t in seq], axis=dim))
    fake_torch.stack = lambda seq, dim=0: _FakeTensor(np.stack([t._arr for t in seq], axis=dim))
    return fake_torch, fake_nn


class TestV19EpisodesModelsFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Fix 1 [P0]: Non-finite floats in TSFM guard_info, metrics, send()
    # ------------------------------------------------------------------
    def test_01a_tsfm_nonfinite_guard_info_serializes_cleanly(self) -> None:
        class _LeakingChronosPipe:
            def predict(self, inputs: list[dict[str, Any]], prediction_length: int = 1, **_kw: Any) -> np.ndarray:
                if len(inputs) == 2:
                    # Target 0: leak NaN when item[1] is perturbed; Target 1: clean.
                    t0 = float(inputs[0]["target"][-1])
                    t1 = float(inputs[1]["target"][-1])
                    if t0 < 50.0 and t1 > 500.0:
                        return np.array([[np.nan, np.nan], [t1, t1]], dtype=np.float64)
                    return np.array([[t0, t0], [t1, t1]], dtype=np.float64)
                return np.array([[float(it["target"][-1])] * prediction_length for it in inputs], dtype=np.float64)

        windows = np.zeros((3, 12, 2), dtype=np.float64)
        windows[:, :, 0] = 10.0  # target 0 -> triggers non-finite cross-batch diff
        windows[:, :, 1] = 100.0  # target 1 -> finite cross-batch diff (must not crash on max(None, 0.0))
        spec = {"targets": ["y0", "y1"], "horizons": [1, 2]}
        with patch.object(worker_main, "_load_chronos", return_value=_LeakingChronosPipe()):
            preds, guard = worker_main._run_tsfm_batch(
                "chronos2_univar",
                windows,
                spec,
                device="cpu",
                params={"batch_size": 8},
            )
        self.assertEqual(preds.shape, (3, 2, 2))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertEqual(guard["batch_size_used"], 1)
        self.assertIsNone(guard["cross_batch_max_diff"])
        self.assertTrue(guard["cross_batch_nonfinite"])
        # Must strictly serialize with allow_nan=False
        dumped = json.dumps(guard, allow_nan=False)
        self.assertIn('"cross_batch_max_diff": null', dumped)

    def test_01b_builtin_ridge_mlp_guards_nonfinite_rmse(self) -> None:
        x = np.linspace(0.0, 1.0, 20)[:, None]
        y = x[:, 0] * 2.0 + 1.0
        mdl = worker_main.BuiltinRidgeMLPModel(steps=5, seed=0)
        with patch.object(mdl, "predict", return_value=np.full_like(y, np.nan)):
            metrics = mdl.fit(x, y)
        self.assertNotIn("train_rmse", metrics)
        json.dumps(metrics, allow_nan=False)

    def test_01c_partitioned_standalone_guards_nonfinite_metrics(self) -> None:
        fake_seq = worker_main.BuiltinSequenceModel(["y"], [1], lookback=4, seed=0)
        h = np.linspace(1.0, 30.0, 30)[:, None]
        fake_seq.fit(h)

        call_n = {"i": 0}

        def _fake_fit_seq(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            call_n["i"] += 1
            if call_n["i"] == 1:
                return {
                    "kind": "builtin_seq",
                    "model": fake_seq,
                    "device": "cpu",
                    "metrics": {"train_mse": float("nan"), "val_norm_mse": float("inf"), "n_windows": 10.0},
                }
            return {
                "kind": "builtin_seq",
                "model": fake_seq,
                "device": "cpu",
                "metrics": {"train_mse": 0.25, "val_norm_mse": 0.5, "n_windows": 10.0},
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(worker_main, "_fit_sequence_estimator", side_effect=_fake_fit_seq),
        ):
            res = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence_forecaster",
                {"history": h, "history_1": h},
                Path(tmp),
                device="cpu",
                config={},
                seed=0,
                spec={
                    "targets": ["y"],
                    "horizons": [1],
                    "series_partitions": [
                        {"step": "1h", "horizons": [1], "season_steps": 24},
                        {"step": "1d", "horizons": [1], "season_steps": 7},
                    ],
                },
            )
        self.assertTrue(res["config"].get("partitioned"))
        self.assertAlmostEqual(res["metrics"]["train_mse"], 0.25)
        self.assertAlmostEqual(res["metrics"]["val_norm_mse"], 0.5)
        json.dumps(res, allow_nan=False)

    def test_01d_sanitize_json_value_and_worker_send_nonfinite(self) -> None:
        raw = {
            "a": float("inf"),
            "b": float("-inf"),
            "c": float("nan"),
            "d": [1.5, np.float64(np.nan), np.float32(np.inf), np.int64(7), np.bool_(True)],
            "e": {"nested": float("nan"), "ok": 3.25},
        }
        cleaned = worker_main._sanitize_json_value(raw)
        encoded = json.dumps(cleaned, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["a"])
        self.assertIsNone(decoded["b"])
        self.assertIsNone(decoded["c"])
        self.assertEqual(decoded["d"], [1.5, None, None, 7, True])
        self.assertIsNone(decoded["e"]["nested"])
        self.assertAlmostEqual(decoded["e"]["ok"], 3.25)

        # Verify worker_main.main() send() does not crash when _handle_request returns non-finite floats.
        code = (
            "import ecogym.episodes.models.worker_main as wm\n"
            "wm._handle_request = lambda msg, dev: {'bad_inf': float('inf'), 'bad_nan': float('nan'), 'ok': 1.0}\n"
            "raise SystemExit(wm.main(['--device', 'cpu']))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            input='{"id": 1, "op": "fake"}\n{"id": 2, "op": "shutdown"}\n',
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        resp1 = next(m for m in lines if m.get("id") == 1)
        self.assertTrue(resp1["ok"])
        self.assertIsNone(resp1["result"]["bad_inf"])
        self.assertIsNone(resp1["result"]["bad_nan"])
        self.assertEqual(resp1["result"]["ok"], 1.0)

    # ------------------------------------------------------------------
    # Fix 2 [P1]: _causal_impute_1d no future backfill leakage
    # ------------------------------------------------------------------
    def test_02_causal_impute_1d_no_future_leakage(self) -> None:
        seq_a = np.array([np.nan, np.nan, 50.0, np.nan, 70.0, np.nan], dtype=np.float64)
        seq_b = np.array([np.nan, np.nan, 9999.0, np.nan, 70.0, np.nan], dtype=np.float64)
        out_a = worker_main._causal_impute_1d(seq_a, fallback=10.0)
        out_b = worker_main._causal_impute_1d(seq_b, fallback=10.0)
        np.testing.assert_allclose(out_a, [10.0, 10.0, 50.0, 50.0, 70.0, 70.0])
        np.testing.assert_allclose(out_b, [10.0, 10.0, 9999.0, 9999.0, 70.0, 70.0])
        # Leading imputed entries MUST NOT depend on future observations
        np.testing.assert_allclose(out_a[:2], out_b[:2])

        # Non-finite fallback safely maps to 0.0
        out_nf = worker_main._causal_impute_1d(np.array([np.nan, 5.0, np.nan]), fallback=float("nan"))
        np.testing.assert_allclose(out_nf, [0.0, 5.0, 5.0])
        out_all_nan = worker_main._causal_impute_1d(np.array([np.nan, np.inf]), fallback=float("inf"))
        np.testing.assert_allclose(out_all_nan, [0.0, 0.0])

    # ------------------------------------------------------------------
    # Fix 3 [P1]: Cross-batch guard NaN-masking + bs=2 OOM fallback
    # ------------------------------------------------------------------
    def test_03a_cross_batch_guard_rejects_finite_vs_nan_and_shape_mismatch(self) -> None:
        items = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]

        def _nan_leak_chunk(chunk: Any, _bs: int) -> np.ndarray:
            if float(np.asarray(chunk[1])[0]) > 100.0:
                return np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float64)
            return np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

        def _inf_leak_chunk(chunk: Any, _bs: int) -> np.ndarray:
            if float(np.asarray(chunk[1])[0]) > 100.0:
                return np.array([[1.0, np.inf], [3.0, 4.0]], dtype=np.float64)
            return np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

        def _shape_leak_chunk(chunk: Any, _bs: int) -> np.ndarray:
            if float(np.asarray(chunk[1])[0]) > 100.0:
                return np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float64)
            return np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)

        for fn in (broker_mod.verify_cross_batch_independence, worker_main._enforce_cross_batch_independence):
            for probe in (_nan_leak_chunk, _inf_leak_chunk, _shape_leak_chunk):
                bs, diff = fn(items, probe, 16)
                self.assertEqual(bs, 1)
                self.assertTrue(math.isinf(diff))

    def test_03b_cross_batch_guard_catches_bs2_oom_and_reraises_non_oom(self) -> None:
        items = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
        cleared = {"n": 0}

        def _oom_chunk(_chunk: Any, _bs: int) -> np.ndarray:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

        def _mps_oom_chunk(_chunk: Any, _bs: int) -> np.ndarray:
            raise RuntimeError("MPS backend out of memory")

        def _non_oom_chunk(_chunk: Any, _bs: int) -> np.ndarray:
            raise RuntimeError("unexpected tensor rank mismatch")

        with patch.object(
            worker_main, "_clear_accelerator_cache", side_effect=lambda: cleared.__setitem__("n", cleared["n"] + 1)
        ):
            bs1, diff1 = worker_main._enforce_cross_batch_independence(items, _oom_chunk, 16)
            self.assertEqual((bs1, diff1), (1, 0.0))
            bs2, diff2 = worker_main._enforce_cross_batch_independence(items, _mps_oom_chunk, 16)
            self.assertEqual((bs2, diff2), (1, 0.0))
            self.assertEqual(cleared["n"], 2)
            with self.assertRaises(RuntimeError):
                worker_main._enforce_cross_batch_independence(items, _non_oom_chunk, 16)

    # ------------------------------------------------------------------
    # Fix 4 [P1]: predict_sequence column alignment when spec=None
    # ------------------------------------------------------------------
    def test_04_predict_sequence_aligns_columns_when_spec_none(self) -> None:
        shim = _load_shim_module()
        rng = np.random.default_rng(7)
        t = np.arange(48, dtype=np.float64)
        temp = 1000.0 + 10.0 * np.sin(t / 4.0)  # intentionally huge different scale in col 0
        soil = 2.0 + 0.05 * t + rng.normal(0.0, 0.01, size=48)  # target in col 1
        df: Any = (
            pd.DataFrame({"timestamp": [f"t{i}" for i in range(48)], "temp": temp, "soil_moisture": soil})
            if _HAS_PANDAS
            else _MiniDataFrame({
                "timestamp": [f"t{i}" for i in range(48)],
                "temp": temp.tolist(),
                "soil_moisture": soil.tolist(),
            })
        )
        df_tail: Any = (
            df.tail(24)
            if _HAS_PANDAS
            else _MiniDataFrame({k: v[-24:] for k, v in df._data.items()})
        )

        with tempfile.TemporaryDirectory() as tmp:
            b = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(Path(tmp) / "cache"),
                artifacts=artifacts_mod.ArtifactStore(Path(tmp) / "artifacts"),
            )
            try:
                captured_calls: list[tuple[str, dict[str, Any], dict[str, np.ndarray]]] = []

                def _dispatch(method: str, payload: dict[str, Any], arrays: dict[str, np.ndarray] | None):
                    captured_calls.append((method, dict(payload), dict(arrays or {})))
                    shared = b._dispatch_shared_rpc_method(
                        method,
                        payload,
                        arrays or {},
                        session_id="test_sess",
                        context=None,
                        default_spec=None,
                        timeout=60.0,
                        cancel=None,
                        check_allowed=lambda _m, _c: None,
                    )
                    assert shared is not None
                    _kind, val, _hit = shared
                    return val, {}

                with patch.object(shim, "_dispatch", side_effect=_dispatch):
                    spec = {"targets": ["soil_moisture"], "horizons": [1, 2]}
                    handle = shim.fit_sequence("builtin_ridge_mlp", df, spec, config={"lookback": 8}, seed=0)
                    fc_with_spec = shim.predict_sequence(handle, df_tail, spec=spec)
                    fc_no_spec = shim.predict_sequence(handle, df_tail)  # default spec=None!

                pred_call_no_spec = [c for c in captured_calls if c[0] == "predict_sequence"][-1]
                self.assertEqual(pred_call_no_spec[1].get("history_columns"), ["temp", "soil_moisture"])
                np.testing.assert_allclose(
                    fc_no_spec["soil_moisture"], fc_with_spec["soil_moisture"], rtol=0, atol=1e-12
                )
                self.assertLess(abs(fc_no_spec["soil_moisture"][0] - soil[-1]), 2.0)
            finally:
                b.close()

    # ------------------------------------------------------------------
    # Fix 5 [P1]: predict_artifact DataFrame/dict + history/future_columns
    # ------------------------------------------------------------------
    def test_05_predict_artifact_dataframe_spec_none_and_dict_future_alignment(self) -> None:
        shim = _load_shim_module()
        t = np.arange(48, dtype=np.float64)
        temp = 500.0 + 5.0 * np.cos(t / 3.0)
        u1 = np.sin(t / 5.0)
        u2 = 20.0 + 3.0 * np.cos(t / 7.0)
        soil = 1.5 + 0.2 * u1 + 0.05 * u2 + 0.01 * t
        # Train sequence artifact with target first [soil_moisture, temp] and future_columns=["u1", "u2"]
        hist_train = np.column_stack([soil, temp])
        fut_train = np.column_stack([u1, u2])

        with tempfile.TemporaryDirectory() as tmp:
            store = artifacts_mod.ArtifactStore(Path(tmp) / "artifacts")
            b = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(Path(tmp) / "cache"),
                artifacts=store,
            )
            try:
                spec = {"targets": ["soil_moisture"], "horizons": [1, 2]}
                manifest = b.train_standalone(
                    name="seq_v19_test",
                    kind="sequence_forecaster",
                    trainer="builtin_ridge_mlp",
                    train_data={
                        "history": hist_train,
                        "future": fut_train,
                        "spec": {**spec, "known_future_columns": ["u1", "u2"]},
                    },
                    config={"lookback": 8},
                    train_tasks=["demo_task"],
                    device="cpu",
                    seed=0,
                )
                digest = manifest["digest"]

                def _dispatch(method: str, payload: dict[str, Any], arrays: dict[str, np.ndarray] | None):
                    shared = b._dispatch_shared_rpc_method(
                        method,
                        payload,
                        arrays or {},
                        session_id="test_sess",
                        context=None,
                        default_spec=None,
                        timeout=60.0,
                        cancel=None,
                        check_allowed=lambda _m, _c: None,
                    )
                    assert shared is not None
                    _kind, val, _hit = shared
                    if isinstance(val, dict):
                        return {"output_kind": "forecasts", "forecasts": broker_mod._json_safe_forecasts(val)}, {}
                    return {"output_kind": "array"}, {"predictions": np.asarray(val)}

                df_tail: Any = (
                    pd.DataFrame({
                        "timestamp": [f"t{i}" for i in range(24)],
                        "temp": temp[-24:],
                        "soil_moisture": soil[-24:],
                    })
                    if _HAS_PANDAS
                    else _MiniDataFrame({
                        "timestamp": [f"t{i}" for i in range(24)],
                        "temp": temp[-24:].tolist(),
                        "soil_moisture": soil[-24:].tolist(),
                    })
                )
                fut_df_ordered: Any = (
                    pd.DataFrame({"u1": [0.5, 0.8], "u2": [25.0, 28.0]})
                    if _HAS_PANDAS
                    else _MiniDataFrame({"u1": [0.5, 0.8], "u2": [25.0, 28.0]})
                )
                fut_df_swapped: Any = (
                    pd.DataFrame({"u2": [25.0, 28.0], "u1": [0.5, 0.8]})
                    if _HAS_PANDAS
                    else _MiniDataFrame({"u2": [25.0, 28.0], "u1": [0.5, 0.8]})
                )

                with patch.object(shim, "_dispatch", side_effect=_dispatch):
                    # (a) DataFrame with non-numeric timestamp & target in col 1, spec=None!
                    fc_df_nospec = shim.predict_artifact(digest, df_tail, future=fut_df_ordered)
                    fc_df_spec = shim.predict_artifact(digest, df_tail, future=fut_df_ordered, spec=spec)
                    np.testing.assert_allclose(
                        fc_df_nospec["soil_moisture"], fc_df_spec["soil_moisture"], rtol=0, atol=1e-12
                    )

                    # (b) Explicit dict with dict-valued history_tail and swapped future DataFrame columns!
                    fc_dict_swapped = shim.predict_artifact(
                        digest,
                        {
                            "history_tail": {"temp": temp[-24:].tolist(), "soil_moisture": soil[-24:].tolist()},
                            "future": fut_df_swapped,
                        },
                        spec=spec,
                    )
                    np.testing.assert_allclose(
                        fc_dict_swapped["soil_moisture"], fc_df_spec["soil_moisture"], rtol=0, atol=1e-12
                    )
            finally:
                b.close()

    # ------------------------------------------------------------------
    # Fix 6 [P1]: fit_custom_model & predict_custom_model _history_columns
    # ------------------------------------------------------------------
    def test_06_custom_model_stores_aligned_history_columns(self) -> None:
        script = (
            "import numpy as np\n"
            "def fit(history, spec, future=None, config=None):\n"
            "    cols = list(spec.get('_history_columns') or [])\n"
            "    assert cols == ['y', 'x1', 'x2'], f'fit got unaligned cols: {cols}'\n"
            "    y_idx = cols.index('y')\n"
            "    return {'y_mean': np.array([float(np.mean(history[:, y_idx]))], dtype=np.float64)}\n"
            "def predict(weights, history, spec, future=None):\n"
            "    cols = list(spec.get('_history_columns') or [])\n"
            "    assert cols == ['y', 'x1', 'x2'], f'predict got unaligned cols: {cols}'\n"
            "    y_idx = cols.index('y')\n"
            "    return {'y': [float(history[-1, y_idx])]}\n"
        )
        # x1 ~ 100, x2 ~ 200, y ~ 7.5
        hist = np.column_stack([np.full(16, 100.0), np.full(16, 200.0), np.full(16, 7.5)])
        with tempfile.TemporaryDirectory() as tmp:
            b = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(Path(tmp) / "cache"),
                artifacts=artifacts_mod.ArtifactStore(Path(tmp) / "artifacts"),
                python_executable=sys.executable,
            )
            try:
                handle, _ = b.fit_custom_model(
                    script,
                    hist,
                    spec={"targets": ["y"], "horizons": [1]},
                    columns=["x1", "x2", "y"],
                    device="cpu",
                    timeout=30.0,
                )
                out, _ = b.predict_custom_model(
                    handle,
                    hist[-4:],
                    spec={"targets": ["y"], "horizons": [1]},
                    columns=["x1", "x2", "y"],
                    timeout=30.0,
                )
                self.assertEqual(out, {"y": [7.5]})
            finally:
                b.close()

    # ------------------------------------------------------------------
    # Fix 7 [P1]: _SANDBOX_CUSTOM_PREDICT_RUNNER._call_predict signatures
    # ------------------------------------------------------------------
    def test_07_sandbox_custom_predict_runner_call_predict_signatures(self) -> None:
        call_predict = _load_custom_predict_call_fn()
        w = {"w": np.array([1.0])}
        h = np.array([[1.0, 2.0]])
        sp = {"targets": ["y"]}
        fut = np.array([[3.0]])
        meta = {"tag": "ok"}

        def p_4_meta(weights: Any, history: Any, spec: Any, meta: Any = None) -> tuple[Any, ...]:
            return (weights, history, spec, meta)

        def p_4_meta_kw(weights: Any, history: Any, spec: Any, meta: Any = None, **kw: Any) -> tuple[Any, ...]:
            return (weights, history, spec, meta, kw)

        def p_3_future(weights: Any, history: Any, future: Any = None) -> tuple[Any, ...]:
            return (weights, history, future)

        def p_3_future_kwonly_meta(
            weights: Any, history: Any, future: Any = None, *, meta: Any = None
        ) -> tuple[Any, ...]:
            return (weights, history, future, meta)

        def p_4_future(weights: Any, history: Any, spec: Any, future: Any = None) -> tuple[Any, ...]:
            return (weights, history, spec, future)

        def p_4_future_kwonly_meta(
            weights: Any, history: Any, spec: Any, future: Any = None, *, meta: Any = None
        ) -> tuple[Any, ...]:
            return (weights, history, spec, future, meta)

        def p_5_swapped(weights: Any, history: Any, spec: Any, meta: Any, future: Any) -> tuple[Any, ...]:
            return (weights, history, spec, meta, future)

        def p_3_spec(weights: Any, history: Any, spec: Any) -> tuple[Any, ...]:
            return (weights, history, spec)

        def p_2_min(weights: Any, history: Any) -> tuple[Any, ...]:
            return (weights, history)

        def p_varargs_kwonly(weights: Any, history: Any, *args: Any, meta: Any = None) -> tuple[Any, ...]:
            return (weights, history, args, meta)

        self.assertEqual(call_predict(p_4_meta, w, h, sp, fut, meta), (w, h, sp, meta))
        self.assertEqual(call_predict(p_4_meta_kw, w, h, sp, fut, meta), (w, h, sp, meta, {"future": fut}))
        self.assertEqual(call_predict(p_3_future, w, h, sp, fut, meta), (w, h, fut))
        self.assertEqual(call_predict(p_3_future_kwonly_meta, w, h, sp, fut, meta), (w, h, fut, meta))
        self.assertEqual(call_predict(p_4_future, w, h, sp, fut, meta), (w, h, sp, fut))
        self.assertEqual(call_predict(p_4_future_kwonly_meta, w, h, sp, fut, meta), (w, h, sp, fut, meta))
        self.assertEqual(call_predict(p_5_swapped, w, h, sp, fut, meta), (w, h, sp, meta, fut))
        self.assertEqual(call_predict(p_3_spec, w, h, sp, fut, meta), (w, h, sp))
        self.assertEqual(call_predict(p_2_min, w, h, sp, fut, meta), (w, h))
        self.assertEqual(call_predict(p_varargs_kwonly, w, h, sp, fut, meta), (w, h, (sp, fut, meta), meta))

    # ------------------------------------------------------------------
    # Fix 8 [P1]: train_standalone action_monotonicity / kept_cols masking
    # ------------------------------------------------------------------
    def test_08a_standalone_builtin_ridge_mlp_masked_and_constant(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(size=(40, 3))
        y1 = 3.0 * x[:, 0] + 2.0 * x[:, 1] - x[:, 2]
        y2 = np.column_stack([2.0 * x[:, 1] + x[:, 2], 5.0 * x[:, 0] - x[:, 2]])

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Single-target masked (col 0 masked out)
            out1 = Path(tmp) / "m1"
            res1 = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y1},
                out1,
                device="cpu",
                config={"action_monotonicity": [[0], [1], [None]]},
                seed=0,
            )
            self.assertEqual(res1["config"]["kept_cols"], [[1, 2]])
            manifest1 = {"trainer": "builtin_ridge_mlp", "config": res1["config"], "kind": "tabular_regressor"}
            x_base = x[:4].copy()
            x_pert = x_base.copy()
            x_pert[:, 0] += 1e6
            p_base, _ = worker_main._predict_from_artifact(
                Path(res1["weights_path"]), manifest1, {"X_test": x_base}, device="cpu"
            )
            p_pert, _ = worker_main._predict_from_artifact(
                Path(res1["weights_path"]), manifest1, {"X_test": x_pert}, device="cpu"
            )
            np.testing.assert_allclose(p_base["predictions"], p_pert["predictions"], rtol=0, atol=0.0)

            # 2) Multi-target heterogeneously masked (col 0 masked for y0; col 1 masked for y1)
            out2 = Path(tmp) / "m2"
            res2 = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y2},
                out2,
                device="cpu",
                config={"action_monotonicity": [[0, 1], [1, 0], [None, None]]},
                seed=0,
            )
            manifest2 = {"trainer": "builtin_ridge_mlp", "config": res2["config"], "kind": "tabular_regressor"}
            x_p0 = x_base.copy()
            x_p0[:, 0] += 1e6
            x_p1 = x_base.copy()
            x_p1[:, 1] += 1e6
            m_base, _ = worker_main._predict_from_artifact(
                Path(res2["weights_path"]), manifest2, {"X_test": x_base}, device="cpu"
            )
            m_p0, _ = worker_main._predict_from_artifact(
                Path(res2["weights_path"]), manifest2, {"X_test": x_p0}, device="cpu"
            )
            m_p1, _ = worker_main._predict_from_artifact(
                Path(res2["weights_path"]), manifest2, {"X_test": x_p1}, device="cpu"
            )
            np.testing.assert_allclose(m_base["predictions"][:, 0], m_p0["predictions"][:, 0], rtol=0, atol=0.0)
            np.testing.assert_allclose(m_base["predictions"][:, 1], m_p1["predictions"][:, 1], rtol=0, atol=0.0)

            # 3) All-masked builtin_ridge_mlp -> constant_tabular
            out3 = Path(tmp) / "m3"
            res3 = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "tabular_regressor",
                {"X_train": x, "y_train": y1},
                out3,
                device="cpu",
                config={"action_monotonicity": [[0], [0], [0]]},
                seed=0,
            )
            manifest3 = {"trainer": "builtin_ridge_mlp", "config": res3["config"], "kind": "tabular_regressor"}
            c_pred, _ = worker_main._predict_from_artifact(
                Path(res3["weights_path"]), manifest3, {"X_test": x_pert}, device="cpu"
            )
            np.testing.assert_allclose(c_pred["predictions"], np.full(4, float(np.mean(y1))), rtol=0, atol=1e-12)

    def test_08b_standalone_gbdt_all_masked_constant_predictor_guarded(self) -> None:
        x = np.ones((12, 2), dtype=np.float64)
        y = np.full(12, 42.5, dtype=np.float64)
        for trainer in ("lightgbm", "xgboost", "catboost"):
            fake_entry = {
                "kind": trainer,
                "models": [worker_main._ConstantTabularPredictor(42.5)],
                "was_1d": True,
                "kept_cols": [[]],
                "backend": trainer,
            }
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(worker_main, "_fit_tabular_estimator", return_value=fake_entry),
            ):
                res = worker_main._save_standalone_artifact(
                    trainer,
                    "tabular_regressor",
                    {"X_train": x, "y_train": y},
                    Path(tmp),
                    device="cpu",
                    config={"action_monotonicity": [[0], [0]]},
                    seed=0,
                )
                self.assertEqual(res["weights_filename"], "weights.safetensors")
                manifest = {"trainer": trainer, "config": res["config"], "kind": "tabular_regressor"}
                pred, _ = worker_main._predict_from_artifact(
                    Path(res["weights_path"]), manifest, {"X_test": np.full((3, 2), 9999.0)}, device="cpu"
                )
                np.testing.assert_allclose(pred["predictions"], [42.5, 42.5, 42.5])

    def test_08c_standalone_tabm_realmlp_action_monotonicity_masking(self) -> None:
        rng = np.random.default_rng(13)
        x = rng.normal(size=(24, 3))
        y = 2.0 * x[:, 1] - x[:, 2]

        seen_shapes: list[tuple[int, ...]] = []

        class _DummyNet:
            def state_dict(self) -> dict[str, Any]:
                return {"w": _FakeTensor(np.ones((2, 1), dtype=np.float32))}

        def _fake_fit_tabm(
            x_in: np.ndarray, y_in: np.ndarray, *, device: str, seed: int, config: Any
        ) -> dict[str, Any]:
            seen_shapes.append(x_in.shape)
            return {
                "kind": "pytorch_tabm",
                "net": _DummyNet(),
                "device": device,
                "med": np.zeros(x_in.shape[1]),
                "mean": np.zeros(x_in.shape[1]),
                "std": np.ones(x_in.shape[1]),
                "y_mean": np.zeros(1),
                "y_std": np.ones(1),
                "was_1d": y_in.ndim == 1,
                "arch_cfg": {
                    "in_features": x_in.shape[1],
                    "out_dim": 1,
                    "k_ensemble": int(config.get("k_ensemble", 8)),
                    "hidden_dim": 16,
                    "n_blocks": 1,
                },
            }

        for trainer in ("tabm", "realmlp"):
            seen_shapes.clear()
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(worker_main, "_fit_pytorch_tabm", side_effect=_fake_fit_tabm):
                    res = worker_main._save_standalone_artifact(
                        trainer,
                        "tabular_regressor",
                        {"X_train": x, "y_train": y},
                        Path(tmp),
                        device="cpu",
                        config={"action_monotonicity": [[0], [1], [None]]},
                        seed=0,
                    )
                self.assertEqual(seen_shapes, [(24, 2)])
                self.assertEqual(res["config"]["kept_cols"], [[1, 2]])

                # Verify _predict_from_artifact slices x_in using kept_cols for pytorch_tabm
                captured_x: list[np.ndarray] = []

                def _fake_pred_tab(
                    _entry: Any, x_arg: np.ndarray, sink: list[np.ndarray] = captured_x
                ) -> np.ndarray:
                    sink.append(np.asarray(x_arg).copy())
                    return np.sum(np.asarray(x_arg), axis=1)

                with (
                    patch.object(
                        worker_main,
                        "_load_artifact_model_cached",
                        return_value={"kind": "pytorch_tabm", "kept_cols": [[1, 2]], "entry": {"kind": "pytorch_tabm"}},
                    ),
                    patch.object(worker_main, "_predict_tabular_entry", side_effect=_fake_pred_tab),
                ):
                    x_a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
                    x_b = x_a.copy()
                    x_b[:, 0] += 1e6
                    pa, _ = worker_main._predict_from_artifact(
                        Path(res["weights_path"]), {"config": res["config"]}, {"X_test": x_a}, device="cpu"
                    )
                    pb, _ = worker_main._predict_from_artifact(
                        Path(res["weights_path"]), {"config": res["config"]}, {"X_test": x_b}, device="cpu"
                    )
                self.assertEqual(captured_x[0].shape, (2, 2))
                np.testing.assert_allclose(pa["predictions"], pb["predictions"], rtol=0, atol=0.0)

        # Also test all-masked tabm -> constant_tabular without needing PyTorch
        with tempfile.TemporaryDirectory() as tmp:
            res_c = worker_main._save_standalone_artifact(
                "tabm",
                "tabular_regressor",
                {"X_train": x, "y_train": y},
                Path(tmp),
                device="cpu",
                config={"action_monotonicity": [[0], [0], [0]]},
                seed=0,
            )
            self.assertEqual(res_c["config"]["kept_cols"], [[]])
            manifest_c = {"trainer": "tabm", "config": res_c["config"], "kind": "tabular_regressor"}
            pc, _ = worker_main._predict_from_artifact(
                Path(res_c["weights_path"]), manifest_c, {"X_test": x[:3] + 1e5}, device="cpu"
            )
            np.testing.assert_allclose(pc["predictions"], np.full(3, float(np.mean(y))), rtol=0, atol=1e-12)

    # ------------------------------------------------------------------
    # Fix 9 [P1]: GBDT early-stopping probe 1 <= best_it < 10 & CB None -> 0
    # ------------------------------------------------------------------
    def test_09_gbdt_early_stopping_small_best_it_and_cb_none(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.normal(size=(80, 3))
        y = x[:, 0] + 0.1 * rng.normal(size=80)

        # LightGBM: best_iteration_ = 3 -> must cap final n_estimators to 10 (not 300)
        lgb_seen: list[int] = []
        fake_lgb = types.ModuleType("lightgbm")
        fake_lgb.early_stopping = lambda *_a, **_k: None

        class _FakeLGBM:
            def __init__(self, n_estimators: int = 300, **_kw: Any) -> None:
                self.n_estimators = n_estimators
                self.best_iteration_ = 3

            def fit(self, *_a: Any, eval_set: Any = None, **_kw: Any) -> _FakeLGBM:
                if eval_set is None:
                    lgb_seen.append(self.n_estimators)
                return self

        fake_lgb.LGBMRegressor = _FakeLGBM
        with patch.dict(sys.modules, {"lightgbm": fake_lgb}):
            worker_main._fit_tabular_estimator("lightgbm", x, y, device="cpu", config={}, seed=0)
        self.assertEqual(lgb_seen, [10])

        # CatBoost: (a) get_best_iteration() == 3 (best_it=4) -> caps to 10; (b) None -> stays 400!
        cb_seen: list[int] = []
        cb_return = {"val": 3}
        fake_cb = types.ModuleType("catboost")

        class _FakeCB:
            def __init__(self, iterations: int = 400, **_kw: Any) -> None:
                self.iterations = iterations

            def fit(self, *_a: Any, eval_set: Any = None, **_kw: Any) -> _FakeCB:
                if eval_set is None:
                    cb_seen.append(self.iterations)
                return self

            def get_best_iteration(self) -> int | None:
                return cb_return["val"]

        fake_cb.CatBoostRegressor = _FakeCB
        with patch.dict(sys.modules, {"catboost": fake_cb}):
            worker_main._fit_tabular_estimator("catboost", x, y, device="cpu", config={}, seed=0)
            cb_return["val"] = None
            worker_main._fit_tabular_estimator("catboost", x, y, device="cpu", config={}, seed=0)
        self.assertEqual(cb_seen, [10, 400])

    # ------------------------------------------------------------------
    # Fix 10 [P1]: validate_model_tools_manifest whitespace & pretrained in trainers
    # ------------------------------------------------------------------
    def test_10_manifest_validation_rejects_whitespace_and_pretrained_trainers(self) -> None:
        base = {"schema": artifacts_mod.MODEL_TOOLS_MANIFEST_SCHEMA, "pretrained": [], "artifacts": []}

        # Whitespace-padded experimental trainer bypass attempt
        probs1 = artifacts_mod.validate_model_tools_manifest(
            {**base, "trainers": [{"alias": "t1", "model_id": " chronos_lora "}]}
        )
        self.assertTrue(any("invalid trainer model_id" in p for p in probs1), probs1)

        # Whitespace-padded disallowed trainer bypass attempt
        probs2 = artifacts_mod.validate_model_tools_manifest(
            {**base, "trainers": [{"alias": "t1", "model_id": " lightgbm "}]},
            allowed_models=["builtin_ridge_mlp"],
        )
        self.assertTrue(any("invalid trainer model_id" in p for p in probs2), probs2)

        # Trailing newline bypass attempt
        probs3 = artifacts_mod.validate_model_tools_manifest(
            {**base, "trainers": [{"alias": "t1", "model_id": "chronos_lora\n"}]}
        )
        self.assertTrue(any("invalid trainer model_id" in p for p in probs3), probs3)

        # Pretrained MODEL_CATALOG IDs must be rejected under trainers
        for pid in ("chronos2_cov", "tabicl_v2", "timesfm25"):
            probs_p = artifacts_mod.validate_model_tools_manifest(
                {**base, "trainers": [{"alias": "t1", "model_id": pid}]}
            )
            self.assertTrue(any("pretrained" in p for p in probs_p), f"{pid}: {probs_p}")

        # Valid trainer passes
        probs_ok = artifacts_mod.validate_model_tools_manifest(
            {**base, "trainers": [{"alias": "t1", "model_id": "lightgbm"}]},
            allowed_models=["lightgbm"],
        )
        self.assertEqual(probs_ok, [])

    # ------------------------------------------------------------------
    # Fix 11 [P2]: _target_dir_name SHA-256 suffix mirrored in client_shim
    # ------------------------------------------------------------------
    def test_11_target_dir_name_collision_free_and_mirrored_in_client_shim(self) -> None:
        d1 = acquire_mod._target_dir_name("org/model", "refs/experiments/run-2026-v1")
        d2 = acquire_mod._target_dir_name("org/model", "refs/experiments/run-2026-v2")
        self.assertNotEqual(d1, d2)

        s1 = acquire_mod._target_dir_name("org/model", "v1/a")
        s2 = acquire_mod._target_dir_name("org/model", "v1_a")
        self.assertNotEqual(s1, s2)
        self.assertEqual(s2, "org__model@v1_a")

        short = acquire_mod._target_dir_name("org/model", "main")
        self.assertEqual(short, "org__model@main")

        # Verify client_shim offline path lookup resolves the exact same directory names
        shim = _load_shim_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rev in ("refs/experiments/run-2026-v1", "refs/experiments/run-2026-v2", "v1/a", "v1_a", "main"):
                dname = acquire_mod._target_dir_name("org/model", rev)
                target = root / dname
                target.mkdir(parents=True, exist_ok=True)
                with (
                    patch.dict(
                        "os.environ",
                        {"ECOGYM_ACQUIRED_MODELS_DIR": str(root), "ECOGYM_JUDGE_MODEL_RPC": "0"},
                        clear=False,
                    ),
                    patch.object(shim, "_resolve_broker_credentials", return_value=("", "")),
                ):
                    resolved = shim.acquired_model_path("org/model", revision=rev)
                self.assertEqual(Path(resolved).resolve(), target.resolve())

    # ------------------------------------------------------------------
    # Fix 12 [P2]: Zero-file download_model_weights fails without clobbering cache
    # ------------------------------------------------------------------
    def test_12_download_model_weights_zero_files_fails_and_preserves_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _dl_good(
                _repo: str, *, local_dir: Path, **_kw: Any
            ) -> tuple[bool, str]:
                (local_dir / "model.safetensors").write_bytes(b"VALID_WEIGHTS_BYTES")
                return True, ""

            def _dl_empty(
                _repo: str, *, local_dir: Path, **_kw: Any
            ) -> tuple[bool, str]:
                # Returns ok=True but downloads 0 files (e.g. unmatched allow_patterns)
                return True, ""

            with (
                patch.object(
                    acquire_mod, "_fetch_hf_model_info", return_value={"sha": "abc1234", "estimated_bytes": 19}
                ),
                patch.object(acquire_mod, "_download_hf_snapshot", side_effect=_dl_good),
            ):
                first = acquire_mod.download_model_weights("org/model", root=root)
            self.assertTrue(first["ok"])
            self.assertEqual(first["files_count"], 1)
            weight_file = Path(first["local_path"]) / "model.safetensors"
            self.assertEqual(weight_file.read_bytes(), b"VALID_WEIGHTS_BYTES")

            with (
                patch.object(
                    acquire_mod, "_fetch_hf_model_info", return_value={"sha": "abc1234", "estimated_bytes": 0}
                ),
                patch.object(acquire_mod, "_download_hf_snapshot", side_effect=_dl_empty),
            ):
                second = acquire_mod.download_model_weights(
                    "org/model", allow_patterns=["*.nonexistent"], root=root
                )
            self.assertFalse(second["ok"])
            self.assertIn("0 files", second["error"])
            # Previously cached valid weights & registry record MUST remain intact!
            self.assertTrue(weight_file.is_file())
            self.assertEqual(weight_file.read_bytes(), b"VALID_WEIGHTS_BYTES")
            reg = acquire_mod.AcquiredResourceRegistry(root)
            rec = reg.get_model("org/model")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["files_count"], 1)

    # ------------------------------------------------------------------
    # Fix 13 [P2]: Compute-slot wait timeout excluded from warmup circuit breaker
    # ------------------------------------------------------------------
    def test_13_compute_slot_wait_timeout_excluded_from_warmup_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(Path(tmp) / "cache"),
                artifacts=artifacts_mod.ArtifactStore(Path(tmp) / "artifacts"),
            )
            try:
                # 1) Direct test of _worker_call_with_arrays expiring during slot wait
                worker_called = {"n": 0}

                @contextlib.contextmanager
                def _slow_slot(cancel: threading.Event | None = None):
                    time.sleep(1.15)
                    yield

                class _FakeWorker:
                    def call(self, *_a: Any, **_k: Any) -> dict[str, Any]:
                        worker_called["n"] += 1
                        return {}

                with (
                    patch.object(broker_mod, "_gpu_slot", _slow_slot),
                    patch.object(b, "_get_worker", return_value=_FakeWorker()),
                    self.assertRaises(broker_mod._ComputeSlotWaitTimeoutError) as ctx,
                ):
                    b._worker_call_with_arrays(
                        "forecast_tsfm",
                        {"model_id": "chronos2_univar"},
                        None,
                        expect_out_arrays=False,
                        lane="gpu",
                        timeout=1.0,
                    )
                self.assertEqual(worker_called["n"], 0)
                self.assertIn("waiting for", str(ctx.exception).lower())
                self.assertIn("lock", str(ctx.exception).lower())

                # 2) warmup_stage_tsfm must NOT trip circuit breaker on _ComputeSlotWaitTimeoutError
                fit_t = np.arange(16, dtype=np.int64)
                fit_v = np.linspace(1.0, 16.0, 16)[:, None]
                st_t = np.arange(16, 20, dtype=np.int64)
                st_v = np.linspace(17.0, 20.0, 4)[:, None]
                spec = {"targets": ["y"], "horizons": [1]}

                with (
                    patch.object(
                        b,
                        "_worker_call_with_arrays",
                        side_effect=broker_mod._ComputeSlotWaitTimeoutError(
                            "model worker op 'forecast_tsfm' timed out waiting for gpu compute slot lock after 5.0s"
                        ),
                    ),
                    self.assertRaises(TimeoutError),
                ):
                    b.warmup_stage_tsfm(
                        "chronos2_univar",
                        stage="val",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=8,
                        timeout=5.0,
                    )
                self.assertEqual(len(b._warmup_failures), 0)

                # 3) Shrunk-budget / transient worker TimeoutError MUST NOT trip circuit breaker,
                #    while deterministic RuntimeError (e.g. CUDA OOM / loader crash) MUST trip it.
                with (
                    patch.object(
                        b,
                        "_worker_call_with_arrays",
                        side_effect=TimeoutError("model worker op 'forecast_tsfm' timed out after 5.0s"),
                    ),
                    self.assertRaises(TimeoutError),
                ):
                    b.warmup_stage_tsfm(
                        "chronos2_univar",
                        stage="val",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=8,
                        timeout=5.0,
                    )
                self.assertEqual(len(b._warmup_failures), 0)

                with (
                    patch.object(
                        b,
                        "_worker_call_with_arrays",
                        side_effect=RuntimeError("CUDA out of memory"),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    b.warmup_stage_tsfm(
                        "chronos2_univar",
                        stage="val",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=8,
                        timeout=5.0,
                    )
                self.assertEqual(len(b._warmup_failures), 1)
            finally:
                b.close()

    # ------------------------------------------------------------------
    # Fix 14 [P2]: ensure_broker(start_http=True) revokes prior HTTP token
    # ------------------------------------------------------------------
    def test_14_ensure_broker_start_http_twice_revokes_prior_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(Path(tmp) / "cache"),
                artifacts=artifacts_mod.ArtifactStore(Path(tmp) / "artifacts"),
            )
            try:
                cfg = config_mod.ModelToolsConfig(model_tools_enabled=True, model_device="cpu")
                ctx = config_mod.ModelToolsContext(config=cfg, broker=b)
                ctx.ensure_broker(start_http=True)
                tok1 = ctx.http_token
                self.assertIsNotNone(tok1)
                self.assertIn(tok1, b._http_sessions)

                ctx.ensure_broker(start_http=True)
                tok2 = ctx.http_token
                self.assertIsNotNone(tok2)
                self.assertNotEqual(tok1, tok2)
                self.assertNotIn(tok1, b._http_sessions)
                self.assertIn(tok2, b._http_sessions)
                self.assertEqual(len(b._http_sessions), 1)

                ctx.release_http_session()
                self.assertIsNone(ctx.http_token)
                self.assertEqual(len(b._http_sessions), 0)
            finally:
                b.close()

    # ------------------------------------------------------------------
    # Fix 15 [P2]: Empty batch (n_items == 0) in _run_tsfm_batch
    # ------------------------------------------------------------------
    def test_15_run_tsfm_batch_empty_batch_short_circuits(self) -> None:
        empty_win = np.zeros((0, 16, 3), dtype=np.float64)
        spec = {"targets": ["y0", "y1"], "horizons": [1, 6, 24]}
        for mid in ("chronos2_cov", "timesfm25", "tirex2"):
            preds, ginfo = worker_main._run_tsfm_batch(
                mid, empty_win, spec, device="cpu", params={"batch_size": 16}
            )
            self.assertEqual(preds.shape, (0, 2, 3))
            self.assertEqual(ginfo["cross_batch_max_diff"], 0.0)
        with self.assertRaises(ValueError):
            worker_main._run_tsfm_batch("nonexistent_tsfm", empty_win, spec, device="cpu", params={})
        # Also test _resolve_target_cov_indices with empty windows
        chosen = worker_main._resolve_target_cov_indices(
            0, 5, np.zeros((0, 16, 5)), live_exog_mask=None, selected_cov_indices=None, max_covariates=2
        )
        self.assertEqual(chosen, [1, 2])

    # ------------------------------------------------------------------
    # Fix 16 [P2]: RevIN.denormalize, nsm_ude_pulse, tirex2, tabicl_v2
    # ------------------------------------------------------------------
    def test_16a_tirex2_preserves_covariates_when_f2p_maps_to_windows(self) -> None:
        captured_items: list[dict[str, Any]] = []

        class _FakeTS:
            def __init__(self, target: Any, past_covariates: Any = None, future_covariates: Any = None) -> None:
                captured_items.append({
                    "target": target.numpy(),
                    "past_covariates": past_covariates.numpy() if past_covariates is not None else None,
                    "future_covariates": future_covariates.numpy() if future_covariates is not None else None,
                })

        class _FakeTiRexModel:
            def forecast(self, ts_items: list[Any], prediction_length: int = 2, **_kw: Any) -> list[np.ndarray]:
                return [np.ones((1, prediction_length), dtype=np.float32) for _ in ts_items]

        fake_torch, fake_nn = _make_fake_torch_module()
        windows = np.zeros((1, 8, 2), dtype=np.float64)
        windows[0, :, 0] = 5.0
        windows[0, :, 1] = 33.0
        covariates = np.zeros((1, 8, 2), dtype=np.float64)
        covariates[0, :, 0] = 111.0
        covariates[0, :, 1] = 222.0
        future_cov = np.full((1, 2, 1), 44.0, dtype=np.float64)

        mod_patch = {} if _HAS_TORCH else {"torch": fake_torch, "torch.nn": fake_nn}
        with (
            patch.dict(sys.modules, mod_patch),
            patch.object(worker_main, "_load_tirex2", return_value=(_FakeTiRexModel(), _FakeTS)),
        ):
            # Case 1: f2p_map=[1] pairs future_covariates[0] with windows[:, :, 1], so BOTH covariates[:, :, 0] and [1]
            # must be preserved in past_covariates!
            captured_items.clear()
            worker_main._run_tsfm_batch(
                "tirex2",
                windows,
                {"targets": ["y"], "horizons": [1, 2]},
                device="cpu",
                params={"batch_size": 1},
                covariates=covariates,
                future_covariates=future_cov,
                future_to_past_col_map=np.array([1], dtype=np.int64),
            )
            self.assertEqual(len(captured_items), 1)
            past_c = captured_items[0]["past_covariates"]
            self.assertIsNotNone(past_c)
            self.assertEqual(past_c.shape, (2, 8))
            np.testing.assert_allclose(past_c[0], 111.0)
            np.testing.assert_allclose(past_c[1], 222.0)
            fut_c = captured_items[0]["future_covariates"]
            np.testing.assert_allclose(fut_c[0, :8], 33.0)
            np.testing.assert_allclose(fut_c[0, 8:], 44.0)

            # Case 2: f2p_map=[-1] pairs future_covariates[0] with covariates[:, :, 0], so ONLY covariates[:, :, 1]
            # goes into past_covariates (no duplication!).
            captured_items.clear()
            worker_main._run_tsfm_batch(
                "tirex2",
                windows,
                {"targets": ["y"], "horizons": [1, 2]},
                device="cpu",
                params={"batch_size": 1},
                covariates=covariates,
                future_covariates=future_cov,
                future_to_past_col_map=np.array([-1], dtype=np.int64),
            )
            past_c2 = captured_items[0]["past_covariates"]
            # windows col 1 (33.0) + covariates col 1 (222.0); covariates col 0 (111.0) is in future_covariates!
            self.assertEqual(past_c2.shape, (2, 8))
            np.testing.assert_allclose(past_c2[0], 33.0)
            np.testing.assert_allclose(past_c2[1], 222.0)
            fut_c2 = captured_items[0]["future_covariates"]
            np.testing.assert_allclose(fut_c2[0, :8], 111.0)
            np.testing.assert_allclose(fut_c2[0, 8:], 44.0)

    def test_16b_tabicl_v2_propagates_last_exc_and_reports_fallback_device(self) -> None:
        rng = np.random.default_rng(23)
        x = rng.normal(size=(16, 3))
        y = x[:, 0] * 2.0

        # Case 1: GPU fails, CPU succeeds -> backend reports tabicl:cpu (not tabicl:cuda)
        fake_tabicl = types.ModuleType("tabicl")

        class _FallbackTabICL:
            def __init__(self, device: str = "cpu", kv_cache: bool = True, **_kw: Any) -> None:
                self.device = device
                self.kv_cache = kv_cache

            def fit(self, _x: np.ndarray, _y: np.ndarray) -> _FallbackTabICL:
                if self.device != "cpu":
                    raise RuntimeError("CUDA out of memory")
                return self

        fake_tabicl.TabICLRegressor = _FallbackTabICL
        with patch.dict(sys.modules, {"tabicl": fake_tabicl}):
            entry = worker_main._fit_tabular_estimator("tabicl_v2", x, y, device="cuda", config={}, seed=0)
        self.assertEqual(entry["backend"], "tabicl:cpu")

        # Case 2: All attempts fail with gated HF error -> original exception propagates
        class _GatedTabICL:
            def __init__(self, device: str = "cpu", kv_cache: bool = True, **_kw: Any) -> None:
                pass

            def fit(self, _x: np.ndarray, _y: np.ndarray) -> _GatedTabICL:
                raise PermissionError("401 Unauthorized: cannot access gated repo jingang/TabICL")

        fake_tabicl.TabICLRegressor = _GatedTabICL
        with patch.dict(sys.modules, {"tabicl": fake_tabicl}), self.assertRaises(PermissionError) as ctx:
            worker_main._fit_tabular_estimator("tabicl_v2", x, y, device="cuda", config={}, seed=0)
        self.assertTrue(worker_main._is_gated_hf_error(ctx.exception))

    def test_16c_revin_denormalize_sign_preserving_clamp_and_nsm_ude_unsorted_horizons(self) -> None:
        fake_torch, fake_nn = _make_fake_torch_module()
        mod_patch = {} if _HAS_TORCH else {"torch": fake_torch, "torch.nn": fake_nn}
        with patch.dict(sys.modules, mod_patch):
            tmod = torch if _HAS_TORCH else fake_torch

            # Build nsm_ude_pulse with unsorted horizons [24, 6, 1] and sorted [1, 6, 24]
            net_unsorted = worker_main._build_torch_sequence_net(
                "nsm_ude_pulse",
                seq_len=8,
                n_targets=1,
                n_exog=0,
                n_horizons=3,
                cfg={"hidden_dim": 8, "predict_residuals": True},
                horizons=[24, 6, 1],
            )
            net_sorted = worker_main._build_torch_sequence_net(
                "nsm_ude_pulse",
                seq_len=8,
                n_targets=1,
                n_exog=0,
                n_horizons=3,
                cfg={"hidden_dim": 8, "predict_residuals": True},
                horizons=[1, 6, 24],
            )
            # Cumulative ODE integration time must stay strictly within [0, 1.0]
            self.assertAlmostEqual(sum(net_unsorted.h_deltas), 1.0, places=6)
            self.assertEqual(net_unsorted.h_deltas, net_sorted.h_deltas)
            self.assertEqual(net_unsorted.gather_indices, (2, 1, 0))

            # Share identical weights and verify unsorted output is exact permutation of sorted output
            if _HAS_TORCH:
                net_unsorted.load_state_dict(net_sorted.state_dict())
            else:
                net_unsorted.seq_enc = net_sorted.seq_enc
                net_unsorted.drift = net_sorted.drift
                net_unsorted.dec = net_sorted.dec

            y_in = tmod.tensor(np.arange(8, dtype=np.float32).reshape(1, 8, 1))
            out_sorted = net_sorted(y_in).detach().cpu().numpy()
            out_unsorted = net_unsorted(y_in).detach().cpu().numpy()
            np.testing.assert_allclose(out_unsorted[:, 0, :], out_sorted[:, 2, :], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(out_unsorted[:, 1, :], out_sorted[:, 1, :], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(out_unsorted[:, 2, :], out_sorted[:, 0, :], rtol=1e-5, atol=1e-6)

            # RevIN.denormalize with weight = -eps^2 (-1e-10) must NOT divide by zero!
            revin = net_sorted.revin
            y_val = tmod.tensor(np.array([[[2.0]]], dtype=np.float32))
            mean_val = tmod.tensor(np.array([[[10.0]]], dtype=np.float32))
            std_val = tmod.tensor(np.array([[[1.0]]], dtype=np.float32))

            for w_val, expected_sign in ((-1e-10, -1.0), (0.0, 1.0), (-2.0, -1.0)):
                if _HAS_TORCH:
                    with torch.no_grad():
                        revin.weight.fill_(w_val)
                else:
                    revin.weight = _FakeTensor(np.array([[[w_val]]], dtype=np.float32))
                revin.residual_mode = True
                res_out = revin.denormalize(y_val, mean_val, std_val).detach().cpu().numpy()
                self.assertTrue(np.all(np.isfinite(res_out)))
                self.assertEqual(math.copysign(1.0, float(res_out[0, 0, 0])), expected_sign)

                revin.residual_mode = False
                full_out = revin.denormalize(y_val, mean_val, std_val).detach().cpu().numpy()
                self.assertTrue(np.all(np.isfinite(full_out)))


if __name__ == "__main__":
    unittest.main()
