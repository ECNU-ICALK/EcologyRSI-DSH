"""Comprehensive unit and regression tests for V22 Mode B model-runtime fixes.

Covers all 8 findings from audit #209 (P1 #1-#4, P2 #5-#8) plus the runtime
``client_shim``/``broker`` side of #214 P1 #6 (Track-2 ``model_def.py`` contract):

1. [#209 P1 #1] ``sequence_features.py``: cross-domain / multi-horizon ``h_eff_s``
   train/serve parity (avoiding ``trained_max_h`` inflation on shorter-horizon partitions).
2. [#209 P1 #2] ``tabular_features.py``, ``client_shim.py``, ``broker.py``: no silent
   column swaps or non-numeric DataFrame crashes on future/history extraction, and
   unconditional assignment of subsetted ``eff_hist_cols`` / ``eff_fut_cols``.
3. [#209 P1 #3] ``client_shim.py``: ``list[dict]`` record-list support (payload, explicit
   history keys, future) + excluding ``segment_id`` and non-numeric metadata from dicts.
4. [#209 P1 #4] ``worker_main.py``: persisting ``control_head_active`` across save/reload
   and neutralizing constrained/unconstrained ``fut_linear.weight`` when two-stage
   orthogonal training exits during Stage 1 (verified with real PyTorch).
5. [#209 P2 #5] ``worker_main.py``: shared deadline across partitions and
   ``pytorch_tabm_multi`` outputs so ``max_seconds`` is never multiplied by ``P``.
6. [#209 P2 #6] ``worker_main.py``: segment-first ``_causal_impute_1d`` before lookback
   slicing in ``_prepare_torch_sequence_inputs`` (matching training).
7. [#209 P2 #7] ``worker_main.py``: TSFM VRAM cache eviction for stale same-family
   entries + chunked PyTorch inference (2048 tabm / 256 seq).
8. [#209 P2 #8] ``catalog.py``: ``realmlp`` lists ``pytabkit`` in ``optional_packages``
   (matching ``tabm``) and probes ``ready`` under torch-only core profile.
9. [#214 P1 #6] ``client_shim.py`` & ``broker.py``: Track-2 ``is_sandbox_py``
   ``predict_artifact`` contract (``time``, ``history_len``, optional ``context_length``
   tail slicing, and ``control_blind`` action-column zeroing).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_MODELS_DIR = _SRC_DIR / "ecogym" / "episodes" / "models"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ecogym.episodes.models import artifacts as artifacts_mod  # noqa: E402
from ecogym.episodes.models import broker as broker_mod  # noqa: E402
from ecogym.episodes.models import catalog as catalog_mod  # noqa: E402
from ecogym.episodes.models import client_shim as shim_mod  # noqa: E402
from ecogym.episodes.models import sequence_features as sf  # noqa: E402
from ecogym.episodes.models import tabular_features as tf  # noqa: E402
from ecogym.episodes.models import worker_main  # noqa: E402
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext  # noqa: E402


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


_PY310_TORCH_EXE = Path(
    os.environ.get("ECOGYM_TEST_TORCH_PYTHON")
    or (Path.home() / "anaconda" / "envs" / "py310" / "bin" / "python")
)
_PANDAS31_EXE = Path(
    os.environ.get("ECOGYM_TEST_PANDAS_PYTHON")
    or (Path.home() / ".ecogym" / "runtime" / "python" / "bin" / "python")
)


class _FakeDatetimeIndex:
    """Minimal pandas DatetimeIndex stub supporting ``dtype``, ``tz``, and ``to_numpy``."""

    def __init__(self, dt64_s: np.ndarray, *, tz: str | None = None) -> None:
        self._arr = np.asarray(dt64_s, dtype="datetime64[s]")
        self.dtype = self._arr.dtype
        self.tz = tz

    def tz_convert(self, target: str) -> _FakeDatetimeIndex:
        return _FakeDatetimeIndex(self._arr, tz=target)

    def tz_localize(self, target: str | None) -> _FakeDatetimeIndex:
        return _FakeDatetimeIndex(self._arr, tz=target)

    def to_numpy(self, dtype: Any = None) -> np.ndarray:
        return self._arr.astype(dtype) if dtype is not None else self._arr


class _MiniDataFrame:
    """Minimal pandas-compatible DataFrame stub supporting ``select_dtypes``, ``attrs``, and ``index``."""

    def __init__(
        self,
        data: dict[str, Any],
        *,
        attrs: dict[str, Any] | None = None,
        index: Any = None,
    ) -> None:
        self._data: dict[str, list[Any]] = {str(k): list(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.attrs: dict[str, Any] = dict(attrs or {})
        self.index = index

    def __len__(self) -> int:
        if not self.columns:
            return 0
        return len(self._data[self.columns[0]])

    def __getitem__(self, cols: Any) -> Any:
        if isinstance(cols, (list, tuple)):
            return _MiniDataFrame({c: self._data[c] for c in cols}, attrs=self.attrs, index=self.index)
        return np.asarray(self._data[cols])

    def select_dtypes(self, include: Any = None) -> _MiniDataFrame:
        keep: dict[str, list[Any]] = {}
        for col, vals in self._data.items():
            if not vals or all(isinstance(v, (int, float, bool, np.number, np.bool_)) for v in vals):
                keep[col] = vals
        return _MiniDataFrame(keep, attrs=self.attrs, index=self.index)

    def to_numpy(self, dtype: Any = None, copy: bool = False) -> np.ndarray:
        if not self.columns:
            return np.zeros((len(self), 0), dtype=dtype or np.float64)
        cols = [np.asarray(self._data[c], dtype=dtype) for c in self.columns]
        arr = np.column_stack(cols)
        return arr.copy() if copy else arr


def _load_installed_shim(tmp_dir: Path, mod_name: str) -> Any:
    shim_path = shim_mod.install_pyshim(tmp_dir)
    spec = importlib.util.spec_from_file_location(mod_name, str(shim_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cd_prefix_item(
    task_id: str,
    *,
    step: str,
    horizons: list[int],
    n_rows: int = 80,
    seed: int = 0,
) -> dict[str, Any]:
    """Create a synthetic task item with monotone/trending future covariates to expose horizon skew."""

    rng = np.random.default_rng(seed)
    t = np.arange(n_rows, dtype=np.float64)
    u_act = 0.2 * t + 0.05 * np.sin(t / 3.0)
    env_c = 15.0 + 0.3 * t + rng.normal(0.0, 0.05, size=n_rows)
    y = 10.0 + 0.5 * u_act + 0.1 * env_c
    cols = ["y", "u_act", "env_c"]
    vals = np.column_stack([y, u_act, env_c])
    fcols = ["u_act", "env_c"]
    max_h = max(horizons)
    fit_fut = np.full((n_rows, max_h, len(fcols)), np.nan, dtype=np.float64)
    for r in range(n_rows):
        for k in range(max_h):
            if r + 1 + k < n_rows:
                fit_fut[r, k, 0] = u_act[r + 1 + k]
                fit_fut[r, k, 1] = env_c[r + 1 + k]
    spec = {
        "task": task_id,
        "step": step,
        "targets": ["y"],
        "horizons": list(horizons),
        "season_steps": 1,
        "columns": [
            {"name": "y", "role": "target"},
            {"name": "u_act", "role": "action"},
            {"name": "env_c", "role": "environment"},
        ],
        "known_future_columns": list(fcols),
        "known_future_specs": [
            {"name": "u_act", "role": "action"},
            {"name": "env_c", "role": "environment"},
        ],
    }
    return {
        "task_id": task_id,
        "stage": "calibration_fit_prefix",
        "step": step,
        "columns": cols,
        "values": vals,
        "spec": spec,
        "future_columns": list(fcols),
        "fit_future": fit_fut,
    }


class V22ReviewModelsTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. [#209 P1 #1] Cross-domain / multi-horizon h_eff_s train/serve parity
    # ------------------------------------------------------------------
    def test_01_sequence_features_multi_horizon_cd1_train_serve_parity(self) -> None:
        """6-step task in a (H=[1,6,24], H=[1,3,6]) suite must match training role_future_series exactly."""

        it_long = _make_cd_prefix_item("dom_a.long@1", step="1h", horizons=[1, 6, 24], n_rows=90, seed=1)
        it_short = _make_cd_prefix_item("dom_b.short@1", step="1d", horizons=[1, 3, 6], n_rows=60, seed=2)

        payload, ci, schema = sf.build_sequence_train_payload([it_long, it_short])
        self.assertTrue(ci)
        self.assertEqual(schema["trained_max_horizon"], 24)
        self.assertEqual(len(payload["histories"]), 2)

        # Training matrix for task B (index 1) at origin r_orig = 50 (tail up to row 50 inclusive)
        train_mat_short = payload["histories"][1]
        r_orig = 50
        hist_prefix = it_short["values"][: r_orig + 1]
        fut_at_orig = it_short["fit_future"][r_orig]  # shape (6, 2)
        self.assertEqual(fut_at_orig.shape, (6, 2))

        prep = sf.featurize_sequence_inference(
            hist_prefix,
            future=fut_at_orig,
            spec=it_short["spec"],
            feature_schema=schema,
            history_columns=it_short["columns"],
            future_columns=it_short["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 3, 6],
            trained_future_columns=schema["future_columns"],
            expected_input_cols=schema["expected_input_cols"],
            expected_n_fut=len(schema["future_columns"]),
            lookback=24,
        )
        serve_mat = prep["model_histories"][0][0]
        # Compare lookback rows well before r_orig - 6 (e.g. row 10, where old h_eff_s=24 diverged by ~1.50)
        offset = (r_orig + 1) - serve_mat.shape[0]
        train_slice = train_mat_short[offset : r_orig + 1]
        self.assertEqual(serve_mat.shape, train_slice.shape)
        # Rows 0..t_tail-7 (strictly interior to history) and row t_tail-1 (using fut_at_orig) must match bit-for-bit!
        max_diff = float(np.max(np.abs(serve_mat[: -6] - train_slice[: -6])))
        self.assertLessEqual(max_diff, 1e-12)
        np.testing.assert_allclose(serve_mat[-1], train_slice[-1], atol=1e-12)

        # Also check when spec omits 'horizons' and trained_horizons=[1,3,6] (partition horizons) with future=None
        spec_no_h = {k: v for k, v in it_short["spec"].items() if k != "horizons"}
        prep_part = sf.featurize_sequence_inference(
            hist_prefix,
            future=None,
            spec=spec_no_h,
            feature_schema=schema,
            history_columns=it_short["columns"],
            future_columns=it_short["future_columns"],
            trained_targets=["y"],
            trained_horizons=[1, 3, 6],
            trained_future_columns=schema["future_columns"],
            expected_input_cols=schema["expected_input_cols"],
            expected_n_fut=len(schema["future_columns"]),
            lookback=24,
        )
        serve_part_mat = prep_part["model_histories"][0][0]
        np.testing.assert_allclose(serve_part_mat[:-6], train_slice[:-6], atol=1e-12)

        # Fallback to trained_max_h ONLY when neither fut_o nor horizons specifies a horizon;
        # when fut_o (length 6) IS provided without horizon metadata, h_eff_s uses fut_o.shape[0] = 6!
        schema_no_tr_h = {k: v for k, v in schema.items() if k != "trained_horizons"}
        prep_fut_only = sf.featurize_sequence_inference(
            hist_prefix,
            future=fut_at_orig,
            spec=spec_no_h,
            feature_schema=schema_no_tr_h,
            history_columns=it_short["columns"],
            future_columns=it_short["future_columns"],
            trained_targets=["y"],
            trained_horizons=(),
            trained_future_columns=schema["future_columns"],
            expected_input_cols=schema["expected_input_cols"],
            expected_n_fut=len(schema["future_columns"]),
            lookback=24,
        )
        np.testing.assert_allclose(prep_fut_only["model_histories"][0][0][:-6], train_slice[:-6], atol=1e-12)

        prep_fb = sf.featurize_sequence_inference(
            hist_prefix,
            future=None,
            spec=spec_no_h,
            feature_schema=schema_no_tr_h,
            history_columns=it_short["columns"],
            future_columns=it_short["future_columns"],
            trained_targets=["y"],
            trained_horizons=(),
            trained_future_columns=schema["future_columns"],
            expected_input_cols=schema["expected_input_cols"],
            expected_n_fut=len(schema["future_columns"]),
            lookback=24,
        )
        # With trained_max_h=24 fallback, far_dz at row 10 looks 24 steps ahead (strictly larger than 6-step far_dz)
        serve_fb_mat = prep_fb["model_histories"][0][0]
        self.assertGreater(float(np.max(np.abs(serve_fb_mat[10] - train_slice[10]))), 0.5)

    # ------------------------------------------------------------------
    # 2. [#209 P1 #2] Column swap/misalignment & non-numeric DataFrame safety
    # ------------------------------------------------------------------
    def test_02_tabular_and_sequence_future_history_column_alignment_no_swap(self) -> None:
        """_extract_future_matrix_and_cols & _extract_history_matrix_and_cols never swap or crash on non-numeric."""

        df = _MiniDataFrame({
            "u2": [20.0, 21.0, 22.0],
            "u1": [1.0, 2.0, 3.0],
            "note": ["a", "b", "c"],
            "segment_id": [0, 0, 0],
        })
        # Reordered future_columns must reorder matrix (NOT silently label u2 as u1!)
        arr, cols = tf._extract_future_matrix_and_cols(df, future_columns=["u1", "u2"])
        assert arr is not None
        self.assertEqual(cols, ["u1", "u2"])
        self.assertEqual(arr.shape, (3, 2))
        np.testing.assert_allclose(arr[:, 0], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(arr[:, 1], [20.0, 21.0, 22.0])

        # Subset future_columns must slice shape to (3, 1)
        arr_sub, cols_sub = tf._extract_future_matrix_and_cols(df, future_columns=["u1"])
        assert arr_sub is not None
        self.assertEqual(cols_sub, ["u1"])
        self.assertEqual(arr_sub.shape, (3, 1))
        np.testing.assert_allclose(arr_sub[:, 0], [1.0, 2.0, 3.0])

        # Partially missing future_columns returns only present columns without mislabeling
        arr_miss, cols_miss = tf._extract_future_matrix_and_cols(df, future_columns=["missing", "u1"])
        assert arr_miss is not None
        self.assertEqual(cols_miss, ["u1"])
        self.assertEqual(arr_miss.shape, (3, 1))
        np.testing.assert_allclose(arr_miss[:, 0], [1.0, 2.0, 3.0])

        # Default extraction skips non-numeric string and segment_id
        arr_def, cols_def = tf._extract_future_matrix_and_cols(df)
        assert arr_def is not None
        self.assertEqual(cols_def, ["u2", "u1"])
        self.assertEqual(arr_def.shape, (3, 2))

        # Only-non-numeric DataFrame returns (None, []) cleanly without crashing
        df_str_only = _MiniDataFrame({"note": ["a", "b"], "segment_id": [0, 0]})
        arr_empty, cols_empty = tf._extract_future_matrix_and_cols(df_str_only)
        self.assertIsNone(arr_empty)
        self.assertEqual(cols_empty, [])

        # Mapping future with reordered keys, string metadata, datetime64, and segment_id
        fut_dict = {
            "u2": [20.0, 21.0],
            "u1": [1.0, 2.0],
            "note": ["x", "y"],
            "ts": np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]"),
            "segment_id": [0, 0],
        }
        arr_d, cols_d = tf._extract_future_matrix_and_cols(fut_dict, future_columns=["u1", "u2"])
        assert arr_d is not None
        self.assertEqual(cols_d, ["u1", "u2"])
        np.testing.assert_allclose(arr_d[:, 0], [1.0, 2.0])
        np.testing.assert_allclose(arr_d[:, 1], [20.0, 21.0])

        arr_d2, cols_d2 = tf._extract_future_matrix_and_cols(fut_dict)
        assert arr_d2 is not None
        self.assertEqual(cols_d2, ["u2", "u1"])

        # History DataFrame skips segment_id (while returning seg_arr) and non-numeric columns
        h_arr, h_cols, h_seg = tf._extract_history_matrix_and_cols(df, history_columns=["missing", "u1", "note"])
        self.assertEqual(h_cols, ["u1"])
        self.assertEqual(h_arr.shape, (3, 1))
        np.testing.assert_allclose(h_arr[:, 0], [1.0, 2.0, 3.0])
        assert h_seg is not None
        np.testing.assert_array_equal(h_seg, [0, 0, 0])

    @unittest.skipUnless(_safe_is_file(_PANDAS31_EXE), "requires pandas 3.1.0 runtime Python")
    def test_02b_real_pandas31_future_history_and_shim_extraction(self) -> None:
        """Live pandas 3.1.0 verification: reordered columns, StringDtype, datetime64, bool, and shim."""

        script = textwrap.dedent(
            f"""
            import importlib.util, sys, tempfile
            from pathlib import Path
            import numpy as np
            import pandas as pd

            sys.path.insert(0, {str(_SRC_DIR)!r})
            from ecogym.episodes.models import client_shim as shim_mod
            from ecogym.episodes.models import tabular_features as tf
            from ecogym.episodes.models import sequence_features as sf

            df = pd.DataFrame({{
                "u2": [20.0, 21.0, 22.0],
                "u1": [1.0, 2.0, 3.0],
                "flag": [True, False, True],
                "note": ["a", "b", "c"],
                "ts": pd.date_range("2025-01-01", periods=3, freq="h"),
                "segment_id": [7, 7, 8],
            }})

            # 1) tabular_features._extract_future_matrix_and_cols
            a1, c1 = tf._extract_future_matrix_and_cols(df, future_columns=["u1", "u2"])
            assert c1 == ["u1", "u2"], c1
            assert a1.shape == (3, 2), a1.shape
            np.testing.assert_allclose(a1[:, 0], [1.0, 2.0, 3.0])
            np.testing.assert_allclose(a1[:, 1], [20.0, 21.0, 22.0])

            a2, c2 = tf._extract_future_matrix_and_cols(df, future_columns=["u1"])
            assert c2 == ["u1"] and a2.shape == (3, 1), (c2, a2.shape)

            a3, c3 = tf._extract_future_matrix_and_cols(df)
            assert c3 == ["u2", "u1", "flag"], c3
            assert a3.shape == (3, 3), a3.shape
            assert float(np.max(np.abs(a3))) < 100.0, "datetime64 leaked into floats!"

            # 2) sequence_features.extract_future_matrix_and_cols delegates cleanly
            a4, c4 = sf.extract_future_matrix_and_cols(df, future_columns=["missing", "u1"])
            assert c4 == ["u1"] and a4.shape == (3, 1), (c4, a4.shape)
            np.testing.assert_allclose(a4[:, 0], [1.0, 2.0, 3.0])

            # 3) client_shim extractors & predict_artifact wire capture
            with tempfile.TemporaryDirectory() as tmp:
                p = shim_mod.install_pyshim(Path(tmp))
                sp = importlib.util.spec_from_file_location("_shim_pd31", str(p))
                mod = importlib.util.module_from_spec(sp)
                sp.loader.exec_module(mod)

                captured = {{}}
                def fake_dispatch(method, wire, arrays):
                    captured["method"] = method
                    captured["wire"] = wire
                    captured["arrays"] = arrays
                    return {{"output_kind": "array"}}, {{"predictions": np.zeros((1,))}}

                mod._dispatch = fake_dispatch
                mod.predict_artifact(
                    "d" * 64,
                    df,
                    future=df,
                    history_columns=["missing", "u1", "u2"],
                    future_columns=["missing", "u1"],
                    spec={{"targets": ["u1"], "horizons": [1]}},
                )
                assert captured["wire"]["history_columns"] == ["u1", "u2"], captured["wire"]
                assert captured["wire"]["future_columns"] == ["u1"], captured["wire"]
                np.testing.assert_allclose(captured["arrays"]["history_tail"][:, 0], [1.0, 2.0, 3.0])
                np.testing.assert_allclose(captured["arrays"]["history_tail"][:, 1], [20.0, 21.0, 22.0])
                np.testing.assert_allclose(captured["arrays"]["future"][:, 0], [1.0, 2.0, 3.0])
                np.testing.assert_array_equal(captured["arrays"]["segment_id"], [7, 7, 8])

                # DatetimeIndex coordinate extraction on pandas 3.1.0 (datetime64[us] default!)
                df_dt = pd.DataFrame(
                    {{"y": [10.0, 11.0, 12.0], "u": [1.0, 2.0, 3.0]}},
                    index=pd.date_range("2025-01-01 00:00", periods=3, freq="h"),
                )
                captured.clear()
                mod.predict_artifact("d" * 64, df_dt, spec={{"targets": ["y"], "horizons": [1], "step": "1h"}})
                t_inf = captured["arrays"]["_ecogym_inferred_time"]
                assert t_inf.dtype == np.int64, t_inf.dtype
                epoch_s = int(np.datetime64("1899-12-30T00:00", "s").astype(np.int64))
                expected_t0 = (int(np.datetime64("2025-01-01T00:00", "s").astype(np.int64)) - epoch_s) // 3600
                np.testing.assert_array_equal(t_inf, [expected_t0, expected_t0 + 1, expected_t0 + 2])

            print("PANDAS31_OK")
            """
        )
        proc = subprocess.run(
            [str(_PANDAS31_EXE), "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("PANDAS31_OK", proc.stdout)

    def test_02c_broker_unconditionally_updates_subsetted_eff_cols(self) -> None:
        """broker.predict_artifact must not mislabel col 0 as 'missing' when columns=['missing', 'a']."""

        df_hist = _MiniDataFrame({"b": [10.0, 11.0, 12.0], "a": [1.0, 2.0, 3.0]})
        df_fut = _MiniDataFrame({"u2": [20.0, 21.0], "u1": [5.0, 6.0]})
        spec = {
            "targets": ["a"],
            "horizons": [1, 2],
            "columns": [{"name": "a", "role": "target"}],
            "known_future_columns": ["u1"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = artifacts_mod.ArtifactStore(root / "arts")
            model_def_src = textwrap.dedent(
                """
                import numpy as np

                def predict(weights_path, arrays, manifest, spec):
                    assert list(spec.get("_history_columns") or []) == ["a"], spec.get("_history_columns")
                    assert list(spec.get("_future_columns") or []) == ["u1"], spec.get("_future_columns")
                    ht = np.asarray(arrays["history_tail"], dtype=np.float64)
                    ft = np.asarray(arrays["future"], dtype=np.float64)
                    assert ht.shape == (3, 1), ht.shape
                    assert ft.shape == (2, 1), ft.shape
                    return {"a": [float(ht[-1, 0]) + float(ft[0, 0]), float(ht[-1, 0]) + float(ft[1, 0])]}
                """
            )
            art = store.save(
                name="broker_subset_cols",
                kind="sequence_custom",
                trainer="custom:test_subset.py",
                weights={"w": np.array([1.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                train_tasks=["t1"],
            )
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                # 1) Top-level DataFrame + future kwarg with partially missing column lists
                fc1, _ = broker.predict_artifact(
                    art["digest"],
                    df_hist,
                    future=df_fut,
                    columns=["missing", "a"],
                    future_columns=["missing_f", "u1"],
                    spec=spec,
                )
                self.assertEqual(fc1, {"a": [8.0, 9.0]})

                # 2) Explicit dict payload with DataFrame history_tail & future
                fc2, _ = broker.predict_artifact(
                    art["digest"],
                    {"history_tail": df_hist, "future": df_fut},
                    columns=["missing", "a"],
                    future_columns=["missing_f", "u1"],
                    spec=spec,
                )
                self.assertEqual(fc2, {"a": [8.0, 9.0]})

                # 3) Column-dict payload with partially missing columns
                fc3, _ = broker.predict_artifact(
                    art["digest"],
                    {"b": [10.0, 11.0, 12.0], "a": [1.0, 2.0, 3.0], "note": ["x", "y", "z"]},
                    future={"u2": [20.0, 21.0], "u1": [5.0, 6.0], "note": ["p", "q"]},
                    columns=["missing", "a"],
                    future_columns=["missing_f", "u1"],
                    spec=spec,
                )
                self.assertEqual(fc3, {"a": [8.0, 9.0]})
            finally:
                broker.close()

    # ------------------------------------------------------------------
    # 3. [#209 P1 #3] client_shim list[dict] records & dict metadata filtering
    # ------------------------------------------------------------------
    def test_03_client_shim_records_list_and_dict_metadata_filtering(self) -> None:
        """client_shim handles list[dict] in payload/history_tail/future and excludes segment_id/strings in dicts."""

        records_hist = [
            {"y": 1.0, "x": 10.0, "note": "row0", "segment_id": 2},
            {"y": 2.0, "x": 20.0, "note": "row1", "segment_id": 2},
            {"y": 3.0, "x": 30.0, "note": "row2", "segment_id": 3},
        ]
        records_fut = [
            {"u2": 200.0, "u1": 5.0, "label": "f0"},
            {"u2": 210.0, "u1": 6.0, "label": "f1"},
        ]
        spec = {"targets": ["y"], "horizons": [1, 2]}

        with tempfile.TemporaryDirectory() as tmp:
            client = _load_installed_shim(Path(tmp), "_test_v22_shim_records")
            captured: dict[str, Any] = {}

            def fake_dispatch(method: str, wire: dict[str, Any], arrays: dict[str, np.ndarray] | None) -> Any:
                captured["method"] = method
                captured["wire"] = dict(wire)
                captured["arrays"] = dict(arrays or {})
                return {"output_kind": "forecasts", "forecasts": {"y": [1.0, 2.0]}}, {}

            client._dispatch = fake_dispatch

            # (a) Top-level payload=list[dict] + future=list[dict] + reordered future_columns
            client.predict_artifact(
                "a" * 64,
                records_hist,
                future=records_fut,
                future_columns=["u1", "u2"],
                spec=spec,
            )
            self.assertEqual(captured["wire"]["history_columns"], ["y", "x"])
            self.assertEqual(captured["wire"]["future_columns"], ["u1", "u2"])
            self.assertEqual(captured["arrays"]["history_tail"].shape, (3, 2))
            np.testing.assert_allclose(captured["arrays"]["history_tail"][:, 0], [1.0, 2.0, 3.0])
            np.testing.assert_array_equal(captured["arrays"]["segment_id"], [2, 2, 3])
            np.testing.assert_allclose(captured["arrays"]["future"][:, 0], [5.0, 6.0])
            np.testing.assert_allclose(captured["arrays"]["future"][:, 1], [200.0, 210.0])

            # (b) Explicit dict {"history_tail": records_hist, "future": records_fut}
            captured.clear()
            client.predict_artifact(
                "a" * 64,
                {"history_tail": records_hist, "future": records_fut},
                history_columns=["x", "y"],
                future_columns=["u1"],
                spec=spec,
            )
            self.assertEqual(captured["wire"]["history_columns"], ["x", "y"])
            self.assertEqual(captured["wire"]["future_columns"], ["u1"])
            np.testing.assert_allclose(captured["arrays"]["history_tail"][:, 0], [10.0, 20.0, 30.0])
            np.testing.assert_allclose(captured["arrays"]["history_tail"][:, 1], [1.0, 2.0, 3.0])
            np.testing.assert_array_equal(captured["arrays"]["segment_id"], [2, 2, 3])
            self.assertEqual(captured["arrays"]["future"].shape, (2, 1))
            np.testing.assert_allclose(captured["arrays"]["future"][:, 0], [5.0, 6.0])

            # (c) Column-dict payload with spec set must exclude segment_id & string/datetime metadata
            captured.clear()
            col_dict = {
                "y": [1.0, 2.0, 3.0],
                "x": [10.0, 20.0, 30.0],
                "segment_id": [4, 4, 5],
                "note": ["s0", "s1", "s2"],
                "ts": np.array(["2025-01-01", "2025-01-02", "2025-01-03"], dtype="datetime64[D]"),
            }
            client.predict_artifact("a" * 64, col_dict, spec=spec)
            self.assertEqual(captured["wire"]["history_columns"], ["y", "x"])
            self.assertEqual(captured["arrays"]["history_tail"].shape, (3, 2))
            np.testing.assert_array_equal(captured["arrays"]["segment_id"], [4, 4, 5])

            # (d) fit_sequence / predict_sequence with reordered future DataFrame + future_columns
            df_fut = _MiniDataFrame({"u2": [20.0, 21.0], "u1": [1.0, 2.0], "note": ["a", "b"]})
            captured.clear()
            client._dispatch = lambda m, w, a: (
                captured.update({"wire": w, "arrays": a}),
                ({"handle": "h1", "forecasts": {"y": [1.0, 2.0]}}, {}),
            )[1]
            client.fit_sequence("dlinear_revin", records_hist, spec, future=df_fut, future_columns=["u1", "u2"])
            self.assertEqual(captured["wire"]["future_columns"], ["u1", "u2"])
            np.testing.assert_allclose(captured["arrays"]["future"][:, 0], [1.0, 2.0])
            np.testing.assert_allclose(captured["arrays"]["future"][:, 1], [20.0, 21.0])

            captured.clear()
            client.predict_sequence("h1", records_hist, future=df_fut, future_columns=["u1", "u2"], spec=spec)
            self.assertEqual(captured["wire"]["future_columns"], ["u1", "u2"])
            np.testing.assert_allclose(captured["arrays"]["future"][:, 0], [1.0, 2.0])

    # ------------------------------------------------------------------
    # 4. [#209 P1 #4] Real PyTorch two_stage_orthogonal + action_monotonicity reload
    # ------------------------------------------------------------------
    @unittest.skipUnless(_safe_is_file(_PY310_TORCH_EXE), "requires py310 PyTorch environment")
    def test_04_two_stage_monotonicity_stage1_early_exit_reload_stays_control_inactive(self) -> None:
        """Real PyTorch save/reload (single & partitioned) must keep control_head_active=False after Stage 1 exit."""

        script = textwrap.dedent(
            f"""
            import sys, tempfile
            from pathlib import Path
            import numpy as np
            import torch

            sys.path.insert(0, {str(_MODELS_DIR)!r})
            import worker_main as wm

            rng = np.random.default_rng(7)
            n = 60
            y = 10.0 + 0.1 * np.arange(n) + rng.normal(0.0, 0.05, size=n)
            ex = rng.normal(size=n)
            hist = np.column_stack([y, ex])
            # 2 future columns: col 0 constrained (+1), col 1 unconstrained (None)
            fut_3d = rng.normal(size=(n, 3, 2))
            spec = {{
                "targets": ["y"],
                "horizons": [1, 2, 3],
                "known_future_columns": ["u_pos", "u_free"],
                "known_future_specs": [
                    {{"name": "u_pos", "role": "action"}},
                    {{"name": "u_free", "role": "environment"}},
                ],
            }}

            # (A) Single-partition artifact: Stage 1 exits immediately via tiny max_seconds
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "single"
                cfg = {{
                    "epochs": 10,
                    "lookback": 12,
                    "two_stage_orthogonal": True,
                    "action_monotonicity": [[1], [None]],
                    "max_seconds": 1e-6,
                }}
                res = wm._save_standalone_artifact(
                    "dlinear_revin",
                    "sequence_forecaster",
                    {{"history": hist, "future": fut_3d}},
                    out_dir,
                    device="cpu",
                    config=cfg,
                    seed=0,
                    spec=spec,
                )
                assert res["metrics"].get("stage2_ran") == 0.0, res["metrics"]
                assert res["config"].get("control_head_active") is False, res["config"]

                manifest = {{
                    "trainer": "dlinear_revin",
                    "kind": "sequence_forecaster",
                    "config": res["config"],
                    "feature_schema": {{}},
                }}
                loaded = wm._load_artifact_model_cached(Path(res["weights_path"]), manifest, "cpu")
                net = loaded["entry"]["net"]
                assert net.control_head_active is False, "control_head_active reset to True on reload!"
                assert loaded["entry"]["control_head_active"] is False

                # Even if someone inspected effective_fut_linear_weight() directly, constrained entries
                # are neutralized to -50.0 (softplus(-50) ~= 1.9e-22) and unconstrained to exact 0.0!
                raw_w = net.fut_linear.weight.detach().cpu().numpy()
                assert float(raw_w[0, 0]) == -50.0 and float(raw_w[0, 2]) == -50.0, raw_w
                assert float(raw_w[0, 1]) == 0.0 and float(raw_w[0, 3]) == 0.0, raw_w
                eff_w = net.effective_fut_linear_weight().detach().cpu().numpy()
                assert float(np.max(np.abs(eff_w))) < 1e-20, f"non-zero effective fut weight: {{eff_w}}"
                assert float(eff_w[0, 1]) == 0.0 and float(eff_w[0, 3]) == 0.0, eff_w

                # Compare in-memory fit_sequence_estimator vs reloaded SafeTensors predictions
                in_mem_entry = wm._fit_sequence_estimator(
                    "dlinear_revin",
                    hist,
                    spec,
                    device="cpu",
                    config=cfg,
                    seed=0,
                    future=fut_3d,
                    future_columns=["u_pos", "u_free"],
                )
                assert in_mem_entry["control_head_active"] is False
                fut_zero = np.zeros((3, 2), dtype=np.float64)
                fut_big = np.full((3, 2), 5.0, dtype=np.float64)
                fcols_t = ["u_pos", "u_free"]
                p_mem = wm._predict_sequence_entry(
                    in_mem_entry, hist[-24:], future=fut_big, future_columns=fcols_t
                )
                p0 = wm._predict_sequence_entry(
                    loaded["entry"], hist[-24:], future=fut_zero, future_columns=fcols_t
                )
                p5 = wm._predict_sequence_entry(
                    loaded["entry"], hist[-24:], future=fut_big, future_columns=fcols_t
                )
                diff = float(np.max(np.abs(p0 - p5)))
                assert diff == 0.0, f"reloaded Stage-1-exited model reacted to future: diff={{diff}}"
                assert float(np.max(np.abs(p_mem - p5))) < 1e-6, f"in-memory vs reloaded diverged: {{p_mem}} vs {{p5}}"

            # (B) Partitioned artifact: Stage 1 exits early on both partitions -> persisted in parts_meta
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "part"
                spec_part = {{
                    **spec,
                    "horizons": [1, 2, 3, 6],
                    "series_partitions": [
                        {{"step": "1d", "horizons": [1, 2, 3], "season_steps": 1}},
                        {{"step": "1h", "horizons": [1, 3, 6], "season_steps": 1}},
                    ],
                }}
                fut_6 = rng.normal(size=(n, 6, 2))
                res_p = wm._save_standalone_artifact(
                    "dlinear_revin",
                    "sequence_forecaster",
                    {{"history_0": hist, "history_1": hist, "future_0": fut_6, "future_1": fut_6}},
                    out_dir,
                    device="cpu",
                    config={{
                        "epochs": 10,
                        "lookback": 12,
                        "two_stage_orthogonal": True,
                        "action_monotonicity": [[1], [None]],
                        "max_seconds": 1e-6,
                    }},
                    seed=0,
                    spec=spec_part,
                )
                parts_meta = res_p["config"]["partitions"]
                assert len(parts_meta) == 2
                for pm in parts_meta:
                    assert pm["control_head_active"] is False, pm
                manifest_p = {{
                    "trainer": "dlinear_revin",
                    "kind": "sequence_forecaster",
                    "config": res_p["config"],
                    "feature_schema": {{}},
                }}
                loaded_p = wm._load_artifact_model_cached(Path(res_p["weights_path"]), manifest_p, "cpu")
                for part in loaded_p["partitions"]:
                    assert part["entry"]["net"].control_head_active is False
                    p0 = wm._predict_sequence_entry(
                        part["entry"], hist[-24:], future=np.zeros((6, 2)), future_columns=["u_pos", "u_free"]
                    )
                    p5 = wm._predict_sequence_entry(
                        part["entry"], hist[-24:], future=np.full((6, 2), 5.0), future_columns=["u_pos", "u_free"]
                    )
                    assert float(np.max(np.abs(p0 - p5))) == 0.0

            # (C) Normal Stage 2 completion -> control_head_active stays True on save & reload
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "stage2"
                res_ok = wm._save_standalone_artifact(
                    "dlinear_revin",
                    "sequence_forecaster",
                    {{"history": hist, "future": fut_3d}},
                    out_dir,
                    device="cpu",
                    config={{
                        "epochs": 4,
                        "lookback": 12,
                        "two_stage_orthogonal": True,
                        "action_monotonicity": [[1], [None]],
                        "max_seconds": 30.0,
                    }},
                    seed=0,
                    spec=spec,
                )
                assert res_ok["metrics"].get("stage2_ran") == 1.0, res_ok["metrics"]
                assert res_ok["config"].get("control_head_active") is True, res_ok["config"]
                manifest_ok = {{
                    "trainer": "dlinear_revin",
                    "kind": "sequence_forecaster",
                    "config": res_ok["config"],
                    "feature_schema": {{}},
                }}
                loaded_ok = wm._load_artifact_model_cached(Path(res_ok["weights_path"]), manifest_ok, "cpu")
                assert loaded_ok["entry"]["net"].control_head_active is True

            print("TORCH_STAGE1_RELOAD_OK")
            """
        )
        proc = subprocess.run(
            [str(_PY310_TORCH_EXE), "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("TORCH_STAGE1_RELOAD_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 5. [#209 P2 #5] Shared deadline across partitions & pytorch_tabm_multi
    # ------------------------------------------------------------------
    def test_05_shared_deadline_partitioned_sequence_and_tabm_multi(self) -> None:
        """Partitioned sequence & pytorch_tabm_multi share one wall-time budget instead of multiplying max_seconds."""

        # (a) Partitioned sequence training with 3 partitions and max_seconds=9.0
        seen_budgets: list[float] = []
        fake_now = [100.0]

        def fake_monotonic() -> float:
            return fake_now[0]

        def fake_fit_seq(trainer: str, hist: np.ndarray, spec: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            cfg_in = kwargs["config"]
            seen_budgets.append(float(cfg_in["max_seconds"]))
            # Simulate partition 0 consuming 4.0s, partition 1 consuming 6.0s (exhausting 9.0s total)
            fake_now[0] += 4.0 if len(seen_budgets) == 1 else 6.0
            m = worker_main.BuiltinSequenceModel(["y"], list(spec["horizons"]), lookback=8)
            m.fit(hist)
            return {"kind": "builtin_seq", "model": m, "metrics": {"n_windows": 10.0}}

        h = np.column_stack([np.linspace(1.0, 20.0, 40)])
        spec_p = {
            "targets": ["y"],
            "horizons": [1, 2, 3, 6],
            "series_partitions": [
                {"step": "1d", "horizons": [1, 2], "season_steps": 1},
                {"step": "1h", "horizons": [1, 3], "season_steps": 1},
                {"step": "5m", "horizons": [1, 6], "season_steps": 1},
            ],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(worker_main.time, "monotonic", side_effect=fake_monotonic),
            mock.patch.object(worker_main, "_fit_sequence_estimator", side_effect=fake_fit_seq),
        ):
            res = worker_main._save_standalone_artifact(
                "dlinear_revin",
                "sequence_forecaster",
                {"history_0": h, "history_1": h, "history_2": h},
                Path(tmp),
                device="cpu",
                config={"max_seconds": 9.0},
                seed=0,
                spec=spec_p,
            )
        # Part 0: 9.0 / 3 = 3.0; Part 1: (9.0 - 4.0) / 2 = 2.5; Part 2: exhausted -> 1e-3
        self.assertEqual(len(seen_budgets), 3)
        self.assertAlmostEqual(seen_budgets[0], 3.0, places=6)
        self.assertAlmostEqual(seen_budgets[1], 2.5, places=6)
        self.assertAlmostEqual(seen_budgets[2], 1e-3, places=6)
        # Original config["max_seconds"] saved cleanly in saved_cfg
        self.assertEqual(res["config"]["max_seconds"], 9.0)

        # (b) Standalone pytorch_tabm_multi with 3 outputs (2 active + 1 constant 0-col) and max_seconds=6.0
        tab_budgets: list[float] = []
        fake_now[0] = 200.0

        def fake_fit_tabm(x_in: np.ndarray, y_in: np.ndarray, **kwargs: Any) -> dict[str, Any]:
            tab_budgets.append(float(kwargs["config"]["max_seconds"]))
            fake_now[0] += 2.0
            dummy_tensor = types.SimpleNamespace(
                detach=lambda: types.SimpleNamespace(
                    cpu=lambda: types.SimpleNamespace(numpy=lambda: np.ones((1,), dtype=np.float32))
                )
            )
            dummy_net = types.SimpleNamespace(state_dict=lambda: {"w": dummy_tensor})
            return {
                "kind": "pytorch_tabm",
                "net": dummy_net,
                "device": "cpu",
                "med": np.zeros(x_in.shape[1], dtype=np.float64),
                "mean": np.zeros(x_in.shape[1], dtype=np.float64),
                "std": np.ones(x_in.shape[1], dtype=np.float64),
                "y_mean": np.zeros(1, dtype=np.float64),
                "y_std": np.ones(1, dtype=np.float64),
                "was_1d": True,
                "arch_cfg": {"in_dim": x_in.shape[1], "out_dim": 1, "k_ensemble": 2, "hidden_dim": 8, "n_blocks": 1},
                "metrics": {},
            }

        x_tr = np.ones((30, 2), dtype=np.float64)
        y_tr = np.ones((30, 3), dtype=np.float64)
        # action_monotonicity: col 0 drops feat 0 (active [1]), col 1 drops both (const), col 2 drops feat 1
        mono = [[0, 0, None], [None, 0, 0]]
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(worker_main.time, "monotonic", side_effect=fake_monotonic),
            mock.patch.object(worker_main, "_fit_pytorch_tabm", side_effect=fake_fit_tabm),
        ):
            worker_main._save_standalone_artifact(
                "tabm",
                "tabular_regressor",
                {"X_train": x_tr, "y_train": y_tr},
                Path(tmp),
                device="cpu",
                config={"max_seconds": 6.0, "action_monotonicity": mono},
                seed=0,
                spec=None,
            )
        # 2 active outputs share 6.0s: first gets 6.0 / 2 = 3.0s, took 2.0s -> second gets (6.0 - 2.0) / 1 = 4.0s
        self.assertEqual(len(tab_budgets), 2)
        self.assertAlmostEqual(tab_budgets[0], 3.0, places=6)
        self.assertAlmostEqual(tab_budgets[1], 4.0, places=6)

        # (c) _fit_tabular_estimator pytorch_tabm_multi fallback shares budget across active outputs
        fb_budgets: list[float] = []
        fake_now[0] = 300.0

        def fake_fit_tabm_fb(x_in: np.ndarray, y_in: np.ndarray, **kwargs: Any) -> dict[str, Any]:
            fb_budgets.append(float(kwargs["config"]["max_seconds"]))
            fake_now[0] += 1.5
            return {"kind": "pytorch_tabm"}

        with (
            mock.patch.dict(sys.modules, {"pytabkit": None}),
            mock.patch.object(worker_main.time, "monotonic", side_effect=fake_monotonic),
            mock.patch.object(worker_main, "_fit_pytorch_tabm", side_effect=fake_fit_tabm_fb),
        ):
            res_fb = worker_main._fit_tabular_estimator(
                "realmlp",
                x_tr,
                y_tr,
                device="cpu",
                config={"max_seconds": 6.0, "action_monotonicity": mono},
                seed=0,
            )
        self.assertEqual(res_fb["kind"], "pytorch_tabm_multi")
        self.assertEqual(len(fb_budgets), 2)
        self.assertAlmostEqual(fb_budgets[0], 3.0, places=6)
        self.assertAlmostEqual(fb_budgets[1], 4.5, places=6)

    # ------------------------------------------------------------------
    # 6. [#209 P2 #6] Segment-first imputation in _prepare_torch_sequence_inputs
    # ------------------------------------------------------------------
    def test_06_segment_first_imputation_matches_training(self) -> None:
        """_prepare_torch_sequence_inputs imputes full segment before slicing lookback & respects segment boundaries."""

        n = 30
        lb = 16
        y = np.linspace(1.0, 30.0, n)
        ex = np.full(n, np.nan, dtype=np.float64)
        # Segment 0: rows 0..4 (value 99.0); Segment 1: rows 5..29 (row 7 finite=10.0, rows 8..29 NaN!)
        ex[2] = 99.0
        ex[7] = 10.0
        hist = np.column_stack([y, ex])
        seg = np.array([0] * 5 + [1] * 25, dtype=np.int64)

        entry = {
            "lookback": lb,
            "n_targets": 1,
            "n_exog": 1,
            "n_fut": 0,
            "horizons": [1, 2],
            "col_med": np.array([0.0, 0.0], dtype=np.float64),
            "col_mean": np.array([0.0, 0.0], dtype=np.float64),
            "col_std": np.array([1.0, 1.0], dtype=np.float64),
            "predict_residuals": True,
            "season_steps": 1,
            "use_seasonal": [[False], [False]],
        }
        yw, ex_out, fut_out, base_mat = worker_main._prepare_torch_sequence_inputs(
            entry, hist, segment_id=seg
        )
        self.assertIsNone(fut_out)
        self.assertEqual(yw.shape, (lb, 1))
        self.assertEqual(ex_out.shape, (lb, 1))
        # Row 7 (inside segment 1, before lookback slice [14..29]) MUST forward-fill 10.0 across all 16 lookback rows!
        np.testing.assert_allclose(ex_out[:, 0], np.full(lb, 10.0, dtype=np.float32), atol=1e-6)
        assert base_mat is not None
        np.testing.assert_allclose(base_mat[:, 0], [30.0, 30.0])

        # Now verify segment boundary isolation: if row 7 is NaN (only segment 0 had 99.0),
        # segment 1 must fall back to col_med=0.0 (NEVER leak 99.0 across segment boundary!).
        hist_iso = hist.copy()
        hist_iso[7, 1] = np.nan
        _, ex_iso, _, _ = worker_main._prepare_torch_sequence_inputs(entry, hist_iso, segment_id=seg)
        np.testing.assert_allclose(ex_iso[:, 0], np.zeros(lb, dtype=np.float32), atol=1e-6)

    # ------------------------------------------------------------------
    # 7. [#209 P2 #7] TSFM VRAM cache eviction & chunked GPU inference
    # ------------------------------------------------------------------
    def test_07_tsfm_cache_eviction_and_chunked_torch_inference(self) -> None:
        """Stale same-family TSFM variants are evicted on reload; tabm (2048) & seq (256) chunk large batches."""

        orig_cache = dict(worker_main._MODEL_CACHE)
        orig_lru = worker_main._ARTIFACT_MODEL_LRU.copy()
        try:
            worker_main._MODEL_CACHE.clear()
            worker_main._ARTIFACT_MODEL_LRU.clear()
            worker_main._ARTIFACT_MODEL_LRU[("keep_art", 0, 0, 0, "cpu")] = {"kind": "dummy"}

            # (a) _load_timesfm evicts stale (ctx_cap, hor_cap) bucket
            class _FakeTimesFM:
                @classmethod
                def from_pretrained(cls, repo: str, device: str = "cpu") -> _FakeTimesFM:
                    return cls()

                def compile(self, cfg: Any) -> None:
                    self.cfg = cfg

            fake_tfm_mod = types.SimpleNamespace(
                TimesFM_2p5_200M_torch=_FakeTimesFM,
                ForecastConfig=lambda **kw: kw,
            )
            fake_torch = types.SimpleNamespace(
                set_float32_matmul_precision=lambda _: None,
                cuda=types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
                bfloat16="bf16",
                float32="f32",
            )
            with mock.patch.dict(sys.modules, {"timesfm": fake_tfm_mod, "torch": fake_torch}):
                worker_main._load_timesfm("cpu", max_context=512, max_horizon=32)
                self.assertIn("timesfm25::cpu::512::32", worker_main._MODEL_CACHE)
                worker_main._load_timesfm("cpu", max_context=768, max_horizon=32)
                self.assertNotIn("timesfm25::cpu::512::32", worker_main._MODEL_CACHE)
                self.assertEqual(list(worker_main._MODEL_CACHE.keys()), ["timesfm25::cpu::768::32"])
                # Artifact LRU must remain intact
                self.assertIn(("keep_art", 0, 0, 0, "cpu"), worker_main._ARTIFACT_MODEL_LRU)

            # (b) _load_chronos evicts stale repo variant AND previous family (timesfm25)
            class _FakeChronosPipe:
                @classmethod
                def from_pretrained(cls, repo_id: str, **kw: Any) -> str:
                    return f"pipe:{repo_id}"

            fake_chronos_mod = types.SimpleNamespace(BaseChronosPipeline=_FakeChronosPipe)
            with mock.patch.dict(sys.modules, {"chronos": fake_chronos_mod, "torch": fake_torch}):
                worker_main._load_chronos("repo/chronos-a", "cpu")
                self.assertEqual(list(worker_main._MODEL_CACHE.keys()), ["chronos::repo/chronos-a::cpu"])
                worker_main._load_chronos("repo/chronos-b", "cpu")
                self.assertEqual(list(worker_main._MODEL_CACHE.keys()), ["chronos::repo/chronos-b::cpu"])

            # (c) Chunked inference in _predict_tabular_entry (2048) & _predict_torch_sequence_batch (256)
            class _FakeTensor:
                def __init__(self, arr: np.ndarray) -> None:
                    self.arr = np.asarray(arr, dtype=np.float32)

                @property
                def shape(self) -> tuple[int, ...]:
                    return self.arr.shape

                def mean(self, dim: int = 1) -> _FakeTensor:
                    return _FakeTensor(np.mean(self.arr, axis=dim))

                def cpu(self) -> _FakeTensor:
                    return self

                def numpy(self) -> np.ndarray:
                    return self.arr

            class _NoGrad:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *args: Any) -> bool:
                    return False

            stub_torch = types.SimpleNamespace(
                device=lambda d: d,
                float32=np.float32,
                no_grad=lambda: _NoGrad(),
                tensor=lambda arr, dtype=None, device=None: _FakeTensor(arr),
            )

            tab_chunk_sizes: list[int] = []

            class _FakeTabmNet:
                def eval(self) -> None:
                    return None

                def __call__(self, xt: _FakeTensor) -> _FakeTensor:
                    tab_chunk_sizes.append(xt.shape[0])
                    # Return (B, K=2, out_dim=1)
                    s = xt.arr.sum(axis=1, keepdims=True)
                    return _FakeTensor(np.stack([s, s + 2.0], axis=1))

            tab_entry = {
                "kind": "pytorch_tabm",
                "net": _FakeTabmNet(),
                "device": "cpu",
                "med": np.zeros(3, dtype=np.float64),
                "mean": np.zeros(3, dtype=np.float64),
                "std": np.ones(3, dtype=np.float64),
                "y_mean": np.array([10.0], dtype=np.float64),
                "y_std": np.array([2.0], dtype=np.float64),
                "was_1d": True,
            }
            x_large = np.arange(4500 * 3, dtype=np.float64).reshape(4500, 3) * 0.001
            with mock.patch.dict(sys.modules, {"torch": stub_torch}):
                pred_tab = worker_main._predict_tabular_entry(tab_entry, x_large)
            self.assertEqual(tab_chunk_sizes, [2048, 2048, 404])
            expected_tab = (x_large.astype(np.float32).sum(axis=1) + 1.0).astype(np.float64) * 2.0 + 10.0
            np.testing.assert_allclose(pred_tab, expected_tab, rtol=1e-5, atol=1e-4)

            seq_chunk_sizes: list[int] = []

            class _FakeSeqNet:
                def eval(self) -> None:
                    return None

                def __call__(self, yw: _FakeTensor, ex: _FakeTensor, fut: _FakeTensor | None = None) -> _FakeTensor:
                    seq_chunk_sizes.append(yw.shape[0])
                    # Return (B, H=2, n_targets=1)
                    last_y = yw.arr[:, -1:, :]
                    out = np.concatenate([last_y, last_y + 1.0], axis=1)
                    if fut is not None:
                        out = out + fut.arr[:, :, :1]
                    return _FakeTensor(out)

            seq_entry = {
                "kind": "torch_seq",
                "net": _FakeSeqNet(),
                "device": "cpu",
                "lookback": 4,
                "n_targets": 1,
                "n_exog": 0,
                "n_fut": 1,
                "horizons": [1, 2],
                "col_med": np.zeros(1, dtype=np.float64),
                "col_mean": np.zeros(1, dtype=np.float64),
                "col_std": np.ones(1, dtype=np.float64),
                "fut_med": np.zeros(1, dtype=np.float64),
                "fut_mean": np.zeros(1, dtype=np.float64),
                "fut_std": np.ones(1, dtype=np.float64),
                "predict_residuals": False,
            }
            n_seq = 513  # Exercises chunk sizes [256, 256, 1] including trailing chunk of size 1!
            tails = [np.full((4, 1), float(i), dtype=np.float64) for i in range(n_seq)]
            futs = [np.full((2, 1), 0.5, dtype=np.float64) for _ in range(n_seq)]
            with mock.patch.dict(sys.modules, {"torch": stub_torch}):
                pred_seq = worker_main._predict_torch_sequence_batch(seq_entry, tails, futures=futs)
            self.assertEqual(seq_chunk_sizes, [256, 256, 1])
            self.assertEqual(pred_seq.shape, (n_seq, 1, 2))
            np.testing.assert_allclose(pred_seq[:, 0, 0], np.arange(n_seq, dtype=np.float64) + 0.5, atol=1e-5)
            np.testing.assert_allclose(pred_seq[:, 0, 1], np.arange(n_seq, dtype=np.float64) + 1.5, atol=1e-5)
        finally:
            worker_main._MODEL_CACHE.clear()
            worker_main._MODEL_CACHE.update(orig_cache)
            worker_main._ARTIFACT_MODEL_LRU.clear()
            worker_main._ARTIFACT_MODEL_LRU.update(orig_lru)

    # ------------------------------------------------------------------
    # 8. [#209 P2 #8] catalog.py realmlp optional pytabkit
    # ------------------------------------------------------------------
    def test_08_catalog_realmlp_pytabkit_is_optional_matching_tabm(self) -> None:
        """realmlp lists pytabkit in optional_packages (matching tabm) and is ready with torch-only core profile."""

        realmlp_spec = catalog_mod.TRAINER_CATALOG["realmlp"]
        tabm_spec = catalog_mod.TRAINER_CATALOG["tabm"]
        self.assertEqual(realmlp_spec.requires_packages, ("torch",))
        self.assertEqual(realmlp_spec.optional_packages, ("pytabkit",))
        self.assertEqual(realmlp_spec.requires_packages, tabm_spec.requires_packages)
        self.assertEqual(realmlp_spec.optional_packages, tabm_spec.optional_packages)

        # Simulate probe_capabilities with torch present and pytabkit absent
        fake_probe_out = json.dumps({
            "present": {"numpy": True, "torch": True, "pytabkit": False},
            "hardware": {"cuda_available": False, "mps_available": False, "cpu_count": 4},
            "cached_repos": {},
        })
        fake_proc = types.SimpleNamespace(returncode=0, stdout=fake_probe_out, stderr="")
        with (
            mock.patch.object(catalog_mod, "resolve_model_python", return_value=Path(sys.executable)),
            mock.patch.object(catalog_mod.subprocess, "run", return_value=fake_proc),
        ):
            caps = catalog_mod.probe_capabilities(device="cpu", refresh=True)
        self.assertEqual(caps["models"]["realmlp"]["status"], "ready")
        self.assertEqual(caps["models"]["tabm"]["status"], "ready")

    # ------------------------------------------------------------------
    # 9. [#214 P1 #6] Track-2 sandbox_py model_def.py predict_artifact contract
    # ------------------------------------------------------------------
    def test_09_track2_sandbox_py_time_history_len_context_length_and_control_blind(self) -> None:
        """client_shim & broker enforce time, history_len, context_length slicing, and control_blind masking."""

        spec: dict[str, Any] = {
            "targets": ["y"],
            "horizons": [1, 2],
            "step": "1h",
            "season_steps": 24,
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "u_ctrl", "role": "action"},
                {"name": "env_temp", "role": "environment"},
            ],
            "known_future_columns": ["u_ctrl", "env_temp"],
            "known_future_specs": [
                {"name": "u_ctrl", "role": "action"},
                {"name": "env_temp", "role": "environment"},
            ],
        }

        # Model verifies the full Track-2 contract and echoes time[-1], history_len[0], tail_len, seg[-1], future sums
        model_def_src = textwrap.dedent(
            """
            import numpy as np

            def predict(weights_path, arrays, manifest, spec):
                assert "history_tail" in arrays and "values" in arrays
                assert "time" in arrays, f"missing time in {sorted(arrays.keys())}"
                assert "history_len" in arrays, f"missing history_len in {sorted(arrays.keys())}"
                vals = np.asarray(arrays["values"], dtype=np.float64)
                t_arr = arrays["time"]
                hl_arr = arrays["history_len"]
                assert t_arr.dtype == np.int64, t_arr.dtype
                assert hl_arr.dtype == np.int64, hl_arr.dtype
                assert t_arr.shape == (vals.shape[0],), (t_arr.shape, vals.shape)
                seg_last = int(arrays["segment_id"][-1]) if "segment_id" in arrays else -99
                if "segment_id" in arrays:
                    assert arrays["segment_id"].shape == (vals.shape[0],)
                fut = arrays.get("future")
                act_sum = float(np.nansum(fut[:, 0])) if (fut is not None and fut.shape[1] >= 1) else 0.0
                env_sum = float(np.nansum(fut[:, 1])) if (fut is not None and fut.shape[1] >= 2) else 0.0
                # Pack contract values cleanly into 2-step forecast so caller can assert every field!
                return {
                    "y": [
                        float(t_arr[-1]) + 0.001 * float(vals.shape[0]) + 1e-6 * float(hl_arr.reshape(-1)[0]),
                        act_sum * 100.0 + env_sum + 0.01 * float(seg_last),
                    ]
                }
            """
        )

        n_full = 40
        t0_dt = np.datetime64("2025-06-01T00:00", "s")
        dt_arr = t0_dt + np.arange(n_full, dtype="timedelta64[h]").astype("timedelta64[s]")
        epoch_s = int(np.datetime64("1899-12-30T00:00", "s").astype(np.int64))
        expected_time = ((dt_arr.astype(np.int64) - epoch_s) // 3600).astype(np.int64)
        seg_full = np.arange(n_full, dtype=np.int64) // 10

        df_dt = _MiniDataFrame(
            {
                "y": np.arange(n_full, dtype=np.float64),
                "u_ctrl": np.ones(n_full, dtype=np.float64),
                "env_temp": np.full(n_full, 20.0, dtype=np.float64),
            },
            attrs={"segment_id": seg_full},
            index=_FakeDatetimeIndex(dt_arr, tz="UTC"),
        )
        fut_df = _MiniDataFrame({"u_ctrl": [3.0, 4.0], "env_temp": [10.0, 12.0]})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = artifacts_mod.ArtifactStore(root / "arts")
            # Artifact A: context_length=16, control_blind=True
            art_cb = store.save(
                name="track2_ctx16_cb",
                kind="sequence_custom",
                trainer="custom:track2.py",
                weights={"w": np.array([1.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                feature_schema={"context_length": 16, "control_blind": True},
                train_tasks=["t1"],
            )
            # Artifact B: context_length=16, control_blind=False
            art_open = store.save(
                name="track2_ctx16_open",
                kind="sequence_custom",
                trainer="custom:track2.py",
                weights={"w": np.array([1.0], dtype=np.float64)},
                weights_filename="weights.safetensors",
                model_def=model_def_src,
                feature_schema={"context_length": 16, "control_blind": False},
                train_tasks=["t1"],
            )
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=broker_mod.ModelCache(root / "cache"),
                artifacts=store,
                python_executable=sys.executable,
            )
            try:
                cancel = threading.Event()
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True),
                    cache=broker.cache,
                    artifacts=store,
                    broker=broker,
                )
                assert ctx is not None
                sess = broker.register_http_session(context=ctx, cancel=cancel)
                env = {
                    broker_mod.BROKER_URL_ENV: sess["url"],
                    broker_mod.BROKER_TOKEN_ENV: sess["token"],
                    shim_mod.JUDGE_RPC_ENV: "0",
                }
                client = _load_installed_shim(root / "ep", "_test_v22_shim_track2")

                with mock.patch.dict(os.environ, env, clear=False):
                    # (a) HTTP shim bare DataFrame with DatetimeIndex + context_length=16 + control_blind=True
                    fc_cb = client.predict_artifact(art_cb["digest"], df_dt, future=fut_df, spec=spec)
                    # time[-1] == expected_time[-1], tail_len == 16, history_len == 40
                    # act_sum == 0.0 (masked!), env_sum == 22.0 (preserved!), seg_last == 3
                    self.assertAlmostEqual(
                        fc_cb["y"][0], float(expected_time[-1]) + 0.016 + 40e-6, places=6
                    )
                    self.assertAlmostEqual(fc_cb["y"][1], 22.0 + 0.03, places=6)

                    # (b) HTTP shim with control_blind=False -> action column NOT zeroed (act_sum = 7.0 -> 700.0)
                    fc_open = client.predict_artifact(art_open["digest"], df_dt, future=fut_df, spec=spec)
                    self.assertAlmostEqual(
                        fc_open["y"][0], float(expected_time[-1]) + 0.016 + 40e-6, places=6
                    )
                    self.assertAlmostEqual(fc_open["y"][1], 700.0 + 22.0 + 0.03, places=6)

                    # (c) Bare ndarray without DatetimeIndex -> fallback time = np.arange(40), sliced to 24..39
                    raw_arr = df_dt.to_numpy(dtype=np.float64)
                    fc_raw = client.predict_artifact(
                        art_cb["digest"],
                        raw_arr,
                        future=np.array([[3.0, 10.0], [4.0, 12.0]], dtype=np.float64),
                        spec=spec,
                    )
                    self.assertAlmostEqual(fc_raw["y"][0], 39.0 + 0.016 + 40e-6, places=6)
                    self.assertAlmostEqual(fc_raw["y"][1], 22.0 - 0.99, places=6)

                    # (d) Explicit caller time & history_len preserved without clobbering
                    fc_exp = client.predict_artifact(
                        art_cb["digest"],
                        {
                            "history_tail": raw_arr[-16:],
                            "time": np.arange(500, 516, dtype=np.int64),
                            "history_len": np.array([999], dtype=np.int64),
                            "future": np.array([[9.0, 5.0], [np.nan, 7.0]], dtype=np.float64),
                        },
                        spec=spec,
                    )
                    self.assertAlmostEqual(fc_exp["y"][0], 515.0 + 0.016 + 999e-6, places=6)
                    self.assertAlmostEqual(fc_exp["y"][1], 12.0 - 0.99, places=6)

                # (e) Direct Python broker.predict_artifact (bypassing client_shim) enforces identical contract
                fc_direct, _ = broker.predict_artifact(art_cb["digest"], df_dt, future=fut_df, spec=spec)
                self.assertAlmostEqual(
                    fc_direct["y"][0], float(expected_time[-1]) + 0.016 + 40e-6, places=6
                )
                self.assertAlmostEqual(fc_direct["y"][1], 22.0 + 0.03, places=6)

                # (f) End-to-end HTTP shim -> broker with list[dict] records (both history & future)
                recs_hist = [
                    {"y": float(i), "u_ctrl": 1.0, "env_temp": 20.0, "note": f"r{i}", "segment_id": int(i // 10)}
                    for i in range(n_full)
                ]
                recs_fut = [
                    {"u_ctrl": 3.0, "env_temp": 10.0, "note": "f0"},
                    {"u_ctrl": 4.0, "env_temp": 12.0, "note": "f1"},
                ]
                with mock.patch.dict(os.environ, env, clear=False):
                    fc_rec = client.predict_artifact(art_cb["digest"], recs_hist, future=recs_fut, spec=spec)
                self.assertAlmostEqual(fc_rec["y"][0], 39.0 + 0.016 + 40e-6, places=6)
                self.assertAlmostEqual(fc_rec["y"][1], 22.0 + 0.03, places=6)

                # (g) Non-sandbox_py artifact via HTTP shim with DatetimeIndex does not leak _ecogym_inferred_time
                bi_model = worker_main.BuiltinRidgeMLPModel(steps=5, seed=0)
                bi_model.fit(np.arange(30, dtype=np.float64).reshape(10, 3), np.arange(10, dtype=np.float64))
                art_bi = store.save(
                    name="builtin_non_sandbox_dt_check",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    weights=bi_model.tensors,
                    weights_filename="weights.safetensors",
                    train_tasks=["t1"],
                )
                with mock.patch.dict(os.environ, env, clear=False):
                    pred_bi = client.predict_artifact(art_bi["digest"], df_dt)
                self.assertEqual(np.asarray(pred_bi).shape, (n_full,))
                self.assertTrue(bool(np.all(np.isfinite(pred_bi))))
            finally:
                broker.close()

    # ------------------------------------------------------------------
    # 10. Standalone isolated Py3.10 worker_main import check
    # ------------------------------------------------------------------
    @unittest.skipUnless(_safe_is_file(_PY310_TORCH_EXE), "requires py310 interpreter")
    def test_10_isolated_py310_worker_import_clean(self) -> None:
        """worker_main.py, tabular_features.py, sequence_features.py import cleanly under python -I -B."""

        code = (
            f"import sys; sys.path.insert(0, {str(_MODELS_DIR)!r}); "
            "import worker_main, tabular_features, sequence_features; "
            "assert hasattr(worker_main, '_config_with_shared_budget'); "
            "assert hasattr(tabular_features, '_try_numeric_1d'); "
            "print('ISOLATED_PY310_OK')"
        )
        proc = subprocess.run(
            [str(_PY310_TORCH_EXE), "-I", "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("ISOLATED_PY310_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
