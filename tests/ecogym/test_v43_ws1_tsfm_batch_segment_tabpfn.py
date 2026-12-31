"""V43 WS-1 regression & invariant tests for Mode B TSFM batching, segmented panels, and TabPFN offline wiring.

Covers:
1. [PF-1] Chronos-2/3 heterogeneous covariate-key grouping in ``worker_main._run_tsfm_batch``
   (prevents HTTP 500 ``All past_covariates must have same keys`` while preserving ``INV-1``
   zero cross-origin coupling, permutation invariance, and per-origin 100%-NaN omission).
2. [RC-A] Active-segment ``valid_lengths`` emission in ``_build_dense_causal_windows`` /
   ``_build_sparse_causal_windows`` / ``warmup_stage_tsfm`` (single + chunked) / ``warmup_probe_tsfm`` /
   ``forecast_tsfm_batch``, ``tsfm_prep_version`` bump (10/11/12), segmented-panel probe sign parity,
   and explicit-``future`` / ``empty_future`` / ``future_to_past_col_map`` / mask warmup cache isolation.
3. [PF-2] ``MODEL_CATALOG['tabpfn_v2'].repo_id``, HF symlink-safe ``_resolve_acquired_tabpfn_ckpt`` &
   local-``.ckpt``-first instantiation (never triggering ``TabPFNLicenseError`` offline),
   ``sandbox_py`` + ``_ensure_offline_acquired_env`` exporting ``TABPFN_MODEL_CACHE_DIR`` /
   ``ECOGYM_TABPFN_CKPT_PATH``, and HF snapshot symlink ``size_bytes`` / ``files_count`` accounting
   in ``_record_hf_catalog_fallback_provenance`` with ``(st_dev, st_ino)`` deduplication and escape guard.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import sandbox_py as sandbox_py_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    TSFM_PREP_VERSION_BASE,
    TSFM_PREP_VERSION_FUTURE,
    TSFM_PREP_VERSION_TIMESFM_FUTURE,
    ModelBroker,
    _build_dense_causal_windows,
    _build_sparse_causal_windows,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext


class _StrictHeterogeneousKeyChronosPipeline:
    """Mock Chronos-2/3 pipeline enforcing Chronos's strict identical-key batch contract."""

    def __init__(self) -> None:
        self.batch_calls: list[list[dict[str, Any]]] = []

    def predict_quantiles(
        self,
        inputs: list[dict[str, Any]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
        batch_size: int = 32,
        **kwargs: Any,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        del batch_size, kwargs
        assert len(inputs) > 0
        ref_past = tuple(sorted((inputs[0].get("past_covariates") or {}).keys()))
        ref_fut = tuple(sorted((inputs[0].get("future_covariates") or {}).keys()))
        for entry in inputs[1:]:
            p_k = tuple(sorted((entry.get("past_covariates") or {}).keys()))
            f_k = tuple(sorted((entry.get("future_covariates") or {}).keys()))
            if p_k != ref_past:
                raise ValueError(f"All past_covariates must have same keys: {ref_past!r} != {p_k!r}")
            if f_k != ref_fut:
                raise ValueError(f"All future_covariates must have same keys: {ref_fut!r} != {f_k!r}")
        self.batch_calls.append(inputs)

        q_out: list[np.ndarray] = []
        m_out: list[np.ndarray] = []
        n_q = len(quantile_levels)
        for entry in inputs:
            tgt = np.asarray(entry["target"], dtype=np.float64)
            fin_t = tgt[np.isfinite(tgt)]
            base = float(fin_t[-1]) if fin_t.size else 0.0
            past_cov = entry.get("past_covariates") or {}
            fut_cov = entry.get("future_covariates") or {}
            # Deterministic item-only function reflecting past-cov length, past values, and future perturbation
            # (simulates how 497 imputed flat-median rows distort level & sensitivity vs real active segment).
            cov_contrib = 0.0
            for k in sorted(past_cov):
                if k.startswith("clk_"):
                    continue
                arr_p = np.asarray(past_cov[k], dtype=np.float64)
                fin_p = arr_p[np.isfinite(arr_p)]
                if fin_p.size:
                    # Mean over the entire supplied past_cov length: leading flat-median padding shifts this!
                    cov_contrib += 0.25 * float(np.mean(fin_p))
            fut_contrib = 0.0
            for k in sorted(fut_cov):
                if k.startswith("clk_"):
                    continue
                arr_f = np.asarray(fut_cov[k], dtype=np.float64)
                fin_f = arr_f[np.isfinite(arr_f)]
                if fin_f.size:
                    # Negative dilution sensitivity when past context is clean; inverted if past is flat-padded
                    p_len = len(tgt)
                    sign = -1.0 if p_len <= 32 else 1.0
                    fut_contrib += sign * 2.0 * float(fin_f[0])
            val = base + cov_contrib + fut_contrib
            q_mat = np.full((1, prediction_length, n_q), val, dtype=np.float64)
            m_mat = np.full((1, prediction_length), val, dtype=np.float64)
            q_out.append(q_mat)
            m_out.append(m_mat)
        return q_out, m_out


class _FakeDataFrame:
    """Minimal pandas-like DataFrame stub for client_shim judge-mode tests (zero pandas dependency)."""

    def __init__(
        self,
        data: dict[str, np.ndarray | list[float]],
        *,
        segment_id: np.ndarray | list[int] | None = None,
    ) -> None:
        self._cols = list(data.keys())
        self._data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
        self.attrs: dict[str, Any] = {}
        if segment_id is not None:
            self.attrs["segment_id"] = np.asarray(segment_id, dtype=np.int64)

    @property
    def columns(self) -> list[str]:
        return list(self._cols)

    def __len__(self) -> int:
        if not self._cols:
            return 0
        return int(self._data[self._cols[0]].shape[0])

    def to_numpy(self, dtype: Any = float, copy: bool = False) -> np.ndarray:
        if not self._cols:
            return np.zeros((0, 0), dtype=dtype)
        mat = np.column_stack([self._data[c] for c in self._cols]).astype(dtype, copy=copy)
        return mat

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({c: self._data[c] for c in key}, segment_id=self.attrs.get("segment_id"))
        return self._data[str(key)]


def _load_shim_module(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    exec(compile(shim_mod.generate_client_shim_source(), f"<{name}>", "exec"), mod.__dict__)
    return mod


class TestPF1ChronosHeterogeneousCovariateGrouping(unittest.TestCase):
    def test_chronos_groups_heterogeneous_past_and_future_keys_with_exact_scatter_and_invariance(self) -> None:
        pipe = _StrictHeterogeneousKeyChronosPipeline()
        # 4 origins with deliberately heterogeneous covariate key sets:
        # - item 0: col_1 varying, col_2 varying, fut finite -> past={col_1, col_2}, fut={col_2}
        # - item 1: col_1 constant (dropped by std filter), col_2 varying, fut finite -> past={col_2}, fut={col_2}
        # - item 2: col_1 varying, col_2 all-NaN in past+future (omitted by faa40e3 Fix 4) -> past={col_1}, fut={}
        # - item 3: col_1 varying, col_2 varying, fut finite (same signature as item 0, different values!)
        seq_len = 16
        windows = np.full((4, seq_len, 3), np.nan, dtype=np.float64)
        t_grid = np.linspace(1.0, 5.0, seq_len)

        # Item 0 (valid_len=12)
        windows[0, 4:, 0] = 10.0 + t_grid[:12]
        windows[0, 4:, 1] = 2.0 + t_grid[:12]
        windows[0, 4:, 2] = 0.5 * t_grid[:12]
        # Item 1 (valid_len=10, col_1 constant -> dropped)
        windows[1, 6:, 0] = 20.0 + t_grid[:10]
        windows[1, 6:, 1] = 3.0  # constant -> std=0 -> dropped
        windows[1, 6:, 2] = 1.0 + 0.3 * t_grid[:10]
        # Item 2 (valid_len=8, col_2 all-NaN in past & future -> omitted)
        windows[2, 8:, 0] = 30.0 + t_grid[:8]
        windows[2, 8:, 1] = 4.0 + 0.4 * t_grid[:8]
        windows[2, 8:, 2] = np.nan
        # Item 3 (valid_len=14, same key signature as item 0)
        windows[3, 2:, 0] = 40.0 + t_grid[:14]
        windows[3, 2:, 1] = 5.0 + 0.2 * t_grid[:14]
        windows[3, 2:, 2] = 2.0 + 0.1 * t_grid[:14]

        valid_lengths = np.array([12, 10, 8, 14], dtype=np.int64)
        fut = np.array(
            [
                [[1.0], [1.0]],
                [[2.0], [2.0]],
                [[np.nan], [np.nan]],
                [[3.0], [3.0]],
            ],
            dtype=np.float64,
        )
        f2p = np.array([2], dtype=np.int64)
        spec = {
            "targets": ["y0"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "state"},
                {"name": "x1", "role": "state"},
                {"name": "u2", "role": "action"},
            ],
            "known_future_columns": ["u2"],
        }
        params = {"batch_size": 8, "max_covariates": 8, "history_columns": ["y0", "x1", "u2"], "future_columns": ["u2"]}

        with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
            preds, ginfo = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params=params,
                future_covariates=fut,
                future_to_past_col_map=f2p,
                valid_lengths=valid_lengths,
            )
            self.assertEqual(preds.shape, (4, 1, 2))
            self.assertTrue(np.all(np.isfinite(preds)))
            self.assertEqual(ginfo.get("covariate_key_groups"), 3)
            # Item 0 & item 3 shared a 2-item group without coupling -> batch_size_used == req_bs (4), NOT 1!
            self.assertEqual(ginfo.get("batch_size_used"), 4)

            # Permutation invariance: shuffling items produces bit-for-bit identical per-item predictions
            perm = [2, 3, 0, 1]
            preds_perm, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows[perm],
                spec,
                device="cpu",
                params=params,
                future_covariates=fut[perm],
                future_to_past_col_map=f2p,
                valid_lengths=valid_lengths[perm],
            )
            np.testing.assert_allclose(preds_perm, preds[perm], atol=1e-12, rtol=1e-12)

            # Zero cross-origin coupling: mutating item 2 does not alter items 0, 1, 3
            win_mut = windows.copy()
            win_mut[2, 8:, 0] += 500.0
            preds_mut, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                win_mut,
                spec,
                device="cpu",
                params=params,
                future_covariates=fut,
                future_to_past_col_map=f2p,
                valid_lengths=valid_lengths,
            )
            np.testing.assert_allclose(preds_mut[[0, 1, 3]], preds[[0, 1, 3]], atol=1e-12, rtol=1e-12)
            self.assertGreater(abs(float(preds_mut[2, 0, 0] - preds[2, 0, 0])), 100.0)

            # Exact parity with single-origin calls for every origin
            for i in range(4):
                single_w = windows[i : i + 1, seq_len - int(valid_lengths[i]) :, :]
                single_p, _ = wm_mod._run_tsfm_batch(
                    "chronos3_cov",
                    single_w,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut[i : i + 1],
                    future_to_past_col_map=f2p,
                )
                np.testing.assert_allclose(preds[i : i + 1], single_p, atol=1e-12, rtol=1e-12)

    def test_broker_forecast_tsfm_batch_segmented_heterogeneous_keys_succeeds_end_to_end(self) -> None:
        """End-to-end broker.forecast_tsfm_batch on segmented panel with heterogeneous per-origin keys."""

        pipe = _StrictHeterogeneousKeyChronosPipeline()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                # 3 segments of 10 rows each:
                # - seg 0: x1 varies, x2 constant, u2 finite
                # - seg 1: x1 constant, x2 varies, u2 finite
                # - seg 2: x1 varies, x2 varies, u2 all-NaN
                n_rows = 30
                hist = np.zeros((n_rows, 4), dtype=np.float64)
                t10 = np.linspace(1.0, 4.0, 10)
                hist[:10, 0] = 10.0 + t10
                hist[:10, 1] = 2.0 * t10
                hist[:10, 2] = 5.0  # constant
                hist[:10, 3] = 0.5 * t10

                hist[10:20, 0] = 20.0 + t10
                hist[10:20, 1] = 7.0  # constant
                hist[10:20, 2] = 3.0 * t10
                hist[10:20, 3] = 0.4 * t10

                hist[20:30, 0] = 30.0 + t10
                hist[20:30, 1] = 1.5 * t10
                hist[20:30, 2] = 2.5 * t10
                hist[20:30, 3] = np.nan

                seg = np.repeat(np.arange(3, dtype=np.int64), 10)
                fut = np.zeros((3, 2, 1), dtype=np.float64)
                fut[0, :, 0] = 1.0
                fut[1, :, 0] = 2.0
                fut[2, :, 0] = np.nan

                spec = {
                    "targets": ["y0"],
                    "horizons": [1, 2],
                    "columns": [
                        {"name": "y0", "role": "state"},
                        {"name": "x1", "role": "state"},
                        {"name": "x2", "role": "state"},
                        {"name": "u2", "role": "action"},
                    ],
                    "known_future_columns": ["u2"],
                }

                captured_vlen: list[np.ndarray] = []

                def _inprocess_worker(_op: str, meta: Any, in_arrays: Any = None, **_kw: Any):
                    assert in_arrays is not None
                    vl = in_arrays.get("valid_lengths")
                    if vl is not None:
                        captured_vlen.append(vl.copy())
                    windows = (
                        in_arrays["batch_windows"]
                        if "batch_windows" in in_arrays
                        else in_arrays["history"][None, :, :]
                    )
                    with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
                        fc, ginfo = wm_mod._run_tsfm_batch(
                            str(meta["model_id"]),
                            windows,
                            meta["spec"],
                            device="cpu",
                            params=meta["params"],
                            future_covariates=in_arrays.get("future_covariates"),
                            future_to_past_col_map=in_arrays.get("future_to_past_col_map"),
                            valid_lengths=vl,
                        )
                    out = fc if "batch_windows" in in_arrays else fc[0]
                    return {"device_used": "cpu", "guard": ginfo}, {"forecasts": out}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inprocess_worker):
                    out_batch, hit_1 = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist,
                        spec,
                        origins=[8, 17, 26],
                        future_covariates=fut,
                        future_to_past_col_map=[3],
                        future_aligned_to_origins=True,
                        segment_id=seg,
                        context_length=64,
                        params={
                            "max_covariates": 2,
                            "history_columns": ["y0", "x1", "x2", "u2"],
                            "future_columns": ["u2"],
                        },
                    )
                    self.assertFalse(hit_1)
                    self.assertEqual(len(out_batch), 3)
                    for r in out_batch:
                        self.assertTrue(all(np.isfinite(v) for v in r["y0"]))
                    # Active segment valid_lengths for origins [8, 17, 26] are [9, 8, 7] (NOT [9, 18, 27]!)
                    self.assertEqual(len(captured_vlen), 1)
                    np.testing.assert_array_equal(captured_vlen[0], np.array([9, 8, 7], dtype=np.int64))

                    # Second call hits per-origin cache cleanly
                    out_cached, hit_2 = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist,
                        spec,
                        origins=[8, 17, 26],
                        future_covariates=fut,
                        future_to_past_col_map=[3],
                        future_aligned_to_origins=True,
                        segment_id=seg,
                        context_length=64,
                        params={
                            "max_covariates": 2,
                            "history_columns": ["y0", "x1", "x2", "u2"],
                            "future_columns": ["u2"],
                        },
                    )
                    self.assertTrue(hit_2)
                    for r1, r2 in zip(out_batch, out_cached, strict=True):
                        np.testing.assert_allclose(r1["y0"], r2["y0"], atol=1e-12, rtol=1e-12)
            finally:
                broker.close()


class TestRCASegmentedValidLengthsAndCacheIsolation(unittest.TestCase):
    def test_dense_and_sparse_windows_emit_exact_active_segment_valid_lengths(self) -> None:
        # 4 fit segments (15 rows each = 60 rows) + 3 stage segments (15 rows each = 45 rows)
        n_fit, n_stage = 60, 45
        fit_vals = np.arange(n_fit * 2, dtype=np.float64).reshape(n_fit, 2)
        stg_vals = (1000.0 + np.arange(n_stage * 2, dtype=np.float64)).reshape(n_stage, 2)
        fit_seg = np.repeat(np.arange(4, dtype=np.int64), 15)
        stg_seg = np.repeat(np.arange(4, 7, dtype=np.int64), 15)

        # Backward compatibility: default return_valid_lengths=False returns only ndarray
        w_compat = _build_dense_causal_windows(
            fit_vals, stg_vals, context_length=512, fit_segment_id=fit_seg, stage_segment_id=stg_seg
        )
        self.assertIsInstance(w_compat, np.ndarray)

        # Segmented dense & sparse return exact active-segment valid_lengths (1..15, NOT 512!)
        dense_w, dense_vl = _build_dense_causal_windows(
            fit_vals,
            stg_vals,
            context_length=512,
            fit_segment_id=fit_seg,
            stage_segment_id=stg_seg,
            return_valid_lengths=True,
        )
        self.assertEqual(dense_w.shape, (n_stage, 105, 2))
        expected_vl = np.tile(np.arange(1, 16, dtype=np.int64), 3)
        np.testing.assert_array_equal(dense_vl, expected_vl)

        pos = np.array([0, 4, 14, 15, 29, 30, 44], dtype=np.int64)
        sparse_w, sparse_vl = _build_sparse_causal_windows(
            fit_vals,
            stg_vals,
            pos,
            context_length=512,
            fit_segment_id=fit_seg,
            stage_segment_id=stg_seg,
            return_valid_lengths=True,
        )
        np.testing.assert_array_equal(sparse_w, dense_w[pos])
        np.testing.assert_array_equal(sparse_vl, expected_vl[pos])

        # Unsegmented panel: valid_lengths == min(end_idx, lb)
        unseg_w, unseg_vl = _build_dense_causal_windows(
            fit_vals[:5], stg_vals[:10], context_length=12, return_valid_lengths=True
        )
        self.assertEqual(unseg_w.shape, (10, 12, 2))
        expected_unseg = np.array([min(5 + p + 1, 12) for p in range(10)], dtype=np.int64)
        np.testing.assert_array_equal(unseg_vl, expected_unseg)

        # Barrier (-1) rows: single trailing -1 inherits prev segment; double -1 clamps to 1
        bar_seg = np.array([10, 10, 10, -1, -1, 11], dtype=np.int64)
        bar_vals = np.ones((6, 2), dtype=np.float64)
        _, bar_vl = _build_dense_causal_windows(
            np.zeros((0, 2)),
            bar_vals,
            context_length=32,
            fit_segment_id=np.zeros(0, dtype=np.int64),
            stage_segment_id=bar_seg,
            return_valid_lengths=True,
        )
        np.testing.assert_array_equal(bar_vl, np.array([1, 2, 3, 4, 1, 1], dtype=np.int64))

    def test_warmup_stage_chunked_and_probe_pass_valid_lengths_and_bump_prep_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            broker._stage_tsfm_chunk_origins = 10  # Force multi-chunk warmup slicing
            try:
                n_fit, n_stage = 30, 25
                fit_vals = np.column_stack([np.linspace(1.0, 2.0, n_fit), np.linspace(0.0, 1.0, n_fit)])
                stg_vals = np.column_stack([np.linspace(2.0, 3.0, n_stage), np.linspace(1.0, 2.0, n_stage)])
                fit_seg = np.repeat(np.arange(2, dtype=np.int64), 15)
                stg_seg = np.array([2] * 15 + [3] * 10, dtype=np.int64)
                stg_fut = np.ones((n_stage, 2, 1), dtype=np.float64)
                spec = {
                    "targets": ["y0"],
                    "horizons": [1, 2],
                    "columns": [{"name": "y0", "role": "state"}, {"name": "u0", "role": "action"}],
                    "known_future_columns": ["u0"],
                }

                captured_vl_chunks: list[np.ndarray] = []

                def _fake_worker(_op: str, _meta: Any, in_arrays: Any = None, **_kw: Any):
                    assert in_arrays is not None
                    bw = in_arrays["batch_windows"]
                    vl = in_arrays.get("valid_lengths")
                    self.assertIsNotNone(vl, "warmup worker call must receive valid_lengths")
                    self.assertEqual(vl.shape, (bw.shape[0],))
                    captured_vl_chunks.append(vl.copy())
                    return {"device_used": "cpu"}, {"forecasts": np.ones((bw.shape[0], 1, 2), dtype=np.float64)}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    # 1) Chunked warmup_stage_tsfm without future -> prep_version == 10
                    res_nofut = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="model_selection",
                        columns=["y0", "u0"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        context_length=512,
                    )
                    self.assertEqual(len(captured_vl_chunks), 3)  # 10 + 10 + 5
                    all_vl = np.concatenate(captured_vl_chunks)
                    expected_vl = np.concatenate([np.arange(1, 16), np.arange(1, 11)])
                    np.testing.assert_array_equal(all_vl, expected_vl)
                    cached_nofut = cache.get("infer", res_nofut["stage_key"])
                    assert cached_nofut is not None
                    self.assertEqual(cached_nofut[1].get("tsfm_prep_version"), TSFM_PREP_VERSION_BASE)
                    self.assertEqual(TSFM_PREP_VERSION_BASE, 10)

                    # 2) warmup_stage_tsfm with future (Chronos -> 11, TimesFM -> 12)
                    res_fut = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="model_selection",
                        columns=["y0", "u0"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        stage_future=stg_fut,
                        future_columns=["u0"],
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        context_length=512,
                    )
                    cached_fut = cache.get("infer", res_fut["stage_key"])
                    assert cached_fut is not None
                    self.assertEqual(cached_fut[1].get("tsfm_prep_version"), TSFM_PREP_VERSION_FUTURE)
                    self.assertEqual(TSFM_PREP_VERSION_FUTURE, 11)

                    res_tfm = broker.warmup_stage_tsfm(
                        "timesfm25",
                        stage="model_selection",
                        columns=["y0", "u0"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        stage_future=stg_fut,
                        future_columns=["u0"],
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        context_length=512,
                    )
                    cached_tfm = cache.get("infer", res_tfm["stage_key"])
                    assert cached_tfm is not None
                    self.assertEqual(cached_tfm[1].get("tsfm_prep_version"), TSFM_PREP_VERSION_TIMESFM_FUTURE)
                    self.assertEqual(TSFM_PREP_VERSION_TIMESFM_FUTURE, 12)

                    # 3) warmup_probe_tsfm passes exact sparse valid_lengths
                    captured_vl_chunks.clear()
                    probe_pos = np.array([2, 14, 15, 22], dtype=np.int64)
                    broker.warmup_probe_tsfm(
                        "chronos3_cov",
                        stage="calibration_uq",
                        columns=["y0", "u0"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        probe_positions=probe_pos,
                        stage_future=stg_fut * 2.0,
                        future_columns=["u0"],
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        context_length=512,
                    )
                    self.assertEqual(len(captured_vl_chunks), 1)
                    np.testing.assert_array_equal(captured_vl_chunks[0], np.array([3, 15, 1, 8], dtype=np.int64))
            finally:
                broker.close()

    def test_segmented_panel_use_raw_history_preserves_probe_sign_and_eliminates_flat_plateau(self) -> None:
        """End-to-end RC-A proof: 15-day segmented panel with lb=512 has ZERO 497-row flat plateau or sign flip."""

        pipe = _StrictHeterogeneousKeyChronosPipeline()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                # 40 fit segments of 15 days = 600 rows (so full.shape[0] > 512 -> lb=512!)
                n_fit, n_stage = 600, 30
                fit_vals = np.column_stack([
                    np.full(n_fit, 50.0, dtype=np.float64),  # fit median = 50.0
                    np.full(n_fit, 100.0, dtype=np.float64),  # fit action median = 100.0
                ])
                # Active stage segment has completely different scale (y=5.0, u=0.0)
                stg_vals = np.column_stack([
                    np.full(n_stage, 5.0, dtype=np.float64),
                    np.zeros(n_stage, dtype=np.float64),
                ])
                fit_seg = np.repeat(np.arange(40, dtype=np.int64), 15)
                stg_seg = np.repeat(np.arange(40, 42, dtype=np.int64), 15)
                base_fut = np.zeros((n_stage, 2, 1), dtype=np.float64)
                pert_fut = np.ones((n_stage, 2, 1), dtype=np.float64) * 3.0
                spec = {
                    "targets": ["y0"],
                    "horizons": [1, 2],
                    "columns": [{"name": "y0", "role": "state"}, {"name": "u0", "role": "action"}],
                    "known_future_columns": ["u0"],
                }

                def _inprocess_worker(op: str, meta: Any, in_arrays: Any = None, **_kw: Any):
                    self.assertEqual(op, "forecast_tsfm")
                    assert in_arrays is not None
                    windows = (
                        in_arrays["batch_windows"]
                        if "batch_windows" in in_arrays
                        else in_arrays["history"][None, :, :]
                    )
                    with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
                        fc, ginfo = wm_mod._run_tsfm_batch(
                            str(meta["model_id"]),
                            windows,
                            meta["spec"],
                            device="cpu",
                            params=meta["params"],
                            origin_steps=in_arrays.get("origin_steps"),
                            covariates=in_arrays.get("covariates"),
                            future_covariates=in_arrays.get("future_covariates"),
                            future_to_past_col_map=in_arrays.get("future_to_past_col_map"),
                            fit_medians=in_arrays.get("fit_medians"),
                            fit_means=in_arrays.get("fit_means"),
                            fit_stds=in_arrays.get("fit_stds"),
                            fit_min=in_arrays.get("fit_min"),
                            fit_lo=in_arrays.get("fit_lo"),
                            fit_hi=in_arrays.get("fit_hi"),
                            live_exog_mask=in_arrays.get("live_exog_mask"),
                            selected_cov_indices=in_arrays.get("selected_cov_indices"),
                            valid_lengths=in_arrays.get("valid_lengths"),
                        )
                    out = fc if "batch_windows" in in_arrays else fc[0]
                    return {"device_used": "cpu", "guard": ginfo}, {"forecasts": out}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inprocess_worker):
                    w_base = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="calibration_uq",
                        columns=["y0", "u0"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        stage_future=base_fut,
                        future_columns=["u0"],
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        context_length=512,
                    )
                    w_pert = broker.warmup_probe_tsfm(
                        "chronos3_cov",
                        stage="calibration_uq",
                        columns=["y0", "u0"],
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        probe_positions=np.array([5, 20], dtype=np.int64),
                        stage_future=pert_fut,
                        future_columns=["u0"],
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        context_length=512,
                    )

                # Every item fed to Chronos must have active-segment length <= 15 (NEVER 512!)
                for batch in pipe.batch_calls:
                    for idx_b, item in enumerate(batch):
                        self.assertLessEqual(len(item["target"]), 15)
                        # Item 0 is never synthetically perturbed by _enforce_cross_batch_independence;
                        # verify its past_covariate col_1 is strictly 0.0 (zero 497-row fit_median=100 plateau!).
                        if idx_b == 0 and "past_covariates" in item and "col_1" in item["past_covariates"]:
                            self.assertLess(float(np.mean(item["past_covariates"]["col_1"])), 1.0)
                # Base forecast level must stay near 5.0 (active segment), NOT shifted by fit_median=100!
                self.assertAlmostEqual(float(w_base["forecasts"][5, 0, 0]), 5.0, places=4)

                # Counterfactual perturbation sign MUST be negative (no sign reversal!)
                delta_pos5 = float(w_pert["forecasts"][0, 0, 0] - w_base["forecasts"][5, 0, 0])
                delta_pos20 = float(w_pert["forecasts"][1, 0, 0] - w_base["forecasts"][20, 0, 0])
                self.assertLess(delta_pos5, -5.0)
                self.assertLess(delta_pos20, -5.0)
            finally:
                broker.close()

    def test_explicit_future_empty_future_and_custom_f2p_cache_isolation_in_judge_mode(self) -> None:
        shim = _load_shim_module("_v43_ws1_shim_cache_iso")
        shim._clear_tsfm_stage_dense_cache()

        n_fit, n_stage = 30, 20
        cols = ["y0", "x1", "u0", "u1"]
        fit_vals = np.column_stack([
            np.linspace(10.0, 20.0, n_fit),
            np.linspace(1.0, 2.0, n_fit),
            np.linspace(1.5, 2.5, n_fit),
            np.linspace(2.5, 3.5, n_fit),
        ])
        stg_vals = np.column_stack([
            np.linspace(21.0, 40.0, n_stage),
            np.linspace(2.0, 4.0, n_stage),
            np.full(n_stage, 2.0),
            np.full(n_stage, 3.0),
        ])
        fit_seg = np.repeat(np.arange(2, dtype=np.int64), 15)
        stg_seg = np.array([2] * 10 + [3] * 10, dtype=np.int64)
        stg_fut = np.zeros((n_stage, 2, 2), dtype=np.float64)
        stg_fut[:, :, 0] = 1.0  # u0
        stg_fut[:, :, 1] = 5.0  # u1
        full_hist = np.vstack([fit_vals, stg_vals])
        full_seg = np.concatenate([fit_seg, stg_seg])

        spec = {
            "targets": ["y0"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "state"},
                {"name": "x1", "role": "state"},
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "state"},
            ],
            "known_future_columns": ["u0", "u1"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            cache = ModelCache(root / "cache")
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=True),
                broker=broker,
                cache=cache,
                artifacts=arts,
            )

            seen_direct_hist_lens: list[int] = []

            def _fake_worker(_op: str, _meta: Any, in_arrays: Any = None, **_kw: Any):
                assert in_arrays is not None
                f2p = in_arrays.get("future_to_past_col_map")
                f2p_bonus = float(np.sum(f2p)) * 0.1 if f2p is not None else 0.0
                if "batch_windows" in in_arrays:
                    bw = in_arrays["batch_windows"]
                    fc_in = in_arrays.get("future_covariates")
                    out = np.zeros((bw.shape[0], 1, 2), dtype=np.float64)
                    for i in range(bw.shape[0]):
                        f_sum = float(np.nansum(fc_in[i, 0])) if fc_in is not None else 0.0
                        out[i, 0, :] = float(bw[i, -1, 0]) + 10.0 * f_sum + f2p_bonus
                    return {"device_used": "cpu"}, {"forecasts": out}
                h = in_arrays["history"]
                seen_direct_hist_lens.append(int(h.shape[0]))
                fc_in = in_arrays.get("future_covariates")
                f_sum = float(np.nansum(fc_in[0])) if fc_in is not None else 0.0
                val = float(h[-1, 0]) + 10.0 * f_sum + f2p_bonus
                return {"device_used": "cpu"}, {"forecasts": np.array([[val, val]], dtype=np.float64)}

            rpc_state = {"pos": 0, "calls": 0}

            class _FakeJudgeRpc(types.ModuleType):
                def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
                    rpc_state["calls"] += 1
                    return broker.handle_judge_call(
                        method,
                        payload,
                        session_id="s_ws1",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=np.arange(n_fit, dtype=np.int64),
                        fit_values=fit_vals,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_vals,
                        step="1d",
                        spec=spec,
                        context=ctx,
                        position=rpc_state["pos"],
                        stage_future=stg_fut,
                        future_columns=["u0", "u1"],
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                    )

            try:
                env_judge = {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)}
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker),
                    mock.patch.dict(os.environ, env_judge, clear=False),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _FakeJudgeRpc("_ecogym_judge_rpc")}),
                ):
                    # Populate warmup & local cache on positions 0, 1, 12 (pos 12 is day 3 of segment 3!)
                    for p in (0, 1, 12):
                        rpc_state["pos"] = p
                        h_df = _FakeDataFrame(
                            {c: full_hist[: n_fit + p + 1, j] for j, c in enumerate(cols)},
                            segment_id=full_seg[: n_fit + p + 1],
                        )
                        f_df = _FakeDataFrame({"u0": stg_fut[p, :, 0], "u1": stg_fut[p, :, 1]})
                        out_base = shim.forecast_tsfm("chronos3_cov", h_df, spec, future=f_df, context_length=512)
                        # f_sum = 1 + 5 = 6, f2p = [2, 3] -> bonus 0.5
                        expected_base = float(stg_vals[p, 0]) + 60.0 + 0.5
                        self.assertAlmostEqual(out_base["y0"][0], expected_base, places=6)

                    # 1) Explicit modified future on pos 12 MUST miss local cache & warmup AND trim to segment 3 (len=3)
                    rpc_state["pos"] = 12
                    h12 = _FakeDataFrame(
                        {c: full_hist[: n_fit + 13, j] for j, c in enumerate(cols)},
                        segment_id=full_seg[: n_fit + 13],
                    )
                    f12_mod = _FakeDataFrame({"u0": [20.0, 20.0], "u1": [5.0, 5.0]})
                    calls_before = rpc_state["calls"]
                    out_mod = shim.forecast_tsfm("chronos3_cov", h12, spec, future=f12_mod, context_length=512)
                    self.assertGreater(rpc_state["calls"], calls_before)
                    self.assertAlmostEqual(out_mod["y0"][0], float(stg_vals[12, 0]) + 250.0 + 0.5, places=6)
                    # Direct path trimmed history strictly to active segment 3 (3 rows, NOT 43!)
                    self.assertEqual(seen_direct_hist_lens[-1], 3)

                    # 2) Explicit custom future_to_past_col_map on unmodified future MUST NOT serve stale warmup!
                    f12_unmod = _FakeDataFrame({"u0": stg_fut[12, :, 0], "u1": stg_fut[12, :, 1]})
                    calls_before = rpc_state["calls"]
                    out_f2p = shim.forecast_tsfm(
                        "chronos3_cov",
                        h12,
                        spec,
                        future=f12_unmod,
                        future_to_past_col_map=[-1, -1],
                        context_length=512,
                    )
                    self.assertGreater(rpc_state["calls"], calls_before)
                    # Custom f2p=[-1, -1] -> bonus -0.2 (different from stage default +0.5)
                    self.assertAlmostEqual(out_f2p["y0"][0], float(stg_vals[12, 0]) + 60.0 - 0.2, places=6)

                    # 3) Explicit empty future={} with use_known_future=True MUST NOT silently substitute stage_future!
                    out_empty = shim.forecast_tsfm(
                        "chronos3_cov",
                        h12,
                        spec,
                        future={},
                        use_known_future=True,
                        context_length=512,
                    )
                    self.assertAlmostEqual(out_empty["y0"][0], float(stg_vals[12, 0]), places=6)

                    # 4) Explicit mask_future_columns=["u0"] drops u0 (f_sum=5.0, f2p=[3] -> bonus 0.3)
                    out_mask = shim.forecast_tsfm(
                        "chronos3_cov",
                        h12,
                        spec,
                        future=f12_unmod,
                        mask_future_columns=["u0"],
                        context_length=512,
                    )
                    self.assertAlmostEqual(out_mask["y0"][0], float(stg_vals[12, 0]) + 50.0 + 0.3, places=6)
            finally:
                broker.close()


class TestPF2TabPFNOfflineAndHFSymlinkProvenance(unittest.TestCase):
    def test_catalog_tabpfn_v2_exposes_repo_id_and_stays_ready_ungated(self) -> None:
        spec = catalog_mod.MODEL_CATALOG["tabpfn_v2"]
        self.assertEqual(spec.repo_id, "Prior-Labs/TabPFN-v2-reg")
        self.assertFalse(spec.gated)
        self.assertTrue(spec.self_managed_weights)
        self.assertEqual(catalog_mod.catalog_ids_for_repo("Prior-Labs/TabPFN-v2-reg"), ("tabpfn_v2",))
        self.assertEqual(catalog_mod.catalog_ids_for_repo("prior-labs/tabpfn-v2-reg"), ("tabpfn_v2",))
        self.assertEqual(catalog_mod.catalog_ids_for_repo("Prior-Labs/tabpfn_2_5"), ("tabpfn_25",))

    def test_worker_tabpfn_resolves_hf_symlink_and_prioritizes_local_ckpt_offline(self) -> None:
        bare_factory_calls = 0
        seen_model_paths: list[str | None] = []

        class _FakeLicenseError(RuntimeError):
            pass

        class _FakeModelVersion:
            V2 = "v2"

        class _FakeTabPFNRegressor:
            def __init__(
                self,
                *,
                device: str = "cpu",
                random_state: int = 0,
                ignore_pretraining_limits: bool = True,
                fit_mode: str | None = None,
                model_path: str | None = None,
            ) -> None:
                del device, random_state, ignore_pretraining_limits, fit_mode
                if model_path is None:
                    raise _FakeLicenseError("TabPFNLicenseError: offline license check blocked")
                self.model_path = model_path
                seen_model_paths.append(model_path)

            @classmethod
            def create_default_for_version(cls, version: Any, **kw: Any) -> Any:
                nonlocal bare_factory_calls
                del version, kw
                bare_factory_calls += 1
                raise _FakeLicenseError("TabPFNLicenseError: create_default_for_version must not run before local ckpt")

            def fit(self, x: Any, y: Any) -> _FakeTabPFNRegressor:
                del x
                self._mean = float(np.mean(y))
                return self

            def predict(self, x: Any) -> np.ndarray:
                return np.full(len(x), self._mean, dtype=np.float32)

        fake_tabpfn = types.ModuleType("tabpfn")
        fake_tabpfn.TabPFNRegressor = _FakeTabPFNRegressor  # type: ignore[attr-defined]
        fake_const = types.ModuleType("tabpfn.constants")
        fake_const.ModelVersion = _FakeModelVersion  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            acq_root.mkdir()
            hf_hub = root / "hf_hub"
            blob_dir = hf_hub / "models--Prior-Labs--TabPFN-v2-reg" / "blobs"
            snap_dir = hf_hub / "models--Prior-Labs--TabPFN-v2-reg" / "snapshots" / "rev_abc"
            blob_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)
            blob_file = blob_dir / "a1b2c3d4e5f6"
            blob_file.write_bytes(b"real-tabpfn-weights")
            ckpt_link = snap_dir / "tabpfn-v2-regressor-2noar4o2.ckpt"
            ckpt_link.symlink_to(Path("..") / ".." / "blobs" / "a1b2c3d4e5f6")

            rng = np.random.default_rng(4301)
            x_tr = rng.normal(size=(16, 4))
            y_tr = rng.normal(3.0, 0.5, size=(16,))

            env_patch = {
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_CACHE": str(hf_hub),
                acquire_mod.ACQUIRED_MODELS_DIR_ENV: str(acq_root),
            }
            with (
                mock.patch.dict(sys.modules, {"tabpfn": fake_tabpfn, "tabpfn.constants": fake_const}),
                mock.patch.dict(os.environ, env_patch, clear=False),
            ):
                os.environ.pop("ECOGYM_TABPFN_CKPT_PATH", None)
                os.environ.pop("TABPFN_MODEL_CACHE_DIR", None)
                entry = wm_mod._fit_tabular_estimator("tabpfn_v2", x_tr, y_tr, device="cpu", config={}, seed=0)
                preds = wm_mod._predict_tabular_entry(entry, x_tr[:3])

            self.assertEqual(bare_factory_calls, 0, "local acquired .ckpt must be prioritized before bare online init")
            self.assertTrue(np.all(np.isfinite(preds)))
            self.assertEqual(len(seen_model_paths), 1)
            assert seen_model_paths[0] is not None
            self.assertTrue(seen_model_paths[0].endswith(".ckpt"))
            self.assertEqual(Path(seen_model_paths[0]), ckpt_link.parent.resolve() / ckpt_link.name)

            # Security boundary: escaping symlink outside acquired root & HF hub cache MUST be rejected!
            outside_file = root / "outside_evil.ckpt"
            outside_file.write_bytes(b"evil-payload")
            escape_acq = root / "escape_acq"
            escape_dir = escape_acq / "Prior-Labs__TabPFN-v2-reg"
            escape_dir.mkdir(parents=True)
            (escape_dir / "tabpfn-v2-regressor.ckpt").symlink_to(outside_file)
            empty_hf = root / "empty_hf_hub"
            empty_hf.mkdir()
            with (
                mock.patch.dict(sys.modules, {"tabpfn": fake_tabpfn, "tabpfn.constants": fake_const}),
                mock.patch.dict(
                    os.environ,
                    {
                        "HF_HUB_OFFLINE": "1",
                        "HF_HUB_CACHE": str(empty_hf),
                        acquire_mod.ACQUIRED_MODELS_DIR_ENV: str(escape_acq),
                    },
                    clear=False,
                ),
            ):
                os.environ.pop("ECOGYM_TABPFN_CKPT_PATH", None)
                os.environ.pop("TABPFN_MODEL_CACHE_DIR", None)
                with self.assertRaises(_FakeLicenseError):
                    wm_mod._fit_tabular_estimator("tabpfn_v2", x_tr, y_tr, device="cpu", config={}, seed=0)

    def test_sandbox_py_and_broker_export_tabpfn_offline_env_and_train_sdk_auto_configures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_root = root / "acquired_models"
            snap_dir = acq_root / "Prior-Labs__TabPFN-v2-reg"
            blobs = acq_root / "blobs"
            snap_dir.mkdir(parents=True)
            blobs.mkdir(parents=True)
            blob_f = blobs / "deadbeef"
            blob_f.write_bytes(b"tabpfn-v2-bytes")
            ckpt_link = snap_dir / "tabpfn-v2-regressor.ckpt"
            ckpt_link.symlink_to(blob_f)

            # 1) Host helper & broker._ensure_offline_acquired_env export TABPFN cache & ckpt env vars
            cache_dir, ckpt_path = sandbox_py_mod.resolve_acquired_tabpfn_paths(acq_root)
            self.assertEqual(cache_dir, snap_dir.resolve())
            self.assertEqual(ckpt_path, snap_dir.resolve() / "tabpfn-v2-regressor.ckpt")

            sb_env = broker_mod._ensure_offline_acquired_env(
                {
                    "HF_TOKEN": "hf_secret",
                    "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root),
                }
            )
            self.assertEqual(sb_env.get("HF_HUB_OFFLINE"), "1")
            self.assertNotIn("HF_TOKEN", sb_env)
            self.assertEqual(sb_env.get("TABPFN_MODEL_CACHE_DIR"), str(snap_dir.resolve()))
            self.assertEqual(
                sb_env.get("ECOGYM_TABPFN_CKPT_PATH"),
                str(snap_dir.resolve() / "tabpfn-v2-regressor.ckpt"),
            )

            # 2) Installed read-only ecogym_train_sdk.py auto-populates env on import
            sdk_dir = root / "train_dir"
            sdk_path = sandbox_py_mod.install_train_sdk(sdk_dir)
            with mock.patch.dict(
                os.environ,
                {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_root)},
                clear=False,
            ):
                os.environ.pop("TABPFN_MODEL_CACHE_DIR", None)
                os.environ.pop("ECOGYM_TABPFN_CKPT_PATH", None)
                spec_sdk = importlib.util.spec_from_file_location("_test_ecogym_train_sdk_ws1", str(sdk_path))
                assert spec_sdk is not None and spec_sdk.loader is not None
                sdk_mod = importlib.util.module_from_spec(spec_sdk)
                spec_sdk.loader.exec_module(sdk_mod)
                self.assertEqual(os.environ.get("TABPFN_MODEL_CACHE_DIR"), str(snap_dir.resolve()))
                self.assertEqual(
                    os.environ.get("ECOGYM_TABPFN_CKPT_PATH"),
                    str(snap_dir.resolve() / "tabpfn-v2-regressor.ckpt"),
                )
                self.assertEqual(
                    sdk_mod.resolve_acquired_tabpfn_ckpt("v2"),
                    str(snap_dir.resolve() / "tabpfn-v2-regressor.ckpt"),
                )

            # 3) Escaping symlink is rejected by sandbox_py as well
            esc_root = root / "esc_acq"
            esc_snap = esc_root / "Prior-Labs__TabPFN-v2-reg"
            esc_snap.mkdir(parents=True)
            outside_ckpt = root / "outside.ckpt"
            outside_ckpt.write_bytes(b"outside")
            (esc_snap / "tabpfn-v2-regressor.ckpt").symlink_to(outside_ckpt)
            self.assertEqual(sandbox_py_mod.resolve_acquired_tabpfn_paths(esc_root), (None, None))

    def test_hf_catalog_fallback_provenance_counts_symlinked_blobs_deduped_and_rejects_escapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            hf_hub = root / "hf_hub"
            model_cache = hf_hub / "models--amazon--chronos-3-small"
            blobs_dir = model_cache / "blobs"
            snap_dir = model_cache / "snapshots" / "rev_xyz"
            blobs_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)

            blob_weights = blobs_dir / "1111aaaa"
            blob_cfg = blobs_dir / "2222bbbb"
            blob_weights.write_bytes(b"W" * 1024)
            blob_cfg.write_bytes(b"C" * 128)

            (snap_dir / "model.safetensors").symlink_to(Path("..") / ".." / "blobs" / "1111aaaa")
            (snap_dir / "config.json").symlink_to(Path("..") / ".." / "blobs" / "2222bbbb")
            # Duplicate symlink to same blob inode -> MUST NOT double-count size_bytes or files_count!
            (snap_dir / "dup.safetensors").symlink_to(Path("..") / ".." / "blobs" / "1111aaaa")
            # Escaping symlink outside HF hub cache -> MUST be ignored!
            outside = root / "outside_secret.bin"
            outside.write_bytes(b"X" * 9999)
            (snap_dir / "escape.bin").symlink_to(outside)

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                with mock.patch.dict(
                    os.environ,
                    {
                        "ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir),
                        "HF_HUB_CACHE": str(hf_hub),
                    },
                    clear=False,
                ):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-3-small",
                            "source": "hf_hub_fallback",
                            "local_path": str(snap_dir),
                            "resolved_revision": "rev_xyz",
                            "device": "cuda",
                        }
                    }
                    rec = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos3_cov")
                    self.assertIsNotNone(rec)
                    assert rec is not None
                    self.assertEqual(rec["files_count"], 2)
                    self.assertEqual(rec["size_bytes"], 1024 + 128)
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
