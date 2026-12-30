"""V41-P0-1 comprehensive regression & adversarial tests:
1. Batched OOF TSFM API (``forecast_tsfm_batch``) across ``client_shim`` -> ``broker`` -> ``worker_main``:
   - Per-origin ``eff_cache`` read, ONE batched GPU worker call for all unique misses, per-origin write-back,
     and O(1) cache interoperability with single-origin ``forecast_tsfm``.
   - Strict causality (rows > origin never leak), segment isolation, ``mask_future_roles``/``mask_future_columns``,
     and variable-length worker batching parity with per-item covariate selection (zero cross-item coupling).
   - Works identically over Judge reverse-RPC and Agent loopback HTTP broker.
2. Broker-side dynamic micro-batching / coalescing & fair per-session GPU checkout:
   - Concurrent single-origin ``forecast_tsfm`` misses coalesce into batched GPU worker calls, deduplicate
     identical keys, isolate incompatible specs/models, and handle leader timeout/cancel handoff safely.
   - Start-Time Fair Queuing (``_FairSlotQueue``) prevents 300s-900s starvation of active episodes behind
     concurrent background storms on a 1-slot GPU.
3. Warmup circuit breaker & budget sizing:
   - Queue-wait / compute-slot / pool / warmup-lock / shrunk-budget ``TimeoutError`` MUST NEVER trip
     ``WarmupCircuitBreakerOpen``; deterministic model/loader/CUDA-OOM ``RuntimeError`` STILL trips it.
   - Dedicated ``stage_warmup_reserve`` in ``judge.py`` keeps ``warmup_stage_tsfm`` healthy even when
     ``fit()`` exhausts ``max_tool_extension`` (strictly clamped to ``wall_deadline`` when set).
4. Hard wall-clock cap + smart trigger + cache/single-flight deduplication on ``_probe_quadratic_scaling_in_slot``:
   - Strict wall-clock ceiling INCLUDING ``model_tool_seconds`` (default ``<= 45s``).
   - Fast-Python Mode B predictors with low ``python_seconds / origins`` and ``step_scaling_ratio < 2.0``
     do NOT trigger synthetic quadratic probes due to RPC/model-tool overhead.
   - Process-wide cached & single-flight probe reuse skips redundant probes across repeated/parallel runs.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import governor as gov_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.judge import (
    QUADRATIC_PROBE_WALL_CAP_SECONDS,
    Limits,
    Run,
    _await_predictor_reply,
    _JudgeSession,
    _should_trigger_quadratic_probe,
    clear_quadratic_probe_cache,
    predictor_spec,
    probe_quadratic_scaling,
    run_predictor,
    stage_stream,
)
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    ModelBroker,
    WarmupCircuitBreakerOpen,
    _ComputeSlotWaitTimeoutError,
    _FairSlotQueue,
    _pack_tsfm_variable_batch,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.client_shim import generate_client_shim_source
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext

from .helpers import synthetic_bench

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None


def _load_shim_module() -> types.ModuleType:
    mod = types.ModuleType("ecogym_models_test_v41")
    exec(compile(generate_client_shim_source(), "ecogym_models.py", "exec"), mod.__dict__)
    return mod


class _FakeDataFrame:
    """Minimal pandas-like DataFrame duck-type for client_shim tests without pandas dependency."""

    def __init__(self, data: dict[str, Any], *, segment_id: Any = None) -> None:
        self._data = {str(k): np.asarray(v, dtype=np.float64) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.attrs: dict[str, Any] = {}
        if segment_id is not None:
            self.attrs["segment_id"] = np.asarray(segment_id, dtype=np.int64)

    def __len__(self) -> int:
        if not self._data:
            return 0
        return int(next(iter(self._data.values())).shape[0])

    def __getitem__(self, key: str | list[str]) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({str(c): self._data[str(c)] for c in key})
        return self._data[key]

    def to_numpy(self, dtype=None, na_value=None, copy: bool = False) -> np.ndarray:
        cols = [self._data[c].astype(np.float64) for c in self.columns]
        mat = np.column_stack(cols) if cols else np.zeros((0, 0), dtype=np.float64)
        out = mat.astype(dtype) if dtype is not None else mat
        return out.copy() if copy else out


def _deterministic_tsfm_worker(
    op: str,
    meta: dict[str, Any],
    in_arrays: dict[str, np.ndarray] | None = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Deterministic causal mock worker matching worker_main's single & variable-length batch contract."""

    assert op == "forecast_tsfm"
    assert in_arrays is not None
    spec = meta.get("spec") or {}
    n_t = max(1, len(spec.get("targets") or ["y"]))
    horizons = [int(h) for h in (spec.get("horizons") or [1])]
    n_h = len(horizons)

    def _score_one(h2d: np.ndarray, f2d: np.ndarray | None) -> np.ndarray:
        out = np.zeros((n_t, n_h), dtype=np.float64)
        for ti in range(n_t):
            col = h2d[:, min(ti, h2d.shape[1] - 1)]
            fin = col[np.isfinite(col)]
            base = float(fin[-1]) if fin.size else 0.0
            mean_v = float(np.mean(fin)) if fin.size else 0.0
            f_adj = float(np.nanmean(f2d)) if (f2d is not None and np.any(np.isfinite(f2d))) else 0.0
            for hi, h in enumerate(horizons):
                out[ti, hi] = base + 0.1 * mean_v + 0.01 * h + 0.5 * f_adj + 0.001 * h2d.shape[0]
        return out

    if "batch_windows" in in_arrays:
        bw = in_arrays["batch_windows"]
        vl = in_arrays.get("valid_lengths")
        fut = in_arrays.get("future_covariates")
        n_b, seq_len, _ = bw.shape
        fc = np.empty((n_b, n_t, n_h), dtype=np.float64)
        for i in range(n_b):
            start_i = (seq_len - int(vl[i])) if (vl is not None and i < vl.size) else 0
            f_i = fut[i] if (fut is not None and fut.ndim == 3) else None
            fc[i] = _score_one(bw[i, start_i:, :], f_i)
        return {"guard": {}, "device_used": "cuda"}, {"forecasts": fc}

    hist = in_arrays["history"]
    f2d = in_arrays.get("future_covariates")
    return {"guard": {}, "device_used": "cuda"}, {"forecasts": _score_one(hist, f2d)}


class TestV41ForecastTsfmBatch(unittest.TestCase):
    """Requirement 1: Batched OOF TSFM API across client_shim -> broker -> worker_main."""

    def _make_spec(self) -> dict[str, Any]:
        return {
            "targets": ["y"],
            "horizons": [1, 3],
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "env_x", "role": "environment"},
                {"name": "ctrl_u", "role": "action"},
            ],
            "known_future_columns": ["env_x", "ctrl_u"],
            "known_future_specs": [
                {"name": "env_x", "role": "environment"},
                {"name": "ctrl_u", "role": "action"},
            ],
            "future_pairings": {"env_x": "env_x", "ctrl_u": "ctrl_u"},
        }

    def test_broker_forecast_tsfm_batch_cache_dedup_interop_and_strict_causality(self) -> None:
        spec = self._make_spec()
        rng = np.random.default_rng(4101)
        hist = rng.normal(10.0, 2.0, size=(80, 3))
        fut = rng.normal(1.0, 0.5, size=(80, 3, 2))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            calls: list[dict[str, Any]] = []

            def _spy_worker(op, meta, in_arrays=None, **kwargs):
                calls.append({
                    "op": op,
                    "keys": sorted((in_arrays or {}).keys()),
                    "batch_n": (
                        int(in_arrays["batch_windows"].shape[0])
                        if (in_arrays and "batch_windows" in in_arrays)
                        else 1
                    ),
                    "valid_lengths": (
                        in_arrays["valid_lengths"].tolist()
                        if (in_arrays and "valid_lengths" in in_arrays)
                        else None
                    ),
                    "fut_shape": (
                        tuple(in_arrays["future_covariates"].shape)
                        if (in_arrays and "future_covariates" in in_arrays)
                        else None
                    ),
                })
                return _deterministic_tsfm_worker(op, meta, in_arrays, **kwargs)

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_spy_worker):
                    # 1) Cold batch with duplicate origins -> ONE GPU worker call for unique misses only!
                    origins_1 = [10, 20, 30, 20, 45]
                    meta_1: dict[str, Any] = {}
                    out_1, hit_1 = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist,
                        spec,
                        origins_1,
                        future_covariates=fut,
                        context_length=24,
                        params={"future_columns": ["env_x", "ctrl_u"], "mask_future_roles": ["action"]},
                        meta_out=meta_1,
                    )
                    self.assertFalse(hit_1)
                    self.assertEqual(len(out_1), 5)
                    self.assertEqual(out_1[1], out_1[3])  # Duplicate origin matches identically
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["batch_n"], 4)  # 4 unique misses, not 5!
                    self.assertEqual(calls[0]["valid_lengths"], [11, 21, 24, 24])
                    self.assertEqual(calls[0]["fut_shape"], (4, 3, 1))  # Action channel masked out!
                    self.assertEqual(meta_1["cache_hits"], 0)
                    self.assertEqual(meta_1["cache_misses"], 4)

                    # 2) Repeat call -> 0 worker calls, all cache hits!
                    meta_2: dict[str, Any] = {}
                    out_2, hit_2 = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist,
                        spec,
                        origins_1,
                        future_covariates=fut,
                        context_length=24,
                        params={"future_columns": ["env_x", "ctrl_u"], "mask_future_roles": ["action"]},
                        meta_out=meta_2,
                    )
                    self.assertTrue(hit_2)
                    self.assertEqual(out_2, out_1)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(meta_2["cache_hits"], 5)
                    self.assertEqual(meta_2["cache_misses"], 0)

                    # 3) Partial overlap -> ONE batched call for ONLY the 2 new origins!
                    meta_3: dict[str, Any] = {}
                    out_3, hit_3 = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist,
                        spec,
                        [10, 35, 45, 60],
                        future_covariates=fut,
                        context_length=24,
                        params={"future_columns": ["env_x", "ctrl_u"], "mask_future_roles": ["action"]},
                        meta_out=meta_3,
                    )
                    self.assertFalse(hit_3)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(calls[1]["batch_n"], 2)  # Only 35 and 60!
                    self.assertEqual(out_3[0], out_1[0])
                    self.assertEqual(out_3[2], out_1[4])
                    self.assertEqual(meta_3["cache_hits"], 2)
                    self.assertEqual(meta_3["cache_misses"], 2)

                    # 4) Interoperability: single-origin forecast_tsfm hits the exact cache written by batch!
                    single_fc, single_hit = broker.forecast_tsfm(
                        "chronos3_cov",
                        hist[:21],
                        spec,
                        future_covariates=fut[20],
                        context_length=24,
                        params={"future_columns": ["env_x", "ctrl_u"], "mask_future_roles": ["action"]},
                    )
                    self.assertTrue(single_hit)
                    self.assertEqual(single_fc, out_1[1])
                    self.assertEqual(len(calls), 2)

                    # 5) Strict causality: wildly mutating rows > max(origins) changes NOTHING and hits cache!
                    hist_mut = hist.copy()
                    hist_mut[46:] += 1e6
                    out_mut, hit_mut = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist_mut,
                        spec,
                        origins_1,
                        future_covariates=fut,
                        context_length=24,
                        params={"future_columns": ["env_x", "ctrl_u"], "mask_future_roles": ["action"]},
                    )
                    self.assertTrue(hit_mut)
                    self.assertEqual(out_mut, out_1)
                    self.assertEqual(len(calls), 2)

                    # 6) Mutating action future channel changes NOTHING when mask_future_roles=["action"]!
                    fut_act_mut = fut.copy()
                    fut_act_mut[:, :, 1] += 999.0
                    out_act, hit_act = broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        hist,
                        spec,
                        origins_1,
                        future_covariates=fut_act_mut,
                        context_length=24,
                        params={"future_columns": ["env_x", "ctrl_u"], "mask_future_roles": ["action"]},
                    )
                    self.assertTrue(hit_act)
                    self.assertEqual(out_act, out_1)
            finally:
                broker.close()

    def test_worker_main_variable_length_batch_exact_parity_and_zero_cross_item_coupling(self) -> None:
        """worker_main._run_tsfm_batch with valid_lengths matches single-origin calls bit-for-bit."""

        spec = {
            "targets": ["y"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "x1", "role": "environment"},
                {"name": "x2", "role": "environment"},
                {"name": "x3", "role": "environment"},
            ],
        }
        rng = np.random.default_rng(4102)
        h_a = rng.normal(5.0, 1.0, size=(18, 4))
        h_a[:, 1] = h_a[:, 0] * 0.9 + 0.01 * rng.normal(size=18)  # Strong x1 for item A
        h_b = rng.normal(-2.0, 1.0, size=(30, 4))
        h_b[:, 3] = h_b[:, 0] * 0.95 + 0.01 * rng.normal(size=30)  # Strong x3 for item B
        f_a = rng.normal(0.0, 1.0, size=(2, 1))
        f_b = rng.normal(3.0, 1.0, size=(2, 1))

        class _FakeChronosPipe:
            def predict_quantiles(
                self,
                inputs,
                prediction_length,
                quantile_levels,
                batch_size=32,
                cross_learning=False,
            ):
                assert cross_learning is False
                rows = []
                for it in inputs:
                    tgt = np.asarray(it["target"], dtype=np.float64)
                    pc = it.get("past_covariates") or {}
                    fc = it.get("future_covariates") or {}
                    cov_sig = sum(float(np.nanmean(v)) for k, v in sorted(pc.items()))
                    fut_sig = sum(float(np.nanmean(v)) for k, v in sorted(fc.items()))
                    v0 = float(tgt[-1]) + 0.05 * len(tgt) + 0.1 * cov_sig + 0.2 * fut_sig
                    rows.append([v0 + h for h in range(1, prediction_length + 1)])
                arr = np.asarray(rows, dtype=np.float64)
                return arr[:, :, None], arr

        with mock.patch.object(wm_mod, "_load_chronos", return_value=_FakeChronosPipe()):
            fc_a_single, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                h_a[None, :, :],
                spec,
                device="cpu",
                params={"max_covariates": 1, "future_columns": ["x1"]},
                future_covariates=f_a[None, :, :],
                future_to_past_col_map=np.array([1], dtype=np.int32),
            )
            fc_b_single, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                h_b[None, :, :],
                spec,
                device="cpu",
                params={"max_covariates": 1, "future_columns": ["x1"]},
                future_covariates=f_b[None, :, :],
                future_to_past_col_map=np.array([1], dtype=np.int32),
            )
            packed = _pack_tsfm_variable_batch(
                [h_a, h_b],
                futs=[f_a, f_b],
                f2p=np.array([1], dtype=np.int32),
            )
            fc_batch, ginfo = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                packed["batch_windows"],
                spec,
                device="cpu",
                params={"max_covariates": 1, "future_columns": ["x1"]},
                future_covariates=packed["future_covariates"],
                future_to_past_col_map=packed["future_to_past_col_map"],
                valid_lengths=packed["valid_lengths"],
            )
            np.testing.assert_allclose(fc_batch[0], fc_a_single[0], atol=1e-10)
            np.testing.assert_allclose(fc_batch[1], fc_b_single[0], atol=1e-10)
            self.assertEqual(ginfo["cross_batch_max_diff"], 0.0)

            # Mutating item A's covariates dramatically MUST NOT perturb item B!
            h_a_pert = h_a.copy()
            h_a_pert[:, 1:] += 500.0
            packed_pert = _pack_tsfm_variable_batch(
                [h_a_pert, h_b],
                futs=[f_a, f_b],
                f2p=np.array([1], dtype=np.int32),
            )
            fc_batch_pert, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                packed_pert["batch_windows"],
                spec,
                device="cpu",
                params={"max_covariates": 1, "future_columns": ["x1"]},
                future_covariates=packed_pert["future_covariates"],
                future_to_past_col_map=packed_pert["future_to_past_col_map"],
                valid_lengths=packed_pert["valid_lengths"],
            )
            np.testing.assert_allclose(fc_batch_pert[1], fc_b_single[0], atol=1e-10)

    def test_client_shim_forecast_tsfm_batch_judge_rpc_and_http_broker(self) -> None:
        spec = self._make_spec()
        shim = _load_shim_module()
        rng = np.random.default_rng(4103)
        n = 50
        df = _FakeDataFrame(
            {
                "y": rng.normal(10.0, 1.0, size=n),
                "env_x": rng.normal(2.0, 0.5, size=n),
                "ctrl_u": rng.normal(0.0, 1.0, size=n),
            },
            segment_id=np.where(np.arange(n) < 25, 0, 1),
        )
        # Exact fit(history, future) dict format: {col_name: (T, H)}
        fit_future = {
            "env_x": rng.normal(1.0, 0.2, size=(n, 3)),
            "ctrl_u": rng.normal(0.0, 1.0, size=(n, 3)),
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_device="cpu",
                    enabled_models=("chronos3_cov",),
                ),
                cache=broker.cache,
            )
            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_deterministic_tsfm_worker):
                    # A) Judge reverse-RPC path
                    class _JudgeBridge:
                        @staticmethod
                        def call(method, payload):
                            return broker.handle_judge_call(
                                method,
                                payload,
                                session_id="judge-batch-1",
                                ipc_dir=ipc_dir,
                                stage="calibration_uq",
                                columns=["y", "env_x", "ctrl_u"],
                                fit_time=np.arange(n, dtype=np.int64),
                                fit_values=df.to_numpy(),
                                stage_time=np.arange(n, n + 5, dtype=np.int64),
                                stage_values=np.zeros((5, 3)),
                                step="1h",
                                spec=spec,
                                position=-1,
                                context=ctx,
                            )

                    with (
                        mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _JudgeBridge}),
                        mock.patch.dict(
                            os.environ,
                            {"ECOGYM_JUDGE_MODEL_RPC": "1", "ECOGYM_JUDGE_IPC_DIR": str(ipc_dir)},
                            clear=False,
                        ),
                    ):
                        self.assertEqual(shim.forecast_tsfm_batch("chronos3_cov", df, spec, []), [])
                        self.assertEqual(
                            shim.forecast_tsfm_batch("chronos3_cov", df, spec, [], return_dict=True), {}
                        )
                        with self.assertRaises(IndexError):
                            shim.forecast_tsfm_batch("chronos3_cov", df, spec, [n])

                        origins = [10, 20, 30, 40]
                        res_list = shim.forecast_tsfm_batch(
                            "chronos3_cov",
                            df,
                            spec,
                            origins,
                            future=fit_future,
                            mask_future_roles=["action"],
                            context_length=16,
                        )
                        self.assertEqual(len(res_list), 4)
                        res_dict = shim.forecast_tsfm_batch(
                            "chronos3_cov",
                            df,
                            spec,
                            origins,
                            future=fit_future,
                            mask_future_roles=["action"],
                            context_length=16,
                            return_dict=True,
                        )
                        self.assertEqual(set(res_dict.keys()), set(origins))
                        for idx, orig in enumerate(origins):
                            self.assertEqual(res_dict[orig], res_list[idx])

                    # B) Loopback HTTP broker path (Agent sandbox)
                    http_info = broker.register_http_session(context=ctx)
                    try:
                        with mock.patch.dict(
                            os.environ,
                            {
                                "ECOGYM_JUDGE_MODEL_RPC": "0",
                                "ECOGYM_MODEL_BROKER_URL": http_info["url"],
                                "ECOGYM_MODEL_BROKER_API_TOKEN": http_info["token"],
                            },
                            clear=False,
                        ):
                            res_http = shim.forecast_tsfm_batch(
                                "chronos3_cov",
                                df,
                                spec,
                                [10, 20, 30, 40],
                                future=fit_future,
                                mask_future_roles=["action"],
                                context_length=16,
                            )
                            self.assertEqual(res_http, res_list)
                    finally:
                        broker.unregister_http_session(http_info["token"])
            finally:
                broker.close()


class TestV41BrokerCoalescingAndFairGpuQueue(unittest.TestCase):
    """Requirement 2: Broker-side dynamic micro-batching & fair per-session GPU scheduling."""

    def test_concurrent_single_origin_forecast_tsfm_coalesces_on_1_slot_gpu(self) -> None:
        """Replay 8 parallel start_check threads issuing sequential single-origin misses on 1-slot GPU."""

        spec = {"targets": ["y"], "horizons": [1, 2]}
        rng = np.random.default_rng(4104)
        worker_batches: list[int] = []
        w_lock = threading.Lock()

        def _slow_gpu_worker(op, meta, in_arrays=None, **kwargs):
            time.sleep(0.06)  # Simulates GPU forward pass so concurrent callers queue & coalesce
            bs = int(in_arrays["batch_windows"].shape[0]) if (in_arrays and "batch_windows" in in_arrays) else 1
            with w_lock:
                worker_batches.append(bs)
            return _deterministic_tsfm_worker(op, meta, in_arrays, **kwargs)

        gov = ComputeGovernor(limit=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_slow_gpu_worker),
                ):
                    n_threads = 8
                    n_steps = 3
                    barrier = threading.Barrier(n_threads)
                    results: dict[tuple[int, int], dict[str, list[float]]] = {}
                    errors: list[BaseException] = []
                    hists = {
                        (ti, si): rng.normal(float(ti + 1), 0.5, size=(12 + ti + si, 2))
                        for ti in range(n_threads)
                        for si in range(n_steps)
                    }

                    def _runner(ti: int) -> None:
                        try:
                            barrier.wait(timeout=5.0)
                            for si in range(n_steps):
                                fc, _ = broker.forecast_tsfm(
                                    "chronos3_cov",
                                    hists[(ti, si)],
                                    spec,
                                    context_length=32,
                                    session_id=f"start_check_{ti}",
                                )
                                results[(ti, si)] = fc
                        except BaseException as exc:
                            errors.append(exc)

                    threads = [threading.Thread(target=_runner, args=(ti,)) for ti in range(n_threads)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=15.0)

                    self.assertEqual(errors, [])
                    self.assertEqual(len(results), n_threads * n_steps)
                    # 24 distinct single-origin misses MUST coalesce into far fewer than 24 worker calls!
                    self.assertLess(len(worker_batches), 12, f"expected coalescing, got batches={worker_batches}")
                    self.assertGreaterEqual(max(worker_batches), 4, f"expected batch>=4, got {worker_batches}")
                    stats = broker.tsfm_coalesce_stats()
                    self.assertGreaterEqual(stats["batches"], 1)
                    self.assertGreaterEqual(stats["coalesced_items"], 4)

                    # Verify exact per-origin numerical parity against single-origin reference!
                    for (ti, si), got_fc in results.items():
                        _, ref_arrs = _deterministic_tsfm_worker(
                            "forecast_tsfm",
                            {"model_id": "chronos3_cov", "spec": spec, "params": {}},
                            {"history": hists[(ti, si)]},
                        )
                        ref_y = ref_arrs["forecasts"][0].tolist()
                        np.testing.assert_allclose(got_fc["y"], ref_y, atol=1e-10)
            finally:
                broker.close()

    def test_coalescing_leader_timeout_hands_off_cleanly_to_followers(self) -> None:
        """If the batch leader times out waiting for the GPU slot, followers requeue and succeed cleanly."""

        spec = {"targets": ["y"], "horizons": [1]}
        gov = ComputeGovernor(limit=1)
        hold_started = threading.Event()
        release_hold = threading.Event()

        def _hold_gpu() -> None:
            with broker._fair_gpu_slot("holder"):
                hold_started.set()
                release_hold.wait(timeout=5.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_deterministic_tsfm_worker),
                ):
                    t_hold = threading.Thread(target=_hold_gpu, daemon=True)
                    t_hold.start()
                    self.assertTrue(hold_started.wait(timeout=5.0))

                    leader_err: list[BaseException] = []
                    follower_out: list[dict[str, list[float]]] = []
                    follower_err: list[BaseException] = []
                    leader_in = threading.Event()

                    def _leader() -> None:
                        try:
                            leader_in.set()
                            broker.forecast_tsfm(
                                "chronos3_cov",
                                np.ones((10, 1)),
                                spec,
                                timeout=0.12,
                                session_id="short_leader",
                            )
                        except BaseException as exc:
                            leader_err.append(exc)

                    def _follower(val: float) -> None:
                        try:
                            fc, _ = broker.forecast_tsfm(
                                "chronos3_cov",
                                np.full((10, 1), val),
                                spec,
                                timeout=5.0,
                                session_id=f"follower_{val}",
                            )
                            follower_out.append(fc)
                        except BaseException as exc:
                            follower_err.append(exc)

                    t_lead = threading.Thread(target=_leader)
                    t_lead.start()
                    self.assertTrue(leader_in.wait(timeout=2.0))
                    time.sleep(0.03)  # Ensure leader opened batch
                    t_f1 = threading.Thread(target=_follower, args=(2.0,))
                    t_f2 = threading.Thread(target=_follower, args=(3.0,))
                    t_f1.start()
                    t_f2.start()

                    t_lead.join(timeout=2.0)
                    self.assertEqual(len(leader_err), 1)
                    self.assertIsInstance(leader_err[0], _ComputeSlotWaitTimeoutError)

                    # Release GPU holder: followers MUST requeue and succeed!
                    release_hold.set()
                    t_hold.join(timeout=2.0)
                    t_f1.join(timeout=5.0)
                    t_f2.join(timeout=5.0)
                    self.assertEqual(follower_err, [])
                    self.assertEqual(len(follower_out), 2)
            finally:
                release_hold.set()
                broker.close()

    def test_coalescing_isolates_incompatible_models_and_deduplicates_identical_keys(self) -> None:
        """Incompatible model_ids never merge into one worker call; identical concurrent misses deduplicate to 1 row."""

        spec = {"targets": ["y"], "horizons": [1, 2]}
        calls: list[tuple[str, int]] = []
        calls_lock = threading.Lock()
        hold_started = threading.Event()
        release_hold = threading.Event()

        def _worker(op, meta, in_arrays=None, **kwargs):
            bs = int(in_arrays["batch_windows"].shape[0]) if (in_arrays and "batch_windows" in in_arrays) else 1
            with calls_lock:
                calls.append((str(meta["model_id"]), bs))
            return _deterministic_tsfm_worker(op, meta, in_arrays, **kwargs)

        gov = ComputeGovernor(limit=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                def _hold_gpu() -> None:
                    with broker._fair_gpu_slot("holder"):
                        hold_started.set()
                        release_hold.wait(timeout=5.0)

                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_worker),
                ):
                    t_hold = threading.Thread(target=_hold_gpu, daemon=True)
                    t_hold.start()
                    self.assertTrue(hold_started.wait(timeout=5.0))

                    same_hist = np.linspace(1.0, 10.0, 20, dtype=np.float64).reshape(10, 2)
                    other_hist = np.linspace(2.0, 12.0, 20, dtype=np.float64).reshape(10, 2)
                    out: dict[str, dict[str, list[float]]] = {}
                    errs: list[BaseException] = []

                    def _call(tag: str, model_id: str, hist: np.ndarray) -> None:
                        try:
                            fc, _ = broker.forecast_tsfm(model_id, hist, spec, session_id=tag)
                            out[tag] = fc
                        except BaseException as exc:
                            errs.append(exc)

                    threads = [
                        threading.Thread(target=_call, args=("a1", "chronos3_cov", same_hist)),
                        threading.Thread(target=_call, args=("a2", "chronos3_cov", same_hist)),
                        threading.Thread(target=_call, args=("a3", "chronos3_cov", other_hist)),
                        threading.Thread(target=_call, args=("b1", "chronos2_cov", same_hist)),
                    ]
                    for t in threads:
                        t.start()
                    time.sleep(0.08)
                    release_hold.set()
                    t_hold.join(timeout=2.0)
                    for t in threads:
                        t.join(timeout=5.0)

                    self.assertEqual(errs, [])
                    self.assertEqual(set(out.keys()), {"a1", "a2", "a3", "b1"})
                    self.assertEqual(out["a1"], out["a2"])
                    # chronos3_cov got 3 concurrent misses (2 identical + 1 distinct) -> deduped to 2 rows in 1 call!
                    c3_calls = [bs for mid, bs in calls if mid == "chronos3_cov"]
                    c2_calls = [bs for mid, bs in calls if mid == "chronos2_cov"]
                    self.assertEqual(c3_calls, [2], f"expected 1 deduped batch of 2 for chronos3_cov, got {calls}")
                    self.assertEqual(c2_calls, [1], f"expected isolated batch of 1 for chronos2_cov, got {calls}")
            finally:
                release_hold.set()
                broker.close()

    def test_chronos_bolt_chunk_handles_variable_length_contexts(self) -> None:
        """_call_chronos_bolt_chunk must support variable-length 1D context arrays without np.stack failure."""

        seen_lens: list[int] = []

        class _FakePipe:
            def predict_quantiles(self, *, context, prediction_length, quantile_levels):
                seen_lens.extend(int(np.asarray(c).shape[0]) for c in context)
                b = len(context)
                q = np.full((b, prediction_length, len(quantile_levels)), 7.0, dtype=np.float32)
                m = np.full((b, prediction_length), 7.0, dtype=np.float32)
                return q, m

        ctx_list = [np.arange(5, dtype=np.float32), np.arange(13, dtype=np.float32)]
        pts = wm_mod._call_chronos_bolt_chunk(_FakePipe(), ctx_list, max_h=3, bs=2)
        self.assertEqual(seen_lens, [5, 13])
        self.assertEqual(pts.shape, (2, 3))
        np.testing.assert_allclose(pts, 7.0)

    def test_fair_gpu_slot_prevents_starvation_of_active_episode_during_start_check_storm(self) -> None:
        """Under 1-slot GPU contention, a newly arriving active episode runs next (not starved)."""

        q = _FairSlotQueue("gpu", lambda: 1)
        order: list[str] = []
        order_lock = threading.Lock()
        heavy_ready = threading.Event()
        stop_heavy = threading.Event()
        heavy_turns = {"n": 0}

        def _heavy_worker(sid: str) -> None:
            while not stop_heavy.is_set():
                s, tag, acq = q.acquire(sid, timeout=5.0)
                try:
                    with order_lock:
                        order.append(sid)
                        heavy_turns["n"] += 1
                        if heavy_turns["n"] >= 6:
                            heavy_ready.set()
                    time.sleep(0.025)
                finally:
                    q.release(s, tag, acq)

        heavies = [threading.Thread(target=_heavy_worker, args=(f"start_{i}",), daemon=True) for i in range(4)]
        for t in heavies:
            t.start()
        try:
            self.assertTrue(heavy_ready.wait(timeout=5.0))
            with order_lock:
                turns_before = len(order)
            t0 = time.monotonic()
            s_act, tag_act, acq_act = q.acquire("active_episode", timeout=2.0)
            wait_s = time.monotonic() - t0
            try:
                with order_lock:
                    turns_at_acquire = len(order)
                    order.append("active_episode")
            finally:
                q.release(s_act, tag_act, acq_act)
            # Active episode MUST acquire within <= 2 heavy turns (not starved behind all 4+ rounds!)
            self.assertLessEqual(turns_at_acquire - turns_before, 2)
            self.assertLess(wait_s, 0.25)
        finally:
            stop_heavy.set()
            for t in heavies:
                t.join(timeout=2.0)


class TestV41WarmupCircuitBreakerAndBudget(unittest.TestCase):
    """Requirement 3: Never trip WarmupCircuitBreakerOpen on queue-wait/shrunk-budget TimeoutError."""

    def test_timeout_errors_never_open_warmup_circuit_breaker_while_deterministic_errors_do(self) -> None:
        fit_t = np.arange(0, 12, dtype=np.int64)
        fit_v = np.ones((12, 1), dtype=np.float64)
        st_t = np.arange(12, 16, dtype=np.int64)
        st_v = np.ones((4, 1), dtype=np.float64)
        spec = {"targets": ["y"], "horizons": [1, 2]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                # 1) All forms of TimeoutError (governor slot timeout, _ComputeSlotWaitTimeoutError,
                #    and shrunk-budget worker TimeoutError) MUST NOT open WarmupCircuitBreakerOpen!
                timeout_cases = [
                    TimeoutError("timed out after 100.70s waiting for a compute slot (in_use=1, capacity=1)"),
                    _ComputeSlotWaitTimeoutError("timed out waiting for fair gpu compute slot"),
                    TimeoutError("model worker op 'forecast_tsfm' timed out after 100.7s"),
                ]
                for exc_obj in timeout_cases:
                    with (
                        mock.patch.object(broker, "_worker_call_with_arrays", side_effect=exc_obj),
                        self.assertRaises(TimeoutError),
                    ):
                        broker.warmup_stage_tsfm(
                            "chronos3_cov",
                            stage="calibration_uq",
                            columns=["y"],
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=st_t,
                            stage_values=st_v,
                            step="1h",
                            spec=spec,
                            context_length=6,
                            timeout=100.7,
                        )
                    self.assertEqual(broker.warmup_circuit_breaker_status(), [])

                    with (
                        mock.patch.object(broker, "_worker_call_with_arrays", side_effect=exc_obj),
                        self.assertRaises(TimeoutError),
                    ):
                        broker.warmup_probe_tsfm(
                            "chronos3_cov",
                            stage="calibration_uq",
                            columns=["y"],
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=st_t,
                            stage_values=st_v,
                            step="1h",
                            spec=spec,
                            probe_positions=[0, 1],
                            context_length=6,
                            timeout=100.7,
                        )
                    self.assertEqual(broker.warmup_circuit_breaker_status(), [])

                # Next call immediately succeeds cleanly (no poisoned 2,016 errors!)
                fake_dense = np.full((4, 1, 2), 5.5, dtype=np.float64)
                with mock.patch.object(
                    broker, "_worker_call_with_arrays", return_value=({"guard": {}}, {"forecasts": fake_dense})
                ):
                    ok_res = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=6,
                        timeout=100.7,
                    )
                    self.assertFalse(ok_res["cache_hit"])
                    np.testing.assert_allclose(ok_res["forecasts"], fake_dense)

                # 2) Deterministic model / CUDA-OOM failure STILL opens WarmupCircuitBreakerOpen!
                with (
                    mock.patch.object(
                        broker,
                        "_worker_call_with_arrays",
                        side_effect=RuntimeError("CUDA out of memory while loading weights"),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    broker.warmup_stage_tsfm(
                        "chronos2_cov",
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=6,
                        timeout=60.0,
                    )
                cb = broker.warmup_circuit_breaker_status()
                self.assertEqual(len(cb), 1)
                self.assertEqual(cb[0]["model_id"], "chronos2_cov")
                self.assertFalse(cb[0]["is_timeout"])
                with self.assertRaises(WarmupCircuitBreakerOpen):
                    broker.warmup_stage_tsfm(
                        "chronos2_cov",
                        stage="calibration_uq",
                        columns=["y"],
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=st_t,
                        stage_values=st_v,
                        step="1h",
                        spec=spec,
                        context_length=6,
                        timeout=60.0,
                    )
            finally:
                broker.close()

    def test_contention_timeout_at_full_budget_never_trips_while_uncontended_240s_trips_scoped(self) -> None:
        fit_t = np.arange(0, 12, dtype=np.int64)
        fit_v = np.ones((12, 1), dtype=np.float64)
        st_t = np.arange(12, 16, dtype=np.int64)
        st_v = np.ones((4, 1), dtype=np.float64)
        spec = {"targets": ["y"], "horizons": [1, 2]}
        common = {
            "stage": "calibration_uq",
            "columns": ["y"],
            "fit_time": fit_t,
            "fit_values": fit_v,
            "stage_time": st_t,
            "stage_values": st_v,
            "step": "1h",
            "spec": spec,
            "context_length": 6,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                # Even at full 600s timeout, slot/lock/queue contention TimeoutError NEVER trips breaker
                for exc_obj in (
                    _ComputeSlotWaitTimeoutError("timed out waiting for fair gpu compute slot after 600.0s"),
                    TimeoutError("timed out after 600.0s waiting for a compute slot (in_use=1, capacity=1)"),
                ):
                    with (
                        mock.patch.object(broker, "_worker_call_with_arrays", side_effect=exc_obj),
                        self.assertRaises(TimeoutError),
                    ):
                        broker.warmup_stage_tsfm("chronos3_cov", timeout=600.0, **common)
                    self.assertEqual(broker.warmup_circuit_breaker_status(), [])

                # Uncontended substantial-budget (>=180s) compute hang trips timeout-scoped breaker
                # (blocks <=240s calls, bypassed and cleared by full 600s warmup)
                with (
                    mock.patch.object(
                        broker,
                        "_worker_call_with_arrays",
                        side_effect=TimeoutError("model worker op 'forecast_tsfm' timed out after 240.0s"),
                    ),
                    self.assertRaises(TimeoutError),
                ):
                    broker.warmup_stage_tsfm("chronos3_cov", timeout=240.0, **common)
                cb = broker.warmup_circuit_breaker_status()
                self.assertEqual(len(cb), 1)
                self.assertTrue(cb[0]["is_timeout"])
                with self.assertRaises(WarmupCircuitBreakerOpen):
                    broker.warmup_stage_tsfm("chronos3_cov", timeout=200.0, **common)
                fake_dense = np.full((4, 1, 2), 3.0, dtype=np.float64)
                with mock.patch.object(
                    broker, "_worker_call_with_arrays", return_value=({"guard": {}}, {"forecasts": fake_dense})
                ):
                    ok = broker.warmup_stage_tsfm("chronos3_cov", timeout=600.0, **common)
                self.assertFalse(ok["cache_hit"])
                self.assertEqual(broker.warmup_circuit_breaker_status(), [])
            finally:
                broker.close()

    def test_governor_slot_timeout_raises_compute_slot_wait_timeout_error(self) -> None:
        gov = ComputeGovernor(limit=1)
        with (
            mock.patch.object(gov_mod, "gpu_governor", return_value=gov),
            gov.slot(),
            self.assertRaises(_ComputeSlotWaitTimeoutError),
            broker_mod._gpu_slot(timeout=0.08),
        ):
            pass

    def test_judge_stage_warmup_reserve_protects_warmup_after_fit_exhausts_tool_extension(self) -> None:
        """Even after fit() consumes 100% of max_tool_extension, stage warmup retains dedicated reserve."""

        stream = SimpleNamespace(
            stage="calibration_uq",
            columns=["y"],
            fit_time=np.arange(4, dtype=np.int64),
            fit_values=np.zeros((4, 1)),
            time=np.arange(4, 8, dtype=np.int64),
            values=np.zeros((4, 1)),
            ask=np.arange(4, dtype=np.int64),
            future_columns=(),
            fit_future=None,
            stage_future=None,
            fit_segment_id=None,
            stage_segment_id=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            seen_timeouts: list[float] = []
            replies = iter([
                {
                    "op": "tool_call",
                    "call_id": "w1",
                    "method": "forecast_tsfm",
                    "payload": {"model_id": "chronos3_cov", "source": "raw_history"},
                },
                {"op": "forecast", "values": {"y": [1.0]}},
            ])

            def _fake_handle(method, payload, *, timeout, **kwargs):
                seen_timeouts.append(float(timeout))
                return {"ok": True, "result": {"forecasts": {"y": [1.0]}}, "cache_hit": False}

            now0 = time.monotonic()
            # Simulate fit() having exhausted all 1200s of max_tool_extension, leaving only 20s on deadline!
            sess = SimpleNamespace(
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir.resolve(),
                session_id="s-warmup-res",
                broker=SimpleNamespace(handle_judge_call=_fake_handle),
                model_context=None,
                stream=stream,
                step="1h",
                spec={"targets": ["y"], "horizons": [1]},
                cancel=None,
                program=SimpleNamespace(reply=lambda _t, _c: next(replies), send=lambda _m: True),
                deadline=now0 + 20.0,
                wall_deadline=None,
                wall_deadline_exceeded=False,
                limit=[now0 + 25.0],
                warmup_call_limit=600.0,
                tool_call_limit=300.0,
                max_tool_extension=1200.0,
                tool_extension_used=1200.0,
                stage_warmup_reserve=300.0,
                stage_warmup_reserve_used=0.0,
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                collect_stage_telemetry=False,
                stop_if_cancelled=lambda: None,
            )
            out = _await_predictor_reply(sess, 30.0, 0)
            self.assertEqual(out, {"op": "forecast", "values": {"y": [1.0]}})
            self.assertEqual(len(seen_timeouts), 1)
            # Warmup received ~320s (20s deadline + 300s reserve), NOT crushed to 20s!
            self.assertGreaterEqual(seen_timeouts[0], 300.0)


class TestV41QuadraticProbeWallCapTriggerAndCache(unittest.TestCase):
    """Requirement 4: Hard wall-clock cap (<=45s), smart Mode B trigger, and cached/single-flight reuse."""

    def tearDown(self) -> None:
        clear_quadratic_probe_cache()

    def test_smart_trigger_skips_fast_python_modeb_and_catches_real_quadratic(self) -> None:
        pred = np.zeros((1, 1, 250), dtype=np.float64)

        # 1) Fast-Python Mode B predictor (10ms/origin Python, 832s model_tool_seconds, ratio=1.2 < 2.0)
        #    whose median_ms_per_origin > 15ms is RPC/tool overhead -> MUST NOT trigger!
        fast_modeb = Run(
            predicted=pred,
            status="ok",
            errors=[],
            fit_seconds=500.0,
            seconds=834.5,
            stderr="",
            protocol="causal_stream/3",
            model_tool_seconds=832.0,
            python_seconds=2.5,
            model_cache_hits=1,
            model_cache_misses=97,
            median_ms_per_origin=28.0,
            stage_steps=250,
            step_scaling_ratio=1.2,
        )
        self.assertFalse(_should_trigger_quadratic_probe(fast_modeb, models_active=True))

        # 2) Mode B predictor with heavy fit() Python (20s) but fast stage Python (1.5s / 250 = 6ms/origin)
        #    and ratio=1.1 -> MUST NOT trigger!
        heavy_fit_fast_stage_modeb = Run(
            predicted=pred,
            status="ok",
            errors=[],
            fit_seconds=520.0,
            seconds=850.0,
            stderr="",
            protocol="causal_stream/3",
            model_tool_seconds=828.5,
            python_seconds=21.5,
            stage_python_seconds=1.5,
            model_cache_hits=10,
            model_cache_misses=2,
            median_ms_per_origin=25.0,
            stage_steps=250,
            step_scaling_ratio=1.1,
        )
        self.assertFalse(_should_trigger_quadratic_probe(heavy_fit_fast_stage_modeb, models_active=True))

        # 3) Mode B predictor with genuine late-vs-early slowdown (step_scaling_ratio=2.4 >= 2.0) -> MUST trigger!
        quad_modeb_ratio = Run(
            predicted=pred,
            status="ok",
            errors=[],
            fit_seconds=10.0,
            seconds=20.0,
            stderr="",
            protocol="causal_stream/3",
            model_tool_seconds=17.0,
            python_seconds=3.0,
            stage_python_seconds=2.0,
            model_cache_hits=5,
            model_cache_misses=1,
            median_ms_per_origin=8.0,
            stage_steps=250,
            step_scaling_ratio=2.4,
        )
        self.assertTrue(_should_trigger_quadratic_probe(quad_modeb_ratio, models_active=True))

        # 4) Mode B predictor with slow Python compute (>15ms/origin) -> MUST trigger!
        slow_py_modeb = Run(
            predicted=pred,
            status="ok",
            errors=[],
            fit_seconds=10.0,
            seconds=20.0,
            stderr="",
            protocol="causal_stream/3",
            model_tool_seconds=10.0,
            python_seconds=10.0,
            stage_python_seconds=8.0,  # 32ms/origin Python!
            model_cache_hits=5,
            model_cache_misses=1,
            median_ms_per_origin=32.0,
            stage_steps=250,
            step_scaling_ratio=1.3,
        )
        self.assertTrue(_should_trigger_quadratic_probe(slow_py_modeb, models_active=True))

        # 5) Mode A pure Python predictor (median_ms > 15ms) -> MUST trigger!
        slow_modea = Run(
            predicted=pred,
            status="ok",
            errors=[],
            fit_seconds=1.0,
            seconds=6.0,
            stderr="",
            protocol="causal_stream/2",
            model_tool_seconds=0.0,
            python_seconds=6.0,
            median_ms_per_origin=20.0,
            stage_steps=250,
            step_scaling_ratio=1.2,
        )
        self.assertTrue(_should_trigger_quadratic_probe(slow_modea, models_active=False))

    @unittest.skipUnless(HAVE_SANDBOX, "requires sandbox runtime")
    def test_quadratic_probe_hard_wall_clock_cap_includes_model_tool_seconds(self) -> None:
        """Quadratic probe MUST enforce hard wall-clock ceiling INCLUDING model_tool_seconds (never 16-23 min!)."""

        self.assertLessEqual(QUADRATIC_PROBE_WALL_CAP_SECONDS, 45.0)
        bench = synthetic_bench()
        stream, _ = stage_stream(bench, "calibration_uq")
        spec = predictor_spec(bench)

        class _SlowTsfmBroker:
            def handle_judge_call(self, method, payload, *, timeout, cancel=None, **kwargs):
                end = time.monotonic() + 8.0
                while time.monotonic() < end:
                    if cancel is not None and cancel.is_set():
                        break
                    time.sleep(0.05)
                sp = kwargs["spec"]
                fc = {t: [1.0 for _ in sp["horizons"]] for t in sp["targets"]}
                return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": False}

            def close_session(self, session_id: str) -> int:
                return 0

        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=_SlowTsfmBroker(),
            tool_call_seconds=300.0,
        )
        prog_code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        # Unbatched TSFM call during fit() that would burn 16-23 min without hard wall cap!\n"
            "        ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec, use_raw_history=True)\n"
            "    def forecast(self, history, future=None):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog = Path(tmp) / "slow_fit_tsfm_prog"
            prog.mkdir()
            (prog / "predictor.py").write_text(prog_code, encoding="utf-8")

            # Verify default cap is ALWAYS passed to _JudgeSession even when wall_deadline=None!
            seen_session_wds: list[float | None] = []
            orig_init = _JudgeSession.__init__

            def _capture_init(self_s, *args, **kwargs):
                seen_session_wds.append(kwargs.get("wall_deadline"))
                return orig_init(self_s, *args, **kwargs)

            t0 = time.monotonic()
            with mock.patch.object(_JudgeSession, "__init__", _capture_init):
                res = probe_quadratic_scaling(
                    prog,
                    stream,
                    spec,
                    RUNTIME,
                    limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                    step=bench.frame.step,
                    model_context=ctx,
                    wall_deadline=t0 + 2.0,
                )
            elapsed = time.monotonic() - t0
            self.assertLessEqual(elapsed, 3.5, f"quadratic_probe ignored hard wall cap: {elapsed:.2f}s")
            self.assertEqual(res["status"], "skipped")
            self.assertFalse(res["is_quadratic"])
            self.assertTrue(res.get("wall_deadline_exceeded"))
            self.assertTrue(seen_session_wds and seen_session_wds[0] is not None)
            self.assertLessEqual(seen_session_wds[0] - t0, 2.1)

    @unittest.skipUnless(HAVE_SANDBOX, "requires sandbox runtime")
    def test_quadratic_probe_cache_and_single_flight_dedup_across_repeated_and_parallel_runs(self) -> None:
        """Repeated and parallel run_predictor calls on the same template reuse cached quadratic_probe."""

        clear_quadratic_probe_cache()
        bench = synthetic_bench()
        stream, _ = stage_stream(bench, "calibration_uq")
        spec = predictor_spec(bench)

        prog_code = (
            "import time\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        pass\n"
            "    def forecast(self, history, future=None):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )
        probe_calls = {"n": 0}
        probe_lock = threading.Lock()
        in_probe = threading.Event()
        allow_probe_finish = threading.Event()

        def _fake_probe(*args, **kwargs):
            with probe_lock:
                probe_calls["n"] += 1
            in_probe.set()
            allow_probe_finish.wait(timeout=5.0)
            return {
                "triggered": True,
                "status": "ok",
                "mode": "forecast",
                "short_rows": 64,
                "long_rows": 512,
                "steps": 3,
                "ms_short": 1.0,
                "ms_long": 1.2,
                "ratio": 1.2,
                "is_quadratic": False,
                "single_fit": True,
            }

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog = Path(tmp) / "cached_start_prog"
            prog.mkdir()
            (prog / "predictor.py").write_text(prog_code, encoding="utf-8")

            with (
                mock.patch.object(judge_mod, "_should_trigger_quadratic_probe", return_value=True),
                mock.patch.object(judge_mod, "_probe_quadratic_scaling_in_slot", side_effect=_fake_probe),
            ):
                out_runs: list[Run] = []
                out_errs: list[BaseException] = []

                def _run_one() -> None:
                    try:
                        r = run_predictor(prog, stream, spec, RUNTIME, step=bench.frame.step)
                        out_runs.append(r)
                    except BaseException as exc:
                        out_errs.append(exc)

                # Launch 2 parallel runs on the exact same template -> single-flight runs probe ONCE!
                t1 = threading.Thread(target=_run_one)
                t2 = threading.Thread(target=_run_one)
                t1.start()
                self.assertTrue(in_probe.wait(timeout=10.0))
                t2.start()
                time.sleep(0.4)
                allow_probe_finish.set()
                t1.join(timeout=15.0)
                t2.join(timeout=15.0)

                self.assertEqual(out_errs, [])
                self.assertEqual(len(out_runs), 2)
                self.assertEqual(probe_calls["n"], 1)
                self.assertTrue(any(bool((r.quadratic_probe or {}).get("cached")) for r in out_runs))

                # 3rd sequential run on identical template -> instant cache hit, still 1 probe call!
                r3 = run_predictor(prog, stream, spec, RUNTIME, step=bench.frame.step)
                self.assertEqual(probe_calls["n"], 1)
                self.assertTrue((r3.quadratic_probe or {}).get("cached"))

                # Modify predictor.py -> content digest changes -> triggers a fresh probe (call #2)!
                (prog / "predictor.py").write_text(prog_code + "\n# modified\n", encoding="utf-8")
                r4 = run_predictor(prog, stream, spec, RUNTIME, step=bench.frame.step)
                self.assertEqual(probe_calls["n"], 2)
                self.assertFalse((r4.quadratic_probe or {}).get("cached", False))


class TestV41ForecastTsfmBatchIntegration(unittest.TestCase):
    """V41 integration tests: forecast_tsfm_batch surfacing, stub invariance, and AST/family wiring."""

    def test_mode_b_prompts_and_brief_surface_forecast_tsfm_batch_only_when_pretrained_enabled(self) -> None:
        from ecogym.episodes.runner import _episode_prompt
        from ecogym.episodes.workspace import _model_tools_section
        from ecogym.evolution.evolver import brief
        from ecogym.harness import resolve as resolve_harness
        from ecogym.kernel import clock
        from ecogym.task.suite import SuiteGates, SuiteSpec

        with tempfile.TemporaryDirectory() as tmp:
            arts = ArtifactStore(Path(tmp) / "arts")
            ctx_pre = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                ),
                run_id="evo:v41_batch_surf_on",
                generation=1,
                artifacts=arts,
            )
            ctx_no_pre = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=False,
                    model_training_enabled=True,
                ),
                run_id="evo:v41_batch_surf_off",
                generation=1,
                artifacts=arts,
            )
            # 1) Inner-loop initial prompt
            p_pre = _episode_prompt(None, model_context=ctx_pre)
            p_no_pre = _episode_prompt(None, model_context=ctx_no_pre)
            p_mode_a = _episode_prompt(None, model_context=None)
            self.assertIn("forecast_tsfm_batch", p_pre)
            self.assertNotIn("forecast_tsfm_batch", p_no_pre)
            self.assertNotIn("forecast_tsfm_batch", p_mode_a)

            # 2) Inner-loop TASK.md model tools section
            t_pre = _model_tools_section(ctx_pre)
            t_no_pre = _model_tools_section(ctx_no_pre)
            self.assertIn("forecast_tsfm_batch", t_pre)
            self.assertIn("mask_future_roles", t_pre)
            self.assertNotIn("forecast_tsfm_batch", t_no_pre)

            # 3) Meta-Evolver EVOLVE.md brief()
            b = synthetic_bench()
            suite = SuiteSpec(
                id="v41.surf@1",
                title="V41",
                train=(b.task.id,),
                holdout=(),
                gates=SuiteGates(0.95, 0.005, 0.05),
            )
            inc = resolve_harness("seed")
            md_pre = brief(
                generation=1,
                suite=suite,
                tasks=[b.task],
                benches={b.task.id: b},
                names=("a", "b"),
                repeats=1,
                episode_minutes=15.0,
                episode_tokens=100_000,
                model=None,
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=20.0,
                tokens=200_000,
                deadline=clock.now() + 1200.0,
                model_context=ctx_pre,
            )
            md_no_pre = brief(
                generation=1,
                suite=suite,
                tasks=[b.task],
                benches={b.task.id: b},
                names=("a", "b"),
                repeats=1,
                episode_minutes=15.0,
                episode_tokens=100_000,
                model=None,
                incumbent=inc,
                limits=Limits(),
                forbidden=(),
                minutes=20.0,
                tokens=200_000,
                deadline=clock.now() + 1200.0,
                model_context=ctx_no_pre,
            )
            self.assertIn("forecast_tsfm_batch(", md_pre)
            self.assertLessEqual(len(md_pre), 10_000)
            self.assertNotIn("forecast_tsfm_batch", md_no_pre)

    def test_ast_family_artifact_and_experience_scanners_recognize_forecast_tsfm_batch(self) -> None:
        import ast

        from ecogym.episodes.models.artifacts import _scan_python_model_calls
        from ecogym.evolution.experience import (
            _active_ast_lines_and_mode_b_tags,
            _extract_unparsed_code_signals,
        )
        from ecogym.evolution.pareto import extract_model_families

        code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        self.oof = ecogym_models.forecast_tsfm_batch(\n"
            "            'chronos3_cov', history, self.spec, [10, 20], future=future, mask_future_roles=['action']\n"
            "        )\n"
            "    def forecast(self, history, future=None):\n"
            "        return {t: [0.0] * len(self.spec['horizons']) for t in self.spec['targets']}\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "predictor.py").write_text(code, encoding="utf-8")
            imports_m, model_ids, art_digests, has_custom = _scan_python_model_calls(tdir)
            self.assertTrue(imports_m)
            self.assertIn("chronos3_cov", model_ids)
            self.assertEqual(art_digests, [])
            self.assertFalse(has_custom)

            fams = extract_model_families(tdir, require_used=True)
            self.assertIn("tsfm_foundation", fams)

        tree = ast.parse(code)
        _lines, mode_b_tags = _active_ast_lines_and_mode_b_tags([(code, tree)])
        self.assertIn("pretrained_model_tool", mode_b_tags)
        u_fams, u_tags = _extract_unparsed_code_signals(code)
        self.assertIn("tsfm_foundation", u_fams)
        self.assertIn("pretrained_model_tool", u_tags)

    @unittest.skipUnless(HAVE_SANDBOX, "sandbox runtime unavailable")
    def test_schema_renaming_invariance_probe_supports_forecast_tsfm_batch_stub(self) -> None:
        from ecogym.episodes.module_runner import run_schema_renaming_invariance_probe

        assert RUNTIME is not None
        prog_code = (
            "import numpy as np\n"
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "        self.bias = {}\n"
            "    def fit(self, history, future=None):\n"
            "        n = len(history)\n"
            "        origins = [max(2, n // 3), max(4, (2 * n) // 3)]\n"
            "        oof = ecogym_models.forecast_tsfm_batch(\n"
            "            'chronos3_cov', history, self.spec, origins,\n"
            "            future=future, mask_future_roles=['action'], return_dict=True,\n"
            "        )\n"
            "        for t in self.spec['targets']:\n"
            "            vals = [float(oof[o][t][0]) for o in origins if o in oof and t in oof[o]]\n"
            "            self.bias[t] = 0.05 * (float(np.mean(vals)) if vals else 0.0)\n"
            "    def forecast(self, history, future=None):\n"
            "        fc = ecogym_models.forecast_tsfm(\n"
            "            'chronos3_cov', history, self.spec, future=future, mask_future_roles=['action'],\n"
            "        )\n"
            "        return {\n"
            "            t: [float(v) + 0.01 * self.bias.get(t, 0.0) for v in fc[t]]\n"
            "            for t in self.spec['targets']\n"
            "        }\n"
        )
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            tdir = Path(tmp) / "tpl_batch"
            tdir.mkdir()
            (tdir / "predictor.py").write_text(prog_code, encoding="utf-8")
            res = run_schema_renaming_invariance_probe(
                tdir,
                RUNTIME,
                limits=Limits(fit_seconds=60.0),
            )
            self.assertTrue(res.get("checked"), res)
            self.assertTrue(res.get("passed"), res)
            self.assertTrue(res.get("mode_b_stub_used"), res)

    def test_v41_hardening_future_alignment_http_cache_parity_and_segment_cov_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=arts,
                python_executable=sys.executable,
            )
            try:
                def fake_worker(_op, _payload, arrays, **_kw):
                    if "batch_windows" in arrays:
                        w = arrays["batch_windows"]
                        f = arrays.get("future_covariates")
                        out = np.zeros((w.shape[0], 1, 1), dtype=np.float64)
                        for i in range(w.shape[0]):
                            fv = float(f[i, 0, 0]) if f is not None else 0.0
                            out[i, 0, 0] = fv * 100.0 + float(w[i, -1, 0])
                        return {"ok": True, "device": "cpu"}, {"forecasts": out}
                    h = arrays["history"]
                    f = arrays.get("future_covariates")
                    fv = float(f[0, 0]) if f is not None else 0.0
                    return {"ok": True, "device": "cpu"}, {
                        "forecasts": np.array([[fv * 100.0 + float(h[-1, 0])]], dtype=np.float64)
                    }

                spec = {"targets": ["y"], "horizons": [1], "columns": ["y"], "known_future_columns": ["u"]}
                ctx = ModelToolsContext.from_config(
                    ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=True),
                    broker=broker,
                    cache=cache,
                    artifacts=arts,
                )
                sess = broker.register_http_session(context=ctx)
                ns: dict[str, Any] = {}
                exec(compile(generate_client_shim_source(), "<shim>", "exec"), ns)

                with mock.patch.dict(
                    os.environ,
                    {ns["BROKER_URL_ENV"]: sess["url"], ns["BROKER_TOKEN_ENV"]: sess["token"]},
                ):
                    with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=fake_worker):
                        # 1A: Non-involution per-origin list when len(origins) == n_rows must NOT re-index.
                        hist_4 = {"y": [10.0, 20.0, 30.0, 40.0]}
                        per_o_fut = [{"u": [9.0]}, {"u": [8.0]}, {"u": [7.0]}, {"u": [6.0]}]
                        res_1a = ns["forecast_tsfm_batch"](
                            "chronos3_cov", hist_4, spec, origins=[1, 2, 3, 0], future=per_o_fut, context_length=4
                        )
                        self.assertEqual([r["y"][0] for r in res_1a], [920.0, 830.0, 740.0, 610.0])

                        # 1B: Dict future sliced by client_shim when len(origins) == max(origins)+1
                        # must NOT be double-indexed by broker.forecast_tsfm_batch.
                        hist_10 = {"y": [float(i) for i in range(10)]}
                        fut_10 = {"u": np.arange(1.0, 11.0).reshape(10, 1)}
                        res_1b = ns["forecast_tsfm_batch"](
                            "chronos3_cov",
                            hist_10,
                            spec,
                            origins=[5, 0, 5, 0, 5, 0],
                            future=fut_10,
                            context_length=10,
                        )
                        self.assertEqual([r["y"][0] for r in res_1b], [605.0, 100.0, 605.0, 100.0, 605.0, 100.0])

                    # 2: HTTP/array cache-key parity between forecast_tsfm_batch and forecast_tsfm.
                    calls: list[tuple[str, Any]] = []

                    def counting_worker(op, payload, arrays, **kw):
                        calls.append((op, payload.get("params", {}).get("history_columns")))
                        return fake_worker(op, payload, arrays, **kw)

                    with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=counting_worker):
                        df_p = {"y": [11.0, 22.0, 33.0, 44.0, 55.0]}
                        spec_p = {"targets": ["y"], "horizons": [1], "columns": ["y"]}
                        ns["forecast_tsfm_batch"]("chronos3_cov", df_p, spec_p, origins=[4], context_length=5)
                        ns["forecast_tsfm"]("chronos3_cov", df_p, spec_p, context_length=5)
                    self.assertEqual(len(calls), 1, calls)

                # 3: 2D covariates must also be masked across segment_id boundaries.
                captured: list[tuple[np.ndarray, np.ndarray]] = []

                def cap_worker(_op, _payload, arrays, **_kw):
                    captured.append((arrays["history"].copy(), arrays["covariates"].copy()))
                    return {"ok": True, "device": "cpu"}, {"forecasts": np.zeros((1, 1), dtype=np.float64)}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=cap_worker):
                    broker.forecast_tsfm_batch(
                        "chronos3_cov",
                        np.arange(12.0).reshape(6, 2),
                        {"targets": ["y"], "horizons": [1]},
                        origins=[4],
                        covariates=np.arange(100.0, 112.0).reshape(6, 2),
                        segment_id=[0, 0, 0, 1, 1, 1],
                        context_length=6,
                    )
                self.assertTrue(bool(np.all(np.isnan(captured[0][0][:3]))))
                self.assertTrue(bool(np.all(np.isnan(captured[0][1][:3]))))
            finally:
                broker.close()

    def test_v41_hardening_coalesce_leader_ram_hit_isolated_from_follower_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                spec = {"targets": ["y"], "horizons": [1]}
                h_lead = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)
                h_foll = np.array([[1.0], [2.0], [9.0]], dtype=np.float64)
                lead_ready = threading.Event()
                foll_ready = threading.Event()

                def hold_slot() -> None:
                    with broker._fair_gpu_slot("holder"):
                        lead_ready.wait(timeout=5.0)
                        foll_ready.wait(timeout=5.0)
                        eff_p, _, _ = broker._prepare_tsfm_params("chronos3_cov", 512, None)
                        km = {
                            "op": "forecast_tsfm",
                            "model_id": "chronos3_cov",
                            "device": "cpu",
                            "targets": ["y"],
                            "horizons": [1],
                            "params": eff_p,
                        }
                        ck_l = broker.cache.make_key("infer", km, {"history": h_lead})
                        lru_l = (str(broker.cache.root.resolve()), ck_l)
                        with broker._tsfm_single_pred_lock:
                            broker._tsfm_single_pred_lru[lru_l] = (np.array([[42.0]], dtype=np.float64), "cpu")
                        time.sleep(0.05)

                out_l: list[dict[str, list[float]]] = []
                err_l: list[BaseException] = []
                err_f: list[BaseException] = []

                def run_lead() -> None:
                    try:
                        res, _ = broker.forecast_tsfm("chronos3_cov", h_lead, spec, session_id="lead")
                        out_l.append(res)
                    except BaseException as exc:
                        err_l.append(exc)

                def run_foll() -> None:
                    try:
                        broker.forecast_tsfm("chronos3_cov", h_foll, spec, session_id="foll")
                    except BaseException as exc:
                        err_f.append(exc)

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=RuntimeError("FOLLOWER_OOM")):
                    th_h = threading.Thread(target=hold_slot)
                    th_h.start()
                    time.sleep(0.05)
                    th_l = threading.Thread(target=run_lead)
                    th_l.start()
                    time.sleep(0.05)
                    lead_ready.set()
                    th_f = threading.Thread(target=run_foll)
                    th_f.start()
                    time.sleep(0.05)
                    foll_ready.set()
                    th_h.join(5.0)
                    th_l.join(5.0)
                    th_f.join(5.0)

                self.assertEqual(out_l, [{"y": [42.0]}])
                self.assertEqual(err_l, [])
                self.assertEqual(len(err_f), 1)
                self.assertIn("FOLLOWER_OOM", str(err_f[0]))
            finally:
                broker.close()

    def test_v41_hardening_quadratic_probe_single_flight_shares_skipped_result(self) -> None:
        clear_quadratic_probe_cache()
        calls: list[int] = []

        def slow_skipped(*_a: Any, **_kw: Any) -> dict[str, Any]:
            calls.append(1)
            time.sleep(0.15)
            return {
                "triggered": True,
                "status": "skipped",
                "short_status": "fit_timeout",
                "long_status": "fit_timeout",
                "is_quadratic": False,
            }

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
            st = mock.MagicMock()
            st.columns = ("y",)
            st.future_columns = ()
            st.fit_segment_id = None
            st.stage_segment_id = None
            spec = {"targets": ["y"], "horizons": [1]}
            results: list[dict[str, Any] | None] = []
            with mock.patch.object(judge_mod, "_probe_quadratic_scaling_in_slot", side_effect=slow_skipped):
                def _run_one() -> None:
                    with judge_mod.judge_governor().slot():
                        results.append(
                            judge_mod._run_or_reuse_quadratic_probe_in_slot(
                                pdir, st, spec, mock.MagicMock(), limits=Limits(), step="1h", cancel=None
                            )
                        )

                threads = [threading.Thread(target=_run_one) for _ in range(4)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(5.0)
            self.assertEqual(len(calls), 1, f"expected 1 single-flight probe call, got {len(calls)}")
            self.assertEqual(len(results), 4)
            self.assertTrue(all(isinstance(r, dict) and r.get("status") == "skipped" for r in results))


if __name__ == "__main__":
    unittest.main()
