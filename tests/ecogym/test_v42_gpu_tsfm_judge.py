"""V42 regression & adversarial tests for GPU T4 FP16, chunked TSFM warmup,
escalating timeout circuit breaker, coalescing micro-wait, judge TSFM-failure
contamination detection, strict wall_deadline enforcement, and TabPFN bridge reconciliation.
"""

from __future__ import annotations

import json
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
    ALWAYS_UNUSABLE_STATUSES,
    HOST_SENSITIVE,
    MODEL_TOOL_CONTAMINATED_STATUS,
    Limits,
    ProbeScenario,
    _assess_model_tool_contamination,
    _await_predictor_reply,
    _is_model_tool_infra_error,
    _JudgeSession,
    judge_program,
    judge_steady,
    predictor_spec,
    score_usable,
    stage_stream,
)
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.models.acquire import (
    AcquiredResourceRegistry,
    classify_package_execution_contract,
    classify_weight_execution_contract,
    probe_acquired_weights_contract,
)
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    WARMUP_FAILURE_TTL,
    WARMUP_TIMEOUT_FAILURE_TTL,
    WARMUP_TIMEOUT_MAX_FAILURE_TTL,
    ModelBroker,
    WarmupCircuitBreakerOpen,
    _ComputeSlotWaitTimeoutError,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext

from .helpers import synthetic_bench

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None


def _make_fake_torch(
    *,
    bf16_supported: bool = False,
    capability: tuple[int, int] | None = (7, 5),
) -> types.ModuleType:
    torch_mod = types.ModuleType("torch")
    torch_mod.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
    torch_mod.float16 = "torch.float16"  # type: ignore[attr-defined]
    torch_mod.float32 = "torch.float32"  # type: ignore[attr-defined]

    cuda_ns = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: bf16_supported,
        empty_cache=lambda: None,
    )
    if capability is not None:
        cuda_ns.get_device_capability = lambda _idx=0: capability
    torch_mod.cuda = cuda_ns  # type: ignore[attr-defined]
    return torch_mod


class TestV42T4Fp16PrecisionAndFallback(unittest.TestCase):
    """RC-1: Tesla T4 (sm_75) uses torch.float16 instead of FP32, with automatic FP32 fallback on non-finite."""

    def tearDown(self) -> None:
        wm_mod._MODEL_CACHE.clear()
        wm_mod._MODEL_DEVICE_USED.clear()
        wm_mod._MODEL_DTYPE_USED.clear()
        wm_mod._CHRONOS_FORCE_FP32_KEYS.clear()
        wm_mod._MODEL_HF_FALLBACK_INFO.clear()

    def test_resolve_cuda_inference_dtype_matrix(self) -> None:
        # Ampere / Ada / Hopper (bf16 supported) -> bfloat16
        t_amp = _make_fake_torch(bf16_supported=True, capability=(8, 0))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_amp, "cuda"), ("torch.bfloat16", "bfloat16"))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_amp, "cuda:0"), ("torch.bfloat16", "bfloat16"))

        # Turing Tesla T4 (sm_75, no bf16) -> float16 (8x speedup vs fp32)
        t_t4 = _make_fake_torch(bf16_supported=False, capability=(7, 5))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_t4, "cuda"), ("torch.float16", "float16"))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_t4, "cuda:0"), ("torch.float16", "float16"))

        # Volta V100 (sm_70, no bf16) -> float16
        t_v100 = _make_fake_torch(bf16_supported=False, capability=(7, 0))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_v100, "cuda"), ("torch.float16", "float16"))

        # Pre-Volta Pascal (sm_61, no fp16 Tensor Cores) -> float32
        t_pascal = _make_fake_torch(bf16_supported=False, capability=(6, 1))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_pascal, "cuda"), ("torch.float32", "float32"))

        # CPU / MPS / force_fp32 -> always float32
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_t4, "cpu"), ("torch.float32", "float32"))
        self.assertEqual(wm_mod._resolve_cuda_inference_dtype(t_t4, "mps"), ("torch.float32", "float32"))
        self.assertEqual(
            wm_mod._resolve_cuda_inference_dtype(t_t4, "cuda", force_fp32=True),
            ("torch.float32", "float32"),
        )

    def test_load_chronos_selects_fp16_on_t4_and_falls_back_to_fp32_on_load_error(self) -> None:
        t_t4 = _make_fake_torch(bf16_supported=False, capability=(7, 5))
        seen_dtypes: list[Any] = []
        fail_fp16_load = {"on": False}

        class _FakeBaseChronos:
            @classmethod
            def from_pretrained(cls, src, **kw):
                dt = kw.get("dtype", kw.get("torch_dtype"))
                seen_dtypes.append(dt)
                if fail_fp16_load["on"] and dt == "torch.float16":
                    raise RuntimeError("mock fp16 load rejected")
                return SimpleNamespace(loaded_dtype=dt, src=src)

        fake_chronos = types.ModuleType("chronos")
        fake_chronos.BaseChronosPipeline = _FakeBaseChronos  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"torch": t_t4, "chronos": fake_chronos}):
            pipe1 = wm_mod._load_chronos("amazon/chronos-3-small", "cuda")
            self.assertEqual(pipe1.loaded_dtype, "torch.float16")
            self.assertEqual(wm_mod._MODEL_DTYPE_USED["chronos::amazon/chronos-3-small::cuda"], "float16")

            # Load error under fp16 automatically falls back cleanly to fp32
            wm_mod._MODEL_CACHE.clear()
            wm_mod._MODEL_DTYPE_USED.clear()
            seen_dtypes.clear()
            fail_fp16_load["on"] = True
            pipe2 = wm_mod._load_chronos("amazon/chronos-3-small", "cuda")
            self.assertEqual(pipe2.loaded_dtype, "torch.float32")
            self.assertEqual(seen_dtypes[0], "torch.float16")
            self.assertIn("torch.float32", seen_dtypes)
            self.assertEqual(wm_mod._MODEL_DTYPE_USED["chronos::amazon/chronos-3-small::cuda"], "float32")
            self.assertIn("chronos::amazon/chronos-3-small::cuda", wm_mod._CHRONOS_FORCE_FP32_KEYS)

    def test_chronos_fp16_nonfinite_output_and_runtime_error_auto_fallback_to_fp32(self) -> None:
        t_t4 = _make_fake_torch(bf16_supported=False, capability=(7, 5))
        load_log: list[str] = []

        class _MockChronosPipe:
            def __init__(self, dtype_name: str, mode: str) -> None:
                self.dtype_name = dtype_name
                self.mode = mode

            def predict_quantiles(
                self,
                inputs=None,
                context=None,
                prediction_length=2,
                quantile_levels=(0.5,),
                batch_size=32,
                cross_learning=False,
            ):
                seq = inputs if inputs is not None else context
                b = len(seq)
                if self.dtype_name == "float16":
                    if self.mode == "nan":
                        arr = np.full((b, prediction_length), np.nan, dtype=np.float64)
                        return arr[:, :, None], arr
                    if self.mode == "runtime_err":
                        raise RuntimeError("expected scalar type Half but found Float")
                rows = []
                for it in seq:
                    tgt = np.asarray(it["target"] if isinstance(it, dict) else it, dtype=np.float64)
                    v = float(tgt[-1])
                    rows.append([v + h for h in range(1, prediction_length + 1)])
                arr = np.asarray(rows, dtype=np.float64)
                return arr[:, :, None], arr

        for model_id, mode in (("chronos3_cov", "nan"), ("chronos_bolt", "nan"), ("chronos3_univar", "runtime_err")):
            wm_mod._MODEL_CACHE.clear()
            wm_mod._MODEL_DTYPE_USED.clear()
            wm_mod._CHRONOS_FORCE_FP32_KEYS.clear()
            load_log.clear()

            class _FakeBaseChronos:
                @classmethod
                def from_pretrained(cls, _src, _mode=mode, **kw):
                    dt = str(kw.get("dtype", kw.get("torch_dtype")))
                    dname = "float16" if "float16" in dt else "float32"
                    load_log.append(dname)
                    return _MockChronosPipe(dname, _mode)

            fake_chronos = types.ModuleType("chronos")
            fake_chronos.BaseChronosPipeline = _FakeBaseChronos  # type: ignore[attr-defined]
            spec = {"targets": ["y"], "horizons": [1, 2]}
            windows = np.array(
                [[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]], [[7.0], [8.0], [9.0]]],
                dtype=np.float64,
            )

            with mock.patch.dict(sys.modules, {"torch": t_t4, "chronos": fake_chronos}):
                preds, ginfo = wm_mod._run_tsfm_batch(
                    model_id, windows, spec, device="cuda", params={"batch_size": 8}
                )
                self.assertEqual(load_log, ["float16", "float32"], f"failed for {model_id}/{mode}")
                self.assertTrue(ginfo.get("fp16_fallback_fp32"), ginfo)
                self.assertEqual(ginfo.get("dtype_used"), "float32")
                self.assertTrue(np.all(np.isfinite(preds)))
                np.testing.assert_allclose(preds[:, 0, 0], [4.0, 7.0, 10.0], atol=1e-6)
                np.testing.assert_allclose(preds[:, 0, 1], [5.0, 8.0, 11.0], atol=1e-6)

                # Subsequent call reuses cached FP32 model without reloading FP16!
                preds2, ginfo2 = wm_mod._run_tsfm_batch(
                    model_id, windows, spec, device="cuda", params={"batch_size": 8}
                )
                self.assertEqual(load_log, ["float16", "float32"])
                self.assertEqual(ginfo2.get("dtype_used"), "float32")
                np.testing.assert_allclose(preds2, preds, atol=1e-12)


class TestV42WarmupChunkingEscalatingBreakerAndMicroWait(unittest.TestCase):
    """RC-2: Chunked incremental warmup, escalating timeout backoff, and multi-client micro-wait."""

    @staticmethod
    def _stage_worker(
        op: str,
        meta: dict[str, Any],
        in_arrays: dict[str, np.ndarray] | None = None,
        **_kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        assert op == "forecast_tsfm" and in_arrays is not None
        bw = in_arrays["batch_windows"]
        steps = in_arrays["origin_steps"]
        fut = in_arrays.get("future_covariates")
        spec = meta.get("spec") or {}
        horizons = [int(h) for h in (spec.get("horizons") or [1])]
        n_t = max(1, len(spec.get("targets") or ["y"]))
        n_b = int(bw.shape[0])
        out = np.zeros((n_b, n_t, len(horizons)), dtype=np.float64)
        for i in range(n_b):
            last_y = float(bw[i, -1, 0])
            f_val = float(np.nanmean(fut[i])) if (fut is not None and np.any(np.isfinite(fut[i]))) else 0.0
            for hi, h in enumerate(horizons):
                out[i, :, hi] = last_y + 0.001 * float(steps[i]) + 0.25 * f_val + 0.1 * h
        return {"guard": {"ok": True}, "device_used": "cuda"}, {"forecasts": out}

    def test_warmup_stage_tsfm_chunks_large_stage_and_resumes_from_incremental_chunk_cache(self) -> None:
        rng = np.random.default_rng(4201)
        n_fit, n_stage = 32, 400
        fit_t = np.arange(0, n_fit, dtype=np.int64)
        st_t = np.arange(n_fit, n_fit + n_stage, dtype=np.int64)
        fit_v = rng.normal(10.0, 1.0, size=(n_fit, 2))
        st_v = rng.normal(10.0, 1.0, size=(n_stage, 2))
        st_fut = rng.normal(2.0, 0.5, size=(n_stage, 2, 1))
        spec = {
            "targets": ["y"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "env_x", "role": "environment"},
            ],
            "known_future_columns": ["env_x"],
        }
        common = {
            "stage": "model_selection",
            "columns": ["y", "env_x"],
            "fit_time": fit_t,
            "fit_values": fit_v,
            "stage_time": st_t,
            "stage_values": st_v,
            "stage_future": st_fut,
            "future_columns": ("env_x",),
            "future_to_past_col_map": (1,),
            "step": "1h",
            "spec": spec,
            "context_length": 16,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Reference unchunked run in separate cache
            broker_ref = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache_ref"),
                artifacts=ArtifactStore(root / "arts_ref"),
                python_executable=sys.executable,
            )
            broker_ref._stage_tsfm_chunk_origins = 1000
            try:
                with mock.patch.object(broker_ref, "_worker_call_with_arrays", side_effect=self._stage_worker):
                    ref_res = broker_ref.warmup_stage_tsfm("chronos3_cov", timeout=600.0, **common)
            finally:
                broker_ref.close()

            # Chunked run (default chunk_size=160 -> [160, 160, 80]) where chunk 2 fails transiently once!
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache_chunk"),
                artifacts=ArtifactStore(root / "arts_chunk"),
                python_executable=sys.executable,
            )
            seen_chunks: list[int] = []
            fail_once = {"triggered": False}

            def _flaky_chunk_worker(op, meta, in_arrays=None, **kwargs):
                bs = int(in_arrays["batch_windows"].shape[0])
                seen_chunks.append(bs)
                if bs == 80 and not fail_once["triggered"]:
                    fail_once["triggered"] = True
                    # Non-contention execution timeout after earlier chunks made real progress:
                    # must NOT poison circuit breaker because partial chunks are cached and resumable!
                    raise TimeoutError("model worker op 'forecast_tsfm' timed out after 250.0s")
                return self._stage_worker(op, meta, in_arrays, **kwargs)

            try:
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_flaky_chunk_worker),
                    self.assertRaises(TimeoutError),
                ):
                    broker.warmup_stage_tsfm("chronos3_cov", timeout=600.0, **common)

                # Attempt 1 ran chunks [160, 160, 80], cached first 2 chunks, and did NOT open breaker!
                self.assertEqual(seen_chunks, [160, 160, 80])
                self.assertEqual(broker.warmup_circuit_breaker_status(), [])

                # Attempt 2 resumes cleanly: ONLY runs the 3rd chunk (80 origins), skipping the 2 cached chunks!
                seen_chunks.clear()
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_flaky_chunk_worker):
                    res = broker.warmup_stage_tsfm("chronos3_cov", timeout=600.0, **common)
                self.assertEqual(seen_chunks, [80])
                self.assertFalse(res["cache_hit"])
                np.testing.assert_allclose(res["forecasts"], ref_res["forecasts"], atol=1e-12)

                # Attempt 3 hits full stage cache directly (0 worker calls)
                seen_chunks.clear()
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_flaky_chunk_worker):
                    res_hit = broker.warmup_stage_tsfm("chronos3_cov", timeout=600.0, **common)
                self.assertTrue(res_hit["cache_hit"])
                self.assertEqual(seen_chunks, [])
                np.testing.assert_allclose(res_hit["forecasts"], ref_res["forecasts"], atol=1e-12)
            finally:
                broker.close()

    def test_escalating_timeout_backoff_stops_120s_death_spiral_while_preserving_contention_exemption(self) -> None:
        self.assertLessEqual(WARMUP_TIMEOUT_FAILURE_TTL, WARMUP_FAILURE_TTL)
        fit_t = np.arange(0, 12, dtype=np.int64)
        fit_v = np.ones((12, 1), dtype=np.float64)
        st_t = np.arange(12, 16, dtype=np.int64)
        st_v = np.ones((4, 1), dtype=np.float64)
        spec = {"targets": ["y"], "horizons": [1, 2]}
        common = {
            "stage": "model_selection",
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
                # 1) Contention TimeoutError at 900s STILL never opens breaker or records strikes (V41 INV-10)
                with (
                    mock.patch.object(
                        broker,
                        "_worker_call_with_arrays",
                        side_effect=_ComputeSlotWaitTimeoutError("timed out waiting for compute slot after 900s"),
                    ),
                    self.assertRaises(_ComputeSlotWaitTimeoutError),
                ):
                    broker.warmup_stage_tsfm("chronos3_cov", timeout=900.0, **common)
                self.assertEqual(broker.warmup_circuit_breaker_status(), [])
                self.assertEqual(broker._warmup_timeout_strikes, {})

                # 2) Genuine 900s execution timeouts escalate TTL: ~900s -> ~1800s -> ~3600s (never 120s loop!)
                exec_err = TimeoutError("model worker op 'forecast_tsfm' timed out after 899.5s")
                expected_floors = (850.0, 1750.0, WARMUP_TIMEOUT_MAX_FAILURE_TTL - 50.0)
                for strike_i, min_ttl in enumerate(expected_floors, start=1):
                    with (
                        mock.patch.object(broker, "_worker_call_with_arrays", side_effect=exec_err),
                        self.assertRaises(TimeoutError),
                    ):
                        broker.warmup_stage_tsfm("chronos3_cov", timeout=900.0, **common)
                    cb = broker.warmup_circuit_breaker_status()
                    self.assertEqual(len(cb), 1)
                    self.assertTrue(cb[0]["is_timeout"])
                    self.assertEqual(cb[0]["failure_count"], strike_i)
                    self.assertGreaterEqual(cb[0]["retry_after_seconds"], min_ttl)

                    # Immediate retry fails fast with WarmupCircuitBreakerOpen
                    with self.assertRaises(WarmupCircuitBreakerOpen):
                        broker.warmup_stage_tsfm("chronos3_cov", timeout=900.0, **common)

                    # Expire the active TTL entry without clearing strike history (simulating time passing)
                    with broker._warmup_lock:
                        for k, rec in list(broker._warmup_failures.items()):
                            broker._warmup_failures[k] = (time.monotonic() - 1.0, *rec[1:])

                # 3) A successful warmup (via bypass_circuit_breaker=True) resets strikes completely
                fake_dense = np.ones((4, 1, 2), dtype=np.float64)
                with mock.patch.object(
                    broker, "_worker_call_with_arrays", return_value=({"guard": {}}, {"forecasts": fake_dense})
                ):
                    broker.warmup_stage_tsfm("chronos3_cov", timeout=900.0, bypass_circuit_breaker=True, **common)
                self.assertEqual(broker.warmup_circuit_breaker_status(), [])
                self.assertEqual(broker._warmup_timeout_strikes, {})
            finally:
                broker.close()

    def test_coalesce_micro_wait_batches_concurrent_clients_with_zero_single_worker_overhead(self) -> None:
        spec = {"targets": ["y"], "horizons": [1]}
        rng = np.random.default_rng(4202)
        worker_batches: list[int] = []
        w_lock = threading.Lock()

        def _fast_worker(_op, _meta, in_arrays=None, **_kwargs):
            assert in_arrays is not None
            if "batch_windows" in in_arrays:
                bw = in_arrays["batch_windows"]
                bs = int(bw.shape[0])
                fc = np.array([[[float(bw[i, -1, 0]) + 1.0]] for i in range(bs)], dtype=np.float64)
            else:
                h = in_arrays["history"]
                bs = 1
                fc = np.array([[float(h[-1, 0]) + 1.0]], dtype=np.float64)
            with w_lock:
                worker_batches.append(bs)
            return {"guard": {}, "device_used": "cuda"}, {"forecasts": fc}

        gov = ComputeGovernor(limit=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            # Use a slightly larger micro-wait in test (20ms) so single-worker vs multi-worker contrast is unmistakable.
            broker._tsfm_coalesce_micro_wait_seconds = 0.025
            try:
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fast_worker),
                ):
                    # 1) Single-worker sequential calls MUST have 0ms micro-wait overhead!
                    t0 = time.monotonic()
                    for idx in range(20):
                        h = np.full((8, 1), float(idx), dtype=np.float64)
                        fc, hit = broker.forecast_tsfm("chronos3_cov", h, spec, session_id="solo_worker")
                        self.assertFalse(hit)
                        self.assertAlmostEqual(fc["y"][0], float(idx) + 1.0)
                    solo_elapsed = time.monotonic() - t0
                    # If 25ms micro-wait fired per call, 20 calls would take >= 0.50s!
                    self.assertLess(
                        solo_elapsed, 0.25, f"single-worker suffered micro-wait overhead: {solo_elapsed:.3f}s"
                    )

                    # 2) Multi-client concurrent sequential calls coalesce cleanly even with a near-0ms worker!
                    worker_batches.clear()
                    n_threads = 4
                    n_steps = 5
                    step_barriers = [threading.Barrier(n_threads) for _ in range(n_steps)]
                    results: dict[tuple[int, int], float] = {}
                    errs: list[BaseException] = []

                    def _client(ti: int) -> None:
                        try:
                            for si in range(n_steps):
                                step_barriers[si].wait(timeout=5.0)
                                val = 100.0 + ti * 10.0 + si
                                h = rng.normal(val, 0.01, size=(10, 1))
                                h[-1, 0] = val
                                fc, _ = broker.forecast_tsfm(
                                    "chronos3_cov",
                                    h,
                                    spec,
                                    session_id=f"peer_{ti}",
                                )
                                results[(ti, si)] = fc["y"][0]
                        except BaseException as exc:
                            errs.append(exc)

                    threads = [threading.Thread(target=_client, args=(ti,)) for ti in range(n_threads)]
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join(timeout=10.0)

                    self.assertEqual(errs, [])
                    self.assertEqual(len(results), n_threads * n_steps)
                    for (ti, si), got in results.items():
                        self.assertAlmostEqual(got, 100.0 + ti * 10.0 + si + 1.0, places=6)
                    # With 4 concurrent peers and micro-wait, 20 misses coalesce into far fewer than 20 calls!
                    self.assertLess(len(worker_batches), 14, f"expected micro-wait coalescing, got {worker_batches}")
                    self.assertGreaterEqual(max(worker_batches), 3, f"expected batch>=3, got {worker_batches}")

                    # 3) Closing peer sessions drops recent session count immediately back to solo
                    for ti in range(n_threads):
                        broker.close_session(f"peer_{ti}")
                    broker.close_session("solo_worker")
                    self.assertEqual(broker._tsfm_recent_sessions, {})
            finally:
                broker.close()


class TestV42JudgeContaminationAndWallDeadline(unittest.TestCase):
    """RC-3: Catastrophic TSFM-failure contamination detection & strict wall_deadline enforcement."""

    def test_score_usable_and_judge_steady_handle_model_tool_degraded_without_breaking_host_sensitive(self) -> None:
        # Preserve legacy and HOST_SENSITIVE semantics exactly
        self.assertTrue(score_usable(None))
        self.assertTrue(score_usable("ok"))
        for st in HOST_SENSITIVE:
            self.assertNotIn(st, ALWAYS_UNUSABLE_STATUSES)
            self.assertFalse(score_usable(st))
            self.assertTrue(score_usable(st, True))
            self.assertTrue(score_usable(st, {"status": st}))

        # model_tool_degraded is NEVER usable, even after rejudging!
        self.assertFalse(score_usable(MODEL_TOOL_CONTAMINATED_STATUS))
        self.assertFalse(score_usable(MODEL_TOOL_CONTAMINATED_STATUS, True))
        self.assertFalse(score_usable(MODEL_TOOL_CONTAMINATED_STATUS, {"status": MODEL_TOOL_CONTAMINATED_STATUS}))

        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)

            # Case A: Degraded attempt 1 recovers cleanly on retry 2 -> usable!
            seq_a = iter([
                ({"status": MODEL_TOOL_CONTAMINATED_STATUS, "coverage": 1.0, "score": 0.19}, "ev1"),
                ({"status": "ok", "coverage": 1.0, "score": 0.33}, "ev2"),
            ])
            rep_a, ev_a = judge_steady(
                bench, pdir, "model_selection", mock.MagicMock(), judge=lambda *a, **k: next(seq_a)
            )
            self.assertEqual(rep_a["status"], "ok")
            self.assertEqual(ev_a, "ev2")
            self.assertTrue(score_usable(rep_a["status"], rep_a.get("rejudged")))

            # Case B: Degraded attempt 1 + degraded attempt 2 -> stays degraded & unusable!
            seq_b = iter([
                ({"status": MODEL_TOOL_CONTAMINATED_STATUS, "coverage": 1.0, "score": 0.19}, "ev1"),
                ({"status": MODEL_TOOL_CONTAMINATED_STATUS, "coverage": 1.0, "score": 0.19}, "ev2"),
            ])
            rep_b, _ = judge_steady(
                bench, pdir, "model_selection", mock.MagicMock(), judge=lambda *a, **k: next(seq_b)
            )
            self.assertEqual(rep_b["status"], MODEL_TOOL_CONTAMINATED_STATUS)
            self.assertFalse(score_usable(rep_b["status"], rep_b.get("rejudged")))

            # Case C: Degraded attempt 1 + timeout attempt 2 -> MUST stay unusable (never flip to usable timeout!)
            seq_c = iter([
                ({"status": MODEL_TOOL_CONTAMINATED_STATUS, "coverage": 1.0, "score": 0.19}, "ev1"),
                ({"status": "timeout", "coverage": 0.4, "score": -0.50}, "ev2"),
            ])
            rep_c, _ = judge_steady(
                bench, pdir, "model_selection", mock.MagicMock(), judge=lambda *a, **k: next(seq_c)
            )
            self.assertEqual(rep_c["status"], MODEL_TOOL_CONTAMINATED_STATUS)
            self.assertFalse(score_usable(rep_c["status"], rep_c.get("rejudged")))

    def test_contamination_classifier_catches_v40_storms_and_spares_benign_or_user_errors(self) -> None:
        # Infra vs user error classification
        self.assertEqual(
            _is_model_tool_infra_error({"ok": False, "circuit_breaker_open": True}, "WarmupCircuitBreakerOpen"),
            (True, True),
        )
        self.assertEqual(
            _is_model_tool_infra_error({"ok": False}, "TimeoutError: model worker op timed out after 899s"),
            (True, False),
        )
        self.assertEqual(
            _is_model_tool_infra_error({"ok": False}, "ValueError: unsupported model_id 'bad_name'"),
            (False, False),
        )

        # V40 GH1 Mode B storm (6,440 circuit-breaker errors during stage) -> contaminated!
        contam, reason = _assess_model_tool_contamination(
            models_active=True,
            stage_calls=6440,
            stage_infra_errors=6440,
            stage_tsfm_calls=6440,
            stage_tsfm_infra_errors=6440,
            fit_tsfm_calls=96,
            total_calls=6536,
            total_infra_errors=6440,
            circuit_breaker_errors=6439,
            stage_steps=683,
        )
        self.assertTrue(contam)
        self.assertIsNotNone(reason)

        # Early-bailout predictor (0/1 stage TSFM succeeded after fit used TSFM) -> contaminated!
        contam_bail, _ = _assess_model_tool_contamination(
            models_active=True,
            stage_calls=1,
            stage_infra_errors=1,
            stage_tsfm_calls=1,
            stage_tsfm_infra_errors=1,
            fit_tsfm_calls=12,
            total_calls=13,
            total_infra_errors=1,
            circuit_breaker_errors=0,
            stage_steps=50,
        )
        self.assertTrue(contam_bail)

        # Benign isolated fallback (2/100 stage calls timed out, 98% succeeded) -> NOT contaminated!
        contam_benign, _ = _assess_model_tool_contamination(
            models_active=True,
            stage_calls=100,
            stage_infra_errors=2,
            stage_tsfm_calls=100,
            stage_tsfm_infra_errors=2,
            fit_tsfm_calls=10,
            total_calls=110,
            total_infra_errors=2,
            circuit_breaker_errors=0,
            stage_steps=100,
        )
        self.assertFalse(contam_benign)

        # Non-TSFM / Mode A -> NOT contaminated!
        contam_modea, _ = _assess_model_tool_contamination(
            models_active=False,
            stage_calls=100,
            stage_infra_errors=100,
            stage_tsfm_calls=100,
            stage_tsfm_infra_errors=100,
            fit_tsfm_calls=10,
            total_calls=110,
            total_infra_errors=100,
            circuit_breaker_errors=100,
            stage_steps=100,
        )
        self.assertFalse(contam_modea)

    @unittest.skipUnless(HAVE_SANDBOX, "requires sandbox runtime")
    def test_sandbox_judge_program_catches_silent_ridge_fallback_on_tsfm_breaker_storm_and_spares_isolated_error(
        self,
    ) -> None:
        assert RUNTIME is not None
        bench = synthetic_bench()
        stream, _ = stage_stream(bench, "calibration_uq")

        # Predictor mirroring V40 GH1 Mode B's silent `except Exception: pass` pure-persistence fallback
        prog_code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        pass\n"
            "    def forecast(self, history, future=None):\n"
            "        try:\n"
            "            return ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec, use_raw_history=True)\n"
            "        except Exception:\n"
            "            return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )

        class _BreakerStormBroker:
            def __init__(self, *, fail_all: bool) -> None:
                self.fail_all = fail_all
                self.calls = 0

            def handle_judge_call(self, method, payload, *, position, spec, **_kwargs):
                self.calls += 1
                if self.fail_all or self.calls == 1:
                    return {
                        "ok": False,
                        "error": (
                            "WarmupCircuitBreakerOpen: warmup_stage_tsfm circuit breaker open "
                            "(model=chronos3_cov, stage=calibration_uq, retry_after=900s)"
                        ),
                        "circuit_breaker_open": True,
                    }
                fc = {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}
                return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": True}

            def close_session(self, session_id: str) -> int:
                return 0

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog = Path(tmp) / "silent_fallback_prog"
            prog.mkdir()
            (prog / "predictor.py").write_text(prog_code, encoding="utf-8")

            # 1) Catastrophic TSFM breaker storm -> NEVER marked "ok" / score_usable=True!
            storm_broker = _BreakerStormBroker(fail_all=True)
            ctx_storm = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                allowed_models=("chronos3_cov",),
                broker=storm_broker,
            )
            probe_scen = ProbeScenario(ask=stream.ask[:2])
            rep_storm, _ev_storm, probe_runs = judge_program(
                bench,
                prog,
                "calibration_uq",
                RUNTIME,
                limits=Limits(fit_seconds=30.0, forecast_seconds=10.0, total_seconds=60.0),
                model_context=ctx_storm,
                probe_scenarios=[probe_scen],
                check_runtime_diagnostics=False,
            )
            self.assertEqual(rep_storm["status"], MODEL_TOOL_CONTAMINATED_STATUS)
            self.assertTrue(rep_storm.get("model_tool_contaminated"))
            self.assertGreaterEqual(rep_storm.get("model_tool_infra_error_count", 0), 5)
            self.assertFalse(score_usable(rep_storm["status"], rep_storm.get("rejudged")))
            # Inline probes were skipped cleanly on contaminated main run
            self.assertEqual(len(probe_runs), 1)
            self.assertEqual(probe_runs[0].status, MODEL_TOOL_CONTAMINATED_STATUS)

            # 2) Isolated 1-step transient error (all remaining steps succeed) -> stays "ok" & usable!
            mild_broker = _BreakerStormBroker(fail_all=False)
            ctx_mild = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                allowed_models=("chronos3_cov",),
                broker=mild_broker,
            )
            rep_mild, _ev_mild = judge_program(
                bench,
                prog,
                "calibration_uq",
                RUNTIME,
                limits=Limits(fit_seconds=30.0, forecast_seconds=10.0, total_seconds=60.0),
                model_context=ctx_mild,
                check_runtime_diagnostics=False,
            )
            self.assertEqual(rep_mild["status"], "ok")
            self.assertFalse(rep_mild.get("model_tool_contaminated", False))
            self.assertTrue(score_usable(rep_mild["status"], rep_mild.get("rejudged")))

    @unittest.skipUnless(HAVE_SANDBOX, "requires sandbox runtime")
    def test_wall_deadline_strictly_clamps_extension_and_warmup_reserve_while_preserving_default(self) -> None:
        assert RUNTIME is not None
        bench = synthetic_bench()
        stream, _ = stage_stream(bench, "calibration_uq")
        spec = predictor_spec(bench)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=SimpleNamespace(close_session=lambda _sid: 0),
        )
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            p_default = Path(tmp) / "p_default"
            p_default.mkdir()
            (p_default / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, spec): pass\n    def fit(self, h): pass\n",
                encoding="utf-8",
            )
            # 1) Normal episode (wall_deadline=None): preserves 3600+1200s + 300s warmup reserve
            s_norm = _JudgeSession(
                p_default,
                Path(tmp) / "p_default.sb",
                stream,
                spec,
                RUNTIME,
                limits=Limits(total_seconds=3600.0),
                step=bench.frame.step,
                cancel=None,
                model_context=ctx,
                wall_deadline=None,
            )
            try:
                self.assertEqual(s_norm.max_tool_extension, 1200.0)
                self.assertEqual(s_norm.stage_warmup_reserve, 300.0)
            finally:
                s_norm.close()

            # 2) _replay_templates-style wall_deadline == now + 1200s with limits.total_seconds=1200s:
            #    NEVER extends max_tool_extension or stage_warmup_reserve past wall_deadline!
            p_cap = Path(tmp) / "p_cap"
            p_cap.mkdir()
            (p_cap / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, spec): pass\n    def fit(self, h): pass\n",
                encoding="utf-8",
            )
            wd = time.monotonic() + 1200.0
            s_cap = _JudgeSession(
                p_cap,
                Path(tmp) / "p_cap.sb",
                stream,
                spec,
                RUNTIME,
                limits=Limits(total_seconds=1200.0),
                step=bench.frame.step,
                cancel=None,
                model_context=ctx,
                wall_deadline=wd,
            )
            try:
                self.assertLessEqual(s_cap.deadline + s_cap.max_tool_extension + s_cap.stage_warmup_reserve, wd + 1e-6)
                self.assertLessEqual(s_cap.max_tool_extension, 0.05)
                self.assertLessEqual(s_cap.stage_warmup_reserve, 0.05)
                self.assertLessEqual(s_cap.limit[0], wd + 1e-6)
            finally:
                s_cap.close()

            # 3) End-to-end sandboxed judge_program with slow broker call respects wall_deadline strictly
            class _Slow8sBroker:
                def handle_judge_call(self, _method, _payload, *, spec, cancel=None, **_kwargs):
                    end = time.monotonic() + 8.0
                    while time.monotonic() < end:
                        if cancel is not None and cancel.is_set():
                            break
                        time.sleep(0.05)
                    fc = {t: [0.0 for _ in spec["horizons"]] for t in spec["targets"]}
                    return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": False}

                def close_session(self, _sid: str) -> int:
                    return 0

            p_slow = Path(tmp) / "p_slow"
            p_slow.mkdir()
            (p_slow / "predictor.py").write_text(
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, h, future=None):\n"
                "        ecogym_models.forecast_tsfm('chronos3_cov', h, self.spec, use_raw_history=True)\n"
                "    def forecast(self, h, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            ctx_slow = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                allowed_models=("chronos3_cov",),
                broker=_Slow8sBroker(),
            )
            t0 = time.monotonic()
            rep_wd, _ = judge_program(
                bench,
                p_slow,
                "calibration_uq",
                RUNTIME,
                limits=Limits(fit_seconds=1200.0, forecast_seconds=60.0, total_seconds=1200.0),
                model_context=ctx_slow,
                check_runtime_diagnostics=False,
                wall_deadline=t0 + 1.8,
            )
            elapsed = time.monotonic() - t0
            self.assertLessEqual(elapsed, 3.5, f"judge_program blew past wall_deadline: {elapsed:.2f}s")
            self.assertIn(rep_wd["status"], ("timeout", "fit_timeout"))
            self.assertTrue(rep_wd.get("wall_deadline_exceeded"))

    def test_await_predictor_reply_wall_timer_slot_cancelled_returns_timeout_not_cancelled(self) -> None:
        """If wall_timer fires slightly early during yield_slot, return wall timeout instead of raising Cancelled."""

        stream = SimpleNamespace(
            stage="calibration_uq",
            columns=["y"],
            fit_time=np.arange(4, dtype=np.int64),
            fit_values=np.zeros((4, 1)),
            time=np.arange(4, 6, dtype=np.int64),
            values=np.zeros((2, 1)),
            ask=np.arange(2, dtype=np.int64),
            future_columns=(),
            fit_future=None,
            stage_future=None,
            fit_segment_id=None,
            stage_segment_id=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            now0 = time.monotonic()
            replies = iter([
                {
                    "op": "tool_call",
                    "call_id": "t1",
                    "method": "forecast_tsfm",
                    "payload": {"model_id": "chronos3_cov", "source": "raw_history"},
                }
            ])

            class _EarlyWallSlotGov:
                def yield_slot(self, cancel=None):
                    class _Ctx:
                        def __enter__(self_c):
                            # Simulate wall_event firing 5ms before wall_deadline!
                            if cancel is not None and hasattr(cancel, "set"):
                                cancel.set()
                            raise judge_mod.SlotCancelled("wall timer")

                        def __exit__(self_c, *a):
                            return False

                    return _Ctx()

            sess = SimpleNamespace(
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir.resolve(),
                session_id="s-wall-race",
                broker=SimpleNamespace(handle_judge_call=lambda *a, **k: {"ok": True, "result": {}}),
                model_context=None,
                stream=stream,
                step="1h",
                spec={"targets": ["y"], "horizons": [1]},
                cancel=None,
                program=SimpleNamespace(reply=lambda _t, _c: next(replies), send=lambda _m: True),
                deadline=now0 + 10.0,
                wall_deadline=now0 + 5.0,
                wall_deadline_exceeded=False,
                limit=[now0 + 5.0],
                warmup_call_limit=60.0,
                tool_call_limit=60.0,
                max_tool_extension=0.0,
                tool_extension_used=0.0,
                stage_warmup_reserve=0.0,
                stage_warmup_reserve_used=0.0,
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                collect_stage_telemetry=False,
                status="ok",
                stop_if_cancelled=lambda: None,
            )
            with mock.patch.object(judge_mod, "judge_governor", return_value=_EarlyWallSlotGov()):
                out = _await_predictor_reply(sess, 10.0, 0)
            self.assertEqual(out, {"op": "timeout", "wall_deadline_exceeded": True})
            self.assertTrue(sess.wall_deadline_exceeded)


class TestV42TabPFNWeightBridgeReconciliation(unittest.TestCase):
    """RC-4: Reconcile Prior-Labs/TabPFN-v2-reg weight metadata with installed tabpfn builtin_pretrained."""

    def test_tabpfn_weight_contracts_consistent_with_package_contract(self) -> None:
        pkg = classify_package_execution_contract("tabpfn")
        self.assertEqual(pkg["bridge_kind"], "builtin_pretrained")
        self.assertEqual(pkg["family"], "tabfm_foundation")
        self.assertTrue(pkg["predictor_invocable"])

        for repo_id, expected_mid in (
            ("Prior-Labs/TabPFN-v2-reg", "tabpfn_v2"),
            ("Prior-Labs/TabPFN-v2", "tabpfn_v2"),
            ("Prior-Labs/tabpfn-v2-regressor", "tabpfn_v2"),
            ("Prior-Labs/TabPFN-2.5", "tabpfn_25"),
            ("Prior-Labs/tabpfn_2_5", "tabpfn_25"),
        ):
            wc = classify_weight_execution_contract(repo_id)
            self.assertEqual(wc["bridge_kind"], "builtin_pretrained", repo_id)
            self.assertEqual(wc["family"], "tabfm_foundation", repo_id)
            self.assertEqual(wc["model_ids"], [expected_mid], repo_id)
            self.assertTrue(wc["predictor_invocable"], repo_id)
            self.assertFalse(wc["requires_sandbox_py_wrapper"], repo_id)
            self.assertEqual(wc["ecogym_models_api"], f"ecogym_models.fit_tabular('{expected_mid}', ...)")
            self.assertEqual(wc["loader_kind"], "tabpfn", repo_id)

        # Classifier-only weights stay sandbox_worker_callable with accurate tabfm_foundation family
        clf_wc = classify_weight_execution_contract("Prior-Labs/TabPFN-v2-clf")
        self.assertEqual(clf_wc["bridge_kind"], "sandbox_worker_callable")
        self.assertEqual(clf_wc["family"], "tabfm_foundation")
        self.assertTrue(clf_wc["requires_sandbox_py_wrapper"])

    def test_probe_acquired_weights_and_worker_probe_report_invocable_now_true(self) -> None:
        fake_tabpfn = types.ModuleType("tabpfn")
        fake_tabpfn.__version__ = "2.1.0"  # type: ignore[attr-defined]
        fake_tabpfn.TabPFNRegressor = type("TabPFNRegressor", (), {})  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "Prior-Labs__TabPFN-v2-reg"
            snap_dir.mkdir()
            (snap_dir / "tabpfn-v2-regressor-2noar4o2.ckpt").write_bytes(b"fake-ckpt")

            with (
                mock.patch.dict(sys.modules, {"tabpfn": fake_tabpfn}),
                mock.patch.dict(os.environ, {acquire_mod.ACQUIRED_MODELS_DIR_ENV: str(root)}, clear=False),
                mock.patch.object(acquire_mod, "_resolve_hf_subprocess_python", return_value=None),
            ):
                cap = probe_acquired_weights_contract("Prior-Labs/TabPFN-v2-reg", snap_dir)
                self.assertEqual(cap["bridge_kind"], "builtin_pretrained")
                self.assertEqual(cap["family"], "tabfm_foundation")
                self.assertEqual(cap["model_ids"], ["tabpfn_v2"])
                self.assertTrue(cap["predictor_invocable"])
                self.assertTrue(cap["invocable_now"])
                self.assertEqual(cap["blocking_reasons"], [])
                self.assertTrue(cap["loader_matched"])

                # Worker-side probe_acquired_weights agrees identically!
                w_probe = wm_mod._handle_request(
                    {"op": "probe_acquired_weights", "repo_id": "Prior-Labs/TabPFN-v2-reg"},
                    "cpu",
                )
                self.assertTrue(w_probe["ok"], w_probe)
                self.assertEqual(w_probe["bridge_kind"], "builtin_pretrained")
                self.assertEqual(w_probe["model_ids"], ["tabpfn_v2"])
                self.assertEqual(w_probe["blocking_reasons"], [])

    def test_registry_reconcile_heals_stale_v40_tabpfn_v2_reg_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "Prior-Labs__TabPFN-v2-reg"
            snap_dir.mkdir()
            (snap_dir / "tabpfn-v2-regressor.ckpt").write_bytes(b"ckpt")

            # Reproduce exact contradictory V40 MC2 Mode B registry entry
            stale_reg = {
                "schema": "ecogym.acquired-resources/1",
                "updated_at": "2026-12-30T00:00:00+00:00",
                "packages": {},
                "models": {
                    "Prior-Labs/TabPFN-v2-reg": {
                        "repo_id": "Prior-Labs/TabPFN-v2-reg",
                        "local_path": str(snap_dir),
                        "rel_path": "Prior-Labs__TabPFN-v2-reg",
                        "size_bytes": 4,
                        "files_count": 1,
                        "execution_contract": {
                            "repo_id": "Prior-Labs/TabPFN-v2-reg",
                            "bridge_kind": "sandbox_worker_callable",
                            "family": "tsfm_foundation",
                            "model_ids": [],
                            "predictor_invocable": False,
                            "requires_sandbox_py_wrapper": True,
                        },
                        "capability_probe": {
                            "repo_id": "Prior-Labs/TabPFN-v2-reg",
                            "bridge_kind": "sandbox_worker_callable",
                            "family": "tsfm_foundation",
                            "model_ids": [],
                            "predictor_invocable": False,
                            "invocable_now": False,
                            "companion_module": "tabpfn",
                            "companion_package": "tabpfn",
                            "companion_importable": True,
                            "companion_version": "2.1.0",
                            "loader_matched": True,
                            "loader_symbol": "TabPFNRegressor",
                            "has_weight_files": True,
                            "blocking_reasons": ["bridge_kind=sandbox_worker_callable:requires_sandbox_py"],
                        },
                    }
                },
                "failed_packages": {},
            }
            (root / "registry.json").write_text(json.dumps(stale_reg), encoding="utf-8")

            reg = AcquiredResourceRegistry(root=root)
            healed = reg.get_model("Prior-Labs/TabPFN-v2-reg")
            assert healed is not None
            self.assertEqual(healed["execution_contract"]["bridge_kind"], "builtin_pretrained")
            self.assertEqual(healed["execution_contract"]["model_ids"], ["tabpfn_v2"])
            self.assertTrue(healed["execution_contract"]["predictor_invocable"])
            self.assertEqual(healed["capability_probe"]["bridge_kind"], "builtin_pretrained")
            self.assertTrue(healed["capability_probe"]["invocable_now"])
            self.assertEqual(healed["capability_probe"]["blocking_reasons"], [])

    def test_worker_tabpfn_v2_falls_back_to_acquired_local_ckpt_when_default_version_fails_offline(self) -> None:
        seen_model_paths: list[str | None] = []

        class _FakeModelVersion:
            V2 = "v2"

        class _FakeTabPFNRegressor:
            def __init__(self, device="cpu", random_state=0, ignore_pretraining_limits=True, model_path=None):
                self.model_path = model_path
                seen_model_paths.append(model_path)

            @classmethod
            def create_default_for_version(cls, version, **kw):
                raise RuntimeError("offline HF cache miss for default TabPFN v2 weights")

            def fit(self, x, y):
                self._mean = float(np.mean(y))
                return self

            def predict(self, x):
                return np.full(len(x), self._mean, dtype=np.float32)

        fake_tabpfn = types.ModuleType("tabpfn")
        fake_tabpfn.TabPFNRegressor = _FakeTabPFNRegressor  # type: ignore[attr-defined]
        fake_const = types.ModuleType("tabpfn.constants")
        fake_const.ModelVersion = _FakeModelVersion  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "Prior-Labs__TabPFN-v2-reg"
            snap_dir.mkdir()
            ckpt = snap_dir / "tabpfn-v2-regressor.ckpt"
            ckpt.write_bytes(b"fake-ckpt")

            rng = np.random.default_rng(4203)
            x_tr = rng.normal(size=(12, 3))
            y_tr = rng.normal(5.0, 1.0, size=(12,))
            with (
                mock.patch.dict(sys.modules, {"tabpfn": fake_tabpfn, "tabpfn.constants": fake_const}),
                mock.patch.dict(os.environ, {acquire_mod.ACQUIRED_MODELS_DIR_ENV: str(root)}, clear=False),
            ):
                entry = wm_mod._fit_tabular_estimator("tabpfn_v2", x_tr, y_tr, device="cpu", config={}, seed=0)
                preds = wm_mod._predict_tabular_entry(entry, x_tr[:3])
                self.assertTrue(np.all(np.isfinite(preds)))
                self.assertIn(str(ckpt.resolve()), seen_model_paths)


if __name__ == "__main__":
    unittest.main()
