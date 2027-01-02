"""V47 WS-A comprehensive unit & integration tests for V47-RC-1, V47-RC-2, and V47-RC-11.

1. V47-RC-1 [P0]: Demand-driven bulk headroom in ``broker._FairSlotQueue``:
   - On ``cap=2``, two concurrent ``bulk`` callers with zero ``fast``/``normal`` waiters acquire
     full capacity (``in_use == 2``) in parallel — eliminating V46's 50% L4 throughput cliff and
     436s+ ``in_use=1, capacity=2, priority=bulk`` timeouts.
   - Immediately reserves headroom whenever any ``fast``/``normal`` waiter is queued, active, or
     within the configurable ``fast_headroom_hold_seconds`` hysteresis window, then releases
     headroom back to queued ``bulk`` waiters once hysteresis expires.
   - Two parallel ``bulk`` workers yield immediately to an arriving ``fast`` probe at the next
     chunk boundary (verified both on ``_FairSlotQueue`` and end-to-end chunked ``ModelBroker``).
   - Anti-starvation aging guarantees aged ``bulk`` forward progress under sustained ``fast`` load.

2. V47-RC-2 [P0]: Error-path GPU timing recording & ``judge.py`` wait-vs-active separation:
   - ``_fair_gpu_slot``, ``_worker_call_with_arrays`` pool/lock wait, ``_warmup_key_lock``, and
     coalescing follower waits all record elapsed wait in ``finally:`` even on timeout/cancel.
   - ``ModelBroker.handle_judge_call`` (and HTTP ``/v1/rpc``) attach separated
     ``warmup_wait_seconds`` / ``gpu_slot_wait_seconds`` / ``warmup_lock_wait_seconds`` /
     ``gpu_compute_seconds`` on ALL error responses (``_ComputeSlotWaitTimeoutError``,
     ``WarmupCircuitBreakerOpen``, generic ``Exception``) without misbilling contention timeouts
     as active GPU compute.
   - ``judge._await_predictor_reply`` extracts ``warmup_wait_seconds`` on both ``ok=True`` and
     ``ok=False`` responses (including ``wall_deadline`` cancellation recovery and component-field
     fallback), separating host GPU wait from active ``session.model_tool_seconds``.

3. V47-RC-11 [P1]: Masked multi-target TSFM batching without 3x serialization (``worker_main.py``):
   - Chronos-2/3 (``chronos3_cov``, ``chronos2_cov``) partitions targets by canonical causal mask:
     same-mask target subsets share a multivariate ``joint_multivar`` / ``grouped_multivar`` pass,
     and distinct-mask univariate targets pack across targets via canonical covariate keys into
     minimal batched ``predict_quantiles`` passes (with automatic fallback for univariate-only
     pipelines).
   - TiRex-2 (``tirex2``) runs same-mask multi-target subsets in ``grouped_multivar`` passes
     (preserving peer targets outside the group in ``past_covariates``) and batches remaining
     distinct-mask univariate targets across targets by ``(n_past, n_fut)`` signature.
   - Chronos-Bolt packs all targets into one batched pass.
   - Proves BOTH reduced forward-pass counts AND strict mathematical zero leakage (``0.0`` diff
     under ``+500.0`` counterfactual perturbation on every masked future channel + ``INV-1`` zero
     cross-origin coupling) AND zero core-purity violations.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import governor as gov_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    ModelBroker,
    WarmupCircuitBreakerOpen,
    _ComputeSlotWaitTimeoutError,
    _FairSlotQueue,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.evolution.antipatch import analyze_patch_smells

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64)

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeTiRexTS:
    def __init__(self, target: Any, past_covariates: Any = None, future_covariates: Any = None) -> None:
        self.target = target
        self.past_covariates = past_covariates
        self.future_covariates = future_covariates


def _make_three_target_spec() -> dict[str, Any]:
    return {
        "targets": ["y0", "y1", "y2"],
        "horizons": [1, 2],
        "season_steps": 24,
        "columns": [
            {"name": "y0", "role": "target"},
            {"name": "y1", "role": "target"},
            {"name": "y2", "role": "target"},
            {"name": "u_a", "role": "action"},
            {"name": "u_b", "role": "action"},
            {"name": "u_c", "role": "action"},
            {"name": "env_x", "role": "environment"},
        ],
        "known_future_columns": ["u_a", "u_b", "u_c", "env_x"],
        "known_future_specs": [
            {"name": "u_a", "role": "action"},
            {"name": "u_b", "role": "action"},
            {"name": "u_c", "role": "action"},
            {"name": "env_x", "role": "environment"},
        ],
        "future_pairings": {
            "u_a": "u_a",
            "u_b": "u_b",
            "u_c": "u_c",
            "env_x": "env_x",
        },
    }


def _make_three_target_arrays(n_items: int = 6, seq_len: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4701)
    windows = np.zeros((n_items, seq_len, 7), dtype=np.float64)
    for i in range(n_items):
        for c in range(7):
            windows[i, :, c] = (
                10.0 * (i + 1)
                + 2.0 * c
                + np.linspace(0.0, 2.0, seq_len)
                + 0.05 * rng.normal(size=seq_len)
            )
    base_fut = np.zeros((n_items, 2, 4), dtype=np.float64)
    for i in range(n_items):
        base_fut[i, :, 0] = [1.0 + i, 1.5 + i]  # u_a
        base_fut[i, :, 1] = [2.0 + i, 2.5 + i]  # u_b
        base_fut[i, :, 2] = [3.0 + i, 3.5 + i]  # u_c
        base_fut[i, :, 3] = [4.0 + i, 4.5 + i]  # env_x
    f2p = np.array([3, 4, 5, 6], dtype=np.int32)
    return windows, base_fut, f2p


class _StrictMultivarChronosPipe:
    """Chronos-2/3 mock supporting native multivariate (G, L) and univariate (L,) targets with strict key checks."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict_quantiles(
        self,
        inputs: list[dict[str, Any]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
        batch_size: int = 32,
        cross_learning: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        assert cross_learning is False
        del batch_size
        assert len(inputs) > 0
        ref_p = tuple(sorted((inputs[0].get("past_covariates") or {}).keys()))
        ref_f = tuple(sorted((inputs[0].get("future_covariates") or {}).keys()))
        ref_ndim = np.asarray(inputs[0]["target"]).ndim
        ref_g = int(np.asarray(inputs[0]["target"]).shape[0]) if ref_ndim == 2 else 1
        for entry in inputs[1:]:
            p_k = tuple(sorted((entry.get("past_covariates") or {}).keys()))
            f_k = tuple(sorted((entry.get("future_covariates") or {}).keys()))
            if p_k != ref_p:
                raise ValueError(f"past_covariates key mismatch: {ref_p!r} != {p_k!r}")
            if f_k != ref_f:
                raise ValueError(f"future_covariates key mismatch: {ref_f!r} != {f_k!r}")
            e_t = np.asarray(entry["target"])
            e_g = int(e_t.shape[0]) if e_t.ndim == 2 else 1
            if e_g != ref_g:
                raise ValueError(f"target variate count mismatch: {ref_g} != {e_g}")
        self.calls.append({
            "n_items": len(inputs),
            "n_targets_g": ref_g,
            "past_keys": ref_p,
            "fut_keys": ref_f,
        })
        q_out: list[np.ndarray] = []
        m_out: list[np.ndarray] = []
        n_q = len(quantile_levels)
        for entry in inputs:
            tgt = np.asarray(entry["target"], dtype=np.float64)
            tgt_2d = tgt[None, :] if tgt.ndim == 1 else tgt
            f_cov = entry.get("future_covariates") or {}
            fut_sum = 0.0
            for k in sorted(f_cov):
                if k.startswith("clk_"):
                    continue
                arr_f = np.asarray(f_cov[k], dtype=np.float64)
                fin_f = arr_f[np.isfinite(arr_f)]
                if fin_f.size:
                    fut_sum += 0.5 * float(np.mean(fin_f))
            g_cnt = int(tgt_2d.shape[0])
            item_m = np.empty((g_cnt, prediction_length), dtype=np.float64)
            for gi in range(g_cnt):
                fin = tgt_2d[gi][np.isfinite(tgt_2d[gi])]
                base = float(fin[-1]) if fin.size else 0.0
                for h in range(prediction_length):
                    item_m[gi, h] = base + fut_sum + 0.1 * (h + 1)
            q_out.append(np.broadcast_to(item_m[:, :, None], (g_cnt, prediction_length, n_q)).copy())
            m_out.append(item_m)
        return q_out, m_out


class _StrictUnivarOnlyChronosPipe:
    """Chronos mock that enforces identical keys and ONLY returns univariate (1, H, Q) outputs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict_quantiles(
        self,
        inputs: list[dict[str, Any]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
        batch_size: int = 32,
        cross_learning: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        assert cross_learning is False
        del batch_size
        ref_p = tuple(sorted((inputs[0].get("past_covariates") or {}).keys()))
        ref_f = tuple(sorted((inputs[0].get("future_covariates") or {}).keys()))
        for entry in inputs[1:]:
            if tuple(sorted((entry.get("past_covariates") or {}).keys())) != ref_p:
                raise ValueError("past_covariates key mismatch")
            if tuple(sorted((entry.get("future_covariates") or {}).keys())) != ref_f:
                raise ValueError("future_covariates key mismatch")
        self.calls.append({
            "n_items": len(inputs),
            "target_ndim": np.asarray(inputs[0]["target"]).ndim,
            "past_keys": ref_p,
            "fut_keys": ref_f,
        })
        q_out: list[np.ndarray] = []
        m_out: list[np.ndarray] = []
        n_q = len(quantile_levels)
        for entry in inputs:
            tgt = np.asarray(entry["target"], dtype=np.float64)
            fin = tgt[np.isfinite(tgt)]
            base = float(fin[-1]) if fin.size else 0.0
            f_cov = entry.get("future_covariates") or {}
            fut_sum = 0.0
            for k in sorted(f_cov):
                if k.startswith("clk_"):
                    continue
                arr_f = np.asarray(f_cov[k], dtype=np.float64)
                fin_f = arr_f[np.isfinite(arr_f)]
                if fin_f.size:
                    fut_sum += 0.5 * float(np.mean(fin_f))
            vals = np.array([base + fut_sum + 0.1 * (h + 1) for h in range(prediction_length)], dtype=np.float64)
            q_out.append(np.broadcast_to(vals[None, :, None], (1, prediction_length, n_q)).copy())
            m_out.append(vals[None, :].copy())
        return q_out, m_out


class _CountingTiRexModel:
    """Deterministic TiRex-2 mock recording forward-pass calls, target counts, and covariate shapes."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def forecast(self, ts_items: list[Any], prediction_length: int = 2, **_kw: Any) -> list[np.ndarray]:
        t0 = ts_items[0].target.numpy()
        p0 = ts_items[0].past_covariates.numpy().shape[0] if ts_items[0].past_covariates is not None else 0
        f0 = ts_items[0].future_covariates.numpy().shape[0] if ts_items[0].future_covariates is not None else 0
        self.calls.append({
            "n_items": len(ts_items),
            "n_targets_g": int(t0.shape[0]),
            "n_past": p0,
            "n_fut": f0,
        })
        outs: list[np.ndarray] = []
        for it in ts_items:
            t_arr = it.target.numpy()
            c_t = int(t_arr.shape[0])
            fut_bonus = 0.0
            if it.future_covariates is not None:
                f_arr = it.future_covariates.numpy()
                fut_bonus = 0.5 * float(np.nanmean(f_arr[:, -prediction_length:])) * float(f_arr.shape[0])
            item_out = np.empty((c_t, 3, prediction_length), dtype=np.float64)
            for ci in range(c_t):
                base = float(t_arr[ci, -1]) + fut_bonus
                for h in range(prediction_length):
                    item_out[ci, :, h] = base + 0.1 * (h + 1)
            outs.append(item_out)
        return outs


class TestV47RC1DemandDrivenBulkHeadroom(unittest.TestCase):
    """V47-RC-1: Demand-driven bulk headroom prevents 50% L4 idle starvation while preserving fast preemption."""

    def test_cap2_two_bulk_callers_zero_fast_waiters_acquire_full_capacity_in_parallel(self) -> None:
        # 1) With grace=0.0: both bulk callers acquire full cap=2 immediately (in_use == 2)!
        q_now = _FairSlotQueue(
            "gpu",
            lambda: 2,
            bulk_headroom_grace_seconds=0.0,
            fast_headroom_hold_seconds=0.2,
        )
        both_in = threading.Event()
        release = threading.Event()
        in_flight = 0
        max_in_flight = 0
        lock = threading.Lock()
        waits: list[float] = []

        def _bulk(idx: int) -> None:
            nonlocal in_flight, max_in_flight
            t0 = time.monotonic()
            s, tag, acq = q_now.acquire(f"b_{idx}", timeout=2.0, priority="bulk")
            waits.append(time.monotonic() - t0)
            try:
                with lock:
                    in_flight += 1
                    max_in_flight = max(max_in_flight, in_flight)
                    if in_flight == 2:
                        both_in.set()
                release.wait(timeout=3.0)
            finally:
                with lock:
                    in_flight -= 1
                q_now.release(s, tag, acq)

        t1 = threading.Thread(target=_bulk, args=(1,))
        t2 = threading.Thread(target=_bulk, args=(2,))
        t1.start()
        t2.start()
        try:
            self.assertTrue(both_in.wait(timeout=1.0), "2 bulk callers stalled instead of using cap=2")
            snap = q_now.queue_snapshot()
            self.assertEqual(snap["in_use"], 2)
            self.assertEqual(snap["in_use_by_priority"]["bulk"], 2)
            self.assertFalse(snap["bulk_headroom_reserved"])
            self.assertTrue(all(w < 0.1 for w in waits), f"unexpected bulk wait with 0 fast waiters: {waits}")
        finally:
            release.set()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
        self.assertEqual(max_in_flight, 2)

        # 2) With production default grace (0.35s): 2 bulk callers STILL both acquire cap=2 in parallel
        #    shortly after grace expires (zero 436s starvation!), never stuck at in_use=1!
        q_def = _FairSlotQueue("gpu", lambda: 2)
        both_def = threading.Event()
        rel_def = threading.Event()
        in_def = 0
        max_def = 0

        def _bulk_def(idx: int) -> None:
            nonlocal in_def, max_def
            s, tag, acq = q_def.acquire(f"bd_{idx}", timeout=2.0, priority="bulk")
            try:
                with lock:
                    in_def += 1
                    max_def = max(max_def, in_def)
                    if in_def == 2:
                        both_def.set()
                rel_def.wait(timeout=3.0)
            finally:
                with lock:
                    in_def -= 1
                q_def.release(s, tag, acq)

        td1 = threading.Thread(target=_bulk_def, args=(1,))
        td2 = threading.Thread(target=_bulk_def, args=(2,))
        td1.start()
        td2.start()
        try:
            self.assertTrue(
                both_def.wait(timeout=1.2),
                "default _FairSlotQueue permanently capped bulk at 1 on cap=2 with 0 fast waiters",
            )
            self.assertEqual(q_def.queue_snapshot()["in_use_by_priority"]["bulk"], 2)
        finally:
            rel_def.set()
            td1.join(timeout=2.0)
            td2.join(timeout=2.0)
        self.assertEqual(max_def, 2)

    def test_cap2_fast_and_normal_waiters_preempt_and_hysteresis_reserves_then_releases(self) -> None:
        q = _FairSlotQueue(
            "gpu",
            lambda: 2,
            bulk_headroom_grace_seconds=0.0,
            fast_headroom_hold_seconds=0.20,
        )
        # Hold slot 1 with bulk #0 and slot 2 with bulk #1 (borrowing full capacity when idle)
        s0, t0, a0 = q.acquire("b0", timeout=2.0, priority="bulk")
        s1, t1, a1 = q.acquire("b1", timeout=2.0, priority="bulk")
        self.assertEqual(q.queue_snapshot()["in_use_by_priority"]["bulk"], 2)

        order: list[str] = []
        o_lock = threading.Lock()
        bulk2_acquired = threading.Event()
        release_bulk2 = threading.Event()

        def _queued_bulk2() -> None:
            sb, tb, ab = q.acquire("b2", timeout=3.0, priority="bulk")
            with o_lock:
                order.append("bulk2")
            bulk2_acquired.set()
            release_bulk2.wait(timeout=3.0)
            q.release(sb, tb, ab)

        def _queued_fast() -> None:
            sf, tf, af = q.acquire("f0", timeout=2.0, priority="fast")
            try:
                with o_lock:
                    order.append("fast0")
                time.sleep(0.015)
            finally:
                q.release(sf, tf, af)

        def _queued_normal() -> None:
            sn, tn, an = q.acquire("n0", timeout=2.0, priority="normal")
            try:
                with o_lock:
                    order.append("normal0")
                time.sleep(0.015)
            finally:
                q.release(sn, tn, an)

        # Enqueue bulk2 FIRST, then fast0 and normal0 while both slots are full
        tb2 = threading.Thread(target=_queued_bulk2)
        tb2.start()
        time.sleep(0.02)
        tf0 = threading.Thread(target=_queued_fast)
        tn0 = threading.Thread(target=_queued_normal)
        tf0.start()
        time.sleep(0.015)
        tn0.start()
        time.sleep(0.02)
        self.assertTrue(q.queue_snapshot()["bulk_headroom_reserved"])

        # Release bulk #1 (chunk boundary!) -> fast0 MUST win first, then normal0, while bulk2 waits
        # during the hysteresis window!
        q.release(s1, t1, a1)
        tf0.join(timeout=2.0)
        tn0.join(timeout=2.0)
        self.assertEqual(order[:2], ["fast0", "normal0"])

        # Right after normal0 finishes (inside 0.20s hysteresis window), bulk2 STILL waits so a follow-up
        # fast probe gets slot 2 with near-zero latency!
        self.assertFalse(bulk2_acquired.is_set())
        self.assertTrue(q.queue_snapshot()["bulk_headroom_reserved"])
        tf_probe0 = time.monotonic()
        sf2, tf2, af2 = q.acquire("f1", timeout=0.5, priority="fast")
        probe_wait = time.monotonic() - tf_probe0
        q.release(sf2, tf2, af2)
        self.assertLess(probe_wait, 0.05)

        # Once 0.20s hysteresis elapses with NO new fast/normal traffic, bulk2 wakes up and borrows slot 2!
        try:
            self.assertTrue(
                bulk2_acquired.wait(timeout=0.8),
                "bulk2 stayed stuck after fast/normal hysteresis expired",
            )
            self.assertEqual(q.queue_snapshot()["in_use_by_priority"]["bulk"], 2)
        finally:
            release_bulk2.set()
            q.release(s0, t0, a0)
            tb2.join(timeout=2.0)

    def test_cap2_sustained_fast_arrivals_with_aged_bulk_still_makes_progress(self) -> None:
        q = _FairSlotQueue(
            "gpu",
            lambda: 2,
            bulk_headroom_grace_seconds=0.0,
            fast_headroom_hold_seconds=1.0,
            anti_starvation_streak=2,
            anti_starvation_seconds=0.04,
        )
        # Saturate both slots initially with fast jobs
        sf_a, tf_a, af_a = q.acquire("init_f1", timeout=2.0, priority="fast")
        sf_b, tf_b, af_b = q.acquire("init_f2", timeout=2.0, priority="fast")
        bulk_got_slot = threading.Event()
        stop_fast = threading.Event()

        def _aged_bulk() -> None:
            sb, tb, ab = q.acquire("aged_b", timeout=3.0, priority="bulk")
            bulk_got_slot.set()
            q.release(sb, tb, ab)

        def _fast_flood(idx: int) -> None:
            while not stop_fast.is_set():
                try:
                    sf, tf, af = q.acquire(f"flood_{idx}", timeout=0.5, priority="fast")
                    time.sleep(0.015)
                    q.release(sf, tf, af)
                except _ComputeSlotWaitTimeoutError:
                    break

        tb = threading.Thread(target=_aged_bulk)
        tb.start()
        time.sleep(0.02)
        flooders = [threading.Thread(target=_fast_flood, args=(i,), daemon=True) for i in range(4)]
        for tf in flooders:
            tf.start()
        time.sleep(0.02)
        q.release(sf_a, tf_a, af_a)
        q.release(sf_b, tf_b, af_b)
        try:
            self.assertTrue(bulk_got_slot.wait(timeout=1.5), "aged bulk starved on cap=2 under sustained fast flood")
        finally:
            stop_fast.set()
            tb.join(timeout=2.0)
            for tf in flooders:
                tf.join(timeout=2.0)

    def test_broker_chunked_bulk_warmups_utilize_both_cap2_slots_and_yield_to_probe(self) -> None:
        spec = {"targets": ["y0"], "horizons": [1]}
        gov2 = ComputeGovernor(limit=2)
        n_fit, n_stage = 10, 40

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            # Configure chunk size=20 (2 chunks per task) and fast demand-driven headroom for unit speed
            broker._stage_tsfm_chunk_origins = 20
            broker._gpu_fair_queue = _FairSlotQueue(
                "gpu",
                lambda: 2,
                bulk_headroom_grace_seconds=0.0,
                fast_headroom_hold_seconds=0.3,
            )
            in_bulk = 0
            max_bulk = 0
            b_lock = threading.Lock()
            both_running = threading.Event()
            probe_ran = threading.Event()
            probe_wait_s: list[float] = []

            def _sim_worker(op: str, _meta: Any, in_arrays: Any = None, **kw: Any):
                nonlocal in_bulk, max_bulk
                assert op == "forecast_tsfm" and in_arrays is not None
                bw = in_arrays["batch_windows"]
                bs = int(bw.shape[0])
                prio = broker_mod._current_broker_gpu_priority()
                t_req = time.monotonic()
                with broker._fair_gpu_slot(timeout=kw.get("timeout"), cancel=kw.get("cancel"), priority=prio):
                    if prio == "fast":
                        probe_wait_s.append(time.monotonic() - t_req)
                        time.sleep(0.01)
                        probe_ran.set()
                    else:
                        with b_lock:
                            in_bulk += 1
                            max_bulk = max(max_bulk, in_bulk)
                            if in_bulk == 2:
                                both_running.set()
                        try:
                            time.sleep(0.12)
                        finally:
                            with b_lock:
                                in_bulk -= 1
                return {"device_used": "cuda", "guard": {}}, {"forecasts": np.ones((bs, 1, 1), dtype=np.float64)}

            errs: list[BaseException] = []

            def _run_bulk(tid: int) -> None:
                try:
                    broker.warmup_stage_tsfm(
                        "chronos3_univar",
                        stage="model_selection",
                        columns=["y0"],
                        fit_time=np.arange(0, n_fit, dtype=np.int64),
                        fit_values=np.full((n_fit, 1), float(tid + 1)),
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=np.full((n_stage, 1), float(tid + 10)),
                        step="1h",
                        spec=spec,
                        context_length=8,
                        timeout=5.0,
                        session_id=f"bulk_task_{tid}",
                    )
                except BaseException as exc:
                    errs.append(exc)

            try:
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov2),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_sim_worker),
                ):
                    tb1 = threading.Thread(target=_run_bulk, args=(1,))
                    tb2 = threading.Thread(target=_run_bulk, args=(2,))
                    tb1.start()
                    tb2.start()
                    self.assertTrue(both_running.wait(timeout=2.0), "2 bulk warmups did not run in parallel on cap=2")
                    # Mid-warmup, launch a fast probe — it must preempt at chunk boundary (< 0.25s)!
                    res_p = broker.warmup_probe_tsfm(
                        "chronos3_univar",
                        stage="calibration_uq",
                        columns=["y0"],
                        fit_time=np.arange(0, n_fit, dtype=np.int64),
                        fit_values=np.full((n_fit, 1), 99.0),
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=np.full((n_stage, 1), 199.0),
                        step="1h",
                        spec=spec,
                        probe_positions=[2, 6],
                        context_length=8,
                        timeout=2.0,
                        session_id="fast_probe",
                    )
                    tb1.join(timeout=5.0)
                    tb2.join(timeout=5.0)
                self.assertEqual(errs, [])
                self.assertEqual(max_bulk, 2)
                self.assertTrue(probe_ran.is_set())
                self.assertEqual(res_p["forecasts"].shape, (2, 1, 1))
                self.assertLess(probe_wait_s[0], 0.25)
            finally:
                broker.close()


class TestV47RC2ErrorPathTimingAndJudgeAttribution(unittest.TestCase):
    """V47-RC-2: Error paths preserve GPU wait timing in broker.py and separate it in judge.py."""

    def test_handle_judge_call_slot_wait_timeout_surfaces_warmup_wait_and_zero_compute(self) -> None:
        gov1 = ComputeGovernor(limit=1)
        spec = {"targets": ["y0"], "horizons": [1]}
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
            hold_started = threading.Event()
            release_hold = threading.Event()

            def _hold_gpu() -> None:
                with broker._fair_gpu_slot("blocker", priority="bulk"):
                    hold_started.set()
                    release_hold.wait(timeout=5.0)

            try:
                with mock.patch.object(gov_mod, "gpu_governor", return_value=gov1):
                    th = threading.Thread(target=_hold_gpu, daemon=True)
                    th.start()
                    self.assertTrue(hold_started.wait(timeout=3.0))
                    # Make a stage warmup call that times out waiting on _fair_gpu_slot after ~0.35s
                    # (note: warmup_stage_tsfm clamps eff_timeout >= 1.0, so pass timeout=0.35 to
                    # _worker_call_with_arrays via forecast_tsfm_batch or patch eff_timeout; even simpler,
                    # call forecast_tsfm with explicit history and timeout=0.35!)
                    hist = np.linspace(1.0, 5.0, 12)[:, None]
                    np.savez(ipc_dir / "req_to.npz", history=hist)
                    resp = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_univar",
                            "context_length": 8,
                            "spec": spec,
                            "ipc_file": "req_to.npz",
                        },
                        session_id="timed_out_sess",
                        ipc_dir=ipc_dir,
                        stage="model_selection",
                        columns=["y0"],
                        fit_time=np.arange(0, 8, dtype=np.int64),
                        fit_values=np.ones((8, 1)),
                        stage_time=np.arange(8, 12, dtype=np.int64),
                        stage_values=np.ones((4, 1)),
                        step="1h",
                        spec=spec,
                        position=0,
                        timeout=0.35,
                    )
                    release_hold.set()
                    th.join(timeout=2.0)

                self.assertFalse(resp["ok"])
                self.assertIn("_ComputeSlotWaitTimeoutError", str(resp.get("error") or ""))
                # Crucial V47-RC-2 invariant: error dict MUST preserve warmup_wait_seconds (~0.35s)
                # and MUST NOT misbill contention wait as gpu_compute_seconds!
                self.assertGreaterEqual(float(resp.get("warmup_wait_seconds", 0.0)), 0.25)
                self.assertGreaterEqual(float(resp.get("gpu_slot_wait_seconds", 0.0)), 0.25)
                self.assertLess(float(resp.get("gpu_compute_seconds", 0.0)), 0.05)
            finally:
                release_hold.set()
                broker.close()

    def test_handle_judge_call_circuit_breaker_and_exception_paths_preserve_accumulated_timing(self) -> None:
        spec = {"targets": ["y0"], "horizons": [1]}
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

            def _raise_cb(*_a: Any, **_kw: Any):
                broker._record_gpu_timing(slot_wait=0.22, lock_wait=0.18, compute=0.0)
                raise WarmupCircuitBreakerOpen(
                    "breaker open",
                    model_id="chronos3_cov",
                    stage="model_selection",
                    stage_key="k1",
                    retry_after_seconds=60.0,
                    original_error="prior hang",
                )

            def _raise_generic(*_a: Any, **_kw: Any):
                broker._record_gpu_timing(slot_wait=0.31, lock_wait=0.09, compute=0.07)
                raise RuntimeError("boom after wait")

            common_kw: dict[str, Any] = {
                "session_id": "err_timing_sess",
                "ipc_dir": ipc_dir,
                "stage": "model_selection",
                "columns": ["y0"],
                "fit_time": np.arange(0, 8, dtype=np.int64),
                "fit_values": np.ones((8, 1)),
                "stage_time": np.arange(8, 12, dtype=np.int64),
                "stage_values": np.ones((4, 1)),
                "step": "1h",
                "spec": spec,
                "position": 0,
            }
            try:
                with mock.patch.object(broker, "_dispatch_shared_rpc_method", side_effect=_raise_cb):
                    resp_cb = broker.handle_judge_call("fit_tabular", {}, **common_kw)
                self.assertFalse(resp_cb["ok"])
                self.assertTrue(resp_cb.get("circuit_breaker_open"))
                self.assertAlmostEqual(resp_cb["warmup_wait_seconds"], 0.40, places=4)
                self.assertAlmostEqual(resp_cb["gpu_slot_wait_seconds"], 0.22, places=4)
                self.assertAlmostEqual(resp_cb["warmup_lock_wait_seconds"], 0.18, places=4)
                self.assertAlmostEqual(resp_cb["gpu_compute_seconds"], 0.0, places=4)

                with mock.patch.object(broker, "_dispatch_shared_rpc_method", side_effect=_raise_generic):
                    resp_ex = broker.handle_judge_call("fit_tabular", {}, **common_kw)
                self.assertFalse(resp_ex["ok"])
                self.assertAlmostEqual(resp_ex["warmup_wait_seconds"], 0.40, places=4)
                self.assertAlmostEqual(resp_ex["gpu_slot_wait_seconds"], 0.31, places=4)
                self.assertAlmostEqual(resp_ex["warmup_lock_wait_seconds"], 0.09, places=4)
                self.assertAlmostEqual(resp_ex["gpu_compute_seconds"], 0.07, places=4)
            finally:
                broker.close()

    def test_warmup_key_lock_timeout_and_coalesce_follower_timeout_record_wait_in_finally(self) -> None:
        spec = {"targets": ["y0"], "horizons": [1]}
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
            leader_in = threading.Event()
            release_leader = threading.Event()

            def _slow_leader(_op: str, _meta: Any, in_arrays: Any = None, **_kw: Any):
                leader_in.set()
                release_leader.wait(timeout=5.0)
                n_b = int(in_arrays["batch_windows"].shape[0])
                return {"device_used": "cuda", "guard": {}}, {"forecasts": np.ones((n_b, 1, 1))}

            common_kw: dict[str, Any] = {
                "ipc_dir": ipc_dir,
                "stage": "model_selection",
                "columns": ["y0"],
                "fit_time": np.arange(0, 8, dtype=np.int64),
                "fit_values": np.ones((8, 1)),
                "stage_time": np.arange(8, 12, dtype=np.int64),
                "stage_values": np.ones((4, 1)),
                "step": "1h",
                "spec": spec,
                "position": 0,
            }
            payload_raw = {
                "model_id": "chronos3_univar",
                "source": "raw_history",
                "context_length": 4,
                "spec": spec,
            }
            try:
                # 1) _warmup_key_lock timeout -> lock_wait recorded in finally and surfaced on ok=False!
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_slow_leader):
                    t_lead = threading.Thread(
                        target=lambda: broker.handle_judge_call(
                            "forecast_tsfm", payload_raw, session_id="lead", timeout=5.0, **common_kw
                        ),
                        daemon=True,
                    )
                    t_lead.start()
                    self.assertTrue(leader_in.wait(timeout=3.0))
                    # Follower times out waiting for _warmup_key_lock after 1.0s (warmup_stage_tsfm min timeout=1.0)
                    # Cancel after 0.25s to keep unit test fast while proving cancel/timeout finally recording!
                    cancel_f = threading.Event()

                    def _cancel_soon() -> None:
                        time.sleep(0.25)
                        cancel_f.set()

                    threading.Thread(target=_cancel_soon, daemon=True).start()
                    resp_lock = broker.handle_judge_call(
                        "forecast_tsfm",
                        payload_raw,
                        session_id="waiter",
                        timeout=5.0,
                        cancel=cancel_f,
                        **common_kw,
                    )
                    release_leader.set()
                    t_lead.join(timeout=3.0)
                self.assertFalse(resp_lock["ok"])
                self.assertGreaterEqual(float(resp_lock.get("warmup_lock_wait_seconds", 0.0)), 0.20)
                self.assertGreaterEqual(float(resp_lock.get("warmup_wait_seconds", 0.0)), 0.20)
                self.assertEqual(float(resp_lock.get("gpu_compute_seconds", 0.0)), 0.0)

                # 2) Coalescing follower timeout -> slot_wait recorded in finally!
                gov1 = ComputeGovernor(limit=1)
                hold_ev = threading.Event()
                rel_ev = threading.Event()

                def _hold_slot() -> None:
                    with broker._fair_gpu_slot("hold_coal"):
                        hold_ev.set()
                        rel_ev.wait(timeout=5.0)

                with mock.patch.object(gov_mod, "gpu_governor", return_value=gov1):
                    th = threading.Thread(target=_hold_slot, daemon=True)
                    th.start()
                    self.assertTrue(hold_ev.wait(timeout=3.0))
                    hist1 = np.linspace(1.0, 4.0, 8)[:, None]
                    hist2 = np.linspace(2.0, 5.0, 8)[:, None]
                    np.savez(ipc_dir / "coal1.npz", history=hist1)
                    np.savez(ipc_dir / "coal2.npz", history=hist2)
                    lead_box: dict[str, Any] = {}

                    def _lead_coal() -> None:
                        lead_box["resp"] = broker.handle_judge_call(
                            "forecast_tsfm",
                            {"model_id": "chronos3_univar", "context_length": 8, "spec": spec, "ipc_file": "coal1.npz"},
                            session_id="coal_lead",
                            timeout=1.5,
                            **common_kw,
                        )

                    tl = threading.Thread(target=_lead_coal, daemon=True)
                    tl.start()
                    time.sleep(0.06)  # Leader opens coalescing batch and blocks on _fair_gpu_slot
                    # Follower joins open batch and times out after 0.30s while waiting in coalescing batch!
                    resp_fol = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos3_univar", "context_length": 8, "spec": spec, "ipc_file": "coal2.npz"},
                        session_id="coal_fol",
                        timeout=0.30,
                        **common_kw,
                    )
                    rel_ev.set()
                    tl.join(timeout=3.0)
                self.assertFalse(resp_fol["ok"])
                self.assertIn("coalescing batch", str(resp_fol.get("error") or ""))
                self.assertGreaterEqual(float(resp_fol.get("warmup_wait_seconds", 0.0)), 0.22)
                self.assertGreaterEqual(float(resp_fol.get("gpu_slot_wait_seconds", 0.0)), 0.22)
                self.assertEqual(float(resp_fol.get("gpu_compute_seconds", 0.0)), 0.0)
            finally:
                release_leader.set()
                broker.close()

    def test_http_rpc_error_path_preserves_gpu_timing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=True, model_device="cpu"),
                broker=broker,
                cache=broker.cache,
                artifacts=broker.artifacts,
            )
            info = broker.register_http_session(context=ctx)
            try:
                def _fail_after_wait(*_a: Any, **_kw: Any):
                    broker._record_gpu_timing(slot_wait=0.33, lock_wait=0.11, compute=0.02)
                    raise RuntimeError("http gpu timeout")

                with mock.patch.object(broker, "_dispatch_shared_rpc_method", side_effect=_fail_after_wait):
                    req = urllib.request.Request(
                        f"{info['url']}/v1/rpc",
                        data=json.dumps({"method": "fit_tabular", "payload": {}}).encode("utf-8"),
                        headers={
                            "Authorization": f"Bearer {info['token']}",
                            "Content-Type": "application/json",
                        },
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as http_ctx:
                        urllib.request.urlopen(req, timeout=5.0)
                    body = json.loads(http_ctx.exception.read().decode("utf-8"))
                self.assertEqual(http_ctx.exception.code, 500)
                self.assertFalse(body["ok"])
                self.assertAlmostEqual(body["warmup_wait_seconds"], 0.44, places=4)
                self.assertAlmostEqual(body["gpu_slot_wait_seconds"], 0.33, places=4)
                self.assertAlmostEqual(body["warmup_lock_wait_seconds"], 0.11, places=4)
                self.assertAlmostEqual(body["gpu_compute_seconds"], 0.02, places=4)
            finally:
                broker.unregister_http_session(info["token"])
                broker.close()

    def test_judge_await_predictor_reply_separates_wait_on_error_and_wall_deadline(self) -> None:
        # 1) Direct unit checks of _extract_rpc_warmup_wait_seconds
        self.assertAlmostEqual(
            judge_mod._extract_rpc_warmup_wait_seconds({"ok": False, "warmup_wait_seconds": 0.42}, 0.50),
            0.42,
            places=6,
        )
        self.assertAlmostEqual(
            judge_mod._extract_rpc_warmup_wait_seconds(
                {"ok": False, "gpu_slot_wait_seconds": 0.25, "warmup_lock_wait_seconds": 0.15},
                0.50,
            ),
            0.40,
            places=6,
        )
        self.assertAlmostEqual(
            judge_mod._extract_rpc_warmup_wait_seconds({"ok": False, "warmup_wait_seconds": 99.0}, 0.30),
            0.30,
            places=6,
        )

        # 2) End-to-end judge._await_predictor_reply -> real broker.handle_judge_call timing out on _fair_gpu_slot!
        gov1 = ComputeGovernor(limit=1)
        spec = {"targets": ["y0"], "horizons": [1]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            hist = np.linspace(1.0, 5.0, 12)[:, None]
            np.savez(ipc_dir / "req_j.npz", history=hist)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            hold_started = threading.Event()
            release_hold = threading.Event()

            def _hold_gpu() -> None:
                with broker._fair_gpu_slot("judge_blocker", priority="bulk"):
                    hold_started.set()
                    release_hold.wait(timeout=5.0)

            class _FakeProg:
                def __init__(self) -> None:
                    self._calls = 0
                    self.sent: list[dict[str, Any]] = []

                def reply(self, timeout: float, cancel: Any = None) -> dict[str, Any]:
                    del timeout, cancel
                    self._calls += 1
                    if self._calls == 1:
                        return {
                            "op": "tool_call",
                            "call_id": "c_timeout",
                            "method": "forecast_tsfm",
                            "payload": {
                                "model_id": "chronos3_univar",
                                "context_length": 8,
                                "spec": spec,
                                "ipc_file": "req_j.npz",
                            },
                        }
                    return {"op": "forecast", "values": {"y0": [1.0]}}

                def send(self, msg: dict[str, Any]) -> bool:
                    self.sent.append(msg)
                    return True

            stream_stub = SimpleNamespace(
                stage="model_selection",
                columns=("y0",),
                fit_time=np.arange(0, 8, dtype=np.int64),
                fit_values=np.ones((8, 1)),
                time=np.arange(8, 12, dtype=np.int64),
                values=np.ones((4, 1)),
                future_columns=(),
                fit_future=None,
                stage_future=None,
                fit_segment_id=None,
                stage_segment_id=None,
            )
            prog = _FakeProg()
            sess = SimpleNamespace(
                program=prog,
                cancel=None,
                wall_deadline=None,
                deadline=time.monotonic() + 30.0,
                limit=[time.monotonic() + 35.0],
                started=time.monotonic(),
                status="ok",
                models_active=True,
                broker=broker,
                model_context=None,
                session_id="judge-err-timing",
                ipc_dir=ipc_dir,
                stream=stream_stub,
                step="1h",
                spec=spec,
                tool_call_limit=0.35,
                warmup_call_limit=0.35,
                max_tool_extension=30.0,
                tool_extension_used=0.0,
                stage_warmup_reserve=30.0,
                stage_warmup_reserve_used=0.0,
                model_tool_seconds=0.0,
                warmup_wait_seconds=0.0,
                rpc_wall_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                model_tool_infra_error_count=0,
                model_tool_devices_used=set(),
                collect_stage_telemetry=False,
                wall_deadline_exceeded=False,
                stop_if_cancelled=lambda: None,
            )
            try:
                with mock.patch.object(gov_mod, "gpu_governor", return_value=gov1):
                    th = threading.Thread(target=_hold_gpu, daemon=True)
                    th.start()
                    self.assertTrue(hold_started.wait(timeout=3.0))
                    rep = judge_mod._await_predictor_reply(sess, 10.0, 0)
                    release_hold.set()
                    th.join(timeout=2.0)

                self.assertEqual(rep["op"], "forecast")
                self.assertEqual(len(prog.sent), 1)
                self.assertFalse(prog.sent[0]["ok"])
                # Key V47-RC-2 proof: ~0.35s GPU slot wait was attributed to warmup_wait_seconds,
                # NOT billed as active model_tool_seconds!
                self.assertGreaterEqual(sess.warmup_wait_seconds, 0.25)
                self.assertLess(sess.model_tool_seconds, 0.08)
                self.assertAlmostEqual(
                    sess.warmup_wait_seconds + sess.model_tool_seconds,
                    sess.rpc_wall_seconds,
                    places=4,
                )

                # 3) Hard wall_deadline expiry during GPU slot wait STILL recovers broker wait timing!
                np.savez(ipc_dir / "req_wd.npz", history=hist)
                prog_wd = _FakeProg()
                prog_wd._calls = 0
                # Override payload ipc_file
                orig_reply = prog_wd.reply

                def _reply_wd(timeout: float, cancel: Any = None) -> dict[str, Any]:
                    m = orig_reply(timeout, cancel)
                    if m.get("op") == "tool_call":
                        m["payload"]["ipc_file"] = "req_wd.npz"
                    return m

                prog_wd.reply = _reply_wd  # type: ignore[method-assign]
                sess_wd = SimpleNamespace(**{**sess.__dict__})
                sess_wd.program = prog_wd
                sess_wd.wall_deadline = time.monotonic() + 0.30
                sess_wd.tool_call_limit = 5.0
                sess_wd.warmup_call_limit = 5.0
                sess_wd.model_tool_seconds = 0.0
                sess_wd.warmup_wait_seconds = 0.0
                sess_wd.rpc_wall_seconds = 0.0
                sess_wd.wall_deadline_exceeded = False
                hold_started.clear()
                release_hold.clear()
                with mock.patch.object(gov_mod, "gpu_governor", return_value=gov1):
                    th2 = threading.Thread(target=_hold_gpu, daemon=True)
                    th2.start()
                    self.assertTrue(hold_started.wait(timeout=3.0))
                    rep_wd = judge_mod._await_predictor_reply(sess_wd, 10.0, 0)
                    release_hold.set()
                    th2.join(timeout=2.0)

                self.assertEqual(rep_wd["op"], "timeout")
                self.assertTrue(sess_wd.wall_deadline_exceeded)
                self.assertGreaterEqual(sess_wd.warmup_wait_seconds, 0.20)
                self.assertLess(sess_wd.model_tool_seconds, 0.12)
            finally:
                release_hold.set()
                broker.close()


class TestV47RC11MaskedTsfmBatchingZeroLeakage(unittest.TestCase):
    """V47-RC-11: Grouped multivariate & cross-target batched masked TSFM with strict RC-4 isolation."""

    def test_chronos3_cov_grouped_multivar_reduces_passes_and_preserves_zero_leakage(self) -> None:
        spec = _make_three_target_spec()
        windows, base_fut, f2p = _make_three_target_arrays(n_items=6, seq_len=20)
        # Greenhouse-like 2-group per-target mask:
        #   y0 & y1 share mask {"u_c"} (keep u_a, u_b, env_x) -> 1 joint multivariate group (G=2)!
        #   y2 masks {"u_a", "u_b"} (keeps u_c, env_x) -> 1 singleton group (G=1)!
        pt_mask_2grp = {"y0": ["u_c"], "y1": ["u_c"], "y2": ["u_a", "u_b"]}
        params = {
            "batch_size": 32,
            "history_columns": ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"],
            "future_columns": ["u_a", "u_b", "u_c", "env_x"],
            "masked_future_columns": pt_mask_2grp,
        }
        pipe = _StrictMultivarChronosPipe()
        with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
            fc_base, g_base = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params=params,
                future_covariates=base_fut,
                future_to_past_col_map=f2p,
            )

        self.assertEqual(g_base["chronos_mode"], "grouped_multivar")
        self.assertEqual(g_base["chronos_target_mask_groups"], 2)
        self.assertEqual(g_base["cross_batch_max_diff"], 0.0)
        # Verify forward pass reduction: ONLY 2 main batch calls (1 with G=2 for [y0,y1], 1 with G=1 for [y2])
        # instead of 3 separate per-target passes!
        main_calls = [c for c in pipe.calls if c["n_items"] == 6]
        self.assertEqual(len(main_calls), 2, f"expected 2 main passes (G=2 + G=1), got {pipe.calls}")
        self.assertEqual(sorted(c["n_targets_g"] for c in main_calls), [1, 2])
        # Total calls (including 2 independence checks per group) = 6 instead of 9!
        self.assertEqual(len(pipe.calls), 6)

        # Uniform mask -> ALL 3 targets in ONE joint_multivar pass (3x fewer passes: 1 main call, 3 total)!
        pipe_uni = _StrictMultivarChronosPipe()
        with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe_uni):
            _fc_uni, g_uni = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params={**params, "masked_future_columns": ["u_c"]},
                future_covariates=base_fut,
                future_to_past_col_map=f2p,
            )
        self.assertEqual(g_uni["chronos_mode"], "joint_multivar")
        self.assertEqual(g_uni["chronos_target_mask_groups"], 1)
        self.assertEqual(len(pipe_uni.calls), 3)  # 2 independence checks + 1 main pass (G=3)!
        self.assertEqual(pipe_uni.calls[-1]["n_targets_g"], 3)

        # Mathematical zero-leakage proof on grouped_multivar:
        fut_uc = base_fut.copy()
        fut_uc[:, :, 2] += 500.0  # Perturb u_c (masked for y0 & y1, active for y2)
        fut_ua = base_fut.copy()
        fut_ua[:, :, 0] += 500.0  # Perturb u_a (active for y0 & y1, masked for y2)
        fut_ub = base_fut.copy()
        fut_ub[:, :, 1] += 500.0  # Perturb u_b (active for y0 & y1, masked for y2)
        fut_env = base_fut.copy()
        fut_env[:, :, 3] += 500.0  # Perturb env_x (active for all)
        with mock.patch.object(wm_mod, "_load_chronos", return_value=_StrictMultivarChronosPipe()):
            fc_uc, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov", windows, spec, device="cpu", params=params,
                future_covariates=fut_uc, future_to_past_col_map=f2p,
            )
            fc_ua, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov", windows, spec, device="cpu", params=params,
                future_covariates=fut_ua, future_to_past_col_map=f2p,
            )
            fc_ub, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov", windows, spec, device="cpu", params=params,
                future_covariates=fut_ub, future_to_past_col_map=f2p,
            )
            fc_env, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov", windows, spec, device="cpu", params=params,
                future_covariates=fut_env, future_to_past_col_map=f2p,
            )
            # INV-1: mutating origin 1 never affects origin 0
            win_o1 = windows.copy()
            win_o1[1] += 500.0
            fut_o1 = base_fut.copy()
            fut_o1[1] += 500.0
            fc_o1, _ = wm_mod._run_tsfm_batch(
                "chronos3_cov", win_o1, spec, device="cpu", params=params,
                future_covariates=fut_o1, future_to_past_col_map=f2p,
            )

        # u_c perturbation: y0 & y1 strictly invariant (0.0), y2 responds strongly!
        np.testing.assert_allclose(fc_uc[:, 0, :], fc_base[:, 0, :], atol=1e-12)
        np.testing.assert_allclose(fc_uc[:, 1, :], fc_base[:, 1, :], atol=1e-12)
        self.assertGreater(float(np.min(np.abs(fc_uc[:, 2, :] - fc_base[:, 2, :]))), 50.0)
        # u_a & u_b perturbations: y2 strictly invariant (0.0), y0 & y1 respond strongly!
        np.testing.assert_allclose(fc_ua[:, 2, :], fc_base[:, 2, :], atol=1e-12)
        np.testing.assert_allclose(fc_ub[:, 2, :], fc_base[:, 2, :], atol=1e-12)
        self.assertGreater(float(np.min(np.abs(fc_ua[:, 0, :] - fc_base[:, 0, :]))), 50.0)
        self.assertGreater(float(np.min(np.abs(fc_ua[:, 1, :] - fc_base[:, 1, :]))), 50.0)
        self.assertGreater(float(np.min(np.abs(fc_ub[:, 0, :] - fc_base[:, 0, :]))), 50.0)
        self.assertGreater(float(np.min(np.abs(fc_ub[:, 1, :] - fc_base[:, 1, :]))), 50.0)
        # env_x perturbation: all 3 respond!
        for ti in range(3):
            self.assertGreater(float(np.min(np.abs(fc_env[:, ti, :] - fc_base[:, ti, :]))), 50.0)
        # INV-1 zero cross-origin coupling!
        np.testing.assert_allclose(fc_o1[0], fc_base[0], atol=1e-12)

    def test_chronos3_cov_distinct_masks_pack_into_single_batched_pass_with_zero_leakage(self) -> None:
        spec = _make_three_target_spec()
        windows, base_fut, f2p = _make_three_target_arrays(n_items=4, seq_len=20)
        # 3 DISTINCT per-target masks (every target masks a different action -> 3 distinct mask groups!):
        pt_mask_3distinct = {"y0": ["u_a"], "y1": ["u_b"], "y2": ["u_c"]}
        params = {
            "batch_size": 32,
            "history_columns": ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"],
            "future_columns": ["u_a", "u_b", "u_c", "env_x"],
            "masked_future_columns": pt_mask_3distinct,
        }
        pipe = _StrictUnivarOnlyChronosPipe()
        with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
            fc_base, g_base = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params=params,
                future_covariates=base_fut,
                future_to_past_col_map=f2p,
            )

        self.assertEqual(g_base["chronos_mode"], "batched_univar")
        self.assertEqual(g_base["chronos_target_mask_groups"], 3)
        self.assertEqual(g_base["cross_batch_max_diff"], 0.0)
        # ALL 3 distinct-mask targets (3 * 4 = 12 items) packed into ONE SINGLE batched pass
        # (2 independence checks + 1 main call of 12 items = 3 calls instead of 9 -> 3x reduction)!
        self.assertEqual(len(pipe.calls), 3, f"expected 1 packed batch (3 total calls), got {pipe.calls}")
        self.assertEqual(pipe.calls[-1]["n_items"], 12)

        # Verify strict zero-leakage for EACH distinct masked action!
        for ch_idx, masked_ti in ((0, 0), (1, 1), (2, 2)):
            fut_p = base_fut.copy()
            fut_p[:, :, ch_idx] += 500.0
            with mock.patch.object(wm_mod, "_load_chronos", return_value=_StrictUnivarOnlyChronosPipe()):
                fc_p, _ = wm_mod._run_tsfm_batch(
                    "chronos3_cov",
                    windows,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut_p,
                    future_to_past_col_map=f2p,
                )
            # Masked target has EXACT 0.0 change
            np.testing.assert_allclose(
                fc_p[:, masked_ti, :],
                fc_base[:, masked_ti, :],
                atol=1e-12,
                err_msg=f"target {masked_ti} leaked ch {ch_idx}",
            )
            # Unmasked targets respond strongly!
            for other_ti in range(3):
                if other_ti != masked_ti:
                    self.assertGreater(float(np.min(np.abs(fc_p[:, other_ti, :] - fc_base[:, other_ti, :]))), 50.0)

        # Verify univariate-only pipeline cleanly falls back when given same-mask multi-target group
        pipe_fb = _StrictUnivarOnlyChronosPipe()
        with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe_fb):
            fc_fb, g_fb = wm_mod._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params={**params, "masked_future_columns": ["u_c"]},
                future_covariates=base_fut,
                future_to_past_col_map=f2p,
            )
        self.assertEqual(g_fb["chronos_mode"], "batched_univar")
        self.assertIn("chronos_joint_fallback_reason", g_fb)
        self.assertTrue(np.all(np.isfinite(fc_fb)))
        self.assertEqual(pipe_fb.calls[-1]["n_items"], 12)

    def test_chronos_fp16_multivar_rejection_preserves_fp16_and_tirex2_fallback_restores_guard_state(self) -> None:
        """[V47-P2-2] Univariate-only Chronos rejecting 2D target under FP16 never forces FP32 reload;
        multivar fallback restores guard_updated state cleanly on both Chronos and TiRex-2."""

        spec = _make_three_target_spec()
        windows, base_fut, f2p = _make_three_target_arrays(n_items=4, seq_len=20)
        params = {
            "batch_size": 32,
            "history_columns": ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"],
            "future_columns": ["u_a", "u_b", "u_c", "env_x"],
            "masked_future_columns": ["u_c"],
        }

        class _ValueErrorOn2DChronosPipe(_StrictUnivarOnlyChronosPipe):
            def predict_quantiles(self, inputs: list[dict[str, Any]], *, prediction_length: int, **kw: Any):
                for item in inputs:
                    if np.asarray(item["target"]).ndim >= 2:
                        raise ValueError("univariate pipeline rejects 2D multivariate target")
                return super().predict_quantiles(inputs, prediction_length=prediction_length, **kw)

        repo_id = "amazon/chronos-3-small"
        cache_key = f"chronos::{repo_id}::cuda"
        pipe_fp16 = _ValueErrorOn2DChronosPipe()
        load_calls = [0]

        def _fake_load(_repo: str, _dev: str):
            load_calls[0] += 1
            return pipe_fp16

        with (
            mock.patch.dict(wm_mod._MODEL_DTYPE_USED, {cache_key: "float16"}, clear=False),
            mock.patch.object(wm_mod, "_load_chronos", side_effect=_fake_load),
        ):
            wm_mod._CHRONOS_FORCE_FP32_KEYS.discard(cache_key)
            try:
                fc_c, g_c = wm_mod._run_tsfm_batch(
                    "chronos3_cov",
                    windows,
                    spec,
                    device="cuda",
                    params=params,
                    future_covariates=base_fut,
                    future_to_past_col_map=f2p,
                )
                self.assertNotIn(cache_key, wm_mod._CHRONOS_FORCE_FP32_KEYS)
            finally:
                wm_mod._CHRONOS_FORCE_FP32_KEYS.discard(cache_key)

        self.assertEqual(load_calls[0], 1, "Must NOT evict/reload FP32 when 2D multivar raises ValueError")
        self.assertFalse(g_c.get("fp16_fallback_fp32", False))
        self.assertEqual(g_c.get("dtype_used"), "float16")
        self.assertEqual(g_c.get("chronos_mode"), "batched_univar")
        self.assertGreaterEqual(int(g_c.get("batch_size_used") or 0), 2)
        self.assertEqual(g_c.get("cross_batch_max_diff"), 0.0)
        self.assertTrue(np.all(np.isfinite(fc_c)))

        # TiRex-2: partial multivar failure after a first sig-group updated guard_updated_tx must restore
        # guard_updated_tx so univariate fallback sets fresh batch_size_used / cross_batch_max_diff!
        fake_torch = types.SimpleNamespace(from_numpy=lambda a: _FakeTensor(a))

        class _PartialFailMultivarTiRex(_CountingTiRexModel):
            def forecast(self, items: list[Any], *, prediction_length: int, output_type: str = "numpy"):
                first_tgt = (
                    items[0].target.numpy() if hasattr(items[0].target, "numpy") else np.asarray(items[0].target)
                )
                if first_tgt.ndim == 2 and first_tgt.shape[0] >= 2:
                    fcov = getattr(items[0], "future_covariates", None)
                    fcov_arr = (
                        fcov.numpy() if hasattr(fcov, "numpy") else (np.asarray(fcov) if fcov is not None else None)
                    )
                    n_fut = int(fcov_arr.shape[0]) if fcov_arr is not None else 0
                    # Second sig-group (fewer future covariates) raises RuntimeError -> falls back to clean univariate!
                    if n_fut < 3:
                        raise RuntimeError("multivar second sig group unsupported")
                    out = super().forecast(items, prediction_length=prediction_length, output_type=output_type)
                    # Perturb batched call on first sig-group so multivar sets safe_bs=1 & guard_updated_tx=True!
                    if len(items) > 1:
                        out = [np.asarray(arr) + 5.0 for arr in out]
                    return out
                return super().forecast(items, prediction_length=prediction_length, output_type=output_type)

        # Distinct future_covariates channel counts force 2 sig_groups in TiRex-2 multivar loop
        tx_windows = windows.copy()
        tx_windows[2:, :, 6] = np.nan
        tx_fut = base_fut.copy()
        tx_fut[2:, :, 3] = np.nan
        tx_model = _PartialFailMultivarTiRex()
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm_mod, "_load_tirex2", return_value=(tx_model, _FakeTiRexTS)),
        ):
            fc_tx, g_tx = wm_mod._run_tsfm_batch(
                "tirex2",
                tx_windows,
                spec,
                device="cpu",
                params=params,
                future_covariates=tx_fut,
                future_to_past_col_map=f2p,
            )
        self.assertIn("tirex2_joint_fallback_reason", g_tx)
        self.assertEqual(g_tx.get("batch_size_used"), 32)
        self.assertEqual(g_tx.get("cross_batch_max_diff"), 0.0)
        self.assertTrue(np.all(np.isfinite(fc_tx)))

    def test_tirex2_grouped_multivar_and_distinct_mask_cross_target_batching_with_zero_leakage(self) -> None:
        spec = _make_three_target_spec()
        windows, base_fut, f2p = _make_three_target_arrays(n_items=4, seq_len=20)
        fake_torch = types.SimpleNamespace(from_numpy=lambda a: _FakeTensor(a))

        # 1) Greenhouse-like 2-group mask: [y0, y1] mask u_c (joint G=2), [y2] masks u_a, u_b (G=1)!
        pt_mask_2grp = {"y0": ["u_c"], "y1": ["u_c"], "y2": ["u_a", "u_b"]}
        params_2grp = {
            "batch_size": 32,
            "history_columns": ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"],
            "future_columns": ["u_a", "u_b", "u_c", "env_x"],
            "masked_future_columns": pt_mask_2grp,
        }
        tx_model = _CountingTiRexModel()
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm_mod, "_load_tirex2", return_value=(tx_model, _FakeTiRexTS)),
        ):
            fc_base, g_base = wm_mod._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=params_2grp,
                future_covariates=base_fut,
                future_to_past_col_map=f2p,
            )
            base_tx_calls = list(tx_model.calls)
            fut_uc = base_fut.copy()
            fut_uc[:, :, 2] += 500.0
            fc_uc, _ = wm_mod._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=params_2grp,
                future_covariates=fut_uc,
                future_to_past_col_map=f2p,
            )
            fut_ua = base_fut.copy()
            fut_ua[:, :, 0] += 500.0
            fc_ua, _ = wm_mod._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=params_2grp,
                future_covariates=fut_ua,
                future_to_past_col_map=f2p,
            )

        self.assertEqual(g_base["tirex2_mode"], "grouped_multivar")
        self.assertEqual(g_base["tirex2_mask_groups"], 2)
        self.assertEqual(g_base["cross_batch_max_diff"], 0.0)
        # Only 2 main passes (G=2 + G=1) instead of 3!
        main_tx = [c for c in base_tx_calls if c["n_items"] == 4]
        self.assertEqual(len(main_tx), 2, f"expected 2 main TiRex passes (G=2 + G=1), got {base_tx_calls}")
        self.assertEqual(sorted(c["n_targets_g"] for c in main_tx), [1, 2])
        # Zero leakage verified!
        np.testing.assert_allclose(fc_uc[:, 0, :], fc_base[:, 0, :], atol=1e-12)
        np.testing.assert_allclose(fc_uc[:, 1, :], fc_base[:, 1, :], atol=1e-12)
        self.assertGreater(float(np.min(np.abs(fc_uc[:, 2, :] - fc_base[:, 2, :]))), 50.0)
        np.testing.assert_allclose(fc_ua[:, 2, :], fc_base[:, 2, :], atol=1e-12)
        self.assertGreater(float(np.min(np.abs(fc_ua[:, 0, :] - fc_base[:, 0, :]))), 50.0)
        self.assertGreater(float(np.min(np.abs(fc_ua[:, 1, :] - fc_base[:, 1, :]))), 50.0)

        # 2) 3 distinct symmetric masks -> ALL 3 targets pack into ONE SINGLE batched model.forecast pass!
        params_3dist = {**params_2grp, "masked_future_columns": {"y0": ["u_a"], "y1": ["u_b"], "y2": ["u_c"]}}
        tx_dist = _CountingTiRexModel()
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm_mod, "_load_tirex2", return_value=(tx_dist, _FakeTiRexTS)),
        ):
            fc_d0, g_d0 = wm_mod._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=params_3dist,
                future_covariates=base_fut,
                future_to_past_col_map=f2p,
            )
            dist_tx_calls = list(tx_dist.calls)
            fut_ub = base_fut.copy()
            fut_ub[:, :, 1] += 500.0
            fc_dub, _ = wm_mod._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=params_3dist,
                future_covariates=fut_ub,
                future_to_past_col_map=f2p,
            )
        self.assertEqual(g_d0["tirex2_mode"], "per_target_cov")
        # 2 independence checks + 1 main call with ALL 12 items (3 targets x 4 origins) -> 3x fewer passes!
        self.assertEqual(len(dist_tx_calls), 3, f"expected 1 packed TiRex batch (3 calls), got {dist_tx_calls}")
        self.assertEqual(dist_tx_calls[-1]["n_items"], 12)
        np.testing.assert_allclose(fc_dub[:, 1, :], fc_d0[:, 1, :], atol=1e-12)
        self.assertGreater(float(np.min(np.abs(fc_dub[:, 0, :] - fc_d0[:, 0, :]))), 50.0)
        self.assertGreater(float(np.min(np.abs(fc_dub[:, 2, :] - fc_d0[:, 2, :]))), 50.0)

    def test_chronos_bolt_packs_all_targets_into_single_pass(self) -> None:
        spec = _make_three_target_spec()
        windows, _base_fut, _f2p = _make_three_target_arrays(n_items=4, seq_len=20)
        bolt_calls: list[int] = []

        class _CountingBoltPipe:
            def predict_quantiles(self, *, context: Any, prediction_length: int, quantile_levels: list[float]):
                b = len(context)
                bolt_calls.append(b)
                vals = np.array([float(np.nanmean(c)) for c in context], dtype=np.float64)
                q = np.broadcast_to(vals[:, None, None], (b, prediction_length, len(quantile_levels))).copy()
                m = np.broadcast_to(vals[:, None], (b, prediction_length)).copy()
                return q, m

        with mock.patch.object(wm_mod, "_load_chronos", return_value=_CountingBoltPipe()):
            fc, ginfo = wm_mod._run_tsfm_batch(
                "chronos_bolt", windows, spec, device="cpu", params={"batch_size": 32}
            )
        self.assertEqual(fc.shape, (4, 3, 2))
        self.assertEqual(ginfo["cross_batch_max_diff"], 0.0)
        # 2 independence checks (size 2) + 1 main call with all 12 items (3 targets x 4 origins)!
        self.assertEqual(bolt_calls, [2, 2, 12])

    def test_core_purity_and_zero_domain_patch_smells(self) -> None:
        from scripts.build_colab_release import validate_core_purity

        self.assertEqual(validate_core_purity(REPO_ROOT), [])
        for rel in (
            "src/ecogym/episodes/models/broker.py",
            "src/ecogym/episodes/models/worker_main.py",
            "src/ecogym/episodes/judge.py",
        ):
            src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            smells = analyze_patch_smells(src_text, path=rel)
            hard_smells = [s for s in smells if s.kind in ("schema_fingerprint", "domain_token")]
            self.assertEqual(hard_smells, [], f"unexpected domain smells in {rel}: {hard_smells}")


if __name__ == "__main__":
    unittest.main()
