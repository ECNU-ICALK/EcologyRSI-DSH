"""V46 WS-7 tests for RC-15 (holdout unified dispatch concurrency) and RC-17 (Mode B GPU cap & speedup guard).

Covers:
1. RC-15 (NEW-JIE-1):
   - ``verify_holdout`` routes through unified ``resolve_dispatch_concurrency`` (hardware cap +
     ledger slow-wait seeding + live gateway AIMD/slow-stream state) with adaptive sliding-window
     submission, never firing an uncontrolled raw-``c`` thundering herd onto slow providers.
   - Fresh-process ledger seeding via ``recent_run_excess_slow_wait_seconds`` (handling fast-track
     rounds with slow evolvers, recovery when latest round is fast, and prior slow holdout attempts).
   - Dynamic mid-holdout AIMD throttling when 429 pressure begins during Wave 1.
   - Hardware & Mode B GPU tier caps (T4/L4) and ``ECOGYM_FORCE_CONCURRENCY=1`` interaction.
   - Full preservation of quota circuit breaker, scored-slot protection, ``FutureCancelledError``,
     and pre-cancelled ``Cancelled`` handling.
2. RC-17 (NEW-JIE-3):
   - (a) ``_fast_track_templates`` caps Mode B GPU fast-track concurrency to broker GPU worker
     capacity (``ECOGYM_MAX_GPU_JOBS`` / broker pool / ``gpu_governor().capacity``), preventing
     8-task cold GPU stampedes onto 2-worker GPUs while leaving Mode A CPU parallelism unaffected.
   - (b) ``_estimate_deterministic_runtime_speedup`` & ``_is_verified_runtime_speedup`` exclude
     ``warmup_wait_seconds`` from execution time (fail-closed if <= 0) and reject asymmetric
     cold-vs-warm ``model_cache_misses`` comparisons in both directions so neither bogus slowdowns
     nor fake cold-incumbent-vs-warm-candidate ``pareto_speedup`` adoptions occur.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import gateway as gw_mod
from ecogym.episodes.agent import Cancelled
from ecogym.episodes.gateway import _UpstreamLimiter, effective_dispatch_concurrency
from ecogym.episodes.governor import configure_gpu_limit, cpu_model_governor, gpu_governor
from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, save_predictions
from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution import loop as loop_mod
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    Snapshot,
    _effective_runtime_seconds,
    _entries_have_cache_miss_asymmetry,
    _fast_track_worker_limit,
    _is_verified_runtime_speedup,
    recent_run_excess_slow_wait_seconds,
    resolve_dispatch_concurrency,
)
from ecogym.evolution.verify import _resolve_holdout_dispatch_concurrency
from ecogym.harness import Harness
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_eval(bench, target_skill: float) -> Evaluation:
    stage = bench.stage(SCORED_STAGE)
    obs = stage.observed
    base = stage.baseline
    pred = obs + (base - obs) * max(0.05, 1.0 - float(target_skill))
    return Evaluation(Genome("m", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))


def _make_minimal_harness(root: Path, name: str = "seed_h") -> Harness:
    hdir = root / name
    (hdir / "template").mkdir(parents=True, exist_ok=True)
    (hdir / "memory").mkdir(parents=True, exist_ok=True)
    (hdir / "template" / "predictor.py").write_text(
        "class Predictor:\n"
        "    def fit(self, history, spec):\n"
        "        return self\n"
        "    def predict(self, history, future, spec):\n"
        "        return {}\n",
        encoding="utf-8",
    )
    (hdir / "instructions.md").write_text("# Instructions\n", encoding="utf-8")
    (hdir / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (hdir / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name}"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(hdir)


def _cpu_hw(cpus: int = 8, ram_gb: float = 51.0) -> dict:
    return {
        "device": "cpu",
        "gpu_name": None,
        "cuda_sm": None,
        "vram_gb": None,
        "bf16_supported": False,
        "gpu_tier": "cpu",
        "tier_rank": 0,
        "recommended_max_gpu_jobs": 0,
        "cpu_count": cpus,
        "ram_gb": ram_gb,
    }


def _gpu_hw(name: str, sm: str, vram_gb: float, *, cpus: int = 12, ram_gb: float = 53.0) -> dict:
    major, minor = (int(p) for p in sm.split("."))
    return {
        "device": "cuda",
        "gpu_name": name,
        "cuda_sm": sm,
        "cuda_sm_major": major,
        "cuda_sm_minor": minor,
        "vram_gb": vram_gb,
        "bf16_supported": major >= 8,
        "cpu_count": cpus,
        "ram_gb": ram_gb,
    }


class TestV46WS7RC15HoldoutDispatchConcurrency(unittest.TestCase):
    """RC-15 (NEW-JIE-1): unified dispatch concurrency control for verify_holdout."""

    def _make_holdout_fixture(
        self,
        root: Path,
        *,
        run_id: str = "evo:ho_rc15",
        concurrency: int = 16,
        repeats: int = 4,
        model_tools_enabled: bool = False,
        rounds: list[dict] | None = None,
    ):
        h0 = synthetic_task(id="syn.rc15_h0@1", dataset="dh")
        h1 = synthetic_task(id="syn.rc15_h1@1", dataset="dh")
        b0 = synthetic_bench(task=h0, frame=synthetic_frame(days=90, seed=101))
        b1 = synthetic_bench(task=h1, frame=synthetic_frame(days=90, seed=102))
        benches_map = {h0.id: b0, h1.id: b1}
        suite = SimpleNamespace(
            id="syn.rc15_suite@1",
            digest="sdig_rc15",
            train=(),
            holdout=(h0.id, h1.id),
            tasks=lambda kind="train": [h0, h1] if kind == "holdout" else [],
            gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        cfg = EvolveConfig(
            suite=suite.id,
            generations=1,
            minutes=5.0,
            repeats=repeats,
            retries=1,
            concurrency=concurrency,
            model_tools_enabled=model_tools_enabled,
        )
        lp = root / "ledger.sqlite3"
        with Ledger(lp) as db:
            db.append(run_id, "evolve_started", {
                "seed": {"digest": "d_seed"},
                "suite": {"id": suite.id, "digest": suite.digest, "train": [], "holdout": [h0.id, h1.id]},
                "config": cfg.to_dict(),
            })
            for rd in (rounds or ()):
                gen = int(rd.get("generation", 1))
                db.append(run_id, "round_started", {"generation": gen, "incumbent": "d_seed"})
                for ev in rd.get("evolvers") or ():
                    db.append(run_id, "evolver_finished", {"generation": gen, **ev})
                if rd.get("episodes"):
                    db.append(run_id, "episodes_finished", {"generation": gen, "episodes": list(rd["episodes"])})
                db.append(run_id, "round_finished", {
                    "generation": gen,
                    "incumbent": "d_fin",
                    "adopted": None,
                })
            db.append(run_id, "evolve_finished", {"final": "d_fin"})
        return lp, suite, benches_map, cfg

    def test_recent_run_excess_slow_wait_handles_fast_track_recovery_and_prior_attempts(self) -> None:
        # 1) Fast-track round with slow evolvers (reproduces slow-endpoint G10 before holdout)
        view_slow = {
            "rounds": [
                {
                    "generation": 9,
                    "finished": True,
                    "evolver": {"status": "finished", "excess_slow_wait_seconds": 400.0},
                    "episodes": [{"episode": "fast:g9", "fast_track": True, "seconds": 12.0}],
                },
                {
                    "generation": 10,
                    "finished": True,
                    "beam_evolvers": [
                        {"status": "finished", "excess_slow_wait_seconds": 600.0},
                        {"status": "finished", "excess_slow_wait_seconds": 1200.0},
                    ],
                    "episodes": [
                        {"episode": "fast:g10_a", "fast_track": True, "seconds": 10.0},
                        {"episode": "fast:g10_b", "fast_track": True, "seconds": 10.0},
                    ],
                },
            ]
        }
        self.assertAlmostEqual(recent_run_excess_slow_wait_seconds(view_slow), 900.0, places=1)

        # 2) Latest round recovered to healthy/fast (0s slow wait) -> returns None (no stale G0 throttle!)
        view_recovered = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "episodes": [{"episode": "ep:g0_0", "status": "finished", "excess_slow_wait_seconds": 800.0}],
                },
                {
                    "generation": 1,
                    "finished": True,
                    "beam_evolvers": [
                        {"status": "finished"},
                        {"status": "finished"},
                    ],
                    "episodes": [{"episode": "fast:g1_a", "fast_track": True, "seconds": 8.0}],
                },
            ]
        }
        self.assertIsNone(recent_run_excess_slow_wait_seconds(view_recovered))

        # 3) Resumed holdout with prior slow holdout attempts seeds slow wait even when view has empty rounds
        prior_attempts = {
            "k1": [{"status": "infra_failed", "finished": {"stats": {"excess_slow_wait_seconds": 720.0}}}],
            "k2": [{"status": "infra_failed", "finished": {"stats": {"excess_slow_wait_seconds": 840.0}}}],
        }
        self.assertAlmostEqual(
            recent_run_excess_slow_wait_seconds({"rounds": []}, attempts=prior_attempts),
            780.0,
            places=1,
        )

    def test_verify_holdout_respects_live_gateway_slow_wait_and_aimd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp, suite, benches_map, _cfg = self._make_holdout_fixture(
                root, run_id="evo:ho_live_gw", concurrency=16, repeats=4
            )
            fake_lim = _UpstreamLimiter(max_inflight=16, rate_limit_min_inflight=2, backoff_cooldown=0.0)
            fake_lim.record_slow_wait(750.0)
            # With c=16 and 750s slow wait: floor(16 / (1 + 0.5 * 750/180)) = floor(16 / 3.0833) = 5
            expected_cap = effective_dispatch_concurrency(16, excess_slow_wait_seconds=750.0)
            self.assertEqual(expected_cap, 5)

            active = 0
            max_active = 0
            total_calls = 0
            lock = threading.Lock()

            def _slow_mock_ep(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                nonlocal active, max_active, total_calls
                with lock:
                    active += 1
                    total_calls += 1
                    call_id = total_calls
                    if active > max_active:
                        max_active = active
                time.sleep(0.04)
                ev = _make_eval(bench, 0.35 if ep_cfg.harness == "d_fin" else 0.25)
                npz = root / f"ep_{call_id}.npz"
                save_predictions(npz, bench, ev)
                p_dig = file_digest(npz)
                with lock:
                    active -= 1
                return {
                    "episode": f"ep:gw_{call_id}",
                    "status": "finished",
                    "score": 0.35 if ep_cfg.harness == "d_fin" else 0.25,
                    "predictions": str(npz),
                    "scored": {
                        "status": "ok",
                        "score": 0.35 if ep_cfg.harness == "d_fin" else 0.25,
                        "predictions_digest": p_dig,
                        "judge_protocol": JUDGE_PROTOCOL,
                    },
                }

            with (
                patch.dict(gw_mod._UPSTREAM_LIMITERS, {("slow", "host", 443, "/"): fake_lim}, clear=True),
                patch.object(loop_mod, "detect_runtime_hardware", return_value=_cpu_hw(8, 51.0)),
                patch.object(verify_mod, "HOLDOUT_STAGGER_SECONDS", 0.0),
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", side_effect=lambda tid: benches_map[tid].task),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_slow_mock_ep),
            ):
                body = verify_mod.verify_holdout(lp, "evo:ho_live_gw", concurrency=16, repeats=4)

            self.assertTrue(body["complete"])
            self.assertEqual(total_calls, 16)
            self.assertLessEqual(max_active, expected_cap)
            self.assertGreaterEqual(max_active, 2)

    def test_verify_holdout_seeds_slow_wait_from_ledger_in_fresh_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp, suite, benches_map, _cfg = self._make_holdout_fixture(
                root,
                run_id="evo:ho_ledger_seed",
                concurrency=16,
                repeats=4,
                rounds=[
                    {
                        "generation": 10,
                        "evolvers": [
                            {"beam_branch": 0, "status": "finished", "excess_slow_wait_seconds": 900.0},
                            {"beam_branch": 1, "status": "finished", "excess_slow_wait_seconds": 1300.0},
                        ],
                        "episodes": [{"episode": "fast:g10_0", "fast_track": True, "seconds": 15.0}],
                    }
                ],
            )
            # Fresh process: _UPSTREAM_LIMITERS is EMPTY! Ledger median = 1100.0s -> scale = 0.25 -> 4 workers!
            expected_cap = effective_dispatch_concurrency(16, excess_slow_wait_seconds=1100.0)
            self.assertEqual(expected_cap, 4)

            active = 0
            max_active = 0
            calls = 0
            lock = threading.Lock()

            def _mock_ep(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                nonlocal active, max_active, calls
                with lock:
                    active += 1
                    calls += 1
                    cid = calls
                    if active > max_active:
                        max_active = active
                time.sleep(0.03)
                ev = _make_eval(bench, 0.30)
                npz = root / f"fresh_{cid}.npz"
                save_predictions(npz, bench, ev)
                p_dig = file_digest(npz)
                with lock:
                    active -= 1
                return {
                    "episode": f"ep:fresh_{cid}",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": str(npz),
                    "scored": {
                        "status": "ok",
                        "score": 0.30,
                        "predictions_digest": p_dig,
                        "judge_protocol": JUDGE_PROTOCOL,
                    },
                }

            with (
                patch.dict(gw_mod._UPSTREAM_LIMITERS, {}, clear=True),
                patch.object(loop_mod, "detect_runtime_hardware", return_value=_cpu_hw(8, 51.0)),
                patch.object(verify_mod, "HOLDOUT_STAGGER_SECONDS", 0.0),
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", side_effect=lambda tid: benches_map[tid].task),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_mock_ep),
            ):
                body = verify_mod.verify_holdout(lp, "evo:ho_ledger_seed", concurrency=16, repeats=4)

            self.assertTrue(body["complete"])
            self.assertEqual(calls, 16)
            self.assertLessEqual(max_active, expected_cap)
            self.assertLess(max_active, 16)

    def test_verify_holdout_dynamically_throttles_subsequent_waves_on_mid_run_429_aimd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp, suite, benches_map, _cfg = self._make_holdout_fixture(
                root, run_id="evo:ho_mid_aimd", concurrency=8, repeats=4
            )
            fake_lim = _UpstreamLimiter(max_inflight=8, rate_limit_min_inflight=2, backoff_cooldown=0.0)
            phase_lock = threading.Lock()
            active = 0
            started = 0
            post_throttle_max_active = 0
            throttled = threading.Event()
            wave1_entered = threading.Event()

            def _mock_ep(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                nonlocal active, started, post_throttle_max_active
                with phase_lock:
                    active += 1
                    started += 1
                    idx = started
                    is_post = throttled.is_set()
                    if is_post and idx > 8 and active > post_throttle_max_active:
                        post_throttle_max_active = active
                    if idx >= 8:
                        wave1_entered.set()
                if idx <= 8:
                    wave1_entered.wait(timeout=2.0)
                    if idx == 1:
                        # Inject sustained 429 burst to drive AIMD effective_limit down to 2 (dispatch cap = 3)
                        for _ in range(10):
                            fake_lim.release(ok=False, status_code=429, rate_limited=True)
                        throttled.set()
                    # Stagger wave-1 exits so post-throttle refill happens cleanly after AIMD drop
                    time.sleep(0.02 + (0.015 * (idx % 4)))
                else:
                    time.sleep(0.04)
                ev = _make_eval(bench, 0.30)
                npz = root / f"mid_{idx}.npz"
                save_predictions(npz, bench, ev)
                p_dig = file_digest(npz)
                with phase_lock:
                    active -= 1
                return {
                    "episode": f"ep:mid_{idx}",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": str(npz),
                    "scored": {
                        "status": "ok",
                        "score": 0.30,
                        "predictions_digest": p_dig,
                        "judge_protocol": JUDGE_PROTOCOL,
                    },
                }

            with (
                patch.dict(gw_mod._UPSTREAM_LIMITERS, {("mid", "host", 443, "/"): fake_lim}, clear=True),
                patch.object(loop_mod, "detect_runtime_hardware", return_value=_cpu_hw(8, 51.0)),
                patch.object(verify_mod, "HOLDOUT_STAGGER_SECONDS", 0.0),
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", side_effect=lambda tid: benches_map[tid].task),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_mock_ep),
            ):
                body = verify_mod.verify_holdout(lp, "evo:ho_mid_aimd", concurrency=8, repeats=4)
                post_aimd_limit = effective_dispatch_concurrency(8)

            self.assertTrue(body["complete"])
            self.assertEqual(started, 16)
            self.assertTrue(throttled.is_set())
            self.assertEqual(post_aimd_limit, 3)
            self.assertLessEqual(post_throttle_max_active, 3)

    def test_hardware_and_mode_b_gpu_caps_in_resolve_dispatch_concurrency(self) -> None:
        cfg_mb = EvolveConfig(suite="syn@1", concurrency=16, model_tools_enabled=True)
        t4_hw = _gpu_hw("Tesla T4", "7.5", 15.0, cpus=4, ram_gb=15.0)
        l4_hw = _gpu_hw("NVIDIA L4", "8.9", 22.5, cpus=12, ram_gb=53.0)
        with (
            patch.dict(gw_mod._UPSTREAM_LIMITERS, {}, clear=True),
            patch.dict(os.environ, {"ECOGYM_FORCE_CONCURRENCY": ""}, clear=False),
        ):
            self.assertEqual(
                _resolve_holdout_dispatch_concurrency(cfg_mb, None, concurrency=16, hardware=t4_hw),
                4,
            )
            self.assertEqual(
                _resolve_holdout_dispatch_concurrency(cfg_mb, None, concurrency=16, hardware=l4_hw),
                8,
            )
            # Slow-stream pressure compounds cleanly on top of Mode B L4 cap (8 -> 3 at 600s)
            self.assertEqual(
                _resolve_holdout_dispatch_concurrency(
                    cfg_mb, None, concurrency=16, hardware=l4_hw, excess_slow_wait_seconds=600.0
                ),
                effective_dispatch_concurrency(8, excess_slow_wait_seconds=600.0),
            )
        # ECOGYM_FORCE_CONCURRENCY=1 overrides static hardware cap, yet STILL obeys slow-stream pacing!
        with (
            patch.dict(gw_mod._UPSTREAM_LIMITERS, {}, clear=True),
            patch.dict(os.environ, {"ECOGYM_FORCE_CONCURRENCY": "1"}, clear=False),
        ):
            self.assertEqual(
                resolve_dispatch_concurrency(16, config=cfg_mb, hardware=t4_hw),
                16,
            )
            self.assertEqual(
                resolve_dispatch_concurrency(16, config=cfg_mb, hardware=t4_hw, excess_slow_wait_seconds=900.0),
                effective_dispatch_concurrency(16, excess_slow_wait_seconds=900.0),
            )

    def test_verify_holdout_pre_cancelled_event_raises_cancelled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp, suite, benches_map, _cfg = self._make_holdout_fixture(
                root, run_id="evo:ho_precancel", concurrency=4, repeats=1
            )
            cancel = threading.Event()
            cancel.set()
            called = 0

            def _should_not_run(*_a, **_kw):
                nonlocal called
                called += 1
                return {}

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_should_not_run),
                self.assertRaises(Cancelled),
            ):
                verify_mod.verify_holdout(lp, "evo:ho_precancel", concurrency=4, cancel=cancel)
            self.assertEqual(called, 0)

    def test_verify_holdout_quota_breaker_with_adaptive_pool_aborts_unsubmitted_and_preserves_scored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp, suite, benches_map, _cfg = self._make_holdout_fixture(
                root, run_id="evo:ho_qb_adapt", concurrency=8, repeats=4
            )
            fake_lim = _UpstreamLimiter(max_inflight=8, rate_limit_min_inflight=2, backoff_cooldown=0.0)
            fake_lim.record_slow_wait(750.0)  # paces 8 -> 2..3
            lock = threading.Lock()
            started = 0
            first_done = threading.Event()

            def _mock_ep(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                nonlocal started
                with lock:
                    started += 1
                    idx = started
                if idx == 1:
                    ev = _make_eval(bench, 0.34)
                    npz = root / "qb_ok.npz"
                    save_predictions(npz, bench, ev)
                    p_dig = file_digest(npz)
                    first_done.set()
                    return {
                        "episode": "ep:qb_ok",
                        "status": "finished",
                        "score": 0.34,
                        "predictions": str(npz),
                        "scored": {
                            "status": "ok",
                            "score": 0.34,
                            "predictions_digest": p_dig,
                            "judge_protocol": JUDGE_PROTOCOL,
                        },
                    }
                first_done.wait(timeout=3.0)
                return {
                    "episode": f"ep:qb_429_{idx}",
                    "status": "infra_failed",
                    "score": None,
                    "predictions": None,
                    "quota_exhausted": True,
                    "upstream_error": "429: Not enough balance (quota_exceeded)",
                    "scored": {},
                }

            with (
                patch.dict(gw_mod._UPSTREAM_LIMITERS, {("qb", "host", 443, "/"): fake_lim}, clear=True),
                patch.object(loop_mod, "detect_runtime_hardware", return_value=_cpu_hw(8, 51.0)),
                patch.object(verify_mod, "HOLDOUT_STAGGER_SECONDS", 0.0),
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_mock_ep),
            ):
                body = verify_mod.verify_holdout(lp, "evo:ho_qb_adapt", concurrency=8, repeats=4)

            self.assertFalse(body["complete"])
            self.assertTrue(body.get("quota_exhausted"))
            self.assertEqual(body.get("aborted_reason"), "quota_exhausted")
            # Paced down to <=3 workers AND aborted on job #2 -> far fewer than 16 episodes ever started!
            self.assertLessEqual(started, 4)
            # First scored slot preserved intact regardless of thread launch ordering
            first_task = next(iter(benches_map))
            first_task_rec = body["versions"]["seed"]["episodes"][first_task]
            self.assertEqual(first_task_rec["episode"], "ep:qb_ok")
            self.assertTrue(any(r["episode"] == "ep:qb_ok" for r in first_task_rec["replicates"]))
            self.assertTrue(all(m["reason"] == "quota_exhausted" for m in body["missing"]))


class TestV46WS7RC17FastTrackGpuCapAndSpeedupGuard(unittest.TestCase):
    """RC-17 (NEW-JIE-3): Mode B GPU fast-track concurrency cap & warmup-wait/cache-miss speedup guards."""

    def test_fast_track_worker_limit_caps_mode_b_and_preserves_mode_a(self) -> None:
        orig_gpu = gpu_governor().capacity
        orig_cpu = cpu_model_governor().capacity
        try:
            # Mode A (model_context=None): full CPU concurrency preserved
            self.assertEqual(_fast_track_worker_limit(16, 16, model_context=None), 16)
            self.assertEqual(_fast_track_worker_limit(16, 6, model_context=None), 6)

            ctx_gpu = ModelToolsContext(config=ModelToolsConfig(model_tools_enabled=True, model_device="auto"))
            ctx_cpu = ModelToolsContext(config=ModelToolsConfig(model_tools_enabled=True, model_device="cpu"))

            # Mode B with gpu_governor capacity=2 caps c=8 -> 2 (exact L4 profile)
            with patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": ""}, clear=False):
                configure_gpu_limit(2)
                self.assertEqual(_fast_track_worker_limit(8, 8, model_context=ctx_gpu), 2)
                configure_gpu_limit(1)
                self.assertEqual(_fast_track_worker_limit(8, 8, model_context=ctx_gpu), 1)

            # Explicit ECOGYM_MAX_GPU_JOBS overrides governor default
            with patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": "3"}, clear=False):
                self.assertEqual(_fast_track_worker_limit(12, 8, model_context=ctx_gpu), 3)

            # Broker pool capacity is honored when ECOGYM_MAX_GPU_JOBS is unset
            ctx_broker = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_device="cuda"),
                broker=SimpleNamespace(_gpu_pool=SimpleNamespace(max_workers=2)),
            )
            with patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": ""}, clear=False):
                self.assertEqual(_fast_track_worker_limit(8, 8, model_context=ctx_broker), 2)

            # Explicit model_device="cpu" uses CPU model capacity
            with patch.dict(os.environ, {"ECOGYM_MAX_CPU_MODEL_JOBS": "3"}, clear=False):
                self.assertEqual(_fast_track_worker_limit(12, 8, model_context=ctx_cpu), 3)
        finally:
            gpu_governor().configure(orig_gpu)
            cpu_model_governor().configure(orig_cpu)

    def test_fast_track_templates_caps_live_concurrency_in_mode_b_only(self) -> None:
        orig_gpu = gpu_governor().capacity
        try:
            tasks = [synthetic_task(id=f"syn.ft_t{i}@1", dataset="dft") for i in range(8)]
            benches = {
                t.id: synthetic_bench(task=t, frame=synthetic_frame(days=90, seed=200 + i))
                for i, t in enumerate(tasks)
            }
            suite = SimpleNamespace(
                id="syn.ft_suite@1",
                title="syn.ft_suite@1",
                digest="sdig_ft",
                train=tuple(t.id for t in tasks),
                holdout=(),
                tasks=lambda kind="train": tasks if kind == "train" else [],
                gates=SuiteGates(min_delta=0.005, confidence=0.95),
            )
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                h = _make_minimal_harness(root, "ft_h")
                snap = Snapshot(until=0, guidance={t.id: "" for t in tasks})

                def _run_ft(mode_b: bool) -> int:
                    cfg = EvolveConfig(
                        suite=suite.id,
                        generations=1,
                        concurrency=8,
                        model_tools_enabled=mode_b,
                        model_device="auto",
                    )
                    lp = root / f"ledger_{'mb' if mode_b else 'ma'}.sqlite3"
                    with patch.object(loop_mod, "suite_spec", return_value=suite):
                        evo = Evolution(cfg, lp)
                    evo.benches = benches

                    active = 0
                    max_active = 0
                    lock = threading.Lock()
                    entered_three = threading.Event()

                    def _fake_judge_steady(bench, program_dir, stage, runtime, **_kw):
                        nonlocal active, max_active
                        with lock:
                            active += 1
                            if active > max_active:
                                max_active = active
                            if active >= 3:
                                entered_three.set()
                        if not mode_b:
                            entered_three.wait(timeout=0.4)
                        time.sleep(0.05)
                        ev = _make_eval(bench, 0.25)
                        rep = {
                            "status": "ok",
                            "score": 0.25,
                            "seconds": 1.0,
                            "cells": [{"cell": "y0@1", "skill": 0.25}],
                        }
                        with lock:
                            active -= 1
                        return rep, ev

                    fake_ctx = (
                        ModelToolsContext(config=ModelToolsConfig(model_tools_enabled=True, model_device="auto"))
                        if mode_b
                        else None
                    )
                    with (
                        patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": ""}, clear=False),
                        patch.object(loop_mod, "discover_runtime", return_value=SimpleNamespace()),
                        patch.object(loop_mod, "judge_steady", side_effect=_fake_judge_steady),
                        patch.object(evo, "_ensure_model_context", return_value=fake_ctx),
                    ):
                        entries = evo._fast_track_templates(
                            "evo:ft_cap", 1, [(h, "candidate", "a")], snap, "plan_ft_12345678", notify=False
                        )
                    self.assertEqual(len(entries), 8)
                    self.assertTrue(all(e["status"] == "finished" for e in entries))
                    return max_active

                gpu_governor().configure(2)
                mode_b_peak = _run_ft(mode_b=True)
                mode_a_peak = _run_ft(mode_b=False)

                # Mode B strictly bounded to GPU broker capacity (2), never stampeding 8 cold tasks!
                self.assertLessEqual(mode_b_peak, 2)
                # Mode A CPU fast-track keeps full parallelism (> 2 concurrent workers)
                self.assertGreater(mode_a_peak, 2)
        finally:
            gpu_governor().configure(orig_gpu)

    def test_speedup_ratio_excludes_warmup_wait_seconds_and_fails_closed(self) -> None:
        t0 = synthetic_task(id="syn.spd0@1", dataset="ds")
        b0 = synthetic_bench(task=t0, frame=synthetic_frame(days=90, seed=301))
        ev_inc = _make_eval(b0, 0.30)
        ev_cand = _make_eval(b0, 0.30)
        pairs = [TaskPair(t0.id, (ev_cand,), (ev_inc,), group="ds")]

        # 1) Candidate waited 99.8s on warmup lock (active execution 2.2s vs incumbent 2.2s) -> ratio 1.0 (not 0.0216!)
        spd1, inc1 = Evolution._estimate_deterministic_runtime_speedup(
            pairs,
            {t0.id: [{"seconds": 102.0, "warmup_wait_seconds": 99.8, "model_cache_misses": 0}]},
            {t0.id: [{"seconds": 2.2, "model_cache_misses": 0}]},
            pair_det=True,
        )
        self.assertAlmostEqual(spd1, 1.0, places=4)
        self.assertAlmostEqual(inc1, 2.2, places=3)

        # 2) Incumbent waited 99.8s on warmup lock (active 2.2s vs candidate 2.2s) -> ratio 1.0 (NOT fake 46.36x!)
        spd2, inc2 = Evolution._estimate_deterministic_runtime_speedup(
            pairs,
            {t0.id: [{"seconds": 2.2, "model_cache_misses": 0}]},
            {t0.id: [{"seconds": 102.0, "warmup_wait_seconds": 99.8, "model_cache_misses": 0}]},
            pair_det=True,
        )
        self.assertAlmostEqual(spd2, 1.0, places=4)
        self.assertAlmostEqual(inc2, 2.2, places=3)

        # 3) Genuine 4x speedup after subtracting warmup_wait_seconds on both sides
        spd3, inc3 = Evolution._estimate_deterministic_runtime_speedup(
            pairs,
            {t0.id: [{"seconds": 22.0, "warmup_wait_seconds": 20.0, "model_cache_misses": 0}]},
            {t0.id: [{"seconds": 48.0, "warmup_wait_seconds": 40.0, "model_cache_misses": 0}]},
            pair_det=True,
        )
        self.assertAlmostEqual(spd3, 4.0, places=4)
        self.assertAlmostEqual(inc3, 8.0, places=3)

        # 4) Fail closed when warmup_wait_seconds >= seconds (zero effective compute)
        self.assertIsNone(_effective_runtime_seconds({"seconds": 50.0, "warmup_wait_seconds": 50.0}))
        spd4, inc4 = Evolution._estimate_deterministic_runtime_speedup(
            pairs,
            {t0.id: [{"seconds": 50.0, "warmup_wait_seconds": 50.0}]},
            {t0.id: [{"seconds": 10.0}]},
            pair_det=True,
        )
        self.assertIsNone(spd4)
        self.assertIsNone(inc4)

        # 5) Nested stats fallback works cleanly
        self.assertAlmostEqual(
            _effective_runtime_seconds({"seconds": 12.5, "stats": {"warmup_wait_seconds": 10.0}}),
            2.5,
            places=3,
        )

    def test_speedup_ratio_blocks_cold_vs_warm_asymmetry_and_prevents_fake_pareto_speedup(self) -> None:
        tasks = [synthetic_task(id=f"syn.cw{i}@1", dataset="dcw") for i in range(4)]
        benches = {
            t.id: synthetic_bench(task=t, frame=synthetic_frame(days=90, seed=400 + i))
            for i, t in enumerate(tasks)
        }
        pairs = []
        for t in tasks:
            ev = _make_eval(benches[t.id], 0.35)
            pairs.append(TaskPair(t.id, (ev,), (ev,), group="dcw"))

        # (A) Cold candidate (misses=1, 40s) vs warm incumbent (misses=0, 1.2s): blocked -> (None, None)
        own_cold = {t.id: [{"seconds": 40.0, "model_cache_misses": 1}] for t in tasks}
        inc_warm = {t.id: [{"seconds": 1.2, "model_cache_misses": 0}] for t in tasks}
        spd_a, rt_a = Evolution._estimate_deterministic_runtime_speedup(pairs, own_cold, inc_warm, pair_det=True)
        self.assertIsNone(spd_a)
        self.assertIsNone(rt_a)

        # (B) Cold incumbent (misses=1, 45s) vs warm candidate (misses=0, 1.0s):
        #     blocked -> (None, None) AND compare_suite MUST NOT adopt fake pareto_speedup!
        own_warm = {t.id: [{"seconds": 1.0, "model_cache_misses": 0}] for t in tasks}
        inc_cold = {t.id: [{"seconds": 45.0, "model_cache_misses": 1}] for t in tasks}
        spd_b, rt_b = Evolution._estimate_deterministic_runtime_speedup(pairs, own_warm, inc_cold, pair_det=True)
        self.assertIsNone(spd_b)
        self.assertIsNone(rt_b)
        dec_fake = compare_suite(
            pairs,
            SuiteGates(min_delta=0.005, confidence=0.95),
            {"test": "cold_inc_vs_warm_cand"},
            deterministic=True,
            speedup_ratio=spd_b,
            incumbent_runtime_seconds=rt_b,
        ).to_dict()
        self.assertFalse(dec_fake["adopted"])
        self.assertNotEqual(dec_fake["reason"], "pareto_speedup")

        # (C) Partial cold asymmetry (inc misses=2 vs cand misses=1) & mixed replicate asymmetry blocked
        self.assertTrue(_entries_have_cache_miss_asymmetry(
            [{"model_cache_misses": 1}], [{"model_cache_misses": 2}]
        ))
        self.assertTrue(_entries_have_cache_miss_asymmetry(
            [{"model_cache_misses": 0}], [{"model_cache_misses": 0}, {"model_cache_misses": 1}]
        ))
        # Missing key vs misses > 0 is also asymmetric
        self.assertTrue(_entries_have_cache_miss_asymmetry(
            [{}], [{"model_cache_misses": 1}]
        ))

        # (D) Both warm (misses=0 on both sides) with genuine 4x speedup -> ALLOWED and adopts pareto_speedup!
        own_fast_warm = {t.id: [{"seconds": 3.0, "model_cache_misses": 0}] for t in tasks}
        inc_slow_warm = {t.id: [{"seconds": 12.0, "model_cache_misses": 0}] for t in tasks}
        spd_d, rt_d = Evolution._estimate_deterministic_runtime_speedup(
            pairs, own_fast_warm, inc_slow_warm, pair_det=True
        )
        self.assertAlmostEqual(spd_d, 4.0, places=4)
        self.assertAlmostEqual(rt_d, 48.0, places=3)
        dec_real = compare_suite(
            pairs,
            SuiteGates(min_delta=0.005, confidence=0.95),
            {"test": "real_warm_speedup"},
            deterministic=True,
            speedup_ratio=spd_d,
            incumbent_runtime_seconds=rt_d,
        ).to_dict()
        self.assertTrue(dec_real["adopted"])
        self.assertEqual(dec_real["reason"], "pareto_speedup")

        # (E) Mode A (no cache miss telemetry on either side) -> symmetric and allowed
        own_ma = {t.id: [{"seconds": 3.0}] for t in tasks}
        inc_ma = {t.id: [{"seconds": 12.0}] for t in tasks}
        spd_e, rt_e = Evolution._estimate_deterministic_runtime_speedup(pairs, own_ma, inc_ma, pair_det=True)
        self.assertAlmostEqual(spd_e, 4.0, places=4)
        self.assertAlmostEqual(rt_e, 48.0, places=3)

        # (F) Equal cold regime (misses=1 on both sides, warmup wait subtracted) -> allowed
        own_eq_cold = {
            t.id: [{"seconds": 15.0, "warmup_wait_seconds": 5.0, "model_cache_misses": 1}] for t in tasks
        }
        inc_eq_cold = {
            t.id: [{"seconds": 40.0, "warmup_wait_seconds": 10.0, "model_cache_misses": 1}] for t in tasks
        }
        spd_f, rt_f = Evolution._estimate_deterministic_runtime_speedup(
            pairs, own_eq_cold, inc_eq_cold, pair_det=True
        )
        self.assertAlmostEqual(spd_f, 3.0, places=4)
        self.assertAlmostEqual(rt_f, 120.0, places=3)

    def test_is_verified_runtime_speedup_guards_asymmetric_and_warmup_inflated_tags(self) -> None:
        # Legitimate verified speedup tag
        self.assertTrue(_is_verified_runtime_speedup({
            "runtime_speedup": {
                "verified": True,
                "ratio": 3.5,
                "ref_total_seconds": 70.0,
                "cand_total_seconds": 20.0,
                "ref_cache_misses": 0,
                "cand_cache_misses": 0,
            }
        }))
        # Explicitly flagged cache_asymmetric
        self.assertFalse(_is_verified_runtime_speedup({
            "runtime_speedup": {"verified": True, "ratio": 10.0, "cache_asymmetric": True}
        }))
        # Asymmetric cache misses (cold ref vs warm cand)
        self.assertFalse(_is_verified_runtime_speedup({
            "runtime_speedup": {
                "verified": True,
                "ratio": 20.0,
                "ref_cache_misses": 1,
                "cand_cache_misses": 0,
            }
        }))
        # Warmup-wait-inflated ref time: raw 100s vs 10s (10x), effective 10s vs 10s (1.0x < 2.0x)
        self.assertFalse(_is_verified_runtime_speedup({
            "runtime_speedup": {
                "verified": True,
                "ratio": 10.0,
                "ref_total_seconds": 100.0,
                "cand_total_seconds": 10.0,
                "ref_warmup_wait_seconds": 90.0,
                "cand_warmup_wait_seconds": 0.0,
            }
        }))
        # Same guard applies via relay_origin
        self.assertFalse(_is_verified_runtime_speedup({
            "relay_origin": {
                "runtime_speedup": {
                    "verified": True,
                    "ref_cache_misses": 1,
                    "cand_cache_misses": 0,
                }
            }
        }))

    def test_validate_core_purity_clean(self) -> None:
        from scripts.build_colab_release import validate_core_purity

        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
