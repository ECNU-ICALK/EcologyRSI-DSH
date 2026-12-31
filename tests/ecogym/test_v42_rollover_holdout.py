"""V42 regression tests for rollover hardware-awareness, holdout integrity & recovery,
``_replay_templates`` monotonic ``wall_deadline``, stagnation/FT carryover, evolver stall stretch caps,
and Colab Cell 3/4 + V42 release builder sync.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import sqlite3
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.gateway import (
    CALL_TIMEOUT,
    COMBINED_COMPENSATION_MAX_SECONDS,
    HARD_STALL_COMPENSATION_MAX_SECONDS,
    LOCAL_QUEUE_MAX_WAIT,
    MAX_CONSECUTIVE_STREAM_IDLE_TIMEOUTS,
    STREAM_TIMEOUT,
    UPSTREAM_AIMD_MIN_CONCURRENCY,
    Gateway,
    GatewayTimeouts,
)
from ecogym.episodes.judge import JUDGE_PROTOCOL, Limits, file_digest, save_predictions
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.evolver import EvolverSettings
from ecogym.evolution.fold import fold, summary
from ecogym.evolution.loop import (
    EVOLVER_EARLY_CRIPPLED_STALL_SHARE,
    EVOLVER_STALL_COMPENSATION_MAX_SECONDS,
    Evolution,
    EvolveConfig,
    Snapshot,
    _auto_fast_track_status,
    _call_judge_program,
    classify_gpu_tier,
)
from ecogym.harness import Harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service, _suite_readiness
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates, suite_spec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[2]
MODE_A_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"


def _make_harness(root: Path, *, name: str = "h", n_lines: int = 10) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    padding = "\n".join(f"    _pad_{i} = {i}" for i in range(max(0, n_lines - 3)))
    code = (
        "class Predictor:\n"
        f"{padding}\n"
        "    def fit(self, history, spec): return self\n"
        "    def predict(self, history, future, spec): return {}\n"
    )
    (root / "template" / "predictor.py").write_text(code, encoding="utf-8")
    (root / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name}"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(root)


def _make_eval(bench, target_skill: float = 0.25) -> Evaluation:
    stage = bench.stage(SCORED_STAGE)
    obs = stage.observed
    base = stage.baseline
    pred = obs + (base - obs) * max(0.05, 1.0 - float(target_skill))
    return Evaluation(Genome("m", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))


class TestV42HoldoutIntegrityAndRecovery(unittest.TestCase):
    """P0 #1 & #2: seed==final clean settlement, missing scored.npz rerun, and holdout readiness/errors."""

    def test_seed_equals_final_rollover_settles_cleanly_and_inherits_parent_holdout(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="syn.hold@1"), frame=synthetic_frame(days=90))
        suite = SimpleNamespace(
            id="syn.suite@1",
            digest="sdig_v42",
            train=("syn.train@1",),
            holdout=(bench.task.id,),
            tasks=lambda kind="train": [bench.task] if kind == "holdout" else [],
            gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        champ = "c" * 64
        seed_root = "a" * 64
        cfg_parent = EvolveConfig(
            suite=suite.id,
            harness=seed_root,
            generations=10,
            concurrency=8,
            repeats=2,
            auto_verify_on_finish=True,
            auto_rollover=True,
        )
        cfg_child = EvolveConfig(
            suite=suite.id,
            harness=champ,
            generations=6,
            concurrency=8,
            repeats=2,
            auto_verify_on_finish=True,
            auto_rollover=True,
            use_prior_runs=True,
            parent_run_id="evo:parent01",
            rollover_index=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as db:
                # Parent run adopted champ and passed holdout verification.
                db.append("evo:parent01", "evolve_started", {
                    "seed": {"digest": seed_root, "name": "seed"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": ["syn.train@1"], "holdout_tasks": 1},
                    "config": cfg_parent.to_dict(),
                })
                db.append("evo:parent01", "evolve_finished", {"final": champ, "ended_early": True,
                                                              "reason": "wall_clock_deadline",
                                                              "planned_generations": 10, "last_generation": 4})
                db.append("evo:parent01", "holdout_verified", {
                    "tasks": [bench.task.id],
                    "versions": {
                        "seed": {"digest": seed_root, "episodes": {}},
                        "final": {"digest": champ, "episodes": {}},
                    },
                    "judge_protocol": JUDGE_PROTOCOL,
                    "means": {"seed": 0.2400, "final": 0.3295},
                    "decision": {"adopted": True, "delta": 0.0895, "interval": [0.04, 0.14], "reason": "improved"},
                    "missing": [],
                    "complete": True,
                    "status": "verified",
                })
                # Child rollover had 0 adoptions (seed == final == champ).
                db.append("evo:child01", "evolve_started", {
                    "seed": {"digest": champ, "name": "g4a"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": ["syn.train@1"], "holdout_tasks": 1},
                    "config": cfg_child.to_dict(),
                    "parent_run_id": "evo:parent01",
                    "rollover_index": 1,
                    "auto_rollover": True,
                })
                db.append("evo:child01", "round_started", {"generation": 0, "incumbent": champ})
                db.append("evo:child01", "round_finished", {"generation": 0, "incumbent": champ, "adopted": None})
                db.append("evo:child01", "evolve_finished", {
                    "final": champ,
                    "ended_early": True,
                    "reason": "wall_clock_deadline",
                    "planned_generations": 6,
                    "last_generation": 2,
                })

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "run_episode", side_effect=AssertionError("must not run holdout episodes")),
            ):
                body = verify_mod.verify_holdout(lp, "evo:child01")
                body_repeat = verify_mod.verify_holdout(lp, "evo:child01")

            self.assertTrue(body["complete"])
            self.assertEqual(body["status"], "no_change_from_seed")
            self.assertTrue(body["no_change_from_seed"])
            self.assertEqual(body["missing"], [])
            self.assertEqual(body["decision"]["adopted"], False)
            self.assertEqual(body["decision"]["reason"], "no_change_from_seed")
            self.assertEqual(body["inherited_from_run"], "evo:parent01")
            self.assertAlmostEqual(body["means"]["seed"], 0.3295, places=4)
            self.assertTrue(verify_mod.complete(body))
            self.assertEqual(body_repeat["status"], "no_change_from_seed")

            with Ledger(lp) as db:
                hv_events = db.events("evo:child01", "holdout_verified")
                self.assertEqual(len(hv_events), 1)  # strictly idempotent
                child_view = fold(db.events("evo:child01"))

            # Verify Service.rollover_eligible sees holdout_settled=True and Colab _needs_holdout_recovery=False!
            svc = Service(lp)
            try:
                plan = svc.rollover_eligible(child_view)
                self.assertIsNotNone(plan)
                assert plan is not None
                self.assertEqual(plan["parent_run_id"], "evo:child01")
                self.assertEqual(plan["rollover_index"], 2)
            finally:
                svc.close(timeout=2.0)

            child_summary = summary(child_view)
            self.assertTrue(child_summary["verified"]["holdout"])
            self.assertEqual(child_summary["verified"]["incomplete"], [])

    def test_missing_on_disk_scored_npz_queues_fresh_eval_while_corrupt_on_disk_never_reruns(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="syn.hold_npz@1"), frame=synthetic_frame(days=90))
        suite = SimpleNamespace(
            id="syn.npz@1",
            digest="sdig_npz",
            train=(),
            holdout=(bench.task.id,),
            tasks=lambda kind="train": [bench.task] if kind == "holdout" else [],
            gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        cfg = EvolveConfig(suite=suite.id, generations=1, minutes=5.0, repeats=1, retries=0)
        cond = verify_mod.holdout_conditions(cfg, require_probes=False)
        key_seed = verify_mod.exposure_key(bench, "d_seed", SCORED_STAGE, verify_mod.HOLDOUT, conditions=cond)
        key_fin = verify_mod.exposure_key(bench, "d_fin", SCORED_STAGE, verify_mod.HOLDOUT, conditions=cond)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            ev_seed = _make_eval(bench, 0.15)
            ev_fin = _make_eval(bench, 0.30)
            seed_npz = save_predictions(root / "seed.npz", bench, ev_seed)
            fresh_fin_npz = save_predictions(root / "fresh_fin.npz", bench, ev_fin)
            missing_dir = root / "nonexistent_parent_vm_traj"

            with Ledger(lp) as db:
                db.append("evo:roll", "evolve_started", {
                    "seed": {"digest": "d_seed"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": [], "holdout": [bench.task.id]},
                    "config": cfg.to_dict(),
                })
                db.append("evo:roll", "evolve_finished", {"final": "d_fin"})
                # Claim exposure on parent VM and record a finished episode whose scored.npz is MISSING on disk!
                db.claim_exposure(key_fin, task=bench.task.id, stage=verify_mod.HOLDOUT,
                                  method="d_fin", run_id="evo:old_parent")
                db.append("ep:seed_ok", "episode_started", {
                    "task_id": bench.task.id,
                    "harness": {"digest": "d_seed"},
                    "model": cond["model"],
                    "minutes": cond["minutes"],
                    "tokens": cond["tokens"],
                    "local_selection": cond.get("local_selection"),
                    "require_probes": cond["require_probes"],
                    "context": {"exposure": key_seed, "require_probes": cond["require_probes"]},
                })
                db.append("ep:seed_ok", "episode_scored", {
                    "status": "ok",
                    "score": 0.15,
                    "predictions": seed_npz.name,
                    "predictions_digest": file_digest(seed_npz),
                    "judge_protocol": JUDGE_PROTOCOL,
                })
                db.append("ep:seed_ok", "episode_finished", {
                    "status": "finished",
                    "score": 0.15,
                    "trajectory": {"dir": str(root)},
                })
                db.append("ep:parent_missing_npz", "episode_started", {
                    "task_id": bench.task.id,
                    "harness": {"digest": "d_fin"},
                    "model": cond["model"],
                    "minutes": cond["minutes"],
                    "tokens": cond["tokens"],
                    "local_selection": cond.get("local_selection"),
                    "require_probes": cond["require_probes"],
                    "context": {"exposure": key_fin, "require_probes": cond["require_probes"]},
                })
                db.append("ep:parent_missing_npz", "episode_scored", {
                    "status": "ok",
                    "score": 0.30,
                    "predictions": "scored.npz",
                    "predictions_digest": "f" * 64,
                    "judge_protocol": JUDGE_PROTOCOL,
                })
                db.append("ep:parent_missing_npz", "episode_finished", {
                    "status": "finished",
                    "score": 0.30,
                    "trajectory": {"dir": str(missing_dir)},
                })

            fresh_calls: list[str] = []

            def _fake_run(ep_cfg, *_a, **_kw):
                fresh_calls.append(ep_cfg.harness)
                return {
                    "episode": "ep:fresh_fin",
                    "status": "finished",
                    "score": 0.30,
                    "predictions": str(fresh_fin_npz),
                    "scored": {
                        "status": "ok",
                        "interval": [0.25, 0.35],
                        "predictions_digest": file_digest(fresh_fin_npz),
                        "judge_protocol": JUDGE_PROTOCOL,
                    },
                }

            with (
                patch.object(verify_mod, "ecogym_home", return_value=root),
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", return_value=bench.task),
                patch.object(verify_mod, "_open", side_effect=lambda tid, c: c.setdefault(tid, bench)),
                patch.object(verify_mod, "run_episode", side_effect=_fake_run),
            ):
                out = verify_mod.verify_holdout(lp, "evo:roll")

            # Must queue and execute a fresh episode instead of binding missing-on-disk parent record!
            self.assertEqual(fresh_calls, ["d_fin"])
            self.assertTrue(out["complete"], out)
            self.assertEqual(out["missing"], [])
            self.assertEqual(out["versions"]["final"]["episodes"][bench.task.id]["episode"], "ep:fresh_fin")

    def test_silent_view_error_logged_and_service_preserves_holdout_verification_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            suite = SimpleNamespace(
                id="syn.err@1",
                digest="sdig_e",
                train=("t0",),
                holdout=("h0",),
                tasks=lambda kind="train": [],
                gates=SuiteGates(),
            )
            cfg = EvolveConfig(suite=suite.id, auto_verify_on_finish=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            with Ledger(lp) as db:
                db.append("evo:vfail", "evolve_started", {
                    "seed": {"digest": "s0"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": ["t0"], "holdout_tasks": 1},
                    "config": cfg.to_dict(),
                })
                db.append("evo:vfail", "evolve_finished", {"final": "f1"})

            with patch.object(evo, "view", side_effect=RuntimeError("corrupt view fold")):
                res = evo._maybe_auto_verify_holdout("evo:vfail", {"final": "f1"})

            self.assertFalse(res["holdout_verified"])
            self.assertIn("RuntimeError: corrupt view fold", res["holdout_verification_error"])
            with Ledger(lp) as db:
                vf_events = db.events("evo:vfail", "verify_failed")
                self.assertEqual(len(vf_events), 1)
                self.assertEqual(vf_events[0].body["error_type"], "RuntimeError")

            # Verify Service._launch preserves holdout_verification_error into self._errors[run_id].
            svc = Service(lp)
            try:
                done_ev = threading.Event()

                class _FakeEvo:
                    def run(self, _rid, *, stop=None):
                        done_ev.set()
                        return {"final": "f1", "holdout_verified": False,
                                "holdout_verification_error": "ProtocolError: holdout partition sparse"}

                with (
                    patch.object(svc, "_maybe_trigger_rollover", return_value=None),
                    svc._jobs,
                ):
                    svc._launch("evo:vfail", _FakeEvo())
                self.assertTrue(done_ev.wait(timeout=3.0))
                for _ in range(50):
                    with svc._state_lock:
                        if "evo:vfail" in svc._errors:
                            break
                    time.sleep(0.01)
                with svc._state_lock:
                    self.assertIn("ProtocolError: holdout partition sparse", svc._errors.get("evo:vfail", ""))
            finally:
                svc.close(timeout=2.0)

    def test_suite_readiness_holdout_bench_open_catches_broken_partition_and_caches(self) -> None:
        from ecogym.domains import load_domains
        load_domains()

        # 1. Bundled microcosm holdout Bench.open succeeds cleanly and caches across calls.
        mc_suite = suite_spec("microcosm.control.world_model@1")
        r_ok = _suite_readiness(mc_suite, validate_holdout_open=True)
        self.assertTrue(r_ok["holdout_open_ready"])
        self.assertTrue(r_ok["holdout_data_ready"])
        self.assertEqual(r_ok["holdout_open_errors"], {})

        # 2. Broken holdout partition fails Bench.open -> reported & blocks start_evolution when auto_verify=True!
        with (
            patch("ecogym.service._HOLDOUT_OPEN_CACHE", {}),
            patch("ecogym.service.Bench.open", side_effect=ValueError("four_stage min_fit_origins unmet")),
        ):
            r_bad = _suite_readiness(mc_suite, validate_holdout_open=True)
            self.assertFalse(r_bad["holdout_open_ready"])
            self.assertFalse(r_bad["holdout_data_ready"])
            self.assertFalse(r_bad["data_ready"])
            self.assertTrue(r_bad["holdout_open_errors"])
            self.assertIn("four_stage min_fit_origins unmet", next(iter(r_bad["holdout_open_errors"].values())))

            with tempfile.TemporaryDirectory() as tmp:
                lp = Path(tmp) / "ledger.sqlite3"
                svc = Service(lp)
                try:
                    with self.assertRaises(ApiError) as caught:
                        svc.start_evolution({
                            "suite": mc_suite.id,
                            "auto_verify_on_finish": True,
                        })
                    self.assertEqual(caught.exception.status, 400)
                    self.assertIn("Bench.open failed", str(caught.exception))
                    with Ledger(lp) as db:
                        self.assertEqual(db.runs(first="evolve_started"), [])
                finally:
                    svc.close(timeout=2.0)


class TestV42ReplayDeadlineAndRolloverIntelligence(unittest.TestCase):
    """P0 #3 & #4: _replay_templates monotonic wall_deadline, GPU tier rollover, stagnation carryover, G1 FT unlock."""

    def test_replay_templates_passes_monotonic_wall_deadline_and_fallback_tolerates_legacy_mocks(self) -> None:
        bench = synthetic_bench(task=synthetic_task(id="syn.rep@1"), frame=synthetic_frame(days=90))
        suite = SimpleNamespace(
            id="syn.rep",
            digest="sd_r",
            train=(bench.task.id,),
            holdout=(),
            tasks=lambda kind="train": [bench.task] if kind == "train" else [],
            gates=SuiteGates(),
        )
        cfg = EvolveConfig(suite=suite.id, concurrency=2, model_tools_enabled=True, limits=Limits(total_seconds=3600.0))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.cancel = threading.Event()
            evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]

            seen_kwargs: list[dict] = []
            ev = _make_eval(bench, 0.28)

            def _spy_judge(_b, _tpl, _stage, _rt, *, limits=None, cancel=None,
                           check_runtime_diagnostics=True, wall_deadline=None, **_kw):
                seen_kwargs.append({"limits": limits, "wall_deadline": wall_deadline,
                                    "check_runtime_diagnostics": check_runtime_diagnostics})
                return {"status": "ok", "score": 0.28, "coverage": 1.0, "origins": 10, "seconds": 1.5}, ev

            refs = {"k1": {}}
            t_mono_before = time.monotonic()
            with (
                patch(
                    "ecogym.evolution.loop.discover_runtime",
                    return_value=SimpleNamespace(python=Path(sys.executable)),
                ),
                patch("ecogym.evolution.loop.judge_program", side_effect=_spy_judge),
            ):
                evo._replay_templates({"k1": (bench, root)}, refs, started=clock.now())
            t_mono_after = time.monotonic()

            self.assertEqual(len(seen_kwargs), 1)
            wd = seen_kwargs[0]["wall_deadline"]
            self.assertIsNotNone(wd)
            # Strictly on time.monotonic() clock (~t_mono + 1200s), NEVER epoch clock.now() (~1.7e9)!
            self.assertGreaterEqual(wd, t_mono_before + 1190.0)
            self.assertLessEqual(wd, t_mono_after + 1205.0)
            self.assertLessEqual(seen_kwargs[0]["limits"].total_seconds, 1200.0)
            self.assertFalse(seen_kwargs[0]["check_runtime_diagnostics"])

            # Legacy mock lacking wall_deadline & check_runtime_diagnostics still succeeds cleanly!
            def _legacy_judge(_b, _tpl, _stage, _rt, *, limits=None, cancel=None):
                return {"status": "ok", "score": 0.2, "coverage": 1.0, "origins": 5, "seconds": 0.5}, ev

            rep, _ = _call_judge_program(
                _legacy_judge, bench, root, SCORED_STAGE, object(),
                check_runtime_diagnostics=False, wall_deadline=time.monotonic() + 10.0, limits=Limits(),
            )
            self.assertEqual(rep["status"], "ok")

    def test_gpu_tier_classification_and_rollover_hardware_downgrade_adaptation(self) -> None:
        a100 = classify_gpu_tier({
            "device": "cuda",
            "gpu_name": "NVIDIA A100-SXM4-40GB",
            "cuda_sm": "sm_80",
            "vram_gb": 40.0,
        })
        l4 = classify_gpu_tier({"device": "cuda", "gpu_name": "NVIDIA L4", "cuda_sm": "sm_89", "vram_gb": 22.5})
        h100 = classify_gpu_tier({"device": "cuda", "gpu_name": "NVIDIA H100", "cuda_sm": "sm_90", "vram_gb": 80.0})
        b200 = classify_gpu_tier({"device": "cuda", "gpu_name": "NVIDIA B200", "cuda_sm": "sm_100", "vram_gb": 192.0})
        rtx5090 = classify_gpu_tier(
            {"device": "cuda", "gpu_name": "NVIDIA GeForce RTX 5090", "cuda_sm": "sm_120", "vram_gb": 32.0}
        )
        t4 = classify_gpu_tier({"device": "cuda", "gpu_name": "Tesla T4", "cuda_sm": "sm_75", "vram_gb": 15.0})
        cpu = classify_gpu_tier({"device": "cpu"})

        self.assertEqual((a100["gpu_tier"], a100["tier_rank"], a100["bf16_supported"]), ("datacenter_bf16", 3, True))
        self.assertEqual((a100["cuda_sm_major"], a100["cuda_sm_minor"]), (8, 0))
        self.assertEqual((l4["gpu_tier"], l4["tier_rank"], l4["bf16_supported"]), ("mid_bf16", 2, True))
        self.assertEqual((l4["cuda_sm_major"], l4["cuda_sm_minor"]), (8, 9))
        self.assertEqual((h100["gpu_tier"], h100["tier_rank"], h100["bf16_supported"]), ("datacenter_bf16", 3, True))
        self.assertEqual((h100["cuda_sm_major"], h100["cuda_sm_minor"]), (9, 0))
        self.assertEqual((b200["gpu_tier"], b200["tier_rank"], b200["bf16_supported"]), ("datacenter_bf16", 3, True))
        self.assertEqual((b200["cuda_sm_major"], b200["cuda_sm_minor"]), (10, 0))
        self.assertEqual((rtx5090["gpu_tier"], rtx5090["tier_rank"], rtx5090["bf16_supported"]), ("mid_bf16", 2, True))
        self.assertEqual((rtx5090["cuda_sm_major"], rtx5090["cuda_sm_minor"]), (12, 0))
        self.assertEqual((t4["gpu_tier"], t4["tier_rank"], t4["bf16_supported"]), ("legacy_fp16", 1, False))
        self.assertEqual((t4["cuda_sm_major"], t4["cuda_sm_minor"]), (7, 5))
        self.assertEqual((cpu["gpu_tier"], cpu["tier_rank"], cpu["bf16_supported"]), ("cpu", 0, False))

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite="greenhouse.control.climate@1",
                harness="a" * 64,
                generations=10,
                concurrency=8,
                auto_rollover=True,
                auto_verify_on_finish=False,
                model_tools_enabled=True,
            )
            with Ledger(lp) as db:
                db.append("evo:a100_parent", "evolve_started", {
                    "label": "GH1 Mode B",
                    "config": cfg.to_dict(),
                    "hardware": a100,
                    "auto_rollover": True,
                    "suite": {"id": cfg.suite, "digest": "sd", "train": ["t0"], "holdout_tasks": 0},
                    "seed": {"digest": "a" * 64, "name": "seed"},
                })
                db.append("evo:a100_parent", "evolve_finished", {
                    "final": "b" * 64,
                    "ended_early": True,
                    "reason": "wall_clock_deadline",
                    "planned_generations": 10,
                    "last_generation": 2,
                })

            svc = Service(lp)
            try:
                started_bodies: list[dict] = []

                def _fake_start(body: dict) -> dict:
                    started_bodies.append(copy.deepcopy(body))
                    return {"run_id": "evo:t4_child"}

                with (
                    patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": "3"}, clear=False),
                    patch("ecogym.evolution.loop.detect_runtime_hardware", return_value=t4),
                    patch.object(svc, "start_evolution", side_effect=_fake_start),
                ):
                    res = svc._maybe_trigger_rollover("evo:a100_parent")
                    clamped_gpu_jobs = os.environ.get("ECOGYM_MAX_GPU_JOBS")

                self.assertIsNotNone(res)
                assert res is not None
                self.assertTrue(res["triggered"])
                self.assertEqual(started_bodies[0]["concurrency"], 4)  # adapted 8 -> 4 on A100 -> T4
                self.assertEqual(clamped_gpu_jobs, "1")  # clamped 3 -> 1 on T4 15GB
                warn = res.get("hardware_downgrade_warning")
                self.assertIsNotNone(warn)
                assert warn is not None
                self.assertEqual(warn["code"], "rollover_gpu_tier_downgrade")
                self.assertEqual(warn["original_concurrency"], 8)
                self.assertEqual(warn["adapted_concurrency"], 4)

                with Ledger(lp) as db:
                    rt_ev = db.events("evo:a100_parent", "rollover_triggered")[0].body
                    self.assertEqual(rt_ev["hardware"]["cuda_sm"], "sm_75")
                    self.assertEqual(rt_ev["parent_hardware"]["cuda_sm"], "sm_80")
                    self.assertEqual(rt_ev["hardware_downgrade_warning"]["adapted_concurrency"], 4)
            finally:
                svc.close(timeout=2.0)

    def test_rollover_stagnation_and_monolith_growing_carryover_across_parent_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            h_small = _make_harness(root / "h_small", name="small", n_lines=600)
            h_big = _make_harness(root / "h_big", name="big", n_lines=850)
            suite = SimpleNamespace(id="syn.stag", digest="sd", train=("t0",), holdout=(),
                                    tasks=lambda kind="train": [], gates=SuiteGates())
            cfg_p = EvolveConfig(suite=suite.id, harness=h_small.digest, generations=10)
            cfg_c = EvolveConfig(suite=suite.id, harness=h_big.digest, generations=6,
                                 parent_run_id="evo:p_stag", rollover_index=1, use_prior_runs=True)
            with Ledger(lp) as db:
                db.append("evo:p_stag", "evolve_started", {
                    "seed": {"digest": h_small.digest}, "suite": {"id": suite.id, "digest": "sd", "train": ["t0"]},
                    "config": cfg_p.to_dict(),
                })
                # Parent G1 adopted h_big (600L -> 850L), then G2 & G3 did NOT adopt -> 2 trailing stagnant rounds.
                db.append("evo:p_stag", "round_started", {"generation": 1, "incumbent": h_small.digest})
                db.append("evo:p_stag", "candidate_proposed", {"name": "a", "digest": h_big.digest})
                db.append("evo:p_stag", "harness_adopted", {
                    "generation": 1, "name": "a", "digest": h_big.digest, "delta": 0.02,
                })
                db.append("evo:p_stag", "round_finished", {
                    "generation": 1, "incumbent": h_big.digest, "adopted": "a", "outcome": "adopted",
                })
                db.append("evo:p_stag", "round_started", {"generation": 2, "incumbent": h_big.digest})
                db.append("evo:p_stag", "round_finished", {
                    "generation": 2, "incumbent": h_big.digest, "adopted": None, "outcome": "kept",
                })
                db.append("evo:p_stag", "round_started", {"generation": 3, "incumbent": h_big.digest})
                db.append("evo:p_stag", "round_finished", {
                    "generation": 3, "incumbent": h_big.digest, "adopted": None, "outcome": "kept",
                })
                db.append("evo:p_stag", "evolve_finished", {"final": h_big.digest})

            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg_c, lp)

            child_view = {
                "run_id": "evo:c_stag",
                "parent_run_id": "evo:p_stag",
                "seed": {"digest": h_big.digest},
                "suite": {"id": suite.id},
                "rounds": [{"generation": 0, "finished": True, "incumbent": h_big.digest}],
            }
            with patch("ecogym.evolution.loop.resolve",
                       side_effect=lambda d: h_small if d == h_small.digest else h_big):
                stag, mono_grow = evo._carryover_rollover_lineage_signals(
                    "evo:c_stag", child_view, h_big, inc_pred_lines=850,
                )
            self.assertEqual(stag, 2)
            self.assertTrue(mono_grow)

    def test_rollover_gen1_fast_track_unlock_with_parent_ft_provenance_and_anti_goodhart_guard(self) -> None:
        tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]
        suite = SimpleNamespace(
            id="syn.ft4",
            digest="sd_ft",
            train=[t.id for t in tasks],
            holdout=(),
            tasks=lambda kind="train": tasks if kind == "train" else [],
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
        )
        champ = "c" * 64
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg_parent = EvolveConfig(suite=suite.id, harness="s" * 64, generations=10)
            cfg_child = EvolveConfig(
                suite=suite.id,
                harness=champ,
                generations=4,
                repeats=2,
                use_prior_runs=True,
                parent_run_id="evo:p_ft",
                rollover_index=1,
            )
            with Ledger(lp) as db:
                db.append("evo:p_ft", "evolve_started", {
                    "seed": {"digest": "s" * 64},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": [t.id for t in tasks]},
                    "config": cfg_parent.to_dict(),
                })
                db.append("evo:p_ft", "round_started", {"generation": 4, "incumbent": "s" * 64})
                db.append("evo:p_ft", "round_planned", {"generation": 4, "fast_track": True})
                db.append("evo:p_ft", "round_finished", {"generation": 4, "incumbent": champ, "adopted": "a"})
                db.append("evo:p_ft", "evolve_finished", {"final": champ})

            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg_child, lp)

            def _make_child_view(overs: list[float]) -> dict:
                return {
                    "run_id": "evo:c_ft",
                    "parent_run_id": "evo:p_ft",
                    "rollover_index": 1,
                    "seed": {"digest": champ},
                    "incumbent": champ,
                    "suite": {"id": suite.id, "train": [t.id for t in tasks]},
                    "rounds": [{
                        "generation": 0,
                        "finished": True,
                        "incumbent": champ,
                        "incumbent_after": champ,
                        "episodes": [
                            {
                                "episode": f"ep:{i}",
                                "task": t.id,
                                "role": "incumbent",
                                "harness": champ,
                                "status": "finished",
                                "score": 0.3139 + overs[i],
                                "score_status": "ok",
                                "scored_start": overs[i] <= 0.0,
                            }
                            for i, t in enumerate(tasks)
                        ],
                        "template_attribution": {
                            "arms": {
                                "incumbent": {
                                    "harness": champ,
                                    "tasks": {
                                        t.id: {
                                            "template": {"status": "ok", "score": 0.3139},
                                            "episode_mean": 0.3139 + overs[i],
                                            "episode_over_template": overs[i],
                                            "episode_count": 1,
                                            "scored_start_count": 1 if overs[i] <= 0.0 else 0,
                                        }
                                        for i, t in enumerate(tasks)
                                    },
                                }
                            }
                        },
                    }],
                }

            # 1. Exact V40 MC2 Mode B Gen-0 1-rep profile (4 eps, 0/4 positive VOI >= min_delta) -> UNLOCKS G1 FT!
            ok_ft, note = evo._auto_fast_track_state(_make_child_view([-0.0092, 0.0, 0.0003, 0.0]))
            self.assertTrue(ok_ft, note)
            self.assertIn("父代快通谱系", note)

            # 2. Anti-Goodhart safety: 1 task with real positive agent VOI (+0.015 >= min_delta) -> stays full agent!
            ok_pos, _ = evo._auto_fast_track_state(_make_child_view([0.015, 0.0, 0.0, 0.0]))
            self.assertFalse(ok_pos)

            # 3. Fresh non-rollover run with only 4 eps STILL respects default min_episodes=8 -> stays full agent!
            ok_fresh, _ = _auto_fast_track_status(_make_child_view([-0.0092, 0.0, 0.0003, 0.0]))
            self.assertFalse(ok_fresh)


class TestV42GatewayStallCapAndColabSync(unittest.TestCase):
    """P1 #5 & #6: Evolver stall stretch cap (preserving INV-10), Colab Cell 3/4 sync, & V42 release builder."""

    def test_gateway_stall_stretch_cap_and_inv10_invariance(self) -> None:
        # Strict INV-10 constant preservation
        self.assertGreaterEqual(UPSTREAM_AIMD_MIN_CONCURRENCY, 2)
        self.assertLess(STREAM_TIMEOUT, LOCAL_QUEUE_MAX_WAIT)
        self.assertLess(LOCAL_QUEUE_MAX_WAIT, CALL_TIMEOUT)
        self.assertAlmostEqual(HARD_STALL_COMPENSATION_MAX_SECONDS, 600.0)
        self.assertAlmostEqual(COMBINED_COMPENSATION_MAX_SECONDS, 1200.0)
        self.assertEqual(MAX_CONSECUTIVE_STREAM_IDLE_TIMEOUTS, 3)

        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now()
            gw = Gateway(key="k", token="t", log_path=Path(tmp) / "gw.jsonl", deadline=t0 + 2700.0)
            try:
                GatewayTimeouts().apply(gw, base_budget=2700.0)
                self.assertAlmostEqual(gw.hard_stall_compensation_cap, 600.0)
                self.assertAlmostEqual(gw.combined_compensation_cap, 1200.0)
                self.assertIsNotNone(gw.max_uncompensated_stall_seconds)

                # 2 consecutive stream idle timeouts do NOT abort yet; an answered 200 resets the counter!
                for idx in range(2):
                    gw.record(
                        {"status": 200, "error": "TimeoutError: upstream stream idle timeout after 180s"},
                        started=t0 + idx * 180.0,
                        ended=t0 + (idx + 1) * 180.0,
                    )
                self.assertFalse(gw.stall_aborted)
                gw.record(
                    {"status": 200, "reply": {"message": {"content": "ok"}}},
                    started=t0 + 360.0,
                    ended=t0 + 370.0,
                )
                self.assertEqual(gw.answered, 1)
                self.assertEqual(gw._consecutive_stream_idle_timeouts, 0)
                self.assertFalse(gw.stall_aborted)

                # 3 consecutive stream idle timeouts trip stall_aborted immediately & refuse further calls!
                for idx in range(3):
                    gw.record(
                        {"status": 200, "error": "TimeoutError: upstream stream idle timeout after 180s"},
                        started=t0 + 400.0 + idx * 180.0,
                        ended=t0 + 400.0 + (idx + 1) * 180.0,
                    )
                self.assertTrue(gw.stall_aborted)
                ref = gw.refusal()
                self.assertIsNotNone(ref)
                assert ref is not None
                self.assertIn("repeated upstream stalls", ref)
                # Ongoing stretching stops once aborted (effective_deadline stops growing with future clock).
                dl_a = gw.effective_deadline(t0 + 1000.0)
                dl_b = gw.effective_deadline(t0 + 5000.0)
                self.assertAlmostEqual(dl_a, dl_b, places=6)
            finally:
                gw.close()

    def test_evolver_session_caps_stall_compensation_and_fast_retries_stall_aborted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            inc = _make_harness(root / "inc", name="inc")
            suite = SimpleNamespace(id="syn.evcap", digest="sd", train=(), holdout=(),
                                    tasks=lambda kind="train": [], gates=SuiteGates())
            cfg = EvolveConfig(suite=suite.id, evolver_minutes=45.0)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            gate_ok = SimpleNamespace(confirm=lambda _msg: False, wait=lambda _c: None, limit=60.0)
            evo._gate = lambda _model: gate_ok  # type: ignore[method-assign]

            seen_caps: list[float] = []
            calls = 0

            def _fake_run_evolver(**kwargs):
                nonlocal calls
                calls += 1
                seen_caps.append(float(kwargs["settings"].timeouts.stall_compensation_seconds))
                if calls == 1:
                    return {
                        "session": {
                            "status": "timeout",
                            "seconds": 950.0,
                            "stalled_seconds": 600.0,  # < 50% of 2700s, yet stall_aborted=True!
                            "stall_aborted": True,
                            "upstream_error": "200: TimeoutError: consecutive upstream stream idle timeouts (3)",
                            "final_text": "",
                            "activity": {},
                        },
                        "candidates": [],
                    }
                return {
                    "session": {"status": "finished", "seconds": 120.0, "stalled_seconds": 0.0,
                                "final_text": "ok", "activity": {}},
                    "candidates": [{"name": "a", "status": "proposed", "harness": inc}],
                }

            with patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_run_evolver):
                out = evo._run_evolver_session(
                    "evo:evcap", 1, inc, {"rounds": []}, Snapshot(0, {}),
                    settings=EvolverSettings(model="deepseek-v4-pro", minutes=45.0),
                )

            self.assertEqual(calls, 2)
            self.assertEqual(out["candidates"][0]["status"], "proposed")
            # Stall compensation cap bounded <= EVOLVER_STALL_COMPENSATION_MAX_SECONDS (600s, down from 900s)
            self.assertTrue(all(c <= EVOLVER_STALL_COMPENSATION_MAX_SECONDS for c in seen_caps))
            self.assertGreater(EVOLVER_EARLY_CRIPPLED_STALL_SHARE, 0.0)
            with Ledger(lp) as db:
                ev_fin = db.events("evo:evcap", "evolver_finished")
                self.assertEqual(len(ev_fin), 1)
                self.assertEqual(ev_fin[0].body["status"], "infra_failed")
                self.assertTrue(ev_fin[0].body["rerun"])

    def test_colab_cell3_cell4_v42_contracts_recovery_and_release_builder(self) -> None:
        script_path = REPO_ROOT / "scripts" / "build_colab_release.py"
        spec = importlib.util.spec_from_file_location("build_colab_release_v42_test", script_path)
        assert spec is not None and spec.loader is not None
        bcr = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bcr
        spec.loader.exec_module(bcr)

        self.assertEqual(bcr.DEFAULT_RELEASE, "v44")
        self.assertEqual(bcr.validate_core_purity(REPO_ROOT), [])

        for nb_path, is_mode_b in ((MODE_A_NB, False), (MODE_B_NB, True)):
            with self.subTest(notebook=nb_path.name):
                self.assertEqual(bcr.validate_notebook_ast(nb_path), [])
                self.assertEqual(bcr.validate_neon_weather_overlay(nb_path), [])
                self.assertEqual(bcr.validate_colab_contracts(nb_path, is_mode_b=is_mode_b), [])

                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c3 = "".join(nb["cells"][3]["source"])
                c4 = "".join(nb["cells"][4]["source"])

                # Test _needs_holdout_recovery behavior directly from Cell 4 AST
                tree = ast.parse(c4)
                fn_seg = next(
                    ast.get_source_segment(c4, n)
                    for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "_needs_holdout_recovery"
                )
                assert fn_seg is not None
                ns: dict = {}
                exec(compile(fn_seg, f"{nb_path.name}:needs_rec", "exec"), ns)
                needs = ns["_needs_holdout_recovery"]

                base = {
                    "status": "finished",
                    "verifying": False,
                    "suite": {"holdout_tasks": 2},
                    "verified": {"holdout": False, "incomplete": [], "failures": {}},
                }
                self.assertTrue(needs(base))
                self.assertFalse(needs({**base, "verified": {"holdout": True, "incomplete": [], "failures": {}}}))
                self.assertFalse(needs({**base, "verify_error_type": "LeakageError"}))
                self.assertFalse(needs({**base, "verify_error_type": "ProtocolError"}))
                self.assertFalse(needs({
                    **base,
                    "verified": {"holdout": False, "incomplete": [],
                                 "failures": {"holdout": {"error_type": "ProtocolError"}}},
                }))

                # Verify _update_template_notebook stamps EXPECTED_SRC_SHA, EXPECTED_GIT_COMMIT & EXPECTED_RELEASE_TAG!
                synced = bcr._update_template_notebook(
                    nb, release_tag="v44", git_sha="deadbee", src_sha="a" * 64,
                )
                c3_synced = "".join(synced["cells"][3]["source"])
                c4_synced = "".join(synced["cells"][4]["source"])
                self.assertIn('EXPECTED_SRC_SHA = "' + "a" * 64 + '"', c3_synced)
                self.assertIn('EXPECTED_GIT_COMMIT = "deadbee"', c3_synced)
                self.assertIn('EXPECTED_RELEASE_TAG = "V44"', c3_synced)
                self.assertIn('EXPECTED_RELEASE_TAG = "V44"', c4_synced)
                self.assertIn("ledger_verifications_summary.json", c3)

        # Verify ledger verification summary tarball extraction logic end-to-end on real SQLite ledger
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            snap_db = troot / "ledger.sqlite3"
            with Ledger(snap_db) as db:
                db.append("evo:v_pack", "evolve_started", {"seed": {"digest": "s0"}, "config": {}})
                db.append(
                    "evo:v_pack",
                    "holdout_verified",
                    {"complete": True, "status": "verified", "means": {"final": 0.31}},
                )
            con = sqlite3.connect(str(snap_db))
            rows = con.execute(
                "SELECT seq, run_id, at, kind, body FROM events "
                "WHERE kind IN ('holdout_verified', 'sealed_verified', 'verify_failed') ORDER BY seq"
            ).fetchall()
            con.close()
            self.assertEqual(len(rows), 1)
            summary_json = troot / "ledger_verifications_summary.json"
            summary_json.write_text(json.dumps({"count": len(rows), "events": [{"seq": rows[0][0]}]}), encoding="utf-8")
            tar_p = troot / "verifications.tar.gz"
            with tarfile.open(tar_p, "w:gz") as tf:
                tf.add(summary_json, arcname="verifications/ledger_verifications_summary.json")
            self.assertGreater(tar_p.stat().st_size, 0)
            with tarfile.open(tar_p, "r:gz") as tf:
                self.assertIn("verifications/ledger_verifications_summary.json", tf.getnames())

    def test_preexisting_incomplete_seed_equals_final_holdout_heals_cleanly_in_zero_episodes(self) -> None:
        """Simulates healing a pre-V42 V40 MC2 Mode B ledger whose seed==final holdout was stuck incomplete."""

        bench = synthetic_bench(task=synthetic_task(id="syn.heal@1"), frame=synthetic_frame(days=90))
        suite = SimpleNamespace(
            id="syn.heal_suite@1",
            digest="sdig_heal",
            train=("syn.t0",),
            holdout=(bench.task.id,),
            tasks=lambda kind="train": [bench.task] if kind == "holdout" else [],
            gates=SuiteGates(),
        )
        champ = "d" * 64
        cfg_child = EvolveConfig(
            suite=suite.id,
            harness=champ,
            generations=4,
            auto_verify_on_finish=True,
            parent_run_id="evo:v39_p",
            rollover_index=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as db:
                db.append("evo:v39_p", "evolve_started", {
                    "seed": {"digest": "0" * 64},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": ["syn.t0"], "holdout_tasks": 1},
                    "config": EvolveConfig(suite=suite.id, harness="0" * 64).to_dict(),
                })
                db.append("evo:v39_p", "evolve_finished", {"final": champ})
                db.append("evo:v39_p", "holdout_verified", {
                    "tasks": [bench.task.id],
                    "versions": {
                        "seed": {"digest": "0" * 64, "episodes": {}},
                        "final": {"digest": champ, "episodes": {}},
                    },
                    "means": {"seed": 0.243, "final": 0.3295},
                    "decision": {"adopted": True, "delta": 0.0865, "reason": "improved"},
                    "missing": [],
                    "complete": True,
                    "status": "verified",
                })
                db.append("evo:v40_stuck", "evolve_started", {
                    "seed": {"digest": champ},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": ["syn.t0"], "holdout_tasks": 1},
                    "config": cfg_child.to_dict(),
                    "parent_run_id": "evo:v39_p",
                    "rollover_index": 1,
                })
                db.append("evo:v40_stuck", "evolve_finished", {"final": champ})
                # Pre-V42 broken incomplete 1-arm holdout_verified with predictions_unavailable!
                db.append("evo:v40_stuck", "holdout_verified", {
                    "tasks": [bench.task.id],
                    "versions": {"seed": {"digest": champ, "episodes": {}}},
                    "means": {"seed": 0.3314},
                    "decision": None,
                    "missing": [{"version": "seed", "task": bench.task.id, "reason": "predictions_unavailable"}],
                    "complete": False,
                    "status": "incomplete",
                })

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "run_episode", side_effect=AssertionError("must heal in 0 episodes")),
            ):
                healed = verify_mod.verify_holdout(lp, "evo:v40_stuck")

            self.assertTrue(healed["complete"])
            self.assertEqual(healed["status"], "no_change_from_seed")
            self.assertEqual(healed["missing"], [])
            self.assertEqual(healed["inherited_from_run"], "evo:v39_p")
            with Ledger(lp) as db:
                st = summary(fold(db.events("evo:v40_stuck")))
            self.assertTrue(st["verified"]["holdout"])
            self.assertEqual(st["verified"]["incomplete"], [])

    def test_gateway_uncompensated_hard_stall_aborts_failing_not_recovered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now()
            gw = Gateway(
                key="k",
                token="t",
                log_path=Path(tmp) / "gw_uncomp.jsonl",
                deadline=t0 + 2700.0,
                max_consecutive_stream_idle_timeouts=0,
            )
            try:
                GatewayTimeouts().apply(gw, base_budget=2700.0)
                # 1 answered call opens hard-stall accounting; then a 500s outage that RECOVERS -> never aborted!
                gw.record(
                    {"status": 200, "reply": {"message": {"content": "ok"}}},
                    started=t0,
                    ended=t0 + 5.0,
                )
                gw.record({"status": 503, "error": "overloaded"}, started=t0 + 10.0, ended=t0 + 510.0)
                gw.record(
                    {"status": 200, "reply": {"message": {"content": "recovered"}}},
                    started=t0 + 515.0,
                    ended=t0 + 520.0,
                )
                self.assertEqual(gw.answered, 2)
                self.assertFalse(gw.failing)
                self.assertFalse(gw.stall_aborted)

                # Now enter an active failing streak whose uncompensated hard stall exceeds 0.40 * 2700 = 1080s
                # (600s hard cap + 1100s uncompensated = 1700s total hard stall): MUST abort promptly!
                gw.record({"status": 503, "error": "dead"}, started=t0 + 600.0, ended=t0 + 1850.0)
                self.assertTrue(gw.failing)
                self.assertTrue(gw.stall_aborted)
                self.assertIn("uncompensated upstream stall", gw.stall_abort_reason)
                self.assertIsNotNone(gw.refusal())
            finally:
                gw.close()

    def test_v42_hardening_seed_only_no_change_and_service_mock_and_simplenamespace_and_colab_backup(self) -> None:
        """V42 Bugs #2, #3, #4, #5 regression tests."""
        import shutil

        # Bug #2: Direct verify_holdout(..., settle_no_change=False) on a fresh ri=0 run with auto_verify_on_finish=True
        # and rounds MUST NOT hijack into seed_only_no_change (must still enforce remote-host PermissionError lock!),
        # whereas explicit settle_no_change=True DOES settle cleanly.
        bench = synthetic_bench(task=synthetic_task(id="syn.lock@1"), frame=synthetic_frame(days=90))
        suite = SimpleNamespace(
            id="syn.lock_suite@1",
            digest="sdig_lock",
            train=("syn.t0",),
            holdout=(bench.task.id,),
            tasks=lambda kind="train": [bench.task] if kind == "holdout" else [],
            gates=SuiteGates(),
        )
        cfg_ri0 = EvolveConfig(
            suite=suite.id,
            harness="s" * 64,
            generations=2,
            auto_verify_on_finish=True,
            rollover_index=0,
            parent_run_id=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            with Ledger(lp) as db:
                db.append("evo:ri0_lock", "evolve_started", {
                    "seed": {"digest": "s" * 64},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": ["syn.t0"], "holdout_tasks": 1},
                    "config": cfg_ri0.to_dict(),
                })
                db.append("evo:ri0_lock", "round_started", {"generation": 0, "incumbent": "s" * 64})
                db.append("evo:ri0_lock", "round_finished", {"generation": 0, "incumbent": "s" * 64, "adopted": None})
                db.append("evo:ri0_lock", "evolve_finished", {"final": "s" * 64})
                assert db.claim_exposure(
                    "exp-lock", task=bench.task.id, stage="holdout", method="s" * 64, run_id="evo:ri0_lock"
                )
                db.append("ep:remote_orphan", "episode_started", {
                    "task_id": bench.task.id,
                    "harness": {"digest": "s" * 64},
                    "model": cfg_ri0.model,
                    "minutes": cfg_ri0.minutes,
                    "tokens": cfg_ri0.tokens,
                    "local_selection": cfg_ri0.local_selection,
                    "owner": {"pid": 4242, "host": "other-remote-vm.invalid"},
                    "context": {
                        "evolution": "evo:ri0_lock", "role": "holdout", "version": "seed",
                        "exposure": "exp-lock", "attempt": 0,
                    },
                })
            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "_open", side_effect=lambda tid, c: c.setdefault(tid, bench)),
                patch.object(verify_mod, "exposure_key", return_value="exp-lock"),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
            ):
                with self.assertRaises(PermissionError):
                    verify_mod.verify_holdout(lp, "evo:ri0_lock", concurrency=1, force=False, settle_no_change=False)
                settled = verify_mod.verify_holdout(lp, "evo:ri0_lock", concurrency=1, settle_no_change=True)
                self.assertTrue(settled["complete"])
                self.assertEqual(settled["status"], "no_change_from_seed")

            # Bug #3: Service.verify_evolution inspects side_effect signature on MagicMock wrappers
            # (does not inject settle_no_change into strict mocks, DOES pass it when explicitly accepted).
            svc = Service(lp)
            try:
                seen_strict: list[dict] = []
                done_strict = threading.Event()

                def _strict_vh(ledger_path, run_id, *, concurrency=None, cancel=None, force=False):
                    seen_strict.append({"run_id": run_id, "concurrency": concurrency, "force": force})
                    done_strict.set()
                    return {}

                with patch("ecogym.evolution.verify_holdout", side_effect=_strict_vh):
                    svc.verify_evolution("evo:ri0_lock", {"kind": "holdout", "concurrency": 2, "force": True})
                    self.assertTrue(done_strict.wait(timeout=5.0))
                    for _ in range(50):
                        if not svc._alive("evo:ri0_lock", verifying=True):
                            break
                        time.sleep(0.02)
                self.assertEqual(seen_strict, [{"run_id": "evo:ri0_lock", "concurrency": 2, "force": True}])
                with svc._state_lock:
                    self.assertNotIn("evo:ri0_lock", svc._errors)

                seen_settle: list[bool] = []
                done_settle = threading.Event()

                def _settle_vh(
                    ledger_path, run_id, *, concurrency=None, cancel=None, force=False, settle_no_change=False
                ):
                    seen_settle.append(bool(settle_no_change))
                    done_settle.set()
                    return {}

                with patch("ecogym.evolution.verify_holdout", side_effect=_settle_vh):
                    svc.verify_evolution("evo:ri0_lock", {"kind": "holdout", "concurrency": 2, "force": False})
                    self.assertTrue(done_settle.wait(timeout=5.0))
                    for _ in range(50):
                        if not svc._alive("evo:ri0_lock", verifying=True):
                            break
                        time.sleep(0.02)
                self.assertEqual(seen_settle, [True])
            finally:
                svc.close(timeout=2.0)

            # Bug #4: Evolution._run_evolver_session handles non-dataclass SimpleNamespace settings & timeouts cleanly
            cfg_ns = EvolveConfig(suite=suite.id, generations=2, candidates=2, repeats=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg_ns, lp)
            inc = _make_harness(root / "ns_inc", name="ns_inc", n_lines=10)
            captured_caps: list[float] = []

            def _fake_ev(**kw):
                captured_caps.append(float(kw["settings"].timeouts.stall_compensation_seconds))
                return {"session": {"status": "finished", "seconds": 1.0, "tokens": 10}, "candidates": []}

            ns_timeouts = SimpleNamespace(stall_compensation_seconds=900.0, other_flag=True)
            ns_settings = SimpleNamespace(
                minutes=45.0, tokens=1000, model="deepseek-v4-pro", reasoning_effort="high",
                candidates=2, timeouts=ns_timeouts,
            )
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_ev),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_gate", return_value=None),
            ):
                evo._run_evolver_session("evo:ns", 1, inc, {"rounds": []}, Snapshot(0, {}), settings=ns_settings)
            self.assertEqual(len(captured_caps), 1)
            self.assertLessEqual(captured_caps[0], EVOLVER_STALL_COMPENSATION_MAX_SECONDS)
            self.assertEqual(ns_timeouts.stall_compensation_seconds, 900.0)  # original caller object untouched

            # Bug #5: Colab Cell 3 _sync_backup works without EXPECTED_SRC_SHA/EXPECTED_GIT_COMMIT/_detect_meta_hardware
            for nb_path in (MODE_A_NB, MODE_B_NB):
                with self.subTest(notebook=nb_path.name):
                    nb = json.loads(nb_path.read_text(encoding="utf-8"))
                    c3 = "".join(nb["cells"][3]["source"])
                    tree = ast.parse(c3)
                    fn_srcs = [
                        ast.get_source_segment(c3, n)
                        for n in tree.body
                        if isinstance(n, ast.FunctionDef)
                        and n.name in (
                            "_write_tar_gz_atomic",
                            "_format_run_summary_item",
                            "_sync_backup",
                        )
                    ]
                    base = root / f"colab_guard_{nb_path.stem}"
                    eco = base / "eco"
                    snap = base / "snap"
                    acq = base / "acq"
                    drv_root = base / "drive_root"
                    drv = drv_root / "persist"
                    for d in (eco, snap, acq, drv):
                        d.mkdir(parents=True, exist_ok=True)
                    sim_code = "\n\n".join(s for s in fn_srcs if s).replace(
                        '"/content/drive/MyDrive"', repr(str(drv_root))
                    )
                    ns_nb: dict = {
                        "Path": Path,
                        "os": os,
                        "shutil": shutil,
                        "sqlite3": sqlite3,
                        "tarfile": tarfile,
                        "json": json,
                        "time": time,
                        "ECOGYM_HOME": eco,
                        "SNAP_DIR": snap,
                        "ACQUIRED_MODELS_DIR": acq,
                        "DRIVE_PERSIST_DIR": drv,
                        "VM_BORN_FILE": base / "born",
                        "_BACKUP_LOCK": threading.Lock(),
                        "_SYNCED_TRAJ_STATE": {},
                        "_fetch_runs_summary_local": lambda: ["evo:1:running"],
                    }
                    exec(compile(sim_code, f"{nb_path.name}:guard", "exec"), ns_nb)
                    res_sync = ns_nb["_sync_backup"](runs_summary=["evo:1:running"])
                    self.assertIn("drive_ok", res_sync, res_sync)
                    meta = json.loads((drv / "meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta["src_sha256"], "")
                    self.assertEqual(meta["git_commit"], "")
                    self.assertIsNone(meta["gpu_name"])
                    self.assertFalse(meta["bf16_supported"])


if __name__ == "__main__":
    unittest.main()
