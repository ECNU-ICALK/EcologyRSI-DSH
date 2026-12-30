"""V40 tests for 24h auto-rollover, Colab 24h contracts, and verified loop.py P0/P1/P2 root fixes.

Covers:
1. EvolveConfig, fold.py, EVOLVE_FIELDS rollover state & validation.
2. Service._maybe_trigger_rollover: strict eligibility, holdout settlement guard,
   strict concurrency-safe idempotency, active-suite guard, and Service._launch auto-trigger.
3. Startup auto-rollover reconciliation from persisted ledger.sqlite3 (fresh VM reconnect).
4. Colab 24h defaults (Cell 3 & Cell 4), opt-in ECOGYM_COLAB_L4_SAFE_CAP_HOURS (no silent 11h clamp),
   start-time deadline computation, and rollover chain keepalive tracking.
5. RC-P1-4: compute_holdout_verify_reserve_seconds decoupled from healthy slow-stream p90.
6. RC-P0-3: Naive-incumbent relay evaluation-scale parity, split-lane isolation, and suite-balanced pooling.
7. RC-P0-5 part 2: Crashed evolver drops placeholder/unverified candidate slots, keeps verified slots,
   and retries once if 0 verified slots remain.
8. RC-P0-6: _check_deterministic_template_nondegrading_superiority rescues single-task incumbent lucky
   spike (IUACAAS) while strictly rejecting genuine candidate degradation.
9. RC-P0-7: Gen-0 non-stock seed invariance pre-check advisory + consecutive no_candidates circuit-breaker.
10. RC-P2-2: candidate_proposed / round_planned template_only & trivial_doc_edit telemetry parity,
    plus INV-9 Winner's Curse guard (never reusing role=="candidate" episodes).
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, save_predictions
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.fold import AFTER_FINISH, EVENT_KINDS, fold, summary
from ecogym.evolution.loop import (
    CONSECUTIVE_NO_CANDIDATES_CIRCUIT_BREAKER,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _consecutive_no_candidates_blocker_streak,
    _extract_seed_invariance_advisory,
    _filter_crashed_session_candidates,
    compute_holdout_verify_reserve_seconds,
)
from ecogym.harness import Harness
from ecogym.kernel.ledger import Ledger
from ecogym.service import EVOLVE_FIELDS, Service
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[2]
MODE_A_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeA_CPU_C32.ipynb"
MODE_B_NB = REPO_ROOT / "colab" / "EcologyRSI_Colab_V16_AllDomains_ModeB_GPU_C16.ipynb"


def _make_harness(
    root: Path,
    *,
    name: str = "inc",
    code: str = (
        "class Predictor:\n"
        "    def fit(self, history, spec): return self\n"
        "    def predict(self, history, future, spec): return {}\n"
    ),
    instructions: str = "Follow protocol cleanly.\n",
) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "template" / "predictor.py").write_text(code, encoding="utf-8")
    (root / "instructions.md").write_text(instructions, encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(root)


def _make_stage_eval(stage, target_skill: float, *, seed: int = 0, name: str = "m") -> Evaluation:
    rng = np.random.default_rng(seed)
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(target_skill))
    jitter = rng.normal(0.0, 0.002, size=stage.size)
    mult = np.clip(raw_target + jitter, 0.05, 2.0)
    pred = obs + err_base * mult[None, :]
    ev = Evaluation(Genome(name, {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - target_skill) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome(name, {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    role: str = "incumbent",
    harness: str = "inc0",
    candidate: str | None = None,
    status: str = "finished",
    scored_start: bool = False,
    fast_track: bool = False,
    seconds: float = 1200.0,
    extra: dict | None = None,
) -> dict:
    return {
        "episode": ep_id,
        "task": task_id,
        "role": role,
        "harness": harness,
        "candidate": candidate,
        "status": status,
        "score": score,
        "score_status": "ok",
        "score_stage": "model_selection",
        "score_limits_match": True,
        "judge_protocol": JUDGE_PROTOCOL,
        "predictions": f"/tmp/{ep_id}.npz",
        "predictions_digest": f"pd_{ep_id}",
        "scored_start": scored_start,
        "fast_track": fast_track,
        "seconds": seconds,
        **(extra or {}),
    }


def _seed_finished_rollover_run(
    ledger_path: Path,
    run_id: str,
    *,
    suite_id: str = "greenhouse.control.climate@1",
    seed_digest: str = "a" * 64,
    incumbent_digest: str = "b" * 64,
    planned_generations: int = 10,
    last_generation: int = 2,
    reason: str = "wall_clock_deadline",
    auto_rollover: bool = True,
    rollover_session_hours: float = 24.0,
    max_rollovers: int = 8,
    parent_run_id: str | None = None,
    rollover_index: int = 0,
    auto_verify_on_finish: bool = True,
    holdout_tasks: int = 2,
    holdout_verified: bool = True,
    holdout_failed: bool = False,
    label: str = "Colab Run",
) -> None:
    cfg = EvolveConfig(
        suite=suite_id,
        harness=seed_digest,
        generations=planned_generations,
        concurrency=8,
        repeats=2,
        minutes=35.0,
        auto_verify_on_finish=auto_verify_on_finish,
        auto_rollover=auto_rollover,
        rollover_session_hours=rollover_session_hours,
        max_rollovers=max_rollovers,
        parent_run_id=parent_run_id,
        rollover_index=rollover_index,
        model_tools_enabled=True,
        model_pretrained_enabled=True,
    )
    with Ledger(ledger_path) as db:
        db.append(run_id, "evolve_started", {
            "label": label,
            "config": cfg.to_dict(),
            "auto_rollover": auto_rollover,
            "rollover_session_hours": rollover_session_hours,
            "max_rollovers": max_rollovers,
            "parent_run_id": parent_run_id,
            "rollover_index": rollover_index,
            "suite": {
                "id": suite_id,
                "title": "Test Suite",
                "digest": "sdig1",
                "train": ["syn:t0", "syn:t1"],
                "holdout_tasks": holdout_tasks,
            },
            "seed": {"digest": seed_digest, "name": "seed", "behavior": "b_seed"},
        })
        for g in range(max(0, last_generation + 1)):
            inc_after = incumbent_digest if g == last_generation else seed_digest
            db.append(run_id, "round_started", {"generation": g, "incumbent": seed_digest})
            db.append(run_id, "round_finished", {
                "generation": g,
                "incumbent": inc_after,
                "adopted": "a" if (g == last_generation and incumbent_digest != seed_digest) else None,
            })
        db.append(run_id, "evolve_finished", {
            "final": incumbent_digest,
            "ended_early": reason == "wall_clock_deadline",
            "reason": reason,
            "planned_generations": planned_generations,
            "last_generation": last_generation,
            "auto_rollover": auto_rollover,
            "rollover_session_hours": rollover_session_hours,
            "max_rollovers": max_rollovers,
            "parent_run_id": parent_run_id,
            "rollover_index": rollover_index,
        })
        if holdout_verified:
            db.append(run_id, "holdout_verified", {
                "complete": True,
                "decision": {"adopted": True, "delta": 0.08, "interval": [0.02, 0.14], "reason": "improved"},
            })
        elif holdout_failed:
            db.append(run_id, "verify_failed", {
                "kind": "holdout",
                "stage": None,
                "error_type": "RuntimeError",
                "message": "holdout boom",
                "error": "verification failed: RuntimeError: holdout boom",
            })


class TestV40RolloverConfigFoldAndService(unittest.TestCase):
    """Tests for 24h budget + automatic immediate chained continuation rollover."""

    def test_evolve_config_rollover_fields_validation_and_fold_tracking(self) -> None:
        cfg_default = EvolveConfig(suite="syn")
        self.assertFalse(cfg_default.auto_rollover)
        self.assertEqual(cfg_default.rollover_session_hours, 24.0)
        self.assertEqual(cfg_default.max_rollovers, 8)
        self.assertIsNone(cfg_default.parent_run_id)
        self.assertEqual(cfg_default.rollover_index, 0)

        cfg_custom = EvolveConfig(
            suite="syn",
            auto_rollover=True,
            rollover_session_hours=18.5,
            max_rollovers=5,
            parent_run_id="  evo:parent01  ",
            rollover_index=2,
        )
        self.assertEqual(cfg_custom.parent_run_id, "evo:parent01")
        rt = EvolveConfig.from_dict(cfg_custom.to_dict())
        self.assertEqual(rt, cfg_custom)

        for bad_kwargs in (
            {"auto_rollover": "yes"},
            {"rollover_session_hours": 0.0},
            {"rollover_session_hours": -5.0},
            {"rollover_session_hours": True},
            {"max_rollovers": -1},
            {"max_rollovers": True},
            {"rollover_index": -1},
            {"rollover_index": False},
            {"parent_run_id": 123},
        ):
            with self.subTest(bad=bad_kwargs), self.assertRaises(ValueError):
                EvolveConfig(suite="syn", **bad_kwargs)

        for fld in ("auto_rollover", "rollover_session_hours", "max_rollovers", "parent_run_id", "rollover_index"):
            self.assertIn(fld, EVOLVE_FIELDS)
        self.assertIn("rollover_triggered", EVENT_KINDS)
        self.assertIn("rollover_triggered", AFTER_FINISH)

        # Verify fold() + summary() track rollover fields AND rollover_triggered AFTER evolve_finished!
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            _seed_finished_rollover_run(
                lp,
                "evo:root01",
                parent_run_id="evo:root00",
                rollover_index=1,
                rollover_session_hours=24.0,
                max_rollovers=6,
                auto_rollover=True,
            )
            with Ledger(lp) as db:
                db.append("evo:root01", "rollover_triggered", {"child_run_id": "evo:child02", "rollover_index": 2})
                view = fold(db.events("evo:root01"))
            self.assertEqual(view["parent_run_id"], "evo:root00")
            self.assertEqual(view["rollover_index"], 1)
            self.assertTrue(view["auto_rollover"])
            self.assertEqual(view["rollover_session_hours"], 24.0)
            self.assertEqual(view["max_rollovers"], 6)
            self.assertEqual(view["rollover_child_run_id"], "evo:child02")
            self.assertEqual(view.get("ignored_after_finish", 0), 0)

            s = summary(view)
            self.assertEqual(s["parent_run_id"], "evo:root00")
            self.assertEqual(s["rollover_index"], 1)
            self.assertTrue(s["auto_rollover"])
            self.assertEqual(s["rollover_session_hours"], 24.0)
            self.assertEqual(s["max_rollovers"], 6)
            self.assertEqual(s["rollover_child_run_id"], "evo:child02")
            self.assertEqual(s["finish_reason"], "wall_clock_deadline")

    def test_service_maybe_trigger_rollover_gates_holdout_and_strict_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            seed_dig = "1" * 64
            inc_dig = "2" * 64
            # 1) Holdout NOT yet settled -> MUST NOT roll over prematurely!
            _seed_finished_rollover_run(
                lp,
                "evo:p1",
                seed_digest=seed_dig,
                incumbent_digest=inc_dig,
                planned_generations=10,
                last_generation=2,
                auto_verify_on_finish=True,
                holdout_tasks=2,
                holdout_verified=False,
            )
            svc = Service(lp)
            try:
                launched_bodies: list[dict] = []

                def _fake_start(body: dict) -> dict:
                    launched_bodies.append(copy.deepcopy(body))
                    cid = f"evo:child{len(launched_bodies):02d}"
                    cfg_c = EvolveConfig(
                        suite=body["suite"],
                        harness=body["harness"],
                        generations=int(body["generations"]),
                        use_prior_runs=bool(body["use_prior_runs"]),
                        deadline_unix=float(body["deadline_unix"]),
                        auto_rollover=bool(body["auto_rollover"]),
                        rollover_session_hours=float(body["rollover_session_hours"]),
                        max_rollovers=int(body["max_rollovers"]),
                        parent_run_id=body["parent_run_id"],
                        rollover_index=int(body["rollover_index"]),
                    )
                    with Ledger(lp) as db:
                        db.append(cid, "evolve_started", {
                            "label": body.get("label", ""),
                            "config": cfg_c.to_dict(),
                            "auto_rollover": cfg_c.auto_rollover,
                            "rollover_session_hours": cfg_c.rollover_session_hours,
                            "max_rollovers": cfg_c.max_rollovers,
                            "parent_run_id": cfg_c.parent_run_id,
                            "rollover_index": cfg_c.rollover_index,
                            "suite": {"id": body["suite"], "train": ["syn:t0"], "holdout_tasks": 2},
                            "seed": {"digest": body["harness"], "name": "inc", "behavior": "b_inc"},
                        })
                    return {"run_id": cid}

                with patch.object(svc, "start_evolution", side_effect=_fake_start):
                    # Before holdout completes: MUST NOT trigger!
                    self.assertIsNone(svc._maybe_trigger_rollover("evo:p1"))
                    self.assertEqual(launched_bodies, [])

                    # Now holdout completes -> triggers ONCE, inheriting incumbent + remaining gens!
                    with Ledger(lp) as db:
                        db.append("evo:p1", "holdout_verified", {
                            "complete": True,
                            "decision": {
                                "adopted": True, "delta": 0.10, "interval": [0.04, 0.16], "reason": "improved"
                            },
                        })

                    # Concurrent blast from 6 threads -> STRICTLY idempotent (exactly 1 launch)!
                    results: list[dict | None] = []
                    barrier = threading.Barrier(6)

                    def _worker() -> None:
                        barrier.wait()
                        results.append(svc._maybe_trigger_rollover("evo:p1"))

                    threads = [threading.Thread(target=_worker) for _ in range(6)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()

                    non_none = [r for r in results if r is not None]
                    self.assertEqual(len(non_none), 1, f"Expected exactly 1 rollover trigger, got {non_none}")
                    self.assertEqual(len(launched_bodies), 1)
                    child_req = launched_bodies[0]
                    self.assertEqual(child_req["harness"], inc_dig)
                    self.assertTrue(child_req["use_prior_runs"])
                    self.assertEqual(child_req["generations"], 8)  # 10 - 2
                    self.assertEqual(child_req["parent_run_id"], "evo:p1")
                    self.assertEqual(child_req["rollover_index"], 1)
                    self.assertTrue(child_req["auto_rollover"])
                    self.assertEqual(child_req["rollover_session_hours"], 24.0)
                    self.assertEqual(child_req["max_rollovers"], 8)
                    self.assertEqual(child_req["concurrency"], 8)
                    self.assertTrue(child_req["model_tools_enabled"])
                    self.assertTrue(child_req["model_pretrained_enabled"])
                    self.assertAlmostEqual(
                        child_req["deadline_unix"] - time.time(), 24.0 * 3600.0, delta=30.0
                    )

                    # Parent view now links directly to rollover_child_run_id!
                    parent_view = svc.evolution("evo:p1")
                    self.assertEqual(parent_view["rollover_child_run_id"], "evo:child01")

                    # Subsequent sequential call is a no-op
                    self.assertIsNone(svc._maybe_trigger_rollover("evo:p1"))
                    self.assertEqual(len(launched_bodies), 1)
            finally:
                svc.close(timeout=2.0)

    def test_rollover_negative_guards_and_startup_reconciliation_from_persisted_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            # Ineligible 1: auto_rollover=False
            _seed_finished_rollover_run(lp, "evo:off", suite_id="suite_off", auto_rollover=False)
            # Ineligible 2: completed all planned generations (10/10)
            _seed_finished_rollover_run(
                lp, "evo:done", suite_id="suite_done", planned_generations=10, last_generation=10
            )
            # Ineligible 3: hit max_rollovers cap (rollover_index == max_rollovers)
            _seed_finished_rollover_run(lp, "evo:capped", suite_id="suite_cap", rollover_index=8, max_rollovers=8)
            # Ineligible 4: finished due to circuit breaker (NOT wall_clock_deadline!)
            _seed_finished_rollover_run(
                lp,
                "evo:cb",
                suite_id="suite_cb",
                reason="consecutive_no_candidates_circuit_breaker",
            )
            # Eligible: finished on wall_clock_deadline, auto_rollover=True, holdout settled, 3/10 gens done!
            _seed_finished_rollover_run(
                lp,
                "evo:ready",
                suite_id="suite_ready",
                seed_digest="a" * 64,
                incumbent_digest="c" * 64,
                planned_generations=10,
                last_generation=3,
                rollover_index=0,
                max_rollovers=8,
                holdout_verified=True,
                label="GH1 Mode B",
            )

            # Fresh Service instance booting against persisted ledger.sqlite3!
            svc = Service(lp)
            try:
                started_reqs: list[dict] = []

                def _fake_start(body: dict) -> dict:
                    started_reqs.append(copy.deepcopy(body))
                    cid = "evo:reconciled01"
                    with Ledger(lp) as db:
                        db.append(cid, "evolve_started", {
                            "label": body.get("label", ""),
                            "config": EvolveConfig(
                                suite=body["suite"],
                                harness=body["harness"],
                                generations=int(body["generations"]),
                                use_prior_runs=True,
                                auto_rollover=True,
                                parent_run_id=body["parent_run_id"],
                                rollover_index=int(body["rollover_index"]),
                            ).to_dict(),
                            "parent_run_id": body["parent_run_id"],
                            "rollover_index": int(body["rollover_index"]),
                            "auto_rollover": True,
                            "suite": {"id": body["suite"], "train": ["syn:t0"], "holdout_tasks": 2},
                            "seed": {"digest": body["harness"], "name": "inc", "behavior": "b_inc"},
                        })
                    return {"run_id": cid}

                with patch.object(svc, "start_evolution", side_effect=_fake_start):
                    dry_items = svc.reconcile_rollovers(dry=True)
                    self.assertEqual([d["parent_run_id"] for d in dry_items], ["evo:ready"])
                    self.assertFalse(dry_items[0]["triggered"])
                    self.assertEqual(started_reqs, [])

                    # Real startup reconciliation (via HTTP/method API) launches ONLY evo:ready!
                    resp = svc.reconcile_rollovers_api({"concurrency": 12, "rollover_session_hours": 24.0})
                    items = resp["rollovers"]
                    self.assertEqual(len(items), 1)
                    self.assertEqual(items[0]["parent_run_id"], "evo:ready")
                    self.assertEqual(items[0]["child_run_id"], "evo:reconciled01")
                    self.assertTrue(items[0]["triggered"])
                    self.assertEqual(started_reqs[0]["harness"], "c" * 64)
                    self.assertEqual(started_reqs[0]["generations"], 7)  # 10 - 3
                    self.assertEqual(started_reqs[0]["concurrency"], 12)
                    self.assertIn("[rollover #1]", started_reqs[0]["label"])

                    # Re-running startup reconciliation is strictly idempotent!
                    self.assertEqual(svc.reconcile_rollovers(), [])
                    self.assertEqual(len(started_reqs), 1)
            finally:
                svc.close(timeout=2.0)

    def test_service_launch_triggers_rollover_immediately_after_run_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            svc = Service(lp)
            try:
                triggered_event = threading.Event()
                triggered_args: list[str] = []

                class _FakeEvolution:
                    def __init__(self) -> None:
                        self.cancel = threading.Event()
                        self.stop_reason = None

                    def run(self, run_id: str, *, stop=None) -> dict:
                        _seed_finished_rollover_run(
                            lp,
                            run_id,
                            planned_generations=10,
                            last_generation=2,
                            auto_rollover=True,
                            holdout_verified=True,
                        )
                        return {"final": "b" * 64, "reason": "wall_clock_deadline"}

                orig_trigger = svc._maybe_trigger_rollover

                def _spy_trigger(rid: str, **kw):
                    triggered_args.append(rid)
                    res = orig_trigger(rid, **kw)
                    triggered_event.set()
                    return res

                with (
                    patch.object(svc, "_maybe_trigger_rollover", side_effect=_spy_trigger),
                    patch.object(svc, "start_evolution", return_value={"run_id": "evo:child_auto"}) as mock_start,
                ):
                    with svc._jobs:
                        svc._launch("evo:auto_src", _FakeEvolution())
                    self.assertTrue(triggered_event.wait(timeout=5.0))
                    self.assertEqual(triggered_args, ["evo:auto_src"])
                    mock_start.assert_called_once()
                    self.assertEqual(mock_start.call_args.args[0]["parent_run_id"], "evo:auto_src")
                    self.assertEqual(mock_start.call_args.args[0]["rollover_index"], 1)
                    self.assertEqual(mock_start.call_args.args[0]["generations"], 8)
            finally:
                svc.close(timeout=2.0)


class TestV40Colab24hAndOptInL4Cap(unittest.TestCase):
    """Tests for Colab 24h defaults, opt-in L4 cap, start-time deadlines, and keepalive chain tracking."""

    def test_both_colab_templates_default_24h_and_no_silent_11h_clamp(self) -> None:
        for nb_path, is_mode_b in ((MODE_A_NB, False), (MODE_B_NB, True)):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c3 = "".join(nb["cells"][3]["source"])
                c4 = "".join(nb["cells"][4]["source"])
                self.assertIn('os.environ.get("ECOGYM_COLAB_MAX_HOURS", "24.0")', c3)
                self.assertIn('ECOGYM_COLAB_MAX_HOURS = float(os.environ.get("ECOGYM_COLAB_MAX_HOURS", "24.0"))', c4)
                self.assertNotIn('"10.5"', c3)
                self.assertNotIn('"10.5"', c4)
                self.assertIn("time.time() + ECOGYM_COLAB_MAX_HOURS * 3600.0", c4)
                self.assertNotIn("born + ECOGYM_COLAB_MAX_HOURS * 3600.0", c4)
                self.assertIn("ECOGYM_AUTO_ROLLOVER", c4)
                self.assertIn("ECOGYM_MAX_ROLLOVERS", c4)
                self.assertIn("ECOGYM_CHAIN_HARNESS", c4)
                self.assertIn("rollover_child_run_id", c4)
                self.assertIn("/api/evolutions/reconcile-rollovers", c4)
                # No premature 11.0h keepalive exit!
                self.assertNotIn("age_h >= max(ECOGYM_COLAB_MAX_HOURS + 0.5, 11.0)", c4)
                if is_mode_b:
                    self.assertIn("ECOGYM_COLAB_L4_SAFE_CAP_HOURS", c4)
                    self.assertNotIn("ECOGYM_COLAB_MAX_HOURS = 11.0", c4)

    def test_mode_b_opt_in_l4_safe_cap_behavior(self) -> None:
        nb_b = json.loads(MODE_B_NB.read_text(encoding="utf-8"))
        c4 = "".join(nb_b["cells"][4]["source"])
        # Extract the top configuration block before _BASE_EVOLVE_CFG
        head = c4.split("_BASE_EVOLVE_CFG", 1)[0]

        def _eval_max_hours(env_overrides: dict[str, str], gpu_name: str) -> float:
            ns: dict = {}
            fake_env = {k: v for k, v in os.environ.items() if not k.startswith("ECOGYM_")}
            fake_env.update(env_overrides)
            with (
                patch.dict(os.environ, fake_env, clear=True),
                patch.object(subprocess, "check_output", return_value=f"{gpu_name}\n"),
            ):
                exec(compile(head, "<mode_b_head>", "exec"), ns, ns)
            return float(ns["ECOGYM_COLAB_MAX_HOURS"])

        # Default on L4 GPU (ECOGYM_COLAB_L4_SAFE_CAP_HOURS unset / 0): respects full 24.0h!
        self.assertEqual(_eval_max_hours({}, "NVIDIA L4"), 24.0)
        # Default on A100 GPU: respects full 24.0h!
        self.assertEqual(_eval_max_hours({}, "NVIDIA A100-SXM4-80GB"), 24.0)
        # Opt-in ECOGYM_COLAB_L4_SAFE_CAP_HOURS=11.0 on L4 -> caps cleanly to 11.0h!
        self.assertEqual(_eval_max_hours({"ECOGYM_COLAB_L4_SAFE_CAP_HOURS": "11.0"}, "NVIDIA L4"), 11.0)
        # Opt-in ECOGYM_COLAB_L4_SAFE_CAP_HOURS=11.0 on A100 -> stays 24.0h (non-L4)!
        self.assertEqual(_eval_max_hours({"ECOGYM_COLAB_L4_SAFE_CAP_HOURS": "11.0"}, "NVIDIA A100-SXM4-80GB"), 24.0)
        # Opt-in cap overridden by ECOGYM_COLAB_ALLOW_OVER_11H=1 -> stays 24.0h!
        self.assertEqual(
            _eval_max_hours(
                {"ECOGYM_COLAB_L4_SAFE_CAP_HOURS": "11.0", "ECOGYM_COLAB_ALLOW_OVER_11H": "1"},
                "NVIDIA L4",
            ),
            24.0,
        )


class TestV40LoopRootFixes(unittest.TestCase):
    """Regression tests for RC-P1-4, RC-P0-3, RC-P0-5p2, RC-P0-6, RC-P0-7, RC-P2-2, and INV-9."""

    def test_rc_p1_4_holdout_reserve_decoupled_from_healthy_slow_stream_p90(self) -> None:
        cfg = EvolveConfig(
            suite="microcosm.control.world_model@2",
            auto_verify_on_finish=True,
            holdout_verify_reserve_seconds=2400.0,
            minutes=35.0,  # nominal_ep_s = 2100.0
            repeats=2,
            concurrency=8,  # 2 arms * 2 holdout * 2 reps = 8 -> 1 wave
        )

        def _view(durs: list[float], *, bad_count: int = 0, cap_sat_count: int = 0) -> dict:
            eps = []
            for i, d in enumerate(durs):
                st = "timeout" if i < bad_count else "finished"
                ex = {"throttle_cap_saturated": True} if i < cap_sat_count else {}
                eps.append(_make_ep(f"ep:r:{i}", f"syn:t{i % 4}", 0.25, status=st, seconds=d, extra=ex))
            return {
                "seed": {"digest": "s0"},
                "incumbent": "c1",
                "suite": {"holdout_tasks": 2},
                "rounds": [{"generation": 1, "finished": True, "episodes": eps}],
            }

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_HOLDOUT_RESERVE_MINUTES", None)
            # V40 SSoT: C=8, 2 arms, 2 holdout -> target R=4 -> 2 waves (so R=4 is never starved!).
            # 1) Exact V39 mc2_mode_b profile: p90=2485.46s (> 1.05*2100=2205s), 0% failures!
            #    MUST use retry_mult=0.25 (NOT 1.0!): 2*2485.46 + 0.25*2485.46 + 300 = 5892.3s (vs 7756.4s at 1.0!)
            r_mc2 = compute_holdout_verify_reserve_seconds(cfg, _view([2485.46] * 48, bad_count=0))
            self.assertAlmostEqual(r_mc2, round(2485.46 * 2.25 + 300.0, 1), places=1)
            self.assertGreaterEqual(r_mc2, 4500.0)  # enough for R=4 (2 waves * 2100 + 300 = 4500s)

            # 2) Exact V39 gh1_mode_b profile: p90=2689.6s, 2/68 = 2.9% bad (< 10%):
            #    MUST use retry_mult=0.50: 2*2689.6 + 0.50*2689.6 + 300 = 7024.0s (vs 8368.8s at 1.0!)
            r_gh1 = compute_holdout_verify_reserve_seconds(cfg, _view([2689.6] * 68, bad_count=2))
            self.assertAlmostEqual(r_gh1, round(2689.6 * 2.50 + 300.0, 1), places=1)

            # 3) >=10% failure rate at p90=2485.46s -> MUST use retry_mult=1.0 (7756.4s)!
            r_fail = compute_holdout_verify_reserve_seconds(cfg, _view([2485.46] * 20, bad_count=2))
            self.assertAlmostEqual(r_fail, round(2485.46 * 3.0 + 300.0, 1), places=1)

            # 4) >=10% explicit throttle_cap_saturated even with status=finished -> MUST use retry_mult=1.0!
            r_sat = compute_holdout_verify_reserve_seconds(cfg, _view([2485.46] * 20, bad_count=0, cap_sat_count=2))
            self.assertAlmostEqual(r_sat, round(2485.46 * 3.0 + 300.0, 1), places=1)

    def test_rc_p0_3_naive_incumbent_relay_scale_parity_and_split_lane_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]
            suite = SimpleNamespace(
                id="syn_naive_relay",
                title="syn_naive_relay",
                train=[t.id for t in tasks],
                holdout=[],
                digest="sd_nr",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=False),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_naive_relay", generations=3, candidates=2, repeats=2, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            seed_h = _make_harness(root / "seed", name="seed", code="V = 0\n")
            tpl_h = _make_harness(root / "tpl", name="tpl", code="V = 1\n")
            wf_h = _make_harness(root / "wf", name="wf", code="V = 1\n", instructions="Substantive workflow edit.\n")

            # Naive incumbent (seed raw template = 0.0000) with Gen-0 agent baseline = +0.0597 (lake1_mode_a!)
            baseline = {t.id: 0.0597 for t in tasks}
            view_naive = {
                "seed": {"digest": seed_h.digest, "name": "seed", "behavior": "b_seed"},
                "incumbent": seed_h.digest,
                "rounds": [{
                    "generation": 0,
                    "finished": True,
                    "incumbent_after": seed_h.digest,
                    "episodes": [
                        _make_ep(f"ep:g0:{i}", t.id, 0.0597, harness=seed_h.digest) for i, t in enumerate(tasks)
                    ],
                    "template_attribution": {
                        "arms": {
                            "incumbent": {
                                "harness": seed_h.digest,
                                "tasks": {
                                    t.id: {
                                        "template": {"status": "ok", "score": 0.0000},
                                        "episode_mean": 0.0597,
                                        "episode_over_template": 0.0597,
                                        "n_episodes": 2,
                                        "keep_rate": 0.0,
                                    }
                                    for t in tasks
                                },
                            }
                        }
                    },
                }],
            }

            tpl_cands = [{"name": "r1a", "digest": tpl_h.digest, "harness": tpl_h, "template_only": True}]
            wf_cands = [{
                "name": "r1b", "digest": wf_h.digest, "harness": wf_h,
                "template_only": False, "trivial_doc_edit": False,
            }]

            # 1) Pure template candidates on naive incumbent MUST judge incumbent on template scale: (True, True)!
            self.assertEqual(
                evo._relay_stage_fast_track(
                    1, tpl_cands, [], view_naive, stage_tasks=tasks[:2], incumbent_baseline=baseline
                ),
                (True, True),
            )
            # 2) Substantive workflow edits route to agent_lane (split-lane isolation preserved!)
            ft_l, ag_l, j_inc = evo._relay_stage_lane_plan(
                1, [*tpl_cands, *wf_cands], [], view_naive, stage_tasks=tasks[:2], incumbent_baseline=baseline
            )
            self.assertEqual([c["name"] for c in ft_l], ["r1a"])
            self.assertEqual([c["name"] for c in ag_l], ["r1b"])
            self.assertTrue(j_inc)

            # 3) Full _relay_propose: +0.037 template beats naive 0.0000 template & advances!
            run_id = "evo:naive_relay_ok"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": "syn_naive_relay", "train": [t.id for t in tasks], "digest": "sd_nr"},
                    "seed": {"digest": seed_h.digest, "name": "seed", "behavior": "b_seed"},
                })
                db.append(run_id, "round_started", {"generation": 0, "incumbent": seed_h.digest})
                db.append(run_id, "episodes_finished", {"episodes": view_naive["rounds"][0]["episodes"]})
                db.append(run_id, "round_finished", {"generation": 0, "incumbent": seed_h.digest, "adopted": None})
                db.append(run_id, "template_attribution_checked", {
                    "generation": 0,
                    "round_plan": None,
                    "arms": view_naive["rounds"][0]["template_attribution"]["arms"],
                })
                db.append(run_id, "round_started", {"generation": 1, "incumbent": seed_h.digest})

            seen_ft_jobs: list[list[tuple[str, str | None]]] = []

            def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, relay_stage=None, notify=True):
                seen_ft_jobs.append([(role, cname) for _, role, cname in jobs])
                out = []
                for h_obj, role, cname in jobs:
                    sc = 0.0000 if role == "incumbent" else 0.0370
                    for t in (tasks or ()):
                        out.append(_make_ep(
                            f"fast:{relay_stage}:{role}:{cname}:{t.id}",
                            t.id,
                            sc,
                            role=role,
                            harness=h_obj.digest,
                            candidate=cname,
                            scored_start=True,
                            fast_track=True,
                        ))
                return out

            def _fake_plan_stage(_rid, _gen, stage, *_a, **_kw):
                st_tasks = tasks[:2] if stage == 1 else tasks[2:]
                cand_item = {
                    "name": f"r{stage}a",
                    "local_name": "a",
                    "label": f"g1r{stage}a",
                    "origin_label": f"g1r{stage}a",
                    "digest": tpl_h.digest,
                    "behavior": "b_tpl",
                    "harness": tpl_h,
                    "template_only": True,
                    "summary": "Better template",
                    "proposal": "Real physics template",
                    "changes": [
                        {"path": "template/predictor.py", "status": "modified", "added": 5, "removed": 1, "patch": ""}
                    ],
                }
                return f"sp_{stage}", st_tasks, [cand_item]

            snap = Snapshot(0, {t.id: None for t in tasks})
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: tpl_h if d == tpl_h.digest else seed_h),
                patch.object(evo, "_base_measurement", return_value="bm0"),
                patch.object(evo, "_orchestration_digest", return_value="od0"),
                patch.object(evo, "_load_relay_stage_checkpoints", return_value={}),
                patch.object(evo, "_incumbent_baseline", return_value=baseline),
                patch.object(evo, "_incumbent_prior_entries", return_value={}),
                patch.object(evo, "_plan_relay_stage", side_effect=_fake_plan_stage),
                patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
            ):
                promoted = evo._relay_propose(run_id, 1, seed_h, view_naive, State(1, seed_h.digest, set()), snap, "m0")

            # Incumbent raw template WAS judged alongside candidate in BOTH stages -> +0.037 promoted!
            self.assertTrue(promoted, "Feasible +0.037 template must advance out of naive-incumbent relay!")
            self.assertEqual(promoted[0]["digest"], tpl_h.digest)
            self.assertGreater(promoted[0]["relay_origin"]["mean_delta"], 0.03)
            self.assertTrue(all(("incumbent", None) in batch for batch in seen_ft_jobs))
            # Outer Final Round stays stochastic (fast_track=False) against Gen-0 agent baseline!
            self.assertFalse(evo._fast_track(1, promoted, view_naive))
            # Fast-track relay incumbent entries NEVER leak into stochastic _unbiased_incumbent_pool_entries!
            live_v = evo.view(run_id)
            pool = evo._unbiased_incumbent_pool_entries(live_v, seed_h, snap, "m0", 1, require_suite_balanced=True)
            for eps_list in pool.values():
                self.assertTrue(all(not e.get("fast_track") for e in eps_list))

    def test_rc_p0_5_crashed_evolver_drops_placeholders_keeps_verified_and_retries_if_empty(self) -> None:
        verified_a = {
            "name": "a",
            "status": "proposed",
            "ok": True,
            "proposal": "# 候选 a\n\n## 假设\nVerified causal feature update.\n",
            "smoke": {"status": "ok", "score": 0.312},
            "problems": [],
        }
        placeholder_b = {
            "name": "b",
            "status": "proposed",
            "ok": True,
            "proposal": "# 候选 b（宿主生成的占位提案：评审没有写提案）\n\n评审没有写。\n",
            "smoke": {"status": "ok", "score": 0.290},
            "problems": [],
        }
        unverified_c = {
            "name": "c",
            "status": "proposed",
            "ok": True,
            "proposal": "# 候选 c\n\nReal text but crashed before check_candidate.\n",
            "smoke": None,
            "problems": [],
        }

        cleaned, dropped = _filter_crashed_session_candidates([verified_a, placeholder_b, unverified_c])
        self.assertEqual(dropped, ["b", "c"])
        by_name = {c["name"]: c for c in cleaned}
        self.assertEqual(by_name["a"]["status"], "proposed")
        self.assertEqual(by_name["b"]["status"], "crashed_unverified_dropped")
        self.assertEqual(by_name["c"]["status"], "crashed_unverified_dropped")

        # Integration with Evolution._run_evolver_session:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id="syn:t0", dataset="g0")]
            suite = SimpleNamespace(
                id="syn_crash",
                title="syn_crash",
                train=["syn:t0"],
                holdout=[],
                digest="sd_cr",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_crash", generations=2, candidates=2, repeats=1, outage_minutes=0.0)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            inc_h = _make_harness(root / "inc", name="inc")
            run_id = "evo:crash01"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": "syn_crash", "train": ["syn:t0"], "digest": "sd_cr"},
                    "seed": {"digest": inc_h.digest, "name": "inc", "behavior": "b_inc"},
                })
            view = evo.view(run_id)
            snap = Snapshot(0, {"syn:t0": None})
            from ecogym.evolution.evolver import EvolverSettings

            settings = EvolverSettings(minutes=30.0, tokens=1_000_000, model="deepseek-v4-pro", candidates=2)

            # Case 1: crashed with verified slot a + placeholder slot b -> keeps a, drops b, NO rerun!
            calls_1 = []

            def _fake_ev_keep_a(**_kw):
                calls_1.append(1)
                return {
                    "session": {"status": "crashed", "seconds": 900.0, "tokens": 1000, "metered_tokens": 1000},
                    "candidates": [copy.deepcopy(verified_a), copy.deepcopy(placeholder_b)],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_ev_keep_a),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_check_seed_invariance_advisory", return_value=None),
            ):
                out1 = evo._run_evolver_session(run_id, 1, inc_h, view, snap, settings=settings)
            self.assertEqual(len(calls_1), 1)
            self.assertEqual(out1["session"]["dropped_crashed_candidates"], ["b"])
            self.assertEqual([c["name"] for c in out1["candidates"] if c["status"] == "proposed"], ["a"])

            # Case 2: crashed with ONLY placeholder slot b -> 0 verified remain -> triggers retry once!
            calls_2 = []

            def _fake_ev_retry(**_kw):
                calls_2.append(1)
                if len(calls_2) == 1:
                    return {
                        "session": {"status": "crashed", "seconds": 900.0, "tokens": 1000, "metered_tokens": 1000},
                        "candidates": [copy.deepcopy(placeholder_b)],
                    }
                return {
                    "session": {"status": "finished", "seconds": 500.0, "tokens": 1000, "metered_tokens": 1000},
                    "candidates": [copy.deepcopy(verified_a)],
                }

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_fake_ev_retry),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_check_seed_invariance_advisory", return_value=None),
            ):
                out2 = evo._run_evolver_session(run_id, 1, inc_h, view, snap, settings=settings)
            self.assertEqual(len(calls_2), 2)
            self.assertEqual([c["name"] for c in out2["candidates"] if c["status"] == "proposed"], ["a"])

    def test_rc_p0_6_det_chk_rescues_iuacaas_incumbent_spike_and_rejects_candidate_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benches = {}
            tasks = []
            for i in range(8):
                b = synthetic_bench(frame=synthetic_frame(days=45, seed=20 + i))
                t = synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}")
                b.task = t
                benches[t.id] = b
                tasks.append(t)
            suite = SimpleNamespace(
                id="syn_det6",
                title="syn_det6",
                train=[t.id for t in tasks],
                holdout=[],
                digest="sd_d6",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03, require_probes=False),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_det6", generations=3, candidates=1, repeats=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = benches

            inc = _make_harness(root / "inc", name="inc", code="V = 1\n")
            cand = _make_harness(root / "cand", name="cand", code="V = 2\n")
            cand_rec = {"name": "a", "digest": cand.digest, "harness": cand, "template_only": True}
            snap = Snapshot(0, {t.id: None for t in tasks})

            def _run_case(
                *,
                t7_cand_ep: float,
                t7_cand_tpl: float,
                t7_inc_tpl: float,
                t7_inc_ep: float,
                extra_failed_t6: bool = False,
                probe_failures: list[str] | None = None,
            ):
                evals_by_ep: dict[str, Evaluation] = {}
                entries: list[dict] = []
                stoch_tasks: list[dict] = []
                # 16 episodes each: cand_keep_rate = 5/16 (31.25%) < inc_keep_rate = 6/16 (37.5%)
                for i, t in enumerate(tasks):
                    stage = benches[t.id].stage("model_selection")
                    if i == 7:
                        c_tpl, i_tpl, c_ep, i_ep = t7_cand_tpl, t7_inc_tpl, t7_cand_ep, t7_inc_ep
                        passed_t = False
                        reason_t = "credible_regression"
                    elif i == 6 and extra_failed_t6:
                        c_tpl, i_tpl, c_ep, i_ep = 0.25, 0.21, 0.25, 0.29
                        passed_t = False
                        reason_t = "credible_regression"
                    else:
                        c_tpl, i_tpl, c_ep, i_ep = 0.25, 0.20, 0.252, 0.205
                        passed_t = True
                        reason_t = "better"

                    stoch_tasks.append({
                        "task": t.id,
                        "candidate": c_ep,
                        "incumbent": i_ep,
                        "delta": c_ep - i_ep,
                        "passed": passed_t,
                        "reason": reason_t,
                    })
                    for r in range(2):
                        c_keep = (i * 2 + r) < 5
                        i_keep = (i * 2 + r) < 6
                        ceid = f"ep:c:{i}:{r}"
                        ieid = f"ep:i:{i}:{r}"
                        c_sc_ep = c_tpl if c_keep else c_ep
                        i_sc_ep = i_tpl if i_keep else i_ep
                        evals_by_ep[ceid] = _make_stage_eval(stage, c_sc_ep, seed=100 + i * 2 + r)
                        evals_by_ep[ieid] = _make_stage_eval(stage, i_sc_ep, seed=200 + i * 2 + r)
                        entries.append(_make_ep(
                            ceid, t.id, c_sc_ep, role="candidate", harness=cand.digest,
                            candidate="a", scored_start=c_keep,
                        ))
                        entries.append(_make_ep(
                            ieid, t.id, i_sc_ep, role="incumbent", harness=inc.digest, scored_start=i_keep
                        ))

                def _fake_ft(_rid, _gen, jobs, _snap, _pid, *, tasks=None, notify=False):
                    out = []
                    for h_obj, role, cname in jobs:
                        for t in (tasks or ()):
                            idx = int(t.id.split(":t")[1])
                            sc = (
                                (t7_cand_tpl if role == "candidate" else t7_inc_tpl)
                                if idx == 7
                                else (0.25 if role == "candidate" else 0.20)
                            )
                            stage = benches[t.id].stage("model_selection")
                            eid = f"fast:{role}:{idx}"
                            evals_by_ep[eid] = _make_stage_eval(
                                stage, sc, seed=500 + idx + (0 if role == "candidate" else 50)
                            )
                            out.append(_make_ep(
                                eid, t.id, sc, role=role, harness=h_obj.digest, candidate=cname,
                                scored_start=True, fast_track=True,
                            ))
                    return out

                reg_names = ["syn:t7"] + (["syn:t6"] if extra_failed_t6 else [])
                stoch_dec = {
                    "adopted": False,
                    "reason": "task_regression:" + ",".join(reg_names),
                    "delta": 0.035,
                    "interval": [0.01, 0.06],
                    "tasks": stoch_tasks,
                    "probe_failures": list(probe_failures or []),
                    "diagnostic_violations": {},
                    "diagnostic_errors": {},
                }
                with (
                    patch.object(evo, "_evaluation", side_effect=lambda e: evals_by_ep[e["episode"]]),
                    patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                    patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                ):
                    return evo._check_deterministic_template_nondegrading_superiority(
                        "evo:d6", 2, inc, cand_rec, entries, stoch_dec, snap, "p2",
                        confidence=0.95, incumbent_is_naive_template=False,
                    )

            # 1) Exact V39 gh1_mode_a G2 IUACAAS lucky-spike scenario:
            #    inc_tpl=0.1194 spiked to inc_ep=0.1810 (+0.0615), while cand_tpl=0.1506 > inc_tpl
            #    and cand_ep=0.1504 >= cand_tpl - 0.5*0.005, cand_keep=31.25% < inc_keep=37.5%, win_share=7/8=87.5%!
            res_iuacaas = _run_case(
                t7_cand_tpl=0.1506, t7_inc_tpl=0.1194, t7_cand_ep=0.1504, t7_inc_ep=0.1810
            )
            self.assertIsNotNone(res_iuacaas)
            assert res_iuacaas is not None
            self.assertTrue(res_iuacaas["passed"])
            self.assertEqual(res_iuacaas["reason"], "improved")
            self.assertEqual(res_iuacaas.get("incumbent_spike_exempt_tasks"), ["syn:t7"])

            # 2) Negative guard: genuine candidate degradation on t7 (cand_ep=0.1100 < cand_tpl - 0.0025) -> REJECTED!
            self.assertIsNone(_run_case(
                t7_cand_tpl=0.1506, t7_inc_tpl=0.1194, t7_cand_ep=0.1100, t7_inc_ep=0.1810
            ))

            # 3) Negative guard: candidate template itself worse than incumbent template on t7 -> REJECTED!
            self.assertIsNone(_run_case(
                t7_cand_tpl=0.1150, t7_inc_tpl=0.1194, t7_cand_ep=0.1150, t7_inc_ep=0.1810
            ))

            # 4) Negative guard: 2/8 (25% > 15%) tasks regressed -> REJECTED!
            self.assertIsNone(_run_case(
                t7_cand_tpl=0.1506, t7_inc_tpl=0.1194, t7_cand_ep=0.1504, t7_inc_ep=0.1810, extra_failed_t6=True
            ))

            # 5) Negative guard: probe failure present -> REJECTED!
            self.assertIsNone(_run_case(
                t7_cand_tpl=0.1506, t7_inc_tpl=0.1194, t7_cand_ep=0.1504, t7_inc_ep=0.1810, probe_failures=["syn:t0"]
            ))

    def test_rc_p0_7_seed_invariance_advisory_and_consecutive_no_candidates_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id="syn:t0", dataset="g0")]
            bench0 = synthetic_bench(frame=synthetic_frame(days=45, seed=7))
            bench0.task = tasks[0]
            suite = SimpleNamespace(
                id="syn_cb",
                title="syn_cb",
                train=["syn:t0"],
                holdout=[],
                digest="sd_cb",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_cb", generations=6, candidates=1, repeats=1, bootstrap_max_steps=0)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {"syn:t0": bench0}

            chained_seed = _make_harness(root / "chained", name="chained_v37", code="V = 99\n")
            run_id = "evo:inv_cb"
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(),
                    "suite": {"id": "syn_cb", "train": ["syn:t0"], "digest": "sd_cb"},
                    "seed": {"digest": chained_seed.digest, "name": "chained_v37", "behavior": "b_ch"},
                })

            # 1) Gen-0 non-stock seed invariance pre-check persists seed_invariance_migration_required advisory
            fake_probe_fail = {
                "checked": True,
                "passed": False,
                "max_abs_diff": 0.245,
                "reason": "prediction_diverged_under_renaming",
                "world_a_only_keys": ["sensor_alpha_raw"],
                "top_divergences": ["t0@h1: 0.245"],
            }
            with (
                patch(
                    "ecogym.evolution.loop.discover_runtime",
                    return_value=SimpleNamespace(python=Path("/usr/bin/python3")),
                ),
                patch("ecogym.evolution.loop.run_schema_renaming_invariance_probe", return_value=fake_probe_fail),
            ):
                adv = evo._check_seed_invariance_advisory(run_id, evo.view(run_id), chained_seed)
            self.assertIsNotNone(adv)
            assert adv is not None
            self.assertEqual(adv["kind"], "seed_invariance_migration_required")
            self.assertEqual(adv["world_a_only_keys"], ["sensor_alpha_raw"])

            # Persisted in ledger view["notes"] and injected into Gen 1 evolver brief!
            persisted = _extract_seed_invariance_advisory(evo.view(run_id), chained_seed.digest)
            self.assertIsNotNone(persisted)
            captured_relay_notes: list[str] = []

            def _capture_ev(**kw):
                captured_relay_notes.append(str(kw.get("relay_note") or ""))
                return {
                    "session": {"status": "finished", "seconds": 10.0, "tokens": 100, "metered_tokens": 100},
                    "candidates": [],
                }

            from ecogym.evolution.evolver import EvolverSettings

            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=_capture_ev),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
            ):
                evo._run_evolver_session(
                    run_id, 1, chained_seed, evo.view(run_id), Snapshot(0, {"syn:t0": None}),
                    settings=EvolverSettings(minutes=10.0, tokens=100_000, model="deepseek-v4-pro", candidates=1),
                )
            self.assertEqual(len(captured_relay_notes), 1)
            self.assertIn("seed_invariance_migration_required", captured_relay_notes[0])
            self.assertIn("sensor_alpha_raw", captured_relay_notes[0])

            # 2) Consecutive no_candidates circuit-breaker unit & full Evolution.run() check
            def _mk_dead_round(gen: int, prob: str) -> dict:
                return {
                    "generation": gen,
                    "finished": True,
                    "adopted": None,
                    "outcome": "no_candidates",
                    "candidates": [{"name": "a", "status": "rejected", "problems": [prob]}],
                }

            # 2 consecutive -> below threshold (3)
            self.assertEqual(
                _consecutive_no_candidates_blocker_streak({"rounds": [
                    _mk_dead_round(1, "schema_renaming invariance failed"),
                    _mk_dead_round(2, "schema_renaming invariance failed"),
                ]}),
                (2, "schema_invariance"),
            )
            # 3 rounds with DIFFERENT blockers -> streak resets to 1
            self.assertEqual(
                _consecutive_no_candidates_blocker_streak({"rounds": [
                    _mk_dead_round(1, "schema_renaming invariance failed"),
                    _mk_dead_round(2, "probe_gate failed"),
                    _mk_dead_round(3, "schema_renaming invariance failed"),
                ]}),
                (1, "schema_invariance"),
            )
            # 3 consecutive identical blockers -> triggers circuit-breaker in Evolution.run() BEFORE Gen 4!
            with Ledger(evo.ledger_path) as db:
                db.append(run_id, "round_started", {"generation": 0, "incumbent": chained_seed.digest})
                db.append(
                    run_id, "round_finished", {"generation": 0, "incumbent": chained_seed.digest, "adopted": None}
                )
                for g in (1, 2, 3):
                    db.append(run_id, "round_started", {"generation": g, "incumbent": chained_seed.digest})
                    db.append(run_id, "candidate_rejected", {
                        "generation": g, "name": "a", "status": "invalid",
                        "problems": ["schema_renaming invariance failed: World A != World B"],
                    })
                    db.append(run_id, "round_finished", {
                        "generation": g, "incumbent": chained_seed.digest,
                        "adopted": None, "outcome": "no_candidates",
                    })

            round_calls: list[int] = []
            with (
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_watch"),
                patch.object(evo, "_round", side_effect=lambda _r, _v, st, **_k: round_calls.append(st.generation)),
            ):
                fin = evo.run(run_id)
            self.assertEqual(CONSECUTIVE_NO_CANDIDATES_CIRCUIT_BREAKER, 3)
            self.assertEqual(round_calls, [], "Circuit-breaker must exit cleanly BEFORE starting Gen 4!")
            self.assertTrue(fin["ended_early"])
            self.assertEqual(fin["reason"], "consecutive_no_candidates_circuit_breaker")
            self.assertEqual(fin["consecutive_no_candidates"], 3)
            self.assertEqual(fin["blocker_family"], "schema_invariance")
            self.assertEqual(fin["last_generation"], 3)
            self.assertEqual(fin["skipped_generation"], 4)

    def test_rc_p2_2_candidate_proposed_flag_parity_and_winners_curse_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id="syn:t0", dataset="g0")]
            bench0 = synthetic_bench(frame=synthetic_frame(days=45, seed=3))
            bench0.task = tasks[0]
            suite = SimpleNamespace(
                id="syn_p2",
                title="syn_p2",
                train=["syn:t0"],
                holdout=[],
                digest="sd_p2",
                gates=SuiteGates(min_delta=0.005, task_cap=0.03),
                tasks=lambda kind="train": tasks if kind == "train" else [],
            )
            cfg = EvolveConfig(suite="syn_p2", generations=3, candidates=2, repeats=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {"syn:t0": bench0}

            inc = _make_harness(root / "inc", name="inc", code="V = 0\n")
            cand_tpl = _make_harness(root / "cand_tpl", name="tpl", code="V = 1\n")
            cand_doc = _make_harness(
                root / "cand_doc", name="doc", code="V = 2\n",
                instructions="Follow protocol cleanly.\n",
            )
            (cand_doc.root / "memory" / "lessons.md").write_text("# Notes\n- Minor note.\n", encoding="utf-8")
            cand_doc = Harness.load(cand_doc.root)
            cand_shell = _make_harness(
                root / "cand_shell", name="shell", code="V = 3\n",
                instructions="Completely rewritten multi-stage agent instructions for workflow.\n" * 10,
            )

            # 1) RC-P2-2: _candidate_record explicitly populates template_only & trivial_doc_edit on body!
            inc_agent_dict = asdict(inc.agent)
            b_tpl, is_tpl = evo._candidate_record(
                1, inc,
                {
                    "name": "a", "status": "proposed", "digest": cand_tpl.digest, "harness": cand_tpl,
                    "agent": dict(inc_agent_dict),
                    "changes": [{"path": "template/predictor.py", "status": "modified", "patch": "+V = 1"}],
                    "problems": [], "warnings": [],
                },
                set(),
            )
            self.assertTrue(is_tpl)
            self.assertIs(b_tpl["template_only"], True)
            self.assertIs(b_tpl["trivial_doc_edit"], False)

            b_doc, is_tpl_doc = evo._candidate_record(
                1, inc,
                {
                    "name": "b", "status": "proposed", "digest": cand_doc.digest, "harness": cand_doc,
                    "agent": dict(inc_agent_dict),
                    "changes": [
                        {"path": "template/predictor.py", "status": "modified", "patch": "+V = 2"},
                        {"path": "memory/lessons.md", "status": "modified", "patch": "+- Minor note."},
                    ],
                    "problems": [], "warnings": [],
                },
                set(),
            )
            self.assertFalse(is_tpl_doc)
            self.assertIs(b_doc["template_only"], False)
            self.assertIs(b_doc["trivial_doc_edit"], True)

            (cand_shell.root / "skills" / "custom").mkdir(parents=True, exist_ok=True)
            (cand_shell.root / "skills" / "custom" / "SKILL.md").write_text(
                "# Custom Workflow Skill\n", encoding="utf-8"
            )
            cand_shell = Harness.load(cand_shell.root)

            b_sh, is_tpl_sh = evo._candidate_record(
                1, inc,
                {
                    "name": "c", "status": "proposed", "digest": cand_shell.digest, "harness": cand_shell,
                    "agent": dict(inc_agent_dict),
                    "changes": [
                        {"path": "template/predictor.py", "status": "modified", "patch": "+V = 3"},
                        {"path": "skills/custom/SKILL.md", "status": "added", "patch": "+# Custom Workflow Skill"},
                    ],
                    "problems": [], "warnings": [],
                },
                set(),
            )
            self.assertFalse(is_tpl_sh)
            self.assertIs(b_sh["template_only"], False)
            self.assertIs(b_sh["trivial_doc_edit"], False)

            # 2) INV-9 Winner's Curse Guard: _unbiased_incumbent_pool_entries NEVER reuses role=="candidate"
            #    episodes even when that candidate was adopted as the new incumbent!
            stage = bench0.stage("model_selection")
            ev_obj = _make_stage_eval(stage, 0.30, seed=1)
            pred_path = root / "pred.npz"
            save_predictions(pred_path, bench0, ev_obj)
            pred_dig = file_digest(pred_path)
            ep_cand_adopted = {
                **_make_ep("ep:winner1", "syn:t0", 0.30, role="candidate", harness=cand_tpl.digest, candidate="a"),
                "predictions": str(pred_path),
                "predictions_digest": pred_dig,
                "guidance": None,
            }
            view_wc = {
                "incumbent": cand_tpl.digest,
                "rounds": [{
                    "generation": 1,
                    "finished": True,
                    "incumbent_after": cand_tpl.digest,
                    "plan": {"measurement": "m0", "guidance": {"syn:t0": None}},
                    "episodes": [ep_cand_adopted],
                }],
            }
            snap = Snapshot(0, {"syn:t0": None})
            pool = evo._unbiased_incumbent_pool_entries(view_wc, cand_tpl, snap, "m0", 2, require_suite_balanced=True)
            self.assertEqual(
                pool,
                {},
                "Winner's Curse guard: role=='candidate' episodes MUST NEVER be reused as incumbent!",
            )


class TestV40HardeningRolloverCloseAndLoopWiring(unittest.TestCase):
    """Targeted regressions for V40 hardening P0 #3, P1 #5, and P1 #8."""

    def test_p0_3_reconcile_rollovers_legacy_opt_in_suites_filter_and_circuit_breaker_block(self) -> None:
        """P0 #3: allow_legacy_rollover rolls over pre-V40 wall_clock_deadline runs, filters suites,
        and NEVER rolls over consecutive_no_candidates_circuit_breaker even with ended_early=True!"""

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            # 1) Pre-V40 V39 wall_clock_deadline run (auto_rollover=False, holdout settled)
            _seed_finished_rollover_run(
                lp,
                "evo:v39_legacy",
                suite_id="greenhouse.control.climate@1",
                auto_rollover=False,
                reason="wall_clock_deadline",
                planned_generations=10,
                last_generation=3,
                holdout_verified=True,
            )
            # 2) Circuit breaker run with ended_early=True (MUST NEVER rollover even with allow_legacy_rollover=True!)
            _seed_finished_rollover_run(
                lp,
                "evo:cb_stop",
                suite_id="aquatics.neon.daily@1",
                auto_rollover=True,
                reason="consecutive_no_candidates_circuit_breaker",
                planned_generations=10,
                last_generation=4,
                holdout_verified=True,
            )
            # Patch evo:cb_stop evolve_finished ended_early=True explicitly (matching loop.py:5033!)
            _seed_finished_rollover_run(
                lp,
                "evo:other_suite",
                suite_id="microcosm.control.world_model@2",
                auto_rollover=False,
                reason="wall_clock_deadline",
                planned_generations=10,
                last_generation=2,
                holdout_verified=True,
            )
            # Explicitly verify legacy ledger with ended_early=True and reason=""
            with Ledger(lp) as db:
                db.append("evo:cb_early", "evolve_started", {
                    "label": "CB Early",
                    "config": EvolveConfig(suite="suite.cb", generations=10, auto_rollover=True).to_dict(),
                    "suite": {"id": "suite.cb", "train": ["t0"], "holdout_tasks": 0},
                    "seed": {"digest": "a" * 64, "name": "seed"},
                })
                db.append("evo:cb_early", "evolve_finished", {
                    "final": "a" * 64,
                    "ended_early": True,
                    "reason": "consecutive_no_candidates_circuit_breaker",
                    "planned_generations": 10,
                    "last_generation": 3,
                })
                db.append("evo:pre_reason", "evolve_started", {
                    "label": "Pre-Reason Legacy",
                    "config": EvolveConfig(suite="suite.legacy", generations=10, auto_rollover=False).to_dict(),
                    "suite": {"id": "suite.legacy", "train": ["t0"], "holdout_tasks": 0},
                    "seed": {"digest": "a" * 64, "name": "seed"},
                })
                db.append("evo:pre_reason", "evolve_finished", {
                    "final": "b" * 64,
                    "ended_early": True,
                    "planned_generations": 10,
                    "last_generation": 2,
                })

            svc = Service(lp)
            try:
                # Without allow_legacy_rollover, none of the legacy/CB runs are eligible
                self.assertEqual(svc.reconcile_rollovers(dry=True), [])

                # With allow_legacy_rollover=True and suites filter: ONLY matching deadline runs!
                dry_gh = svc.reconcile_rollovers_api({
                    "dry": True,
                    "allow_legacy_rollover": True,
                    "suites": ["greenhouse.control.climate@1"],
                })["rollovers"]
                self.assertEqual([d["parent_run_id"] for d in dry_gh], ["evo:v39_legacy"])

                # All suites with allow_legacy_rollover=True: includes legacy/deadline runs — NEVER cb_stop/cb_early!
                dry_all = svc.reconcile_rollovers_api({"dry": True, "allow_legacy_rollover": True})["rollovers"]
                eligible_ids = {d["parent_run_id"] for d in dry_all}
                self.assertEqual(eligible_ids, {"evo:v39_legacy", "evo:other_suite", "evo:pre_reason"})
                self.assertNotIn("evo:cb_stop", eligible_ids)
                self.assertNotIn("evo:cb_early", eligible_ids)
            finally:
                svc.close(timeout=2.0)

    def test_p0_3_colab_cell4_eligible_blocks_circuit_breaker_and_keepalive_never_hangs(self) -> None:
        """P0 #3: Colab Cell 4 _eligible_for_rollover blocks circuit breaker, delegates to reconcile-rollovers,
        and resets rollover_pending=False when reconcile-rollovers returns [] so keepalive reaches FINAL_SYNC."""

        import ast

        for nb_path in (MODE_A_NB, MODE_B_NB):
            with self.subTest(notebook=nb_path.name):
                nb = json.loads(nb_path.read_text(encoding="utf-8"))
                c4 = "".join(nb["cells"][4]["source"])
                tree = ast.parse(c4)
                fn_segs = [
                    ast.get_source_segment(c4, node)
                    for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name in ("_needs_holdout_recovery", "_eligible_for_rollover")
                ]
                ns: dict = {
                    "ECOGYM_AUTO_ROLLOVER": True,
                    "ECOGYM_MAX_ROLLOVERS": 8,
                }
                exec(compile("\n\n".join(s for s in fn_segs if s), f"{nb_path.name}:helpers", "exec"), ns)
                elig = ns["_eligible_for_rollover"]

                base_item = {
                    "status": "finished",
                    "active": False,
                    "verifying": False,
                    "rollover_child_run_id": None,
                    "suite": {"id": "greenhouse.control.climate@1", "holdout_tasks": 2},
                    "verified": {"holdout": True, "incomplete": [], "failures": {}},
                    "generations": 10,
                    "rounds_finished": 3,
                    "auto_rollover": True,
                    "rollover_index": 0,
                }
                # Circuit breaker with ended_early=True MUST return False!
                self.assertFalse(
                    elig({
                        **base_item,
                        "finish_reason": "consecutive_no_candidates_circuit_breaker",
                        "ended_early": True,
                    })
                )
                # wall_clock_deadline returns True!
                self.assertTrue(
                    elig({**base_item, "finish_reason": "wall_clock_deadline", "ended_early": True})
                )
                # Pre-V40 legacy ledger with reason="" and ended_early=True returns True!
                self.assertTrue(
                    elig({**base_item, "finish_reason": "", "ended_early": True, "auto_rollover": False})
                )
                # Normal early-stop with another non-deadline reason returns False!
                self.assertFalse(
                    elig({**base_item, "finish_reason": "user_stopped", "ended_early": True})
                )

                # Confirm keepalive resets rollover_pending = False unconditionally after clean /reconcile-rollovers!
                self.assertIn('"allow_legacy_rollover": True', c4)
                # Verify rollover_pending = False appears AFTER `if any(rr.get("triggered")...)`
                keepalive_slice = c4.split("KEEPALIVE_AUTO_ROLLOVER", 1)[1].split("KEEPALIVE_ROLLOVER_ERR", 1)[0]
                self.assertIn("rollover_pending = False", keepalive_slice)

    def test_p1_5_service_close_waits_for_in_flight_rollover_hook_before_returning(self) -> None:
        """P1 #5: Service.close() joins active post-verify/post-finish _maybe_trigger_rollover threads cleanly."""

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "svc_close_race.sqlite3"
            with Ledger(lp) as db:
                db.append("evo:done", "evolve_started", {"seed": {"digest": "s0"}, "config": {}, "tasks": []})
                db.append("evo:done", "evolve_finished", {"incumbent": "s0"})
            svc = Service(lp)
            entered_rollover = threading.Event()
            release_rollover = threading.Event()
            rollover_finished = threading.Event()

            def _slow_rollover(_run_id: str, **_kw):
                entered_rollover.set()
                release_rollover.wait(timeout=5.0)
                with Ledger(lp) as db:
                    _ = db.events("evo:done")
                rollover_finished.set()
                return None

            with (
                patch("ecogym.evolution.verify_holdout", return_value=None),
                patch.object(svc, "_maybe_trigger_rollover", side_effect=_slow_rollover),
            ):
                svc.verify_evolution("evo:done", {"kind": "holdout"})
                self.assertTrue(entered_rollover.wait(timeout=5.0))
                # Wait until _verifying has already been popped while _maybe_trigger_rollover is STILL running!
                for _ in range(50):
                    with svc._jobs:
                        if "evo:done" not in svc._verifying:
                            break
                    time.sleep(0.01)
                with svc._jobs:
                    self.assertNotIn("evo:done", svc._verifying)
                    self.assertTrue(svc._rollover_threads)

                close_done = threading.Event()
                close_res: list[bool] = []

                def _run_close() -> None:
                    close_res.append(svc.close(timeout=5.0))
                    close_done.set()

                t_close = threading.Thread(target=_run_close, daemon=True)
                t_close.start()
                # close() MUST NOT return while rollover hook is still touching the ledger!
                self.assertFalse(close_done.wait(timeout=0.15))
                release_rollover.set()
                self.assertTrue(close_done.wait(timeout=5.0))
                self.assertTrue(rollover_finished.is_set())
                self.assertEqual(close_res, [True])

    def test_p1_8_finalize_local_candidates_forwards_suite_min_delta(self) -> None:
        """P1 #8: Evolution._finalize_local_candidates passes self.suite.gates.min_delta to select_local_finalists."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [synthetic_task(id=f"syn:t{i}", dataset=f"g{i % 2}") for i in range(4)]

            def _run_with_min_delta(md: float) -> list[str]:
                suite = SimpleNamespace(
                    id="syn_md",
                    title="syn_md",
                    train=[t.id for t in tasks],
                    holdout=[],
                    digest="sd_md",
                    gates=SuiteGates(min_delta=md, task_cap=0.03),
                    tasks=lambda kind="train": tasks if kind == "train" else [],
                )
                cfg = EvolveConfig(suite="syn_md", generations=2, candidates=2, repeats=2)
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, root / f"l_{md}.sqlite3")
                good_smoke = {
                    "tasks": {
                        f"syn:t{i}": {"status": "ok", "score": 0.25, "incumbent_score": 0.20}
                        for i in range(4)
                    }
                }
                # Sibling b has robust_delta = -0.02: pruned at min_delta=0.005, NOT pruned at min_delta=0.50!
                mild_bad_smoke = {
                    "tasks": {
                        f"syn:t{i}": {"status": "ok", "score": 0.18, "incumbent_score": 0.20}
                        for i in range(4)
                    }
                }
                pending = [
                    {
                        "name": "a", "digest": "da", "smoke": good_smoke,
                        "_body": {"name": "a", "status": "proposed", "problems": []},
                        "_candidate": {"name": "a", "status": "proposed", "problems": []},
                    },
                    {
                        "name": "b", "digest": "db", "smoke": mild_bad_smoke,
                        "_body": {"name": "b", "status": "proposed", "problems": []},
                        "_candidate": {"name": "b", "status": "proposed", "problems": []},
                    },
                ]
                with patch.object(evo, "_log"):
                    kept = evo._finalize_local_candidates(
                        "evo:md", pending, prefer_template_only=False, keep_keys=("name", "digest")
                    )
                return [item["name"] for item in kept]

            self.assertEqual(_run_with_min_delta(0.005), ["a"])
            self.assertEqual(_run_with_min_delta(0.50), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
