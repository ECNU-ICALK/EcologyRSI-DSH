"""Comprehensive V19 audit regression tests for evolution loop, verify, relay, fold, process, and ensemble fixes."""

from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import Cancelled
from ecogym.episodes.history import fold_episode
from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, save_predictions
from ecogym.episodes.models.config import ModelToolsContext
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import loop as loop_mod
from ecogym.evolution import verify
from ecogym.evolution.ensemble import EVERY, ensemble_scores
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot, State
from ecogym.evolution.process import evolver_session
from ecogym.evolution.relay import (
    DEFAULT_MIN_DELTA,
    DEFAULT_TASK_CAP,
    _relay_beats_incumbent,
    _relay_stepping_stone,
    pick_stage_elites,
    pick_stage_leader,
    rank_stage_candidates,
    select_finalists,
)
from ecogym.harness import Harness, behavior_digest
from ecogym.kernel.ledger import Event, Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_task


@dataclass
class _FakeAgent:
    model: str = "deepseek-v4-flash"
    effort: str = "low"


def _make_harness_dir(root: Path, name: str, predictor_body: str, *, model: str = "deepseek-v4-flash") -> Harness:
    h_dir = root / name
    (h_dir / "template").mkdir(parents=True, exist_ok=True)
    (h_dir / "harness.toml").write_text(
        f'name = "{name}"\nparent = ""\nauthor = "test"\nsummary = "{name}"\n\n[agent]\nmodel = "{model}"\n',
        encoding="utf-8",
    )
    (h_dir / "instructions.md").write_text(f"# {name}\n", encoding="utf-8")
    (h_dir / "template" / "predictor.py").write_text(predictor_body, encoding="utf-8")
    return Harness.load(h_dir)


def _eval_with_const_error(stage, err: float, tag: str = "g") -> Evaluation:
    obs = np.asarray(stage.observed, dtype=float)
    pred = obs - float(err)
    return Evaluation(Genome(tag), stage, pred, np.zeros(len(stage.cells), dtype=int))


class TestFix01TargetedIncumbentRefreshLatestPrograms(unittest.TestCase):
    """F1 [P1]: latest_programs merges targeted incumbent_refresh_tasks reps instead of overwriting Gen 0."""

    def test_targeted_incumbent_refresh_merges_with_prior_replicates(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 0,
                    "finished": True,
                    "plan": {"id": "p0"},
                    "episodes": [
                        {
                            "task": "T1",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep0_t1_0",
                        },
                        {
                            "task": "T1",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep0_t1_1",
                        },
                        {
                            "task": "T4",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep0_t4_0",
                        },
                        {
                            "task": "T4",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep0_t4_1",
                        },
                    ],
                },
                {
                    "generation": 1,
                    "finished": True,
                    "plan": {"id": "p1", "incumbent_refresh_tasks": {"T4": 1}},
                    "episodes": [
                        {
                            "task": "T1",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep0_t1_0",
                            "reused": True,
                        },
                        {
                            "task": "T1",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep0_t1_1",
                            "reused": True,
                        },
                        {
                            "task": "T4",
                            "harness": "H0",
                            "role": "incumbent",
                            "status": "finished",
                            "episode": "ep1_t4_0",
                        },
                    ],
                },
            ]
        }
        progs = verify.latest_programs(view, "H0")
        self.assertEqual(progs["T1"], ["ep0_t1_0", "ep0_t1_1"])
        self.assertEqual(progs["T4"], ["ep0_t4_0", "ep0_t4_1", "ep1_t4_0"])

    def test_sealed_plan_does_not_mark_targeted_refresh_task_missing_replicates(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            config = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=8, tokens=3000, repeats=2)
            train_tasks = [SimpleNamespace(id="T1"), SimpleNamespace(id="T4")]
            suite = SimpleNamespace(
                id="demo",
                digest="suite",
                gates=SuiteGates(),
                tasks=lambda side: train_tasks if side == "train" else [],
            )
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:r1",
                    "evolve_started",
                    {
                        "seed": {"digest": "H0"},
                        "suite": {"digest": "suite"},
                        "config": config.to_dict(),
                    },
                )
                for ep_id, tid in (
                    ("ep0_t1_0", "T1"),
                    ("ep0_t1_1", "T1"),
                    ("ep0_t4_0", "T4"),
                    ("ep0_t4_1", "T4"),
                    ("ep1_t4_0", "T4"),
                ):
                    db.append(
                        ep_id,
                        "episode_started",
                        {
                            "task_id": tid,
                            "harness": {"digest": "H0"},
                            "model": "deepseek-v4-flash",
                            "minutes": 8,
                            "tokens": 3000,
                            "local_selection": config.local_selection,
                            "context": {"role": "incumbent"},
                        },
                    )
                    db.append(
                        ep_id,
                        "episode_scored",
                        {
                            "digest": f"{ep_id}-prog",
                            "score": 0.2,
                            "interval": None,
                            "predictions": "pred.npz",
                            "judge_protocol": JUDGE_PROTOCOL,
                        },
                    )
                    db.append(ep_id, "episode_finished", {"status": "finished", "trajectory": {"dir": str(root)}})
                db.append("evo:r1", "round_started", {"generation": 0, "incumbent": "H0"})
                db.append("evo:r1", "round_planned", {"id": "p0", "generation": 0})
                db.append(
                    "evo:r1",
                    "episodes_finished",
                    {
                        "episodes": [
                            {
                                "task": "T1",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep0_t1_0",
                            },
                            {
                                "task": "T1",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep0_t1_1",
                            },
                            {
                                "task": "T4",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep0_t4_0",
                            },
                            {
                                "task": "T4",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep0_t4_1",
                            },
                        ]
                    },
                )
                db.append("evo:r1", "round_finished", {"generation": 0, "incumbent": "H0"})
                db.append("evo:r1", "round_started", {"generation": 1, "incumbent": "H0"})
                db.append(
                    "evo:r1",
                    "round_planned",
                    {
                        "id": "p1",
                        "generation": 1,
                        "incumbent_refresh_tasks": {"T4": 1},
                    },
                )
                db.append(
                    "evo:r1",
                    "episodes_finished",
                    {
                        "episodes": [
                            {
                                "task": "T1",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep0_t1_0",
                                "reused": True,
                            },
                            {
                                "task": "T1",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep0_t1_1",
                                "reused": True,
                            },
                            {
                                "task": "T4",
                                "harness": "H0",
                                "role": "incumbent",
                                "status": "finished",
                                "episode": "ep1_t4_0",
                            },
                        ]
                    },
                )
                db.append("evo:r1", "round_finished", {"generation": 1, "incumbent": "H0"})
                db.append("evo:r1", "evolve_finished", {"final": "H0"})
                view = fold(db.events("evo:r1"))
                with (
                    patch.object(
                        verify, "_key_bench", side_effect=lambda tid, benches: SimpleNamespace(identity=f"id-{tid}")
                    ),
                    patch.object(
                        verify, "look_key", side_effect=lambda b, look, st: f"{look.harness}:{look.task}:{st}"
                    ),
                ):
                    looks, missing = verify.sealed_plan(db, view, suite, "validation")
            self.assertEqual(missing, [])
            self.assertEqual(verify.reuse_only(missing), frozenset())
            t4_look = next(look for look in looks if look.task == "T4")
            self.assertEqual(t4_look.episodes, ("ep0_t4_0", "ep0_t4_1", "ep1_t4_0"))


class TestFix02EpisodeContextRequireProbes(unittest.TestCase):
    """F2 [P1]: Evolution._episode includes require_probes=True in EpisodeConfig.context when suite requires probes."""

    def _run_one_episode(self, *, require_probes: bool) -> dict:
        captured = {}
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=4, tokens=2000)
        evo.suite = SimpleNamespace(gates=SuiteGates(require_probes=require_probes))
        evo.cancel = threading.Event()
        evo._gates = {}
        evo._start_cache = {}
        evo.benches = {"t1": SimpleNamespace()}
        evo.ledger_path = Path("/tmp/unused.sqlite3")
        evo.on_event = None
        evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
        evo._episode_start_local_score = lambda *_a, **_kw: None  # type: ignore[method-assign]
        evo._episode_scored_meta = lambda *_a, **_kw: None  # type: ignore[method-assign]

        harness = SimpleNamespace(digest="h" * 64, agent=_FakeAgent())
        task = SimpleNamespace(id="t1")
        snap = Snapshot(until="2026-01-01T00:00:00Z", guidance={"t1": None})

        def fake_run_episode(ep_cfg, ledger_path, **kwargs):
            captured["config"] = ep_cfg
            return {
                "episode": "ep:1",
                "status": "finished",
                "score": 0.4,
                "tokens": 100,
                "metered_tokens": 100,
                "seconds": 1.0,
                "predictions": "/tmp/p.npz",
                "scored": {
                    "status": "ok",
                    "predictions_digest": "d" * 64,
                    "judge_protocol": JUDGE_PROTOCOL,
                },
            }

        with patch.object(loop_mod, "run_episode", side_effect=fake_run_episode):
            evo._episode("evo:1", 1, harness, "candidate", "a", task, 0, snap, "plan1", 0)
        return captured

    def test_require_probes_true_propagates_to_context_and_conditions(self) -> None:
        cap_true = self._run_one_episode(require_probes=True)
        cap_false = self._run_one_episode(require_probes=False)

        cfg_true = cap_true["config"]
        cfg_false = cap_false["config"]
        self.assertTrue(cfg_true.require_probes)
        self.assertTrue(cfg_true.context.get("require_probes"))
        self.assertFalse(cfg_false.require_probes)
        self.assertNotIn("require_probes", cfg_false.context)

        # Simulate folded episode records from episode_started (which stores context but no top-level require_probes)
        def _folded(cfg):
            evs = [
                Event(
                    seq=1,
                    run_id="ep:1",
                    kind="episode_started",
                    at="2026-01-01T00:00:00Z",
                    body={
                        "task_id": cfg.task,
                        "harness": {"digest": cfg.harness},
                        "model": cfg.model,
                        "minutes": cfg.minutes,
                        "tokens": cfg.tokens,
                        "local_selection": cfg.local_selection,
                        "context": cfg.context,
                    },
                    hash="1" * 64,
                ),
            ]
            return fold_episode(evs)

        cond_true = verify.conditions_of(_folded(cfg_true))
        cond_false = verify.conditions_of(_folded(cfg_false))
        holdout_record = {
            "model": cfg_true.model,
            "minutes": cfg_true.minutes,
            "tokens": cfg_true.tokens,
            "local_selection": cfg_true.local_selection,
            "context": {"role": "holdout", "require_probes": True},
        }
        cond_holdout = verify.conditions_of(holdout_record)

        self.assertEqual(cond_true, cond_holdout)
        self.assertTrue(cond_true.get("require_probes"))
        self.assertNotIn("require_probes", cond_false)
        self.assertNotEqual(cond_true, cond_false)


class TestFix03HoldoutLeakageRelayAndRejected(unittest.TestCase):
    """F3 [P1]: holdout_leakage indexes non-carried relay_stage_planned and local_pruned/budget_capped digests."""

    def test_leakage_catches_relay_and_pruned_or_capped_but_not_duplicate_or_carried(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                # Source run A trained on holdout task H1
                db.append(
                    "evo:src",
                    "evolve_started",
                    {
                        "seed": {"digest": "seed_builtin"},
                        "suite": {"id": "train_with_h1", "train": ["H1", "T1"]},
                        "config": EvolveConfig(suite="train_with_h1").to_dict(),
                    },
                )
                db.append("evo:src", "round_started", {"generation": 1, "incumbent": "seed_builtin"})
                db.append(
                    "evo:src",
                    "relay_stage_planned",
                    {
                        "generation": 1,
                        "stage": 1,
                        "candidates": [
                            {"name": "r1a", "digest": "dig_relay_new"},
                            {"name": "r1_lead", "digest": "dig_carried_only", "carried_leader": True},
                        ],
                    },
                )
                db.append(
                    "evo:src",
                    "candidate_rejected",
                    {"name": "b1", "digest": "dig_local_pruned", "status": "local_pruned"},
                )
                db.append(
                    "evo:src",
                    "candidate_rejected",
                    {"name": "b2", "digest": "dig_budget_capped", "status": "budget_capped"},
                )
                db.append(
                    "evo:src", "candidate_rejected", {"name": "b3", "digest": "dig_duplicate", "status": "duplicate"}
                )
                db.append(
                    "evo:src", "candidate_rejected", {"name": "b4", "digest": "dig_unchanged", "status": "unchanged"}
                )
                db.append("evo:src", "candidate_rejected", {"name": "b5", "digest": "dig_invalid", "status": "invalid"})

                def _check(seed_dig: str) -> list[dict]:
                    view = {
                        "run_id": "evo:target",
                        "seed": {"digest": seed_dig, "from_run": None},
                        "incumbent": seed_dig,
                        "suite": {"id": "target_suite", "train": ["T2"]},
                        "rounds": [],
                    }
                    return verify.holdout_leakage(db, view, ["H1"])

                for leaky in ("dig_relay_new", "dig_local_pruned", "dig_budget_capped"):
                    leaks = _check(leaky)
                    self.assertTrue(leaks, f"Expected leakage for {leaky}")
                    self.assertEqual(leaks[0]["source_run"], "evo:src")
                    self.assertEqual(leaks[0]["tasks"], ["H1"])

                for clean in ("dig_carried_only", "dig_duplicate", "dig_unchanged", "dig_invalid"):
                    self.assertEqual(_check(clean), [], f"Unexpected false-positive leakage for {clean}")


class TestFix04BootstrapGenerationModelContext(unittest.TestCase):
    """F4 [P1]: _ensure_model_context is monotonic and _run_bootstrap passes generation=1 to eval/probe helpers."""

    def test_ensure_model_context_never_regresses_generation_or_replenishes_budget(self) -> None:
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(
            suite="demo",
            model_tools_enabled=True,
            model_training_enabled=True,
            model_max_trains_per_gen=4,
        )
        evo.tasks = [SimpleNamespace(id="t1")]
        evo.suite = SimpleNamespace(tasks=lambda _side: [])
        evo._active_run_id = "evo:m1"
        evo._cache_lock = threading.Lock()
        evo._run_model_context = None

        ctx = evo._ensure_model_context("evo:m1", generation=1)
        assert ctx is not None
        self.assertEqual(ctx.generation, 1)
        self.assertEqual(ctx.train_budget_remaining, 4)

        # Spend all 4 trainings in generation 1
        for expected_rem in (3, 2, 1, 0):
            self.assertEqual(ctx.consume_train_budget(), expected_rem)
        self.assertEqual(ctx.train_budget_remaining, 0)

        # Lower generation call (e.g. helper passing 0) must NOT regress or reset budget
        ctx_after_0 = evo._ensure_model_context("evo:m1", generation=0)
        self.assertIs(ctx_after_0, ctx)
        self.assertEqual(ctx.generation, 1)
        self.assertEqual(ctx.train_budget_remaining, 0)

        # Same generation call must NOT reset budget
        ctx_after_1 = evo._ensure_model_context("evo:m1", generation=1)
        self.assertIs(ctx_after_1, ctx)
        self.assertEqual(ctx.generation, 1)
        self.assertEqual(ctx.train_budget_remaining, 0)

        # Higher generation call advances and replenishes budget
        ctx_after_2 = evo._ensure_model_context("evo:m1", generation=2)
        self.assertIs(ctx_after_2, ctx)
        self.assertEqual(ctx.generation, 2)
        self.assertEqual(ctx.train_budget_remaining, 4)

    def test_run_bootstrap_passes_generation_1_to_fast_track_and_v2_helpers(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_seed = _make_harness_dir(root, "seed", "class Predictor:\n    pass\n")
            h_cand1 = _make_harness_dir(root, "cand1", "class Predictor:\n    x = 1\n")
            h_cand2 = _make_harness_dir(root, "cand2", "class Predictor:\n    x = 2\n")
            cands_by_step = {1: h_cand1, 2: h_cand2}
            harnesses = {h.digest: h for h in (h_seed, h_cand1, h_cand2)}
            bench = synthetic_bench()
            t1_id = bench.task.id
            ev_inc = _eval_with_const_error(bench.stage(SCORED_STAGE), 0.5, "inc")
            ev_cand = _eval_with_const_error(bench.stage(SCORED_STAGE), 0.2, "cand")

            evo = Evolution.__new__(Evolution)
            evo.config = EvolveConfig(
                suite="demo",
                auto_fast_track=True,
                bootstrap_max_steps=2,
                model_tools_enabled=True,
                model_training_enabled=True,
                model_max_trains_per_gen=2,
            )
            evo.tasks = [bench.task]
            evo.benches = {t1_id: bench}
            evo.suite = SimpleNamespace(
                id="demo",
                gates=SuiteGates(min_delta=0.005),
                tasks=lambda side: evo.tasks if side == "train" else [],
            )
            evo.cancel = threading.Event()
            evo.on_event = None
            evo.ledger_path = root / "boot_ledger.sqlite3"
            with Ledger(evo.ledger_path):
                pass
            evo._active_run_id = "evo:boot"
            evo._cache_lock = threading.Lock()
            evo._run_model_context = ModelToolsContext.from_config(
                evo.config, run_id="evo:boot", generation=0, allowed_train_tasks=(t1_id,), forbidden_tasks=()
            )
            evo._evaluations = {"ep_inc": ev_inc, "ep_cand": ev_cand}
            evo._log = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo._log_evolver_finished = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo._measurement = lambda: "meas1"  # type: ignore[method-assign]
            evo._evolver_model_for = lambda *_a, **_kw: "deepseek-v4-flash"  # type: ignore[method-assign]
            evo._gen0_bootstrap_baseline = lambda _v: {
                "inc_agent_score": 0.1,
                "inc_tpl_score": 0.0,
                "group_inc_agent": {"demo": 0.1},
            }  # type: ignore[method-assign]

            seen_gens: dict[str, list[int]] = {"evolver": [], "fast_track": [], "prefetch": [], "pair": []}

            def fake_evolver(rid, gen, inc, view, snap, **kwargs):
                seen_gens["evolver"].append(gen)
                ctx = evo._ensure_model_context(rid, generation=gen)
                assert ctx is not None
                ctx.consume_train_budget()
                step_h = cands_by_step[int(kwargs.get("bootstrap_step") or 1)]
                return {
                    "candidates": [
                        {
                            "name": "a",
                            "status": "proposed",
                            "harness": step_h,
                            "summary": "improved",
                            "proposal": "improved",
                            "changes": [{"path": "template/predictor.py", "patch": "+x"}],
                            "problems": [],
                        }
                    ],
                    "status": "finished",
                }

            def fake_fast_track(rid, gen, jobs, snap, plan_id, **kwargs):
                seen_gens["fast_track"].append(gen)
                evo._ensure_model_context(rid, generation=gen)
                return [
                    {
                        "episode": "ep_inc",
                        "task": t1_id,
                        "role": "incumbent",
                        "status": "finished",
                        "score": ev_inc.score(),
                        "predictions": "/tmp/inc.npz",
                        "fast_track": True,
                    },
                    {
                        "episode": "ep_cand",
                        "task": t1_id,
                        "role": "candidate",
                        "candidate": "a",
                        "status": "finished",
                        "score": ev_cand.score(),
                        "predictions": "/tmp/cand.npz",
                        "fast_track": True,
                    },
                ]

            def fake_prefetch(rid, gen, cands, entries, **kwargs):
                seen_gens["prefetch"].append(gen)
                evo._ensure_model_context(rid, generation=gen)
                return {}

            def fake_pair(task, own, own_evals, cand_h, **kwargs):
                seen_gens["pair"].append(kwargs["generation"])
                evo._ensure_model_context(kwargs["run_id"], generation=kwargs["generation"])
                return {
                    "probe_passed": None,
                    "probe_pass_rate": None,
                    "diagnostic_violation_rate": None,
                    "failed_probes": (),
                    "probe_status": "not_declared",
                    "diagnostic_status": "not_declared",
                    "incumbent_probe_pass_rate": None,
                }

            evo._run_evolver_session = fake_evolver  # type: ignore[method-assign]
            evo._fast_track_templates = fake_fast_track  # type: ignore[method-assign]
            evo._prefetch_round_v2_metadata = fake_prefetch  # type: ignore[method-assign]
            evo._task_pair_v2_metadata = fake_pair  # type: ignore[method-assign]
            evo._candidate_record = lambda gen, inc, raw, seen, **kw: (
                {
                    "digest": raw["harness"].digest,
                    "behavior": behavior_digest(raw["harness"]),
                    "status": "proposed",
                    "summary": "ok",
                },
                True,
            )  # type: ignore[method-assign]

            view = {"rounds": [], "bootstrap_steps": [], "bootstrap_frontier": []}
            evo.view = lambda _rid: view  # type: ignore[method-assign]
            state = State(generation=1, incumbent=h_seed.digest, tried={behavior_digest(h_seed)}, frontier=())

            with patch.object(loop_mod, "resolve", side_effect=lambda d: harnesses[d]):
                evo._run_bootstrap("evo:boot", view, state)

            # Across BOTH bootstrap steps (step 1 & step 2), every helper gets generation=1
            # and training budget drains 2 -> 1 -> 0 without oscillation.
            self.assertEqual(seen_gens["evolver"], [1, 1])
            self.assertEqual(seen_gens["fast_track"], [1, 1])
            self.assertEqual(seen_gens["prefetch"], [1, 1])
            self.assertEqual(seen_gens["pair"], [1, 1])
            self.assertEqual(evo._run_model_context.generation, 1)
            self.assertEqual(evo._run_model_context.train_budget_remaining, 0)


class TestFix05SelectFinalistsOverlappingStagesSetUnion(unittest.TestCase):
    """F5 [P2]: select_finalists computes expected tasks via set union across stages_seen, not sum."""

    def test_overlapping_stages_winner_prevents_eb_clamp_misfire(self) -> None:
        # 4 tasks shared across BOTH Stage 1 and Stage 2 (e.g., relay_batch=4 on a 4-task suite).
        # Leader L wins strongly on Stage 1, dips slightly on Stage 2 (misses beats_incumbent on S2 alone),
        # yet wins cleanly across merged tasks (3/4 better, strong positive mean/HL/robust).
        # Runner-up R was ONLY evaluated on Stage 1 with a moderately high S1 score;
        # without the fix, _exp = 4+4 = 8 -> _min_paired_tasks(8)=5 > 4 -> has_verified_final_viable=False
        # -> EB shrinkage clamps stage_offsets[1] to 0.0 -> unverified R wrongly outranks verified L!
        tasks = ["T1", "T2", "T3", "T4"]
        stage1 = {
            "stage": 1,
            "tasks": tasks,
            "candidates": [
                {"name": "r1a", "label": "g1r1a", "digest": "d_leader", "behavior": "b_leader"},
                {"name": "r1b", "label": "g1r1b", "digest": "d_runner", "behavior": "b_runner"},
            ],
            "ranking": [
                {
                    "name": "r1a",
                    "label": "g1r1a",
                    "digest": "d_leader",
                    "behavior": "b_leader",
                    "paired": 4,
                    "total_tasks": 4,
                    "better": 4,
                    "mean_delta": 0.12,
                    "hl_delta": 0.12,
                    "robust_delta": 0.12,
                    "beats_incumbent": True,
                    "task_deltas": [
                        {"task": "T1", "candidate": 0.62, "incumbent": 0.50, "delta": 0.12},
                        {"task": "T2", "candidate": 0.62, "incumbent": 0.50, "delta": 0.12},
                        {"task": "T3", "candidate": 0.62, "incumbent": 0.50, "delta": 0.12},
                        {"task": "T4", "candidate": 0.62, "incumbent": 0.50, "delta": 0.12},
                    ],
                },
                {
                    "name": "r1b",
                    "label": "g1r1b",
                    "digest": "d_runner",
                    "behavior": "b_runner",
                    "paired": 4,
                    "total_tasks": 4,
                    "better": 4,
                    "mean_delta": 0.09,
                    "hl_delta": 0.09,
                    "robust_delta": 0.09,
                    "beats_incumbent": True,
                    "task_deltas": [
                        {"task": "T1", "candidate": 0.59, "incumbent": 0.50, "delta": 0.09},
                        {"task": "T2", "candidate": 0.59, "incumbent": 0.50, "delta": 0.09},
                        {"task": "T3", "candidate": 0.59, "incumbent": 0.50, "delta": 0.09},
                        {"task": "T4", "candidate": 0.59, "incumbent": 0.50, "delta": 0.09},
                    ],
                },
            ],
        }
        stage2 = {
            "stage": 2,
            "tasks": tasks,
            "candidates": [
                {
                    "name": "r2_lead",
                    "label": "g1r1a",
                    "digest": "d_leader",
                    "behavior": "b_leader",
                    "carried_leader": True,
                },
            ],
            "ranking": [
                {
                    "name": "r2_lead",
                    "label": "g1r1a",
                    "digest": "d_leader",
                    "behavior": "b_leader",
                    "paired": 4,
                    "total_tasks": 4,
                    "better": 2,
                    "mean_delta": -0.005,
                    "hl_delta": -0.005,
                    "robust_delta": -0.025,
                    "beats_incumbent": False,
                    "task_deltas": [
                        {"task": "T1", "candidate": 0.51, "incumbent": 0.50, "delta": 0.01},
                        {"task": "T2", "candidate": 0.51, "incumbent": 0.50, "delta": 0.01},
                        {"task": "T3", "candidate": 0.49, "incumbent": 0.50, "delta": -0.01},
                        {"task": "T4", "candidate": 0.47, "incumbent": 0.50, "delta": -0.03},
                    ],
                },
            ],
        }

        finalists = select_finalists([stage1, stage2], limit=1)
        self.assertEqual(len(finalists), 1)
        # With union(_exp=4), L is verified final-viable so S1 shift is NOT clamped to 0.0 and L beats R.
        self.assertEqual(finalists[0]["digest"], "d_leader")


class TestFix06RelayGateParametersNoneAndSteppingStone(unittest.TestCase):
    """F6 [P2]: Relay helpers coalesce None gate params and thread min_delta/task_cap to stepping stones."""

    def test_none_gate_params_do_not_crash_and_coalesce_to_defaults(self) -> None:
        tasks = [SimpleNamespace(id=f"T{i}") for i in range(4)]
        cands = [{"name": "a", "digest": "da", "behavior": "ba"}]
        entries = [
            {"task": f"T{i}", "role": "candidate", "candidate": "a", "status": "finished", "score": 0.6}
            for i in range(4)
        ]
        baseline = {f"T{i}": 0.5 for i in range(4)}

        ranked_none = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline=baseline, min_delta=None, task_cap=None
        )
        ranked_def = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline=baseline, min_delta=DEFAULT_MIN_DELTA, task_cap=DEFAULT_TASK_CAP
        )
        self.assertEqual(ranked_none, ranked_def)
        self.assertTrue(ranked_none[0]["beats_incumbent"])

        self.assertTrue(
            _relay_beats_incumbent(
                paired=4,
                better=3,
                mean_delta=0.05,
                hl_delta=0.05,
                robust_delta=0.04,
                total_tasks=4,
                min_delta=-0.01,
                practical_delta=None,
                task_cap=None,
            )
        )

        stage_rec = {"stage": 1, "tasks": [t.id for t in tasks], "candidates": cands, "ranking": ranked_none}
        fin_none = select_finalists([stage_rec], limit=1, min_delta=None, task_cap=None)
        self.assertEqual([f["digest"] for f in fin_none], ["da"])

    def test_pick_stage_leader_and_elites_honor_custom_min_delta_and_task_cap(self) -> None:
        # Sub-threshold candidate (beats_incumbent=False) eligible as stepping stone under defaults
        # (mean_delta=0.008 >= 0.5*0.005=0.0025, min_delta=-0.02 >= -2.0*0.03=-0.06),
        # but rejected under stricter min_delta=0.05 or tighter task_cap=0.005.
        row = {
            "name": "r1a",
            "label": "g1r1a",
            "digest": "d_ss",
            "behavior": "b_ss",
            "paired": 4,
            "total_tasks": 4,
            "better": 3,
            "mean_delta": 0.008,
            "hl_delta": 0.008,
            "robust_delta": -0.01,
            "min_delta": -0.02,
            "win_rate": 0.75,
            "beats_incumbent": False,
        }
        self.assertTrue(_relay_stepping_stone(row, practical_delta=None, task_cap=None))
        self.assertFalse(_relay_stepping_stone(row, practical_delta=0.05, task_cap=0.03))
        self.assertFalse(_relay_stepping_stone(row, practical_delta=0.005, task_cap=0.005))

        lead_default = pick_stage_leader(
            [row],
            fallback_digest="d_inc",
            fallback_label="inc",
            allow_stepping_stone=True,
            min_delta=None,
            task_cap=None,
        )
        self.assertTrue(lead_default["advanced"])
        self.assertEqual(lead_default["digest"], "d_ss")

        lead_strict_delta = pick_stage_leader(
            [row],
            fallback_digest="d_inc",
            fallback_label="inc",
            allow_stepping_stone=True,
            min_delta=0.05,
            task_cap=0.03,
        )
        self.assertFalse(lead_strict_delta["advanced"])
        self.assertEqual(lead_strict_delta["digest"], "d_inc")

        elites_strict_cap = pick_stage_elites(
            [row],
            k=2,
            fallback_elites=[{"digest": "d_inc", "label": "inc"}],
            allow_stepping_stone=True,
            min_delta=0.005,
            task_cap=0.005,
        )
        self.assertEqual(len(elites_strict_cap), 1)
        self.assertEqual(elites_strict_cap[0]["digest"], "d_inc")


class TestFix07FoldBootstrapSideChannelEvents(unittest.TestCase):
    """F7 [P2]: fold attaches bootstrap notes/screens/artifacts to bootstrap_step and Gen 1 graduation, not Gen 0."""

    def test_bootstrap_side_events_do_not_pollute_gen0_and_merge_onto_gen1_graduation(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:b1",
                    "evolve_started",
                    {
                        "seed": {"digest": "seed0", "name": "seed"},
                        "suite": {"id": "demo", "train": ["t1"]},
                        "config": EvolveConfig(suite="demo").to_dict(),
                    },
                )
                # Gen 0 starts and finishes cleanly
                db.append("evo:b1", "round_started", {"generation": 0, "incumbent": "seed0"})
                db.append("evo:b1", "round_finished", {"generation": 0, "incumbent": "seed0", "outcome": "baseline"})
                # Cold-start bootstrap step 1 runs before Gen 1 round_started
                db.append("evo:b1", "bootstrap_step_started", {"step": 1, "max_steps": 3, "incumbent": "seed0"})
                db.append("evo:b1", "evolver_note", {"generation": 1, "kind": "hypothesis", "text": "boot note 1"})
                db.append("evo:b1", "evolver_screen", {"generation": 1, "variants": [{"name": "v1", "status": "ok"}]})
                db.append(
                    "evo:b1", "evolver_model_trained", {"generation": 1, "name": "m1", "artifact_digest": "a" * 64}
                )
                db.append("evo:b1", "evolver_model_train_failed", {"generation": 1, "name": "m_bad", "error": "oom"})
                db.append("evo:b1", "evolver_resource_acquired", {"kind": "package", "packages": ["scipy"], "ok": True})
                db.append(
                    "evo:b1",
                    "evolver_finished",
                    {"generation": 1, "bootstrap_step": 1, "status": "finished", "final_text": "boot done"},
                )
                db.append("evo:b1", "bootstrap_step_finished", {"step": 1, "graduated": True, "completed": True})
                # Gen 1 graduation round
                db.append(
                    "evo:b1", "round_started", {"generation": 1, "incumbent": "seed0", "bootstrap_graduation": True}
                )
                db.append("evo:b1", "round_finished", {"generation": 1, "incumbent": "cand1", "outcome": "adopted"})

                view = fold(db.events("evo:b1"))

        g0, g1 = view["rounds"][0], view["rounds"][1]
        for field in ("notes", "screens", "model_artifacts", "model_train_failures", "acquired_resources"):
            self.assertEqual(g0[field], [], f"Gen 0 wrongly polluted with bootstrap {field}")
            self.assertEqual(len(view["bootstrap_steps"][0][field]), 1, f"bootstrap_step missing {field}")
            self.assertEqual(len(g1[field]), 1, f"Gen 1 graduation missing {field}")

        sess1 = evolver_session(view, 1, steps=False)
        self.assertIsNotNone(sess1)
        assert sess1 is not None
        self.assertEqual(len(sess1["notes"]), 1)
        self.assertEqual(sess1["notes"][0]["text"], "boot note 1")

    def test_open_round_respects_generation_match_and_allows_untyped_resource_events(self) -> None:
        events = [
            Event(
                seq=1,
                run_id="evo:x",
                kind="evolve_started",
                at="2026-01-01T00:00:01Z",
                body={
                    "seed": {"digest": "s0", "name": "seed"},
                    "suite": {"id": "demo", "train": ["t1"]},
                    "config": EvolveConfig(suite="demo").to_dict(),
                },
                hash="1" * 64,
            ),
            Event(
                seq=2,
                run_id="evo:x",
                kind="round_started",
                at="2026-01-01T00:00:02Z",
                body={
                    "generation": 1,
                    "incumbent": "s0",
                },
                hash="2" * 64,
            ),
            Event(
                seq=3,
                run_id="evo:x",
                kind="evolver_note",
                at="2026-01-01T00:00:03Z",
                body={
                    "generation": 0,
                    "kind": "stale",
                    "text": "wrong gen",
                },
                hash="3" * 64,
            ),
            Event(
                seq=4,
                run_id="evo:x",
                kind="evolver_resource_acquired",
                at="2026-01-01T00:00:04Z",
                body={
                    "kind": "package",
                    "packages": ["timm"],
                    "ok": True,
                },
                hash="4" * 64,
            ),
        ]
        view = fold(events)
        self.assertEqual(len(view["notes"]), 1)
        self.assertEqual(view["rounds"][0]["notes"], [])
        self.assertEqual(len(view["rounds"][0]["acquired_resources"]), 1)


class TestFix08ProcessEvolverSessionRelayBeamFallback(unittest.TestCase):
    """F8 [P2]: evolver_session(stage=None) on relay+beam selects latest relay stage and enforces beam_branch check."""

    def test_relay_beam_stage_none_routes_branches_accurately_and_exposes_beam_branches(self) -> None:
        with TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:rb",
                    "evolve_started",
                    {
                        "seed": {"digest": "s0", "name": "seed"},
                        "suite": {"id": "demo", "train": ["t1"]},
                        "config": EvolveConfig(suite="demo", relay_stages=2, beam_width=3).to_dict(),
                    },
                )
                db.append("evo:rb", "round_started", {"generation": 1, "incumbent": "s0"})
                for st in (1, 2):
                    for br in (1, 2, 3):
                        db.append(
                            "evo:rb",
                            "evolver_finished",
                            {
                                "generation": 1,
                                "relay_stage": st,
                                "beam_branch": br,
                                "beam_parent": f"parent_s{st}_b{br}",
                                "status": "finished",
                                "model": "deepseek-v4-flash",
                                "final_text": f"stage{st}-branch{br}",
                            },
                        )
                db.append("evo:rb", "round_finished", {"generation": 1, "incumbent": "s0"})
                view = fold(db.events("evo:rb"))

        # stage=None, branch=1 MUST return Stage 2 Branch 1 (NOT Branch 3!)
        s_b1 = evolver_session(view, 1, steps=False, stage=None, branch=1)
        self.assertIsNotNone(s_b1)
        assert s_b1 is not None
        self.assertEqual(s_b1["final_text"], "stage2-branch1")
        self.assertEqual(s_b1["beam_branch"], 1)
        self.assertEqual([b["branch"] for b in s_b1["beam_branches"]], [1, 2, 3])

        # stage=None, branch=2 MUST return Stage 2 Branch 2 (NOT None / 404!)
        s_b2 = evolver_session(view, 1, steps=False, stage=None, branch=2)
        self.assertIsNotNone(s_b2)
        assert s_b2 is not None
        self.assertEqual(s_b2["final_text"], "stage2-branch2")
        self.assertEqual(s_b2["beam_branch"], 2)

        # stage=None, branch=None MUST still include beam_branches
        s_def = evolver_session(view, 1, steps=False, stage=None, branch=None)
        self.assertIsNotNone(s_def)
        assert s_def is not None
        self.assertEqual([b["branch"] for b in s_def["beam_branches"]], [1, 2, 3])

        # stage=1, branch=1 still returns Stage 1 Branch 1
        s1_b1 = evolver_session(view, 1, steps=False, stage=1, branch=1)
        self.assertIsNotNone(s1_b1)
        assert s1_b1 is not None
        self.assertEqual(s1_b1["final_text"], "stage1-branch1")
        self.assertEqual(s1_b1["stage"], 1)

    def test_legacy_branch1_fallback_requires_beam_branch_is_none(self) -> None:
        base_round = {
            "generation": 1,
            "incumbent": "s0",
            "started_at": "2026-01-01T00:00:00Z",
            "notes": [],
            "candidates": [],
            "relay_stages": [],
        }
        view_tagged_b2 = {
            "run_id": "evo:leg",
            "rounds": [{**base_round, "evolver": {"beam_branch": 2, "final_text": "only-b2"}}],
        }
        self.assertIsNone(evolver_session(view_tagged_b2, 1, steps=False, branch=1))
        got_b2 = evolver_session(view_tagged_b2, 1, steps=False, branch=2)
        self.assertIsNotNone(got_b2)
        assert got_b2 is not None
        self.assertEqual(got_b2["final_text"], "only-b2")

        view_untagged = {
            "run_id": "evo:leg2",
            "rounds": [{**base_round, "evolver": {"final_text": "legacy-single"}}],
        }
        got_legacy = evolver_session(view_untagged, 1, steps=False, branch=1)
        self.assertIsNotNone(got_legacy)
        assert got_legacy is not None
        self.assertEqual(got_legacy["final_text"], "legacy-single")


class TestFix09RelayStageResumePopulatesSeen(unittest.TestCase):
    """F9 [P2]: Resuming a planned mid-stage populates stage_seen/stage_seen_fps and blocks Stage 3 duplicates."""

    def test_resumed_stage2_candidates_are_blocked_as_duplicates_in_stage3(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness_dir(root, "inc", "class Predictor:\n    v = 0\n")
            h_s1 = _make_harness_dir(root, "s1", "class Predictor:\n    v = 1\n")
            h_s2_nonlead = _make_harness_dir(root, "s2_nonlead", "class Predictor:\n    v = 2\n")
            # Build h_s3_dup with identical instructions.md & template/predictor.py (identical behavior_digest!)
            h_s3_dup_dir = root / "s3_dup"
            (h_s3_dup_dir / "template").mkdir(parents=True, exist_ok=True)
            (h_s3_dup_dir / "harness.toml").write_text(
                'name = "s3_dup"\nparent = ""\nauthor = "test"\nsummary = "dup"\n\n'
                '[agent]\nmodel = "deepseek-v4-flash"\n',
                encoding="utf-8",
            )
            (h_s3_dup_dir / "instructions.md").write_text("# s2_nonlead\n", encoding="utf-8")
            (h_s3_dup_dir / "template" / "predictor.py").write_text("class Predictor:\n    v = 2\n", encoding="utf-8")
            h_s3_dup = Harness.load(h_s3_dup_dir)
            self.assertEqual(behavior_digest(h_s2_nonlead), behavior_digest(h_s3_dup))
            harnesses = {h.digest: h for h in (h_inc, h_s1, h_s2_nonlead, h_s3_dup)}

            tasks = [SimpleNamespace(id=f"T{i}", dataset="demo") for i in range(4)]
            evo = Evolution.__new__(Evolution)
            evo.config = EvolveConfig(
                suite="demo", relay_stages=3, candidates=2, relay_batch=2, beam_width=1, evolver_minutes=105.0,
            )
            # V31 Pillar 5: MIN_STAGE_MINUTES = 20.0 -> 60m enables 3 stages; < 40m (35m) collapses to 1 stage
            self.assertEqual(EvolveConfig(suite="demo", relay_stages=3, evolver_minutes=60.0).stages, 3)
            self.assertEqual(EvolveConfig(suite="demo", relay_stages=3, evolver_minutes=35.0).stages, 1)
            evo.tasks = tasks
            evo.benches = {t.id: SimpleNamespace() for t in tasks}
            evo.suite = SimpleNamespace(id="demo", gates=SuiteGates(), tasks=lambda _s: tasks)
            evo.cancel = threading.Event()
            evo._log = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo._log_evolver_finished = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo._measurement = lambda: "meas_r"  # type: ignore[method-assign]
            evo._fast_track_note = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo._evolver_model_for = lambda *_a, **_kw: "deepseek-v4-flash"  # type: ignore[method-assign]
            evo._relay_incumbent_baseline = lambda *_a, **_kw: ({t.id: 0.5 for t in tasks}, {})  # type: ignore[method-assign]
            evo._task_difficulty_scores = lambda *_a, **_kw: {}  # type: ignore[method-assign]
            evo._gen0_balance_scores = lambda *_a, **_kw: {}  # type: ignore[method-assign]
            evo._relay_stage_fast_track = lambda *_a, **_kw: (False, False)  # type: ignore[method-assign]
            evo._relay_episodes = lambda _rid, _gen, st, stage_found, *_a, **_kw: [
                {"task": t.id, "role": "candidate", "candidate": c["name"], "status": "finished", "score": 0.4}
                for c in stage_found
                for t in tasks[:2]
            ]  # type: ignore[method-assign]
            evo._promote_relay_finalists = lambda _rid, _gen, _inc, completed: list(completed)  # type: ignore[method-assign]

            # Stage 1 finished; Stage 2 planned (NOT finished) with non-leader candidate h_s2_nonlead
            saved_round = {
                "generation": 1,
                "relay_stages": [
                    {
                        "stage": 1,
                        "measurement": "meas_r",
                        "finished": True,
                        "tasks": ["T0", "T1"],
                        "candidates": [
                            {"name": "r1a", "label": "g1r1a", "digest": h_s1.digest, "behavior": behavior_digest(h_s1)}
                        ],
                        "leader": {"advanced": False, "digest": h_inc.digest, "label": "incumbent"},
                        "ranking": [],
                    },
                    {
                        "stage": 2,
                        "measurement": "meas_r",
                        "finished": False,
                        "plan_id": "plan_s2",
                        "tasks": ["T2", "T3"],
                        "candidates": [
                            {
                                "name": "r2a",
                                "label": "g1r2a",
                                "digest": h_s2_nonlead.digest,
                                "behavior": behavior_digest(h_s2_nonlead),
                                "template_only": True,
                            }
                        ],
                    },
                ],
            }
            live_view = {"rounds": [saved_round]}
            evo.view = lambda _rid: live_view  # type: ignore[method-assign]

            stage3_outcomes: dict[str, list] = {"rejected": [], "found": []}

            def fake_run_evolver_session(rid, gen, inc, view, snap, **kwargs):
                # Stage 3 attempts to propose a duplicate of Stage 2's resumed non-leader candidate!
                return {
                    "candidates": [
                        {
                            "name": "a",
                            "status": "proposed",
                            "digest": h_s3_dup.digest,
                            "harness": h_s3_dup,
                            "summary": "dup of s2",
                            "proposal": "dup",
                            "changes": [{"path": "template/predictor.py", "patch": "+v = 2"}],
                            "problems": [],
                        }
                    ],
                    "status": "finished",
                }

            evo._run_evolver_session = fake_run_evolver_session  # type: ignore[method-assign]

            orig_log = evo._log

            def capture_log(rid, kind, body):
                if kind == "relay_stage_planned" and body.get("stage") == 3:
                    stage3_outcomes["rejected"] = list(body.get("rejected") or ())
                    stage3_outcomes["found"] = list(body.get("candidates") or ())
                orig_log(rid, kind, body)

            evo._log = capture_log  # type: ignore[method-assign]

            state = State(generation=1, incumbent=h_inc.digest, tried={behavior_digest(h_inc)}, frontier=())
            snap = Snapshot(until="2026-01-01T00:00:00Z", guidance={t.id: None for t in tasks})

            with patch.object(loop_mod, "resolve", side_effect=lambda d: harnesses[d]):
                evo._relay_propose("evo:r3", 1, h_inc, live_view, state, snap, "meas_r")

            self.assertEqual(
                stage3_outcomes["found"], [], "Duplicate of resumed Stage 2 candidate must NOT be accepted in Stage 3"
            )
            self.assertEqual(len(stage3_outcomes["rejected"]), 1)
            self.assertEqual(stage3_outcomes["rejected"][0]["status"], "duplicate")


class TestFix10EnsembleSkipsUnfinishedAndOrdersRelayStagesFirst(unittest.TestCase):
    """F10 [P2]: ensemble_scores skips finished=False rounds and orders relay_stages before round episodes."""

    def test_ensemble_skips_aborted_round_and_prefers_final_gate_fast_track_over_relay_stage(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            stage = bench.stage(SCORED_STAGE)

            def _save(name: str, err: float) -> tuple[str, str]:
                p = root / f"{name}.npz"
                save_predictions(p, bench, _eval_with_const_error(stage, err, name))
                return str(p), file_digest(p)

            # Aborted round (finished=False) has a terrible prediction (err=5.0)
            p_abort, d_abort = _save("abort", 5.0)
            # Harness A: relay stage had bad fast-track prediction (err=4.0),
            # while final round gate had good prediction (err=0.2)
            p_a_stage, d_a_stage = _save("a_stage", 4.0)
            p_a_final, d_a_final = _save("a_final", 0.2)
            # Harness B: clean fast-track prediction (err=-0.2) so average(A_final, B) has err=0.0 (perfect score=1.0!)
            p_b_final, d_b_final = _save("b_final", -0.2)

            view = {
                "rounds": [
                    {
                        "generation": 1,
                        "finished": False,
                        "episodes": [
                            {
                                "episode": "ep:abort_c",
                                "task": "t1",
                                "harness": "H_ABORT",
                                "status": "finished",
                                "fast_track": True,
                                "predictions": p_abort,
                                "predictions_digest": d_abort,
                            }
                        ],
                        "relay_stages": [],
                    },
                    {
                        "generation": 1,
                        "finished": True,
                        "relay_stages": [
                            {
                                "stage": 1,
                                "episodes": [
                                    {
                                        "episode": "ep:a_stage",
                                        "task": "t1",
                                        "harness": "H_A",
                                        "status": "finished",
                                        "fast_track": True,
                                        "predictions": p_a_stage,
                                        "predictions_digest": d_a_stage,
                                    }
                                ],
                            }
                        ],
                        "episodes": [
                            {
                                "episode": "ep:a_final",
                                "task": "t1",
                                "harness": "H_A",
                                "status": "finished",
                                "fast_track": True,
                                "predictions": p_a_final,
                                "predictions_digest": d_a_final,
                            },
                            {
                                "episode": "ep:b_final",
                                "task": "t1",
                                "harness": "H_B",
                                "status": "finished",
                                "fast_track": True,
                                "predictions": p_b_final,
                                "predictions_digest": d_b_final,
                            },
                        ],
                    },
                ]
            }

            scores = ensemble_scores(view, lambda _tid: bench, include_fast_track=True)
            self.assertIn(EVERY, scores)
            entry = scores[EVERY]["t1"]
            # Exactly 2 members (H_A final + H_B final; H_ABORT skipped!)
            self.assertEqual(entry["n"], 2)
            # avg(+0.2, -0.2) == 0.0 error -> score == 1.0
            # (if relay stage +4.0 overwrote final, avg error would be +1.9)
            self.assertAlmostEqual(entry["score"], 1.0, places=5)


class TestFix11ThreadPoolExecutorBaseExceptionCancels(unittest.TestCase):
    """F11 [P2]: ThreadPoolExecutor blocks set cancel and cancel pending futures on BaseException."""

    def test_verify_holdout_interrupt_sets_local_stop_event_and_unblocks_workers(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            config = EvolveConfig(suite="demo", model="deepseek-v4-flash", minutes=4, tokens=2000, concurrency=2)
            holdout_tasks = [SimpleNamespace(id="H1"), SimpleNamespace(id="H2")]
            suite = SimpleNamespace(
                id="demo",
                digest="suite",
                gates=SuiteGates(),
                tasks=lambda side: holdout_tasks if side == "holdout" else [],
            )
            with Ledger(ledger_path) as db:
                db.append(
                    "evo:int",
                    "evolve_started",
                    {
                        "seed": {"digest": "H0"},
                        "suite": {"digest": "suite"},
                        "config": config.to_dict(),
                    },
                )
                db.append("evo:int", "evolve_finished", {"final": "H0"})

            worker2_started = threading.Event()
            worker2_cancel_seen = threading.Event()

            def fake_run_episode(ep_cfg, _lp, **kwargs):
                cancel_ev = kwargs["cancel"]
                self.assertIsNotNone(cancel_ev)
                if ep_cfg.task == "H1":
                    # Wait until H2 is inside run_episode, then simulate Ctrl-C on H1
                    worker2_started.wait(timeout=2.0)
                    raise KeyboardInterrupt("ctrl-c")
                worker2_started.set()
                # Block up to 5s unless cancel_ev is signalled promptly!
                if cancel_ev.wait(timeout=5.0):
                    worker2_cancel_seen.set()
                    raise Cancelled("cancelled promptly")
                raise AssertionError("worker2 was NOT cancelled on KeyboardInterrupt")

            def fake_open(tid, benches):
                benches[tid] = SimpleNamespace(task=SimpleNamespace(id=tid, probes=(), diagnostics=()))

            t0 = time.monotonic()
            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "_open", side_effect=fake_open),
                patch.object(verify, "exposure_key", side_effect=lambda b, h, *a, **kw: f"exp-{b.task.id}-{h}"),
                patch.object(verify, "run_episode", side_effect=fake_run_episode),
                self.assertRaises(KeyboardInterrupt),
            ):
                verify.verify_holdout(ledger_path, "evo:int", cancel=None, concurrency=2)
            elapsed = time.monotonic() - t0
            self.assertTrue(worker2_cancel_seen.is_set())
            self.assertLess(elapsed, 2.5)

    def test_run_beam_branches_sets_cancel_on_keyboard_interrupt(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness_dir(root, "inc", "class Predictor:\n    v = 0\n")
            h_p2 = _make_harness_dir(root, "p2", "class Predictor:\n    v = 1\n")

            evo = Evolution.__new__(Evolution)
            evo.config = EvolveConfig(suite="demo", concurrency=2, beam_width=2, candidates=2)
            evo.cancel = threading.Event()
            evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]

            b2_started = threading.Event()
            b2_saw_cancel = threading.Event()

            def fake_run_evolver_session(rid, gen, inc, view, snap, **kwargs):
                if kwargs.get("beam_branch") == 1:
                    b2_started.wait(timeout=2.0)
                    raise KeyboardInterrupt("ctrl-c")
                b2_started.set()
                if evo.cancel.wait(timeout=5.0):
                    b2_saw_cancel.set()
                    raise Cancelled("beam cancelled")
                raise AssertionError("branch 2 did not receive cancel")

            evo._run_evolver_session = fake_run_evolver_session  # type: ignore[method-assign]
            snap = Snapshot(until="2026-01-01T00:00:00Z", guidance={})

            t0 = time.monotonic()
            with self.assertRaises(KeyboardInterrupt):
                evo._run_beam_branches(
                    "evo:beam",
                    1,
                    h_inc,
                    {"rounds": []},
                    snap,
                    [({"label": "inc", "digest": h_inc.digest}, h_inc), ({"label": "p2", "digest": h_p2.digest}, h_p2)],
                    total_candidates=2,
                    total_minutes=4.0,
                    total_tokens=1000,
                    chosen_model="deepseek-v4-flash",
                )
            elapsed = time.monotonic() - t0
            self.assertTrue(evo.cancel.is_set())
            self.assertTrue(b2_saw_cancel.is_set())
            self.assertLess(elapsed, 2.5)

    def test_fast_track_templates_sets_cancel_and_cancels_pending_on_interrupt(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            h_inc = _make_harness_dir(root, "inc", "class Predictor:\n    v = 0\n")
            from dataclasses import replace as _dc_replace

            t1 = _dc_replace(synthetic_task(), id="t1")
            t2 = _dc_replace(synthetic_task(), id="t2")
            tasks = [t1, t2]
            benches = {t.id: synthetic_bench(t) for t in tasks}

            evo = Evolution.__new__(Evolution)
            evo.config = EvolveConfig(suite="demo", concurrency=2)
            evo.tasks = tasks
            evo.benches = benches
            evo.suite = SimpleNamespace(gates=SuiteGates())
            evo.cancel = threading.Event()
            evo._evaluations = {}
            evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]

            t2_started = threading.Event()
            t2_cancelled = threading.Event()

            def fake_judge_steady(bench, *_a, **kwargs):
                cancel_ev = kwargs["cancel"]
                if bench.task.id == "t1":
                    t2_started.wait(timeout=2.0)
                    raise KeyboardInterrupt("ctrl-c")
                t2_started.set()
                if cancel_ev.wait(timeout=5.0):
                    t2_cancelled.set()
                    raise Cancelled("ft cancelled")
                raise AssertionError("t2 did not see cancel")

            snap = Snapshot(until="2026-01-01T00:00:00Z", guidance={"t1": None, "t2": None})
            t0 = time.monotonic()
            with (
                patch.object(loop_mod, "ecogym_home", return_value=root),
                patch.object(loop_mod, "scratch_root", return_value=root),
                patch.object(loop_mod, "discover_runtime", return_value=SimpleNamespace()),
                patch.object(loop_mod, "judge_steady", side_effect=fake_judge_steady),
                self.assertRaises(KeyboardInterrupt),
            ):
                evo._fast_track_templates("evo:ft", 1, [(h_inc, "incumbent", None)], snap, "plan12345678")
            elapsed = time.monotonic() - t0
            self.assertTrue(evo.cancel.is_set())
            self.assertTrue(t2_cancelled.is_set())
            self.assertLess(elapsed, 2.5)

    def test_replay_templates_sets_cancel_on_interrupt(self) -> None:
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="demo", concurrency=2)
        evo.cancel = threading.Event()
        evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]

        cancelled_futures: list[bool] = []

        class _FakePool:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def submit(self, _fn, *_args):
                f: Future = Future()
                if not cancelled_futures:
                    f.set_exception(KeyboardInterrupt("ctrl-c"))
                    cancelled_futures.append(False)
                else:
                    orig_cancel = f.cancel

                    def _track_cancel():
                        cancelled_futures.append(True)
                        return orig_cancel()

                    f.cancel = _track_cancel  # type: ignore[method-assign]
                return f

        refs = {("a", "t1"): {}, ("a", "t2"): {}}
        pending = {("a", "t1"): (object(), Path("/tmp/a")), ("a", "t2"): (object(), Path("/tmp/b"))}
        with (
            patch.object(loop_mod, "discover_runtime", return_value=SimpleNamespace()),
            patch.object(loop_mod, "ThreadPoolExecutor", _FakePool),
            self.assertRaises(KeyboardInterrupt),
        ):
            evo._replay_templates(pending, refs, started=0.0)
        self.assertTrue(evo.cancel.is_set())
        self.assertTrue(any(cancelled_futures))


class TestFix12WatchUsesIncumbentModelOnResume(unittest.TestCase):
    """F12 [P2]: Evolution._watch passes current incumbent (fallback seed) to run_models."""

    def test_watch_uses_incumbent_over_seed_and_falls_back_to_seed(self) -> None:
        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="demo", model=None)
        evo._gates = {}
        evo._log = lambda *_a, **_kw: None  # type: ignore[method-assign]

        seen_harnesses: list[str] = []

        def fake_run_models(_cfg, harness_ref):
            seen_harnesses.append(harness_ref)
            return [f"model-for-{harness_ref}"]

        with patch.object(loop_mod, "run_models", side_effect=fake_run_models):
            evo._watch("evo:w1", {"seed": {"digest": "seed_dig"}, "incumbent": "inc_dig"})
            self.assertEqual(seen_harnesses, ["inc_dig"])
            self.assertIn("model-for-inc_dig", evo._gates)
            self.assertNotIn("model-for-seed_dig", evo._gates)

            # Fallback to seed when incumbent is absent/None
            evo._watch("evo:w1", {"seed": {"digest": "seed_dig"}, "incumbent": None})
            self.assertEqual(seen_harnesses, ["inc_dig", "seed_dig"])
            self.assertIn("model-for-seed_dig", evo._gates)


if __name__ == "__main__":
    unittest.main()
