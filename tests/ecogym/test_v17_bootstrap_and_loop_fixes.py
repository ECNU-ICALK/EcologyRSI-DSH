"""Tests for v17 cold-start template bootstrap, loop fixes (Bug 2 & Bug 3), and P1 efficiency improvements."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import (
    TaskPair,
    compare_suite,
    signed_rank_interval,
)
from ecogym.evolution.fold import EVENT_KINDS, evolver_sessions, fold, summary
from ecogym.evolution.loop import (
    STOCHASTIC_INCUMBENT_REUSE_MAX_AGE,
    Evolution,
    EvolveConfig,
    RunStopped,
    Snapshot,
    _auto_fast_track_status,
    _episode_health_fields,
    _episode_healthy_for_reuse,
    _extract_agent_local_baseline,
    _filter_optional_kwargs,
    _recent_template_attribution_saturated,
    _recent_template_attribution_voi,
    _should_retry_degenerate_episode,
)
from ecogym.evolution.verify import holdout_leakage, latest_programs
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench

_REAL_99C4_ENV = os.environ.get("ECOGYM_V17_99C4_LEDGER", "").strip()
REAL_99C4_LEDGER: Path | None = Path(_REAL_99C4_ENV) if _REAL_99C4_ENV else None
CLIENT_JS = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"


def _make_voi_view(
    overs: list[float],
    *,
    kept_count: int,
    total_episodes: int = 16,
    tpl_score: float = 0.40,
    incumbent: str = "h_inc",
) -> dict:
    tasks = {}
    for i, ov in enumerate(overs):
        tasks[f"t{i}"] = {
            "episode_count": 2,
            "episode_mean": tpl_score + ov,
            "episode_over_template": ov,
            "template": {"status": "ok", "score": tpl_score},
        }
    episodes = [
        {
            "episode": f"ep:{i}",
            "task": f"t{i % max(1, len(overs))}",
            "harness": incumbent,
            "role": "incumbent",
            "status": "finished",
            "score": tpl_score,
            "scored_start": i < kept_count,
            "predictions": "p.npz",
            "predictions_digest": "d",
        }
        for i in range(total_episodes)
    ]
    return {
        "incumbent": incumbent,
        "seed": {"digest": "h_seed"},
        "rounds": [
            {
                "generation": 1,
                "finished": True,
                "incumbent": "h_seed",
                "incumbent_after": incumbent,
                "episodes": episodes,
                "template_attribution": {
                    "status": "complete",
                    "arms": {
                        "incumbent": {
                            "harness": incumbent,
                            "tasks": tasks,
                        }
                    },
                },
            }
        ],
    }


def _eval_with_score(stage, target_skill: float) -> Evaluation:
    """Construct a valid deterministic ``Evaluation`` on ``stage`` whose ``score()`` equals ``target_skill``."""

    # On synthetic_bench, skill = 1 - RMSE(pred, obs) / RMSE(base, obs).
    # Setting pred = obs + (1 - target_skill) * (base - obs) yields exact RMSE ratio == |1 - target_skill|
    # (for target_skill <= 1.0, exact score == target_skill).
    alpha = 1.0 - float(target_skill)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"g_{target_skill:.4f}"), stage, predicted, unscored)


class Bug2FastTrackVoiTests(unittest.TestCase):
    def test_negative_outlier_se_inflation_unlocked_via_ucb_pos(self) -> None:
        # V30 replaced ucb_pos zero-clipping with sign-honest paired bootstrap 95% upper bound boot_ucb:
        # 7 tasks with 0.000 over + 1 task with -0.100 negative outlier -> boot_ucb <= 0.0 < 0.005!
        overs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.10]
        view = _make_voi_view(overs, kept_count=12, total_episodes=16)
        voi = _recent_template_attribution_voi(view)
        self.assertIsNotNone(voi)
        self.assertNotIn("ucb_pos", voi)
        self.assertGreater(voi["ucb"], 0.005)
        self.assertLessEqual(voi["boot_ucb"], 0.0)
        self.assertEqual(voi["max_over"], 0.0)

        sat, _, _ = _recent_template_attribution_saturated(view, min_delta=0.005)
        self.assertTrue(sat)
        enabled, reason = _auto_fast_track_status(view, min_delta=0.005)
        self.assertTrue(enabled, reason)

    def test_min_ucb_and_ucb_pos_never_worse_than_ucb(self) -> None:
        # V30 sign-honest boot_ucb on unclipped paired lifts preserves negative harm without clipping to 0.0!
        overs = [-0.02, -0.02, -0.02, -0.02, 0.004, 0.004, 0.004, 0.004]
        view = _make_voi_view(overs, kept_count=11, total_episodes=16)
        voi = _recent_template_attribution_voi(view)
        self.assertIsNotNone(voi)
        self.assertNotIn("ucb_pos", voi)
        self.assertLess(voi["ucb"], 0.005)
        self.assertLess(voi["boot_ucb"], 0.005)
        enabled, reason = _auto_fast_track_status(view, min_delta=0.005)
        self.assertTrue(enabled, reason)

    def test_high_retention_fallback_and_invariant3_preservation(self) -> None:
        # 1) 5c57 g7 a profile: keep=14/16=87.5%, mean_over=0.0021 < 0.0025, max_over=0.013 < 0.03 -> True
        v_5c57 = _make_voi_view([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0038, 0.013], kept_count=14, total_episodes=16)
        enabled, reason = _auto_fast_track_status(v_5c57, min_delta=0.005, task_cap=0.03)
        self.assertTrue(enabled, reason)

        # 2) Broad real-upside suite (<75% saturated, mean_over=0.0056 >= min_delta) -> stays False
        v_high = _make_voi_view([0.0, 0.0, 0.0, 0.0, 0.0, 0.010, 0.015, 0.020], kept_count=14, total_episodes=16)
        enabled_high, _ = _auto_fast_track_status(v_high, min_delta=0.005, task_cap=0.03)
        self.assertFalse(enabled_high)

        # 3) max_over >= task_cap blocks fallback even at 93.75% retention
        v_cap = _make_voi_view([-0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.035], kept_count=15, total_episodes=16)
        enabled_cap, _ = _auto_fast_track_status(v_cap, min_delta=0.005, task_cap=0.03)
        self.assertFalse(enabled_cap)

        # 4) Invariant 3: noisy_high_voi stays False, tight_zero stays True
        v_noisy = _make_voi_view([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.03], kept_count=10, total_episodes=16)
        self.assertFalse(_auto_fast_track_status(v_noisy, min_delta=0.005)[0])
        v_zero = _make_voi_view([0.0] * 8, kept_count=10, total_episodes=16)
        self.assertTrue(_auto_fast_track_status(v_zero, min_delta=0.005)[0])


class Bug3EpisodeHealthAndRetryTests(unittest.TestCase):
    def test_episode_health_fields_persists_ratchet_and_start_local(self) -> None:
        result = {
            "status": "timeout",
            "exit_code": 1,
            "submissions": 0,
            "local_evaluations": 3,
            "kept_start": False,
            "auto_ratchet": True,
            "auto_workspace_ratchet": False,
            "start_local_score": 0.0123456,
        }
        fields = _episode_health_fields(result)
        self.assertEqual(fields["exit_code"], 1)
        self.assertEqual(fields["submissions"], 0)
        self.assertEqual(fields["local_evaluations"], 3)
        self.assertFalse(fields["kept_start"])
        self.assertTrue(fields["auto_ratchet"])
        self.assertFalse(fields["auto_workspace_ratchet"])
        self.assertAlmostEqual(fields["start_local_score"], 0.012346, places=6)

    def test_legacy_ledger_backfill_and_surgical_reuse_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                # 1) Naive-start zero-score timeout fallback (0 subs, 3 local evals, no ratchet, not kept_start)
                ledger.append("ep:naive_to", "episode_started", {
                    "task_id": "t0", "start": {"local": {"score": 0.0}},
                })
                ledger.append("ep:naive_to", "episode_scored", {"start": True, "score": 0.0})
                ledger.append("ep:naive_to", "episode_finished", {
                    "status": "timeout", "exit_code": 1, "submissions": 0, "local_evaluations": 3,
                    "kept_start": False, "auto_ratchet": False, "auto_workspace_ratchet": False,
                })

                # 2) Strong-start timeout fallback (start_local_score = 0.35, score = 0.35) -> healthy!
                ledger.append("ep:strong_to", "episode_started", {
                    "task_id": "t0", "start": {"local": {"score": 0.35}},
                })
                ledger.append("ep:strong_to", "episode_scored", {"start": True, "score": 0.35})
                ledger.append("ep:strong_to", "episode_finished", {
                    "status": "timeout", "exit_code": 1, "submissions": 0, "local_evaluations": 3,
                    "kept_start": False, "auto_ratchet": False,
                })

                # 3) Naive-start timeout WITH auto_ratchet -> healthy!
                ledger.append("ep:ratchet_to", "episode_started", {
                    "task_id": "t0", "start": {"local": {"score": 0.0}},
                })
                ledger.append("ep:ratchet_to", "episode_scored", {"start": False, "score": 0.1772})
                ledger.append("ep:ratchet_to", "episode_finished", {
                    "status": "timeout", "exit_code": 1, "submissions": 0, "local_evaluations": 0,
                    "kept_start": False, "auto_ratchet": True, "auto_workspace_ratchet": True,
                })

                # 4) Timeout WITH kept_start=True -> healthy!
                ledger.append("ep:kept_to", "episode_started", {
                    "task_id": "t0", "start": {"local": {"score": 0.0}},
                })
                ledger.append("ep:kept_to", "episode_scored", {"start": True, "score": 0.0})
                ledger.append("ep:kept_to", "episode_finished", {
                    "status": "timeout", "exit_code": 1, "submissions": 0, "local_evaluations": 2,
                    "kept_start": True, "auto_ratchet": False,
                })

                # 5) Timeout WITH submissions=1 -> healthy!
                ledger.append("ep:sub_to", "episode_started", {
                    "task_id": "t0", "start": {"local": {"score": 0.0}},
                })
                ledger.append("ep:sub_to", "episode_scored", {"start": False, "score": 0.4321})
                ledger.append("ep:sub_to", "episode_finished", {
                    "status": "timeout", "exit_code": 1, "submissions": 1, "local_evaluations": 2,
                })

                # Legacy round entries omit kept_start / auto_ratchet / start_local_score
                self.assertFalse(_episode_healthy_for_reuse(
                    {"episode": "ep:naive_to", "status": "timeout", "score": 0.0, "scored_start": True},
                    ledger=ledger,
                ))
                # V30 strict ex-ante closed partition: timeout without accepted submission or kept_start is
                # invalid regardless of start_local_score (never conditioning on score=0.0 vs 0.35!).
                self.assertFalse(_episode_healthy_for_reuse(
                    {"episode": "ep:strong_to", "status": "timeout", "score": 0.35, "scored_start": True},
                    ledger=ledger,
                ))
                self.assertTrue(_episode_healthy_for_reuse(
                    {"episode": "ep:ratchet_to", "status": "timeout", "score": 0.1772, "scored_start": False},
                    ledger=ledger,
                ))
                self.assertTrue(_episode_healthy_for_reuse(
                    {"episode": "ep:kept_to", "status": "timeout", "score": 0.0, "scored_start": True},
                    ledger=ledger,
                ))
                self.assertTrue(_episode_healthy_for_reuse(
                    {"episode": "ep:sub_to", "status": "timeout", "score": 0.4321, "scored_start": False},
                    ledger=ledger,
                ))

    @unittest.skipUnless(
        REAL_99C4_LEDGER is not None and REAL_99C4_LEDGER.is_file(),
        "set ECOGYM_V17_99C4_LEDGER to run optional offline 99c4 ledger replay",
    )
    def test_real_99c4_g3_ledger_filters_only_two_zero_fallback_episodes(self) -> None:
        assert REAL_99C4_LEDGER is not None
        with Ledger(REAL_99C4_LEDGER) as ledger:
            run_ids = sorted({ev.run_id for ev in ledger.events(kind="evolve_started")})
            self.assertTrue(run_ids)
            run_id = run_ids[-1]
            view = fold(ledger.events(run_id))
            g3 = next((r for r in view["rounds"] if int(r.get("generation", -1)) == 3), None)
            self.assertIsNotNone(g3)

            filtered_eps: set[str] = set()
            health_by_ep: dict[str, bool] = {}
            for ep in g3.get("episodes") or ():
                ep_id = str(ep.get("episode") or "")
                ok = _episode_healthy_for_reuse(ep, ledger=ledger)
                health_by_ep[ep_id] = ok
                if not ok:
                    filtered_eps.add(ep_id)

            # V20 also filters ep:f8043ac8a9ba (tool_loop_aborted=True, exit_code=1, 0 eval/0 sub, auto_ratchet=True)
            self.assertEqual(filtered_eps, {"ep:6bc036904f3e", "ep:a3cc07c19a6c", "ep:f8043ac8a9ba"})
            self.assertTrue(health_by_ep.get("ep:5a92018fc811"))
            self.assertTrue(health_by_ep.get("ep:a0c10c1525bb"))
            self.assertFalse(health_by_ep.get("ep:f8043ac8a9ba"))

    def test_should_retry_degenerate_episode_for_naive_start_zero_timeout(self) -> None:
        # Naive-start zero-score timeout MUST retry even when local_evaluations > 0
        self.assertTrue(_should_retry_degenerate_episode(
            {
                "status": "timeout",
                "exit_code": 1,
                "submissions": 0,
                "local_evaluations": 5,
                "kept_start": False,
                "auto_ratchet": False,
                "auto_workspace_ratchet": False,
                "seconds": 2700.0,
            },
            {"start": True},
            budget_seconds=2700.0,
            score=0.0,
            start_local_score=0.0,
        ))

        # V30 closed partition: timeout with scored.start=True & kept_start=False retries regardless of score,
        # while timeout with accepted submission (scored.start=False) does NOT retry!
        self.assertTrue(_should_retry_degenerate_episode(
            {
                "status": "timeout",
                "exit_code": 1,
                "submissions": 0,
                "local_evaluations": 5,
                "kept_start": False,
                "auto_ratchet": False,
                "seconds": 2700.0,
            },
            {"start": True},
            budget_seconds=2700.0,
            score=0.40,
            start_local_score=0.40,
        ))
        self.assertFalse(_should_retry_degenerate_episode(
            {
                "status": "timeout",
                "exit_code": 1,
                "submissions": 1,
                "accepted_submissions": 1,
                "local_evaluations": 5,
                "kept_start": False,
                "auto_ratchet": False,
                "seconds": 2700.0,
            },
            {"start": False},
            budget_seconds=2700.0,
            score=0.40,
            start_local_score=0.40,
        ))

        # kept_start=True must NOT retry
        self.assertFalse(_should_retry_degenerate_episode(
            {
                "status": "timeout",
                "exit_code": 1,
                "submissions": 0,
                "local_evaluations": 5,
                "kept_start": True,
                "seconds": 2700.0,
            },
            {"start": True},
            budget_seconds=2700.0,
            score=0.0,
            start_local_score=0.0,
        ))

        # auto_ratchet=True must NOT retry
        self.assertFalse(_should_retry_degenerate_episode(
            {
                "status": "timeout",
                "exit_code": 1,
                "submissions": 0,
                "local_evaluations": 5,
                "auto_ratchet": True,
                "seconds": 2700.0,
            },
            {"start": False},
            budget_seconds=2700.0,
            score=0.0,
            start_local_score=0.0,
        ))


class P1EfficiencyAndBaselineTests(unittest.TestCase):
    def test_stochastic_reuse_max_age_preserved(self) -> None:
        self.assertEqual(STOCHASTIC_INCUMBENT_REUSE_MAX_AGE, 2)

    def test_gen0_auto_repeats_and_episode_attribution(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id=f"t{i}", dataset=f"g{i % 2}") for i in range(8)]
        suite = SimpleNamespace(
            id="s8", title="s8", train=[t.id for t in tasks], holdout=[], digest="sd8",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_c32 = Evolution(EvolveConfig(suite="s8", repeats=2, concurrency=32), lp)
                evo_c24 = Evolution(EvolveConfig(suite="s8", repeats=2, concurrency=24), lp)
                evo_c16 = Evolution(EvolveConfig(suite="s8", repeats=2, concurrency=16), lp)
                evo_c8 = Evolution(EvolveConfig(suite="s8", repeats=2, concurrency=8), lp)
                evo_off = Evolution(EvolveConfig(suite="s8", repeats=2, concurrency=32, gen0_auto_repeats=False), lp)
            # V29 [P1-2]: Scale Gen 0 baseline to R=4 only when concurrency >= 2 * n_tasks (<= 2 waves);
            # c=8, K=8 stays at base repeats=2 instead of burning 4 sequential waves (~2h).
            self.assertEqual(evo_c32._gen0_repeats(), 4)
            self.assertEqual(evo_c24._gen0_repeats(), 4)
            self.assertEqual(evo_c16._gen0_repeats(), 4)
            self.assertEqual(evo_c8._gen0_repeats(), 2)
            self.assertEqual(evo_off._gen0_repeats(), 2)

            # Small-concurrency (<= 4) with 2 tasks stays untouched at repeats=2
            suite2 = SimpleNamespace(
                id="s2", title="s2", train=["t0", "t1"], holdout=[], digest="sd2",
                gates=SuiteGates(), tasks=lambda _: tasks[:2],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite2):
                evo_small = Evolution(EvolveConfig(suite="s2", repeats=2, concurrency=4), lp)
            self.assertEqual(evo_small._gen0_repeats(), 2)

            # _episode_attribution marks 4-rep Gen 0 complete even when config.repeats == 2
            ev_obj = _eval_with_score(stage, 0.40)
            case = [
                {
                    "episode": f"ep:g0:{r}",
                    "task": "t0",
                    "harness": "seed",
                    "role": "incumbent",
                    "replicate": r,
                    "status": "finished",
                    "predictions": "p.npz",
                    "predictions_digest": "pd",
                    "score_stage": "model_selection",
                    "judge_protocol": evo_c32._judge_protocol(),
                }
                for r in range(4)
            ]
            with patch.object(evo_c32, "_evaluation", return_value=ev_obj):
                row, _ = evo_c32._episode_attribution(case, program="prog")
            self.assertEqual(row["episode_count"], 4)
            self.assertIsNotNone(row["episode_mean"])
            self.assertAlmostEqual(row["episode_mean"], 0.40, places=3)

    def test_incremental_expired_reuse_refresh_and_verify_latest_programs(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id=f"t{i}", dataset=f"ds{i % 2}") for i in range(4)]
        suite = SimpleNamespace(
            id="s4", title="s4", train=[t.id for t in tasks], holdout=[], digest="sd4",
            gates=SuiteGates(test="t", confidence=0.95, min_delta=0.005),
            tasks=lambda _: tasks,
        )
        harnesses = {
            "seed": SimpleNamespace(digest="seed", name="seed"),
            "cand": SimpleNamespace(digest="cand", name="cand"),
        }
        base_eval = _eval_with_score(stage, 0.25)
        cand_eval = _eval_with_score(stage, 0.45)

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s4", generations=4, repeats=2, concurrency=2, reuse_incumbent=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            guid = {t.id: "g0" for t in tasks}
            run_id = "evo:inc-refresh"
            g0_eps = [
                {
                    "episode": f"ep:g0:{t.id}:{r}",
                    "task": t.id,
                    "harness": "seed",
                    "role": "incumbent",
                    "candidate": None,
                    "replicate": r,
                    "guidance": "g0",
                    "status": "finished",
                    "score": 0.25,
                    "scored_start": False,  # stochastic -> expires after STOCHASTIC_INCUMBENT_REUSE_MAX_AGE=2
                    "predictions": "p.npz",
                    "predictions_digest": "pd",
                    "score_stage": "model_selection",
                    "score_status": "ok",
                    "score_limits_match": True,
                    "judge_protocol": evo._judge_protocol(),
                    "submissions": 1,
                    "exit_code": 0,
                }
                for r in range(2)
                for t in tasks
            ]
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "seed", "name": "seed"},
                    "suite": {"digest": "sd4", "train": [t.id for t in tasks]},
                    "config": cfg.to_dict(),
                })
                ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {
                    "id": "p0", "generation": 0, "incumbent": "seed", "measurement": "m1",
                    "expert_until": 0, "guidance": guid, "candidates": [], "fast_track": False,
                })
                ledger.append(run_id, "episodes_finished", {"generation": 0, "episodes": g0_eps})
                ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
                # Finish Gen 1 & Gen 2 without adoption so Gen 3 has age == 3 > STOCHASTIC_INCUMBENT_REUSE_MAX_AGE (2)
                for g in (1, 2):
                    ledger.append(run_id, "round_started", {"generation": g, "incumbent": "seed"})
                    ledger.append(run_id, "round_planned", {
                        "id": f"p{g}", "generation": g, "incumbent": "seed", "measurement": "m1",
                        "expert_until": 0, "guidance": guid, "candidates": [], "fast_track": False,
                        "incumbent_reused": True,
                    })
                    ledger.append(run_id, "episodes_finished", {"generation": g, "episodes": []})
                    ledger.append(run_id, "round_finished", {"generation": g, "incumbent": "seed", "outcome": "kept"})

            snap = Snapshot(0, guid)
            view = evo.view(run_id)
            with patch.object(evo, "_evaluation", return_value=base_eval):
                # Age 3 > 2 -> full reuse MUST expire
                self.assertIsNone(evo._reusable_incumbent_episodes(view, harnesses["seed"], snap, "m1", 3))
                # Incremental refresh kicks in with 1 rep/task instead of 2!
                self.assertEqual(
                    evo._incremental_incumbent_refresh_repeats(view, harnesses["seed"], snap, "m1", 3),
                    1,
                )

            captured_inc_reps: list[int | None] = []

            def fake_episodes(rid, gen, jobs, snapshot, plan_id, **kwargs):
                captured_inc_reps.append(kwargs.get("incumbent_repeats"))
                inc_r = kwargs.get("incumbent_repeats") or cfg.repeats
                out = []
                for t in tasks:
                    for r in range(inc_r):
                        out.append({
                            "episode": f"ep:g{gen}:inc:{t.id}:{r}",
                            "task": t.id, "harness": "seed", "role": "incumbent", "candidate": None,
                            "replicate": r, "guidance": "g0", "status": "finished", "score": 0.25,
                            "predictions": "p.npz", "predictions_digest": "pd", "score_stage": "model_selection",
                            "score_status": "ok", "score_limits_match": True, "judge_protocol": evo._judge_protocol(),
                            "submissions": 1, "exit_code": 0,
                        })
                    for r in range(cfg.repeats):
                        out.append({
                            "episode": f"ep:g{gen}:cand:{t.id}:{r}",
                            "task": t.id, "harness": "cand", "role": "candidate", "candidate": "a",
                            "replicate": r, "guidance": "g0", "status": "finished", "score": 0.45,
                            "predictions": "p.npz", "predictions_digest": "pd", "score_stage": "model_selection",
                            "score_status": "ok", "score_limits_match": True, "judge_protocol": evo._judge_protocol(),
                            "submissions": 1, "exit_code": 0,
                        })
                return out

            proposed = [{"name": "a", "digest": "cand", "harness": harnesses["cand"]}]
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_propose", return_value=proposed),
                patch.object(evo, "_episodes", side_effect=fake_episodes),
                patch.object(
                    evo,
                    "_evaluation",
                    side_effect=lambda e: cand_eval if e.get("role") == "candidate" else base_eval,
                ),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                evo._round(run_id, view, evo.state(view))

            self.assertEqual(captured_inc_reps, [1])
            final_view = evo.view(run_id)
            g3 = final_view["rounds"][-1]
            self.assertEqual(g3["plan"].get("incumbent_refresh_repeats"), 1)
            dec = g3["candidates"][0]["decision"]
            self.assertEqual(dec["incumbent_round_count"], 4)   # 1 rep * 4 tasks
            self.assertEqual(dec["incumbent_pool_count"], 12)   # (1 fresh + 2 Gen-0) * 4 tasks
            self.assertTrue(dec["adopted"])

            # verify.latest_programs MUST preserve pooled >= 2 seed episodes (not shrink to 1!)
            seed_progs = latest_programs(final_view, "seed")
            for t in tasks:
                self.assertEqual(len(seed_progs[t.id]), 3)

    def test_template_attribution_complete_on_incremental_refresh_round(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [SimpleNamespace(id=f"t{i}", dataset=f"ds{i % 2}") for i in range(4)]
        suite = SimpleNamespace(
            id="s4", title="s4", train=[t.id for t in tasks], holdout=[], digest="sd4",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        base_eval = _eval_with_score(stage, 0.30)
        cand_eval = _eval_with_score(stage, 0.35)

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            tpl_root = Path(tmp) / "h_seed"
            (tpl_root / "template").mkdir(parents=True)
            (tpl_root / "template" / "predictor.py").write_text("x = 1\n", encoding="utf-8")
            cfg = EvolveConfig(suite="s4", generations=4, repeats=2, concurrency=2, reuse_incumbent=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            for t in tasks:
                evo.benches[t.id] = bench
            run_id = "evo:inc-tattr"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "seed": {"digest": "seed"}, "suite": {"digest": "sd4"}, "config": cfg.to_dict(),
                })
                ledger.append(run_id, "round_started", {"generation": 3, "incumbent": "seed"})
                ledger.append(run_id, "round_planned", {
                    "id": "p3", "generation": 3, "incumbent": "seed", "measurement": "m1",
                    "incumbent_refresh_repeats": 1, "candidates": [{"name": "a", "digest": "cand"}],
                })
                ledger.append(run_id, "round_finished", {"generation": 3, "incumbent": "seed", "outcome": "kept"})

            h_seed = SimpleNamespace(digest="seed", root=tpl_root)
            h_cand = SimpleNamespace(digest="cand", root=tpl_root)
            jobs = [(h_seed, "incumbent", None), (h_cand, "candidate", "a")]
            # Only 1 incumbent episode/task (incremental refresh) and 2 candidate episodes/task
            entries = []
            for t in tasks:
                entries.append({
                    "episode": f"ep:inc:{t.id}:0", "task": t.id, "harness": "seed",
                    "role": "incumbent", "candidate": None, "replicate": 0,
                    "status": "finished", "score": 0.30, "predictions": "p.npz",
                    "predictions_digest": "pd_inc", "score_stage": "model_selection",
                    "score_status": "ok", "score_limits_match": True,
                    "judge_protocol": evo._judge_protocol(),
                })
                for r in range(2):
                    entries.append({
                        "episode": f"ep:cand:{t.id}:{r}", "task": t.id, "harness": "cand",
                        "role": "candidate", "candidate": "a", "replicate": r,
                        "status": "finished", "score": 0.35, "predictions": "p.npz",
                        "predictions_digest": "pd_cand", "score_stage": "model_selection",
                        "score_status": "ok", "score_limits_match": True,
                        "judge_protocol": evo._judge_protocol(),
                    })
            plan = {"id": "p3", "measurement": "m1", "incumbent_refresh_repeats": 1}

            def fake_replay(pending, references, started):
                for key in pending:
                    references[key].update({"status": "ok", "source": "fixed_replay", "score": 0.28})

            with (
                patch.object(
                    evo,
                    "_evaluation",
                    side_effect=lambda e: cand_eval if e.get("role") == "candidate" else base_eval,
                ),
                patch.object(evo, "_replay_templates", side_effect=fake_replay),
            ):
                evo._record_template_attribution(run_id, 3, plan, jobs, entries, evo.view(run_id), incumbent_pool=None)

            view = evo.view(run_id)
            tattr = view["rounds"][-1]["template_attribution"]
            self.assertEqual(tattr["status"], "complete")
            for t in tasks:
                inc_row = tattr["arms"]["incumbent"]["tasks"][t.id]
                self.assertEqual(inc_row["episode_count"], 1)
                self.assertIsNotNone(inc_row["episode_mean"])
                self.assertIsNotNone(inc_row["episode_over_template"])

    def test_extract_agent_local_baseline_zero_hidden_leakage_and_optional_kwargs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                # 3 replicates for t0 with visible local scores 0.40, 0.46, 0.50 (median = 0.46)
                # and deliberately distinct hidden model_selection score 0.99 -> MUST NOT leak!
                for idx, loc_sc in enumerate((0.40, 0.50, 0.46)):
                    ep = f"ep:g0:{idx}"
                    ledger.append(ep, "episode_started", {"task_id": "t0", "start": {"local": {"score": 0.0}}})
                    ledger.append(ep, "episode_submitted", {"n": 1, "digest": f"d{idx}", "local": {"score": loc_sc}})
                    ledger.append(ep, "episode_scored", {"n": 1, "digest": f"d{idx}", "start": False, "score": 0.99})
                    ledger.append(ep, "episode_finished", {"status": "finished", "submissions": 1})

                # 1 replicate for t1 that scored start template (visible start score 0.12, hidden 0.88)
                ledger.append("ep:g0:t1", "episode_started", {"task_id": "t1", "start": {"local": {"score": 0.12}}})
                ledger.append("ep:g0:t1", "episode_scored", {"start": True, "score": 0.88})
                ledger.append("ep:g0:t1", "episode_finished", {"status": "finished", "submissions": 0})

                view = {
                    "incumbent": "seed",
                    "seed": {"digest": "seed"},
                    "rounds": [
                        {
                            "generation": 0,
                            "finished": True,
                            "episodes": [
                                {
                                    "episode": "ep:g0:0", "task": "t0", "harness": "seed",
                                    "role": "incumbent", "status": "finished", "predictions": "p0.npz",
                                },
                                {
                                    "episode": "ep:g0:1", "task": "t0", "harness": "seed",
                                    "role": "incumbent", "status": "finished", "predictions": "p1.npz",
                                },
                                {
                                    "episode": "ep:g0:2", "task": "t0", "harness": "seed",
                                    "role": "incumbent", "status": "finished", "predictions": "p2.npz",
                                },
                                {
                                    "episode": "ep:g0:t1", "task": "t1", "harness": "seed",
                                    "role": "incumbent", "status": "finished", "predictions": "p3.npz",
                                },
                            ],
                        }
                    ],
                }
                baseline = _extract_agent_local_baseline(view, ledger)
                self.assertAlmostEqual(baseline["t0"], 0.46, places=6)
                self.assertAlmostEqual(baseline["t1"], 0.12, places=6)
                self.assertNotAlmostEqual(baseline["t0"], 0.99, places=2)

        def legacy_fn(run_id, generation):
            return run_id, generation

        def new_fn(
            run_id,
            *,
            agent_local_baseline=None,
            bootstrap_mode=False,
            bootstrap_frontier=(),
            force_template_only=False,
            bootstrap_probe_floor=None,
        ):
            return locals()

        optional = {
            "agent_local_baseline": {"t0": 0.46},
            "bootstrap_mode": True,
            "bootstrap_frontier": ({"digest": "x"},),
            "force_template_only": True,
            "bootstrap_probe_floor": 0.60,
        }
        self.assertEqual(_filter_optional_kwargs(legacy_fn, optional), {})
        self.assertEqual(_filter_optional_kwargs(new_fn, optional), optional)


class P01BootstrapAndGraduationTests(unittest.TestCase):
    def _build_cold_start_run(
        self,
        tmp: str,
        *,
        generations: int = 2,
        bootstrap_max_steps: int = 3,
        auto_fast_track: bool = True,
        template_fast_track: bool = False,
        gen0_agent_score: float = 0.40,
        gen0_tpl_score: float = 0.0,
        require_probes: bool = True,
        min_probe_pass_rate: float = 0.70,
        max_diagnostic_violation_rate: float = 0.05,
    ):
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(
                id=f"t{i}",
                dataset=f"grp{i // 4}",
                probes=(SimpleNamespace(name="p1"),) if require_probes else (),
                diagnostics=(SimpleNamespace(name="d1"),),
            )
            for i in range(8)
        ]
        gates = SuiteGates(
            test="signed_rank",
            confidence=0.95,
            min_delta=0.005,
            require_probes=require_probes,
            min_probe_pass_rate=min_probe_pass_rate if require_probes else None,
            max_diagnostic_violation_rate=max_diagnostic_violation_rate,
        )
        suite = SimpleNamespace(
            id="s8_boot",
            title="s8_boot",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_boot",
            gates=gates,
            tasks=lambda _: tasks,
        )
        lp = Path(tmp) / "ledger.sqlite3"
        cfg = EvolveConfig(
            suite="s8_boot",
            generations=generations,
            candidates=2,
            repeats=2,
            concurrency=2,
            auto_fast_track=auto_fast_track,
            template_fast_track=template_fast_track,
            bootstrap_max_steps=bootstrap_max_steps,
            reuse_incumbent=True,
            check_adoptions=False,
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(cfg, lp)
        for t in tasks:
            evo.benches[t.id] = SimpleNamespace(
                task=SimpleNamespace(
                    id=t.id,
                    dataset=t.dataset,
                    probes=(SimpleNamespace(name="p1"),) if require_probes else (),
                    diagnostics=(SimpleNamespace(name="d1"),),
                )
            )
        run_id = "evo:boot-run"
        guid = {t.id: "g0" for t in tasks}
        g0_eps = [
            {
                "episode": f"ep:g0:{t.id}:{r}",
                "task": t.id,
                "harness": "seed",
                "role": "incumbent",
                "candidate": None,
                "replicate": r,
                "guidance": "g0",
                "status": "finished",
                "score": gen0_agent_score,
                "scored_start": False,
                "predictions": "p.npz",
                "predictions_digest": "pd",
                "score_stage": "model_selection",
                "score_status": "ok",
                "score_limits_match": True,
                "judge_protocol": evo._judge_protocol(),
                "submissions": 1,
                "exit_code": 0,
            }
            for r in range(2)
            for t in tasks
        ]
        tattr_tasks = {
            t.id: {
                "episode_count": 2,
                "episode_mean": gen0_agent_score,
                "episode_over_template": gen0_agent_score - gen0_tpl_score,
                "template": {"status": "ok", "score": gen0_tpl_score},
            }
            for t in tasks
        }
        with Ledger(lp) as ledger:
            for ep in g0_eps:
                ledger.append(
                    ep["episode"], "episode_started",
                    {"task_id": ep["task"], "start": {"local": {"score": gen0_tpl_score}}},
                )
                ledger.append(
                    ep["episode"], "episode_submitted",
                    {"n": 1, "digest": "sub1", "local": {"score": gen0_agent_score - 0.02}},
                )
                ledger.append(
                    ep["episode"], "episode_scored",
                    {"n": 1, "digest": "sub1", "start": False, "score": gen0_agent_score},
                )
                ledger.append(ep["episode"], "episode_finished", {"status": "finished", "submissions": 1})
            ledger.append(run_id, "evolve_started", {
                "seed": {"digest": "seed", "name": "seed"},
                "suite": {"digest": "sd_boot", "train": [t.id for t in tasks]},
                "config": cfg.to_dict(),
            })
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
            ledger.append(run_id, "round_planned", {
                "id": "p0", "generation": 0, "incumbent": "seed", "measurement": "m1",
                "expert_until": 0, "guidance": guid, "candidates": [], "fast_track": False,
            })
            ledger.append(run_id, "episodes_finished", {"generation": 0, "episodes": g0_eps})
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
            ledger.append(run_id, "template_attribution_checked", {
                "generation": 0,
                "round_plan": "p0",
                "status": "complete",
                "arms": {"incumbent": {"harness": "seed", "tasks": tattr_tasks}},
            })
        return evo, run_id, tasks, stage

    def _make_harness(self, digest_id: str):
        @dataclass
        class _FakeAgent:
            model: str = "m"
            effort: str = "low"

        return SimpleNamespace(
            digest=digest_id,
            name=digest_id,
            agent=_FakeAgent(),
            root=Path("/nonexistent"),
        )

    def test_end_to_end_bootstrap_graduation_and_gen2_fast_track_unlock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, run_id, tasks, stage = self._build_cold_start_run(tmp, generations=1, bootstrap_max_steps=3)
            harnesses = {
                "seed": self._make_harness("seed"),
                "boot_s1": self._make_harness("boot_s1"),
                "boot_s2": self._make_harness("boot_s2"),
            }
            scores_by_harness = {
                "seed": 0.0,
                "boot_s1": 0.30,  # Step 1: strong jump, < 0.40 -> continues to Step 2
                "boot_s2": 0.46,  # Step 2: >= 0.40 + group balanced + hard gates -> early graduation!
            }
            eval_cache = {
                "seed_agent": _eval_with_score(stage, 0.40),
                "seed_tpl": _eval_with_score(stage, 0.0),
                "boot_s1": _eval_with_score(stage, 0.30),
                "boot_s2": _eval_with_score(stage, 0.46),
            }
            evolver_calls: list[dict] = []

            def fake_run_evolver_session(rid, gen, inc, view, snap, **kwargs):
                step = kwargs.get("bootstrap_step")
                evolver_calls.append({
                    "generation": gen,
                    "step": step,
                    "starting": kwargs.get("starting").digest if kwargs.get("starting") else None,
                    "bootstrap_mode": kwargs.get("bootstrap_mode"),
                    "force_template_only": kwargs.get("force_template_only"),
                    "bootstrap_frontier": list(kwargs.get("bootstrap_frontier") or ()),
                    "bootstrap_probe_floor": kwargs.get("bootstrap_probe_floor"),
                })
                dig = "boot_s1" if step == 1 else "boot_s2"
                return {
                    "session": {
                        "status": "finished", "seconds": 12.0, "tokens": 500,
                        "metered_tokens": 500, "final_text": "ok",
                    },
                    "candidates": [
                        {
                            "name": "a",
                            "status": "proposed",
                            "ok": True,
                            "digest": dig,
                            "harness": harnesses[dig],
                            "agent": {"model": "m", "effort": "low"},
                            "changes": [{"path": "template/model.py", "patch": f"+# {dig}"}],
                            "summary": f"template candidate {dig}",
                            "proposal": f"# 候选 a\n{dig}\n",
                            "problems": [],
                            "warnings": [],
                        }
                    ],
                }

            def fake_fast_track(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, notify=True, **kw):
                out = []
                for h, role, name in jobs:
                    sc = scores_by_harness[h.digest]
                    for t in tasks:
                        out.append({
                            "episode": f"fast:boot{bootstrap_step}:{h.digest}:{t.id}",
                            "task": t.id,
                            "harness": h.digest,
                            "role": role,
                            "candidate": name,
                            "replicate": 0,
                            "status": "finished",
                            "score": sc,
                            "fast_track": True,
                            "scored_start": True,
                            "predictions": "p.npz",
                            "predictions_digest": f"pd_{h.digest}",
                            "probes": {
                                "probe_passed": True, "probe_pass_rate": 0.90,
                                "probe_status": "passed", "failed_probes": [],
                            },
                            "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                        })
                return out

            def fake_episodes(rid, gen, jobs, snap, plan_id, **kwargs):
                out = []
                inc_r = kwargs.get("incumbent_repeats") or evo.config.repeats
                for h, role, name in jobs:
                    reps = inc_r if role == "incumbent" else evo.config.repeats
                    sc = 0.40 if role == "incumbent" else 0.46
                    for r in range(reps):
                        for t in tasks:
                            out.append({
                                "episode": f"ep:g{gen}:{role}:{h.digest}:{t.id}:{r}",
                                "task": t.id,
                                "harness": h.digest,
                                "role": role,
                                "candidate": name,
                                "replicate": r,
                                "guidance": "g0",
                                "status": "finished",
                                "score": sc,
                                "scored_start": (role == "candidate"),
                                "predictions": "p.npz",
                                "predictions_digest": f"pd_{h.digest}",
                                "score_stage": "model_selection",
                                "score_status": "ok",
                                "score_limits_match": True,
                                "judge_protocol": evo._judge_protocol(),
                                "submissions": 0 if role == "candidate" else 1,
                                "exit_code": 0,
                                "probes": {
                                    "probe_passed": True, "probe_pass_rate": 0.90,
                                    "probe_status": "passed", "failed_probes": [],
                                },
                                "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                            })
                return out

            def fake_eval(entry):
                if entry.get("harness") == "seed":
                    return eval_cache["seed_tpl"] if entry.get("fast_track") else eval_cache["seed_agent"]
                return eval_cache[entry["harness"]]

            def fake_record_tattr(rid, gen, plan, jobs, entries, view, **kw):
                # After Gen 1 adopts boot_s2, agents keep template 100% with 0.000 over
                if gen == 1:
                    tmap = {
                        t.id: {
                            "episode_count": 2,
                            "episode_mean": 0.46,
                            "episode_over_template": 0.0,
                            "template": {"status": "ok", "score": 0.46},
                        }
                        for t in tasks
                    }
                    evo._log(rid, "template_attribution_checked", {
                        "generation": 1,
                        "round_plan": plan["id"],
                        "status": "complete",
                        "arms": {"a": {"harness": "boot_s2", "tasks": tmap}},
                    })

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_run_evolver_session),
                patch.object(evo, "_fast_track_templates", side_effect=fake_fast_track),
                patch.object(evo, "_episodes", side_effect=fake_episodes),
                patch.object(evo, "_evaluation", side_effect=fake_eval),
                patch.object(evo, "_record_template_attribution", side_effect=fake_record_tattr),
                patch.object(evo, "_record_round_playbook"),
            ):
                evo._rounds(run_id, stop=None)

            # Verify bootstrap evolver calls & contract
            self.assertEqual(len(evolver_calls), 2)
            self.assertEqual(evolver_calls[0]["step"], 1)
            self.assertEqual(evolver_calls[0]["starting"], "seed")
            self.assertTrue(evolver_calls[0]["bootstrap_mode"])
            self.assertTrue(evolver_calls[0]["force_template_only"])
            self.assertAlmostEqual(evolver_calls[0]["bootstrap_probe_floor"], 0.60, places=4)

            self.assertEqual(evolver_calls[1]["step"], 2)
            self.assertEqual(evolver_calls[1]["starting"], "boot_s1")
            self.assertEqual(len(evolver_calls[1]["bootstrap_frontier"]), 1)
            self.assertEqual(evolver_calls[1]["bootstrap_frontier"][0]["digest"], "boot_s1")

            view = evo.view(run_id)
            self.assertTrue(view["bootstrap_completed"])
            self.assertTrue(view["bootstrap_graduated"])
            self.assertEqual(view["bootstrap_exit_reason"], "reached_agent_baseline")
            self.assertEqual(len(view["bootstrap_steps"]), 2)
            self.assertEqual(len(view["bootstrap_evolvers"]), 2)

            # Official Gen 1 graduation adopted boot_s2 via full-agent Wilcoxon (NOT fast_track)
            self.assertEqual(len(view["adoptions"]), 1)
            self.assertEqual(view["adoptions"][0]["generation"], 1)
            self.assertEqual(view["adoptions"][0]["digest"], "boot_s2")
            g1 = next(r for r in view["rounds"] if r["generation"] == 1)
            self.assertTrue(g1["plan"].get("bootstrap_graduation"))
            self.assertFalse(g1["plan"].get("fast_track"))
            self.assertEqual(g1["candidates"][0]["decision"]["basis"], "tasks_signed_rank")

            # Gen 2 auto_fast_track is now UNLOCKED immediately!
            ft_ok, ft_reason = _auto_fast_track_status(view, min_delta=0.005, task_cap=0.03)
            self.assertTrue(ft_ok, ft_reason)

    def test_bootstrap_crash_resume_mid_step_and_pre_graduation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, run_id, tasks, stage = self._build_cold_start_run(tmp, generations=1, bootstrap_max_steps=3)
            harnesses = {
                "seed": self._make_harness("seed"),
                "boot_s1": self._make_harness("boot_s1"),
                "boot_s2": self._make_harness("boot_s2"),
            }
            scores = {"seed": 0.0, "boot_s1": 0.30, "boot_s2": 0.45}
            eval_cache = {
                "seed_agent": _eval_with_score(stage, 0.40),
                "seed_tpl": _eval_with_score(stage, 0.0),
                "boot_s1": _eval_with_score(stage, 0.30),
                "boot_s2": _eval_with_score(stage, 0.45),
            }
            steps_run: list[int] = []

            def fake_ev(rid, gen, inc, view, snap, **kwargs):
                st = kwargs["bootstrap_step"]
                steps_run.append(st)
                dig = "boot_s1" if st == 1 else "boot_s2"
                return {
                    "session": {
                        "status": "finished", "seconds": 5.0, "tokens": 100,
                        "metered_tokens": 100, "final_text": "",
                    },
                    "candidates": [{
                        "name": "a", "status": "proposed", "ok": True, "digest": dig,
                        "harness": harnesses[dig], "agent": {"model": "m", "effort": "low"},
                        "changes": [{"path": "template/model.py", "patch": f"+# {dig}"}],
                        "summary": dig, "proposal": "", "problems": [], "warnings": [],
                    }],
                }

            def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id, "harness": h.digest, "role": role, "candidate": name, "replicate": 0,
                        "status": "finished", "score": scores[h.digest], "fast_track": True, "scored_start": True,
                        "predictions": "p.npz", "predictions_digest": f"pd_{h.digest}",
                        "probes": {
                            "probe_passed": True, "probe_pass_rate": 0.90,
                            "probe_status": "passed", "failed_probes": [],
                        },
                        "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    }
                    for h, role, name in jobs
                    for t in tasks
                ]

            def fake_eval(entry):
                if entry.get("harness") == "seed":
                    return eval_cache["seed_tpl"] if entry.get("fast_track") else eval_cache["seed_agent"]
                return eval_cache[entry["harness"]]

            # Part A: Stop right after Step 1 completes (before Step 2)
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                patch.object(evo, "_fast_track_templates", side_effect=fake_ft),
                patch.object(evo, "_evaluation", side_effect=fake_eval),
                self.assertRaises(RunStopped),
            ):
                evo._rounds(run_id, stop=lambda: len(steps_run) >= 1)

            self.assertEqual(steps_run, [1])
            mid_view = evo.view(run_id)
            self.assertFalse(mid_view["bootstrap_completed"])
            self.assertEqual(len(mid_view["bootstrap_steps"]), 1)

            # Part B: Resume -> runs ONLY Step 2 (NOT Step 1!), graduates, then stop BEFORE Gen 1 starts!
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                patch.object(evo, "_fast_track_templates", side_effect=fake_ft),
                patch.object(evo, "_evaluation", side_effect=fake_eval),
                self.assertRaises(RunStopped),
            ):
                evo._rounds(run_id, stop=lambda: len(steps_run) >= 2)

            self.assertEqual(steps_run, [1, 2])
            grad_view = evo.view(run_id)
            self.assertTrue(grad_view["bootstrap_completed"])
            self.assertTrue(grad_view["bootstrap_graduated"])
            self.assertEqual(len(grad_view["rounds"]), 1)  # Only Gen 0 so far

            # Part C: Resume -> _pending_graduated_candidate launches Gen 1 without re-running bootstrap!
            seen_round_grad: list[str] = []

            def fake_round(rid, v, st, *, graduated_candidate=None):
                seen_round_grad.append(str((graduated_candidate or {}).get("digest")))
                evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed"})
                evo._log(rid, "round_finished", {
                    "generation": 1, "incumbent": "boot_s2", "adopted": "a", "outcome": "adopted",
                })

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_round", side_effect=fake_round),
            ):
                evo._rounds(run_id, stop=None)

            self.assertEqual(steps_run, [1, 2])  # Never re-ran any bootstrap step
            self.assertEqual(seen_round_grad, ["boot_s2"])

    def test_bootstrap_2step_no_progress_and_below_half_exit(self) -> None:
        # Subtest 1: 2 consecutive steps with gain < 0.010 -> early exit "no_progress"
        # Subtest 2 (V29 [P1-1]): below_half_agent_baseline only aborts early when ALSO plateaued
        # (gain < BOOTSTRAP_PLATEAU_MIN_GAIN=0.010); mid-climb runs continue to max_steps.
        for label, step_scores, expected_reason in (
            ("no_progress", (0.004, 0.007), "no_progress"),
            ("below_half", (0.10, 0.104), "below_half_agent_baseline"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                evo, run_id, tasks, stage = self._build_cold_start_run(tmp, generations=1, bootstrap_max_steps=3)
                harnesses = {
                    "seed": self._make_harness("seed"),
                    "c1": self._make_harness("c1"),
                    "c2": self._make_harness("c2"),
                }
                score_map = {"seed": 0.0, "c1": step_scores[0], "c2": step_scores[1]}
                eval_map = {k: _eval_with_score(stage, v) for k, v in score_map.items()}
                steps_run: list[int] = []
                fallback_round_grad: list[object] = []

                def _run_case(
                    evo_inst=evo,
                    rid_val=run_id,
                    tasks_list=tasks,
                    h_map=harnesses,
                    s_map=score_map,
                    e_map=eval_map,
                    s_run=steps_run,
                    fb_grad=fallback_round_grad,
                ) -> None:
                    def fake_ev(rid, gen, inc, view, snap, **kwargs):
                        st = kwargs["bootstrap_step"]
                        s_run.append(st)
                        dig = "c1" if st == 1 else "c2"
                        return {
                            "session": {
                                "status": "finished", "seconds": 3.0, "tokens": 50,
                                "metered_tokens": 50, "final_text": "",
                            },
                            "candidates": [{
                                "name": "a", "status": "proposed", "ok": True, "digest": dig,
                                "harness": h_map[dig], "agent": {"model": "m", "effort": "low"},
                                "changes": [{"path": "template/model.py", "patch": f"+# {dig}"}],
                                "summary": dig, "proposal": "", "problems": [], "warnings": [],
                            }],
                        }

                    def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                        return [
                            {
                                "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                                "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                                "replicate": 0, "status": "finished", "score": s_map[h.digest],
                                "fast_track": True, "scored_start": True, "predictions": "p.npz",
                                "predictions_digest": f"pd_{h.digest}",
                                "probes": {
                                    "probe_passed": True, "probe_pass_rate": 0.90,
                                    "probe_status": "passed", "failed_probes": [],
                                },
                                "diagnostics": {
                                    "passed": True, "violation_rate": 0.0, "diagnostic_status": "ok",
                                },
                            }
                            for h, role, name in jobs
                            for t in tasks_list
                        ]

                    def fake_round(rid, v, st, *, graduated_candidate=None):
                        fb_grad.append(graduated_candidate)
                        evo_inst._log(rid, "round_started", {"generation": 1, "incumbent": "seed"})
                        evo_inst._log(rid, "round_finished", {
                            "generation": 1, "incumbent": "seed", "outcome": "kept",
                        })

                    with (
                        patch("ecogym.evolution.loop.resolve", side_effect=h_map.get),
                        patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                        patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                        patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                        patch("ecogym.episodes.expert.guidance", return_value=[]),
                        patch.object(evo_inst, "_open_benches"),
                        patch.object(evo_inst, "_measurement", return_value="m1"),
                        patch.object(evo_inst, "_run_evolver_session", side_effect=fake_ev),
                        patch.object(evo_inst, "_fast_track_templates", side_effect=fake_ft),
                        patch.object(evo_inst, "_evaluation", side_effect=lambda e: e_map[e["harness"]]),
                        patch.object(evo_inst, "_round", side_effect=fake_round),
                    ):
                        evo_inst._rounds(rid_val, stop=None)

                _run_case()

                self.assertEqual(steps_run, [1, 2])  # Stopped before Step 3!
                view = evo.view(run_id)
                self.assertTrue(view["bootstrap_completed"])
                self.assertFalse(view["bootstrap_graduated"])
                self.assertEqual(view["bootstrap_exit_reason"], expected_reason)
                self.assertEqual(fallback_round_grad, [None])  # Fell back to normal Gen 1

    def test_bootstrap_plateau_graduates_strong_hard_gate_candidate(self) -> None:
        # Strong Step 1 (0.240, hard_gates_passed=True, below inc_agent_score=0.262) followed by
        # slow sub-0.010 but >=0.005 crawls at Step 2 (+0.007 -> 0.247) & Step 3 (+0.006 -> 0.253):
        # 2-step slow plateau MUST run through Step 3 and graduate best_hard ("c3")!
        with tempfile.TemporaryDirectory() as tmp:
            evo, run_id, tasks, stage = self._build_cold_start_run(
                tmp, generations=1, bootstrap_max_steps=3, gen0_agent_score=0.262, gen0_tpl_score=0.0,
            )
            harnesses = {
                "seed": self._make_harness("seed"),
                "c1": self._make_harness("c1"),
                "c2": self._make_harness("c2"),
                "c3": self._make_harness("c3"),
            }
            score_map = {"seed": 0.0, "c1": 0.240, "c2": 0.247, "c3": 0.253}
            eval_map = {k: _eval_with_score(stage, v) for k, v in score_map.items()}
            steps_run: list[int] = []
            graduated_digests: list[str | None] = []

            def fake_ev(rid, gen, inc, view, snap, **kwargs):
                st = kwargs["bootstrap_step"]
                steps_run.append(st)
                dig = f"c{st}"
                return {
                    "session": {
                        "status": "finished", "seconds": 4.0, "tokens": 50,
                        "metered_tokens": 50, "final_text": "",
                    },
                    "candidates": [{
                        "name": "a", "status": "proposed", "ok": True, "digest": dig,
                        "harness": harnesses[dig], "agent": {"model": "m", "effort": "low"},
                        "changes": [{"path": "template/model.py", "patch": f"+# {dig}"}],
                        "summary": dig, "proposal": "", "problems": [], "warnings": [],
                    }],
                }

            def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, **kw):
                return [
                    {
                        "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                        "task": t.id, "harness": h.digest, "role": role, "candidate": name, "replicate": 0,
                        "status": "finished", "score": score_map[h.digest], "fast_track": True, "scored_start": True,
                        "predictions": "p.npz", "predictions_digest": f"pd_{h.digest}",
                        "probes": {
                            "probe_passed": True, "probe_pass_rate": 0.90,
                            "probe_status": "passed", "failed_probes": [],
                        },
                        "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                    }
                    for h, role, name in jobs
                    for t in tasks
                ]

            def fake_round(rid, v, st, *, graduated_candidate=None):
                graduated_digests.append(graduated_candidate["digest"] if graduated_candidate else None)
                evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed"})
                evo._log(rid, "round_finished", {
                    "generation": 1, "incumbent": "c3", "adopted": "a", "outcome": "adopted",
                })

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                patch.object(evo, "_fast_track_templates", side_effect=fake_ft),
                patch.object(evo, "_evaluation", side_effect=lambda e: eval_map[e["harness"]]),
                patch.object(evo, "_round", side_effect=fake_round),
            ):
                evo._rounds(run_id, stop=None)

            self.assertEqual(steps_run, [1, 2, 3])
            view = evo.view(run_id)
            self.assertTrue(view["bootstrap_completed"])
            self.assertTrue(view["bootstrap_graduated"])
            self.assertEqual(view["bootstrap_exit_reason"], "plateau_hard_gates_passed")
            self.assertEqual(graduated_digests, ["c3"])

    def test_bootstrap_invalid_high_score_step1_does_not_poison_valid_step2_step3(self) -> None:
        # Step 1 produces an INVALID probe-failing candidate (hard_gates_passed=False).
        # Step 2 and Step 3 make strong valid hard-gate progress and MUST NOT falsely trip no_progress
        # due to Step 1's invalid high score! V20 also gates forced max_steps graduation:
        # (a) sub-baseline ok3=0.265 vs gen0_agent_score=0.40 (< 0.85 * 0.40) is declined honestly;
        # (b) healthy ok3=0.35 (>= 0.85 * 0.40) with healthy tasks/groups graduates cleanly.
        cases = [
            (
                "sub_baseline_declined",
                {"seed": 0.0, "bad1": 0.30, "ok2": 0.25, "ok3": 0.265},
                False,
                "max_steps_below_agent_baseline",
                None,
                (0.0, 0.25, 0.015),
            ),
            (
                "healthy_graduated",
                {"seed": 0.0, "bad1": 0.38, "ok2": 0.32, "ok3": 0.35},
                True,
                "max_steps_hard_gates_passed",
                "ok3",
                (0.0, 0.32, 0.03),
            ),
        ]
        for label, score_map, expect_grad, expect_reason, expect_digest, expect_gains in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                evo, run_id, tasks, stage = self._build_cold_start_run(
                    tmp, generations=1, bootstrap_max_steps=3, gen0_agent_score=0.40, gen0_tpl_score=0.0,
                )
                harnesses = {
                    "seed": self._make_harness("seed"),
                    "bad1": self._make_harness("bad1"),
                    "ok2": self._make_harness("ok2"),
                    "ok3": self._make_harness("ok3"),
                }
                probe_map = {"seed": (True, 0.90), "bad1": (False, 0.50), "ok2": (True, 0.90), "ok3": (True, 0.90)}
                eval_map = {k: _eval_with_score(stage, v) for k, v in score_map.items()}
                steps_run: list[int] = []
                graduated_digests: list[str | None] = []

                def fake_ev(rid, gen, inc, view, snap, _harnesses=harnesses, _steps_run=steps_run, **kwargs):
                    st = kwargs["bootstrap_step"]
                    _steps_run.append(st)
                    dig = {1: "bad1", 2: "ok2", 3: "ok3"}[st]
                    return {
                        "session": {
                            "status": "finished", "seconds": 4.0, "tokens": 50,
                            "metered_tokens": 50, "final_text": "",
                        },
                        "candidates": [{
                            "name": "a", "status": "proposed", "ok": True, "digest": dig,
                            "harness": _harnesses[dig], "agent": {"model": "m", "effort": "low"},
                            "changes": [{"path": "template/model.py", "patch": f"+# {dig}"}],
                            "summary": dig, "proposal": "", "problems": [], "warnings": [],
                        }],
                    }

                def fake_ft(
                    rid, gen, jobs, snap, plan_id, *, bootstrap_step=None,
                    _probe_map=probe_map, _score_map=score_map, _tasks=tasks, **kw,
                ):
                    out = []
                    for h, role, name in jobs:
                        p_ok, p_rate = _probe_map[h.digest]
                        for t in _tasks:
                            out.append({
                                "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                                "task": t.id, "harness": h.digest, "role": role, "candidate": name, "replicate": 0,
                                "status": "finished", "score": _score_map[h.digest],
                                "fast_track": True, "scored_start": True,
                                "predictions": "p.npz", "predictions_digest": f"pd_{h.digest}",
                                "probes": {
                                    "probe_passed": p_ok, "probe_pass_rate": p_rate,
                                    "probe_status": "passed" if p_ok else "failed",
                                    "failed_probes": [] if p_ok else ["p1"],
                                },
                                "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                            })
                    return out

                def fake_round(rid, v, st, *, graduated_candidate=None, _evo=evo, _grads=graduated_digests):
                    _grads.append(graduated_candidate["digest"] if graduated_candidate else None)
                    _evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed"})
                    _evo._log(rid, "round_finished", {
                        "generation": 1, "incumbent": "ok3", "adopted": "a", "outcome": "adopted",
                    })

                with (
                    patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                    patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
                    patch("ecogym.evolution.loop._safe_behavior", side_effect=lambda h, d: f"beh_{d}"),
                    patch("ecogym.evolution.loop._guidance_digest", return_value="g0"),
                    patch("ecogym.episodes.expert.guidance", return_value=[]),
                    patch.object(evo, "_open_benches"),
                    patch.object(evo, "_measurement", return_value="m1"),
                    patch.object(evo, "_run_evolver_session", side_effect=fake_ev),
                    patch.object(evo, "_fast_track_templates", side_effect=fake_ft),
                    patch.object(evo, "_evaluation", side_effect=lambda e, _em=eval_map: _em[e["harness"]]),
                    patch.object(evo, "_round", side_effect=fake_round),
                ):
                    evo._rounds(run_id, stop=None)

                self.assertEqual(steps_run, [1, 2, 3])
                view = evo.view(run_id)
                self.assertTrue(view["bootstrap_completed"])
                self.assertEqual(view["bootstrap_graduated"], expect_grad)
                self.assertEqual(view["bootstrap_exit_reason"], expect_reason)
                self.assertEqual(graduated_digests, [expect_digest])
                for idx, exp_gain in enumerate(expect_gains):
                    self.assertAlmostEqual(view["bootstrap_steps"][idx]["hard_step_gain"], exp_gain, places=6)

    def test_bootstrap_disabled_when_zero_or_auto_fast_track_off_or_strong_seed(self) -> None:
        cases = [
            ("max_steps_0", {"bootstrap_max_steps": 0, "auto_fast_track": True, "gen0_tpl_score": 0.0}),
            ("auto_ft_false", {"bootstrap_max_steps": 3, "auto_fast_track": False, "gen0_tpl_score": 0.0}),
            ("tpl_ft_true", {"bootstrap_max_steps": 3, "template_fast_track": True, "gen0_tpl_score": 0.0}),
            ("strong_seed", {"bootstrap_max_steps": 3, "auto_fast_track": True, "gen0_tpl_score": 0.37}),
        ]
        for label, kwargs in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                evo, run_id, _, _ = self._build_cold_start_run(tmp, **kwargs)
                view = evo.view(run_id)
                state = evo.state(view)
                self.assertFalse(evo._should_run_bootstrap(view, state))

    def test_official_graduation_exact_wilcoxon_null_fpr_under_5_percent(self) -> None:
        # Under H0 (symmetric i.i.d. task deltas across N=8 tasks), enumerate all 2^8 = 256 sign vectors.
        # Official one-sided Wilcoxon at confidence=0.95 (tail=0.05) rejects iff lower Hodges-Lehmann > 0.
        magnitudes = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        rejections = 0
        for signs in itertools.product((-1.0, 1.0), repeat=8):
            deltas = magnitudes * np.array(signs)
            low, _ = signed_rank_interval(deltas, tail=0.05)
            if low > 0.0:
                rejections += 1
        fpr = rejections / 256.0
        self.assertEqual(rejections, 10)
        self.assertAlmostEqual(fpr, 10 / 256, places=9)
        self.assertLess(fpr, 0.05)

        # Also confirm compare_suite on N=8 with zero improvement never adopts under official graduation gates
        stage = synthetic_bench().stage("model_selection")
        same_eval = _eval_with_score(stage, 0.40)
        pairs = [
            TaskPair(f"t{i}", (same_eval, same_eval), (same_eval, same_eval), group=f"g{i // 4}")
            for i in range(8)
        ]
        dec = compare_suite(pairs, SuiteGates(test="signed_rank", confidence=0.95, min_delta=0.005), "null-seed")
        self.assertFalse(dec.adopted)

    def test_fold_verify_and_client_js_bootstrap_rendering(self) -> None:
        self.assertIn("bootstrap_step_started", EVENT_KINDS)
        self.assertIn("bootstrap_step_finished", EVENT_KINDS)

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                # Prior run A proposes harness "h_boot_leak" during bootstrap while training on holdout task "ht0"
                ledger.append("evo:prior", "evolve_started", {
                    "seed": {"digest": "s_prior"},
                    "suite": {"id": "s_prior", "train": ["ht0"], "holdout": []},
                    "config": EvolveConfig(suite="s_prior").to_dict(),
                })
                ledger.append("evo:prior", "bootstrap_step_started", {
                    "step": 1, "max_steps": 3, "incumbent": "s_prior", "inc_agent_score": 0.4, "inc_tpl_score": 0.0,
                })
                ledger.append("evo:prior", "evolver_finished", {
                    "generation": 1, "bootstrap_step": 1, "status": "finished",
                    "seconds": 30.0, "tokens": 1200, "metered_tokens": 1200, "candidates": [],
                })
                ledger.append("evo:prior", "bootstrap_step_finished", {
                    "step": 1, "max_steps": 3, "best_score": 0.42, "step_gain": 0.42,
                    "candidates": [{
                        "name": "a", "label": "b1a", "digest": "h_boot_leak",
                        "det_score": 0.42, "hard_gates_passed": True,
                    }],
                    "frontier": [{
                        "label": "b1a", "digest": "h_boot_leak", "det_score": 0.42,
                        "probe_pass_rate": 0.85, "hard_gates_passed": True,
                    }],
                    "completed": True, "graduated": True, "exit_reason": "reached_agent_baseline",
                    "graduated_candidate": {"label": "b1a", "digest": "h_boot_leak", "det_score": 0.42},
                })

                # Run B starts from "h_boot_leak" with holdout=["ht0"] -> verify.holdout_leakage MUST detect it!
                ledger.append("evo:target", "evolve_started", {
                    "seed": {"digest": "h_boot_leak"},
                    "suite": {"id": "s_target", "train": ["t0"], "holdout": ["ht0"]},
                    "config": EvolveConfig(suite="s_target").to_dict(),
                })

                prior_view = fold(ledger.events("evo:prior"))
                self.assertEqual(len(evolver_sessions(prior_view)), 1)
                prior_summary = summary(prior_view)
                self.assertEqual(prior_summary["bootstrap_steps"], 1)
                self.assertTrue(prior_summary["bootstrap_graduated"])
                self.assertEqual(prior_summary["tokens"], 1200)

                target_view = fold(ledger.events("evo:target"))
                leaks = holdout_leakage(ledger, target_view, ["ht0"])
                self.assertTrue(leaks, "holdout_leakage must flag bootstrap-proposed harness digests")
                self.assertEqual(leaks[0]["source_run"], "evo:prior")

        # Node.js VM verification of client.js bootstrap rendering (no NaN / undefined / broken output)
        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

let src = fs.readFileSync(process.argv[1], "utf8");
src = src.replace(
  "return module.exports;",
  "exports.__test = { phaseOf, runFacts, BootstrapCard, LiveCard, ConfigCard }; return module.exports;"
);
const h = (type, props, ...children) => ({ type, props: props || {}, children: children.flat() });
const Fragment = Symbol("Fragment");
const reactStub = {
  createElement: h, Fragment,
  Component: class Component {},
  useState: (v) => [v, () => {}],
  useEffect: () => {},
  useMemo: (fn) => fn(),
  useCallback: (fn) => fn,
  useRef: (v) => ({ current: v }),
};
let loadedDef = null;
const sandbox = {
  console, Date, Math, Number, String, Boolean, Array, Object, Set, Map, JSON, RegExp, Error, Promise, Symbol, Intl,
  isFinite, isNaN, parseFloat, parseInt, URLSearchParams,
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { hash: "", search: "", pathname: "/" },
    addEventListener: () => {},
  },
  document: {
    getElementById: () => null,
    querySelector: () => null,
    createElement: () => ({ setAttribute: () => {}, dataset: {}, textContent: "" }),
    head: { append: () => {}, appendChild: () => {} },
  },
  navigator: {},
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
vm.runInNewContext(src, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? reactStub : {})).__test;

function flatten(node) {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(flatten).join(" ");
  if (typeof node.type === "function") return flatten(node.type({ ...node.props, children: node.children }));
  return flatten(node.children || []);
}

const baseCfg = {
  generations: 5, candidates: 2, repeats: 2, concurrency: 16, minutes: 45, tokens: 200000,
  evolver_model: "m", evolver_minutes: 40, evolver_tokens: 200000,
  auto_fast_track: true, early_prune: true, beam_width: 1, reuse_incumbent: true,
  bootstrap_max_steps: 3,
};

// 1) Active bootstrap step between Gen 0 and Gen 1
const activeBootView = {
  run_id: "evo:boot1", status: "running", active: true,
  started_at: new Date(Date.now() - 120000).toISOString(),
  config: baseCfg,
  suite: { id: "s", train: ["t0", "t1", "t2", "t3"] },
  seed: { digest: "seed0001" }, incumbent: "seed0001",
  adoptions: [],
  rounds: [{ generation: 0, finished: true, episodes: [] }],
  bootstrap_steps: [{
    step: 1, max_steps: 3, finished: false,
    started_at: new Date(Date.now() - 30000).toISOString(),
    inc_agent_score: 0.40, inc_tpl_score: 0.0, candidates: [], frontier: [],
  }],
  bootstrap_frontier: [],
  bootstrap_evolvers: [],
  bootstrap_completed: false, bootstrap_graduated: false,
};
const activePhase = exp.phaseOf(activeBootView);
assert(activePhase.includes("模板引导第 1/3 步"), activePhase);
assert(!activePhase.includes("NaN"), activePhase);
const liveTxt = flatten(
  exp.LiveCard({ view: activeBootView, catalog: {}, go: () => {}, liveEpisodes: [], liveInfo: null })
);
assert(liveTxt.includes("模板引导第 1/3 步"), liveTxt);
assert(!liveTxt.includes("NaN") && !liveTxt.includes("undefined"), liveTxt);

// 2) Graduated bootstrap + Gen 1 graduation round
const gradView = {
  ...activeBootView,
  bootstrap_completed: true, bootstrap_graduated: true,
  bootstrap_exit_reason: "reached_agent_baseline",
  bootstrap_steps: [
    {
      step: 1, max_steps: 3, finished: true, best_score: 0.30, step_gain: 0.30,
      inc_agent_score: 0.40, inc_tpl_score: 0.0,
      candidates: [{ label: "b1a", det_score: 0.30 }],
      frontier: [{ label: "b1a", digest: "d1", det_score: 0.30, hard_gates_passed: true }],
      evolver: { seconds: 90, tokens: 4000 },
    },
    {
      step: 2, max_steps: 3, finished: true, graduated: true, best_score: 0.45, step_gain: 0.15,
      inc_agent_score: 0.40, inc_tpl_score: 0.0,
      candidates: [{ label: "b2a", det_score: 0.45 }],
      frontier: [{ label: "b2a", digest: "d2", det_score: 0.45, probe_pass_rate: 0.88, hard_gates_passed: true }],
      evolver: { seconds: 80, tokens: 3500 },
    },
  ],
  bootstrap_frontier: [{ label: "b2a", digest: "d2", det_score: 0.45, probe_pass_rate: 0.88, hard_gates_passed: true }],
  bootstrap_evolvers: [{ tokens: 4000 }, { tokens: 3500 }],
  rounds: [
    { generation: 0, finished: true, episodes: [] },
    {
      generation: 1, finished: false, bootstrap_graduation: true,
      started_at: new Date(Date.now() - 15000).toISOString(),
      plan: {
        id: "p1", bootstrap_graduation: true, incumbent_refresh_repeats: 1,
        candidates: [{ name: "a", digest: "d2" }],
      },
      episodes: [],
    },
  ],
};
const gradPhase = exp.phaseOf(gradView);
assert(gradPhase.includes("模板引导毕业门禁"), gradPhase);
assert(!gradPhase.includes("NaN"), gradPhase);
const facts = exp.runFacts(gradView).join(" | ");
assert(facts.includes("模板引导 2 步（已毕业）"), facts);
assert(facts.includes("8K token"), facts);
assert(!facts.includes("NaN"), facts);
const bootTxt = flatten(exp.BootstrapCard({ view: gradView }));
assert(bootTxt.includes("已毕业") && bootTxt.includes("Step 2/3") && bootTxt.includes("probe 88%"), bootTxt);
assert(!bootTxt.includes("NaN") && !bootTxt.includes("undefined"), bootTxt);
const plateauBootTxt = flatten(
  exp.BootstrapCard({ view: { ...gradView, bootstrap_exit_reason: "plateau_hard_gates_passed" } })
);
assert(plateauBootTxt.includes("平台期且硬门禁通过"), plateauBootTxt);
const gradLiveTxt = flatten(
  exp.LiveCard({ view: gradView, catalog: {}, go: () => {}, liveEpisodes: [], liveInfo: null })
);
// 4 train tasks * (1 incumbent refresh + 2 candidate repeats * 1 candidate) = 12 episodes, NOT reviewing!
assert(gradLiveTxt.includes("0 / 12 个回合已结束"), gradLiveTxt);
assert(!gradLiveTxt.includes("评审智能体正在读证据"), gradLiveTxt);
assert(!gradLiveTxt.includes("NaN") && !gradLiveTxt.includes("undefined"), gradLiveTxt);
const cfgTxt = flatten(exp.ConfigCard({ view: gradView, catalog: {}, go: () => {} }));
assert(cfgTxt.includes("冷启动模板引导") && cfgTxt.includes("最多 3 步"), cfgTxt);
assert(!cfgTxt.includes("NaN"), cfgTxt);

console.log(JSON.stringify({ ok: true }));
"""
        proc = subprocess.run(
            ["node", "-e", node_script, str(CLIENT_JS)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"])


class ServiceAndCliBootstrapForwardingTests(unittest.TestCase):
    """Ensure Service API / HTTP POST and CLI forward bootstrap_max_steps & gen0_auto_repeats."""

    def test_service_and_http_post_forward_bootstrap_max_steps_and_gen0_auto_repeats(self) -> None:
        import os
        import threading
        import urllib.error
        import urllib.request

        from ecogym.domains import load_domains
        from ecogym.service import EVOLVE_FIELDS, ApiError, Service, make_server

        load_domains()
        self.assertIn("bootstrap_max_steps", EVOLVE_FIELDS)
        self.assertIn("gen0_auto_repeats", EVOLVE_FIELDS)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "cache").mkdir()
            env = {
                "ECOGYM_HOME": str(root),
                "ECOGYM_DATA_ROOT": str(root / "data"),
                "ECOGYM_CACHE_DIR": str(root / "cache"),
            }
            captured: list[EvolveConfig] = []

            class _FakeEvolution:
                def __init__(self, config: EvolveConfig, ledger_path: Path) -> None:
                    self.config = config
                    self.ledger_path = ledger_path
                    captured.append(config)

                def start(self, *, label: str = "") -> str:
                    del label
                    return f"evo:boot{len(captured):02d}"

            with patch.dict(os.environ, env, clear=False):
                svc = Service(root / "ledger.sqlite3")
                server = make_server(svc, "127.0.0.1", 0)
                base = f"http://127.0.0.1:{server.server_address[1]}"
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

                def post_evolutions(body: dict) -> tuple[int, dict]:
                    req = urllib.request.Request(
                        f"{base}/api/evolutions",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Ecogym": "1"},
                        method="POST",
                    )
                    try:
                        with opener.open(req, timeout=10) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as err:
                        raw = err.read().decode("utf-8")
                        err.close()
                        return err.code, json.loads(raw) if raw else {}

                try:
                    with patch(
                        "ecogym.episodes.models.probe_capabilities",
                        return_value={"hardware": {}, "groups": []},
                    ):
                        defaults = svc.catalog()["evolve_defaults"]
                    self.assertEqual(defaults["bootstrap_max_steps"], 3)
                    self.assertTrue(defaults["gen0_auto_repeats"])

                    suite_id = "microcosm.control.world_model@1"
                    with (
                        patch("ecogym.evolution.Evolution", _FakeEvolution),
                        patch.object(svc, "_launch"),
                    ):
                        # Direct Service.start_evolution calls
                        svc.start_evolution({"suite": suite_id, "bootstrap_max_steps": 0})
                        self.assertEqual(captured[-1].bootstrap_max_steps, 0)
                        self.assertTrue(captured[-1].gen0_auto_repeats)

                        svc.start_evolution({"suite": suite_id, "bootstrap_max_steps": 2, "gen0_auto_repeats": False})
                        self.assertEqual(captured[-1].bootstrap_max_steps, 2)
                        self.assertFalse(captured[-1].gen0_auto_repeats)

                        # Real HTTP POST /api/evolutions calls
                        st0, body0 = post_evolutions({"suite": suite_id, "bootstrap_max_steps": 0})
                        self.assertEqual(st0, 201, body0)
                        self.assertEqual(captured[-1].bootstrap_max_steps, 0)

                        st2, body2 = post_evolutions({
                            "suite": suite_id,
                            "bootstrap_max_steps": 2,
                            "gen0_auto_repeats": False,
                        })
                        self.assertEqual(st2, 201, body2)
                        self.assertEqual(captured[-1].bootstrap_max_steps, 2)
                        self.assertFalse(captured[-1].gen0_auto_repeats)

                        # Invalid bootstrap_max_steps values rejected cleanly with HTTP 400
                        for bad in (-1, 11, True):
                            with self.assertRaises(ApiError) as caught:
                                svc.start_evolution({"suite": suite_id, "bootstrap_max_steps": bad})
                            self.assertEqual(caught.exception.status, 400)
                            st_bad, _ = post_evolutions({"suite": suite_id, "bootstrap_max_steps": bad})
                            self.assertEqual(st_bad, 400)
                finally:
                    server.shutdown()
                    server.server_close()
                    svc.close()

    def test_cli_evolve_run_forwards_bootstrap_max_steps_and_gen0_auto_repeats(self) -> None:
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest.mock import MagicMock

        from ecogym.cli import build_parser
        from ecogym.cli import main as cli_main

        parser = build_parser()
        default_args = parser.parse_args(["evolve", "run", "--suite", "demo@1"])
        self.assertEqual(default_args.bootstrap_max_steps, 3)
        self.assertTrue(default_args.gen0_auto_repeats)

        custom_args = parser.parse_args([
            "evolve", "run", "--suite", "demo@1", "--bootstrap-max-steps", "0", "--no-gen0-auto-repeats",
        ])
        self.assertEqual(custom_args.bootstrap_max_steps, 0)
        self.assertFalse(custom_args.gen0_auto_repeats)

        captured: list[EvolveConfig] = []

        class _FakeEvolution:
            def __init__(self, config: EvolveConfig, ledger: Path, on_event: object = None) -> None:
                del ledger, on_event
                captured.append(config)
                self.tasks = ["t1", "t2"]
                self.suite = MagicMock(gates=MagicMock(test="t", confidence=0.95))

            def start(self, label: str = "") -> str:
                del label
                return "evo:v17cli01"

            def view(self, run_id: str) -> dict:
                del run_id
                return {"seed": {"name": "seed", "digest": "0" * 64}}

            def run(self, run_id: str) -> dict:
                del run_id
                return {
                    "seed": "0" * 64, "final": "0" * 64, "adoptions": 0,
                    "episodes": 0, "attempts": 0, "tokens": 0,
                }

        cases = (
            (
                [
                    "evolve", "run", "--suite", "demo@1",
                    "--bootstrap-max-steps", "0", "--no-gen0-auto-repeats", "--json",
                ],
                0,
                False,
            ),
            (["evolve", "run", "--suite", "demo@1", "--bootstrap-max-steps", "2", "--json"], 2, True),
        )
        for argv, exp_boot, exp_gen0 in cases:
            out, err = io.StringIO(), io.StringIO()
            with (
                patch("ecogym.task.suite.suite_spec", return_value=MagicMock(repeats=2)),
                patch("ecogym.evolution.Evolution", _FakeEvolution),
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                code = cli_main(argv)
            self.assertEqual(code, 0, err.getvalue())
            self.assertEqual(captured[-1].bootstrap_max_steps, exp_boot)
            self.assertEqual(captured[-1].gen0_auto_repeats, exp_gen0)


if __name__ == "__main__":
    unittest.main()
