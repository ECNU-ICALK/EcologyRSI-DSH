"""Comprehensive tests for bounded Top-K Beam Evolution, episode-growth efficiency caps,
Playbook/evidence/ensemble/screen bug fixes, and edge cases."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import AgentSpec, Cancelled
from ecogym.episodes.judge import Limits
from ecogym.episodes.runner import STRONG_START_STUCK_ELAPSED_SHARE, _follow_up
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import SuiteDecision
from ecogym.evolution.beam import (
    ELITE_LAG_TOLERANCE,
    MAX_BEAM_WIDTH,
    allocate_beam_slots,
    extract_frontier,
    render_beam_brief,
    select_top_k_frontier,
)
from ecogym.evolution.ensemble import MAX_PAIRWISE_VERSIONS, ensemble_scores, version_diversity
from ecogym.evolution.evidence import contrast_pairs, overview, write_evidence
from ecogym.evolution.evolver import (
    COLD_START_NAIVE_LOCAL_SCORE,
    HARD_OVERLAP_EDITS,
    METHOD_RESEARCH_MARKER,
    SCREEN_TASK_FIT_SECONDS,
    SCREEN_TASK_FORECAST_SECONDS,
    SCREEN_TASK_TOTAL_SECONDS,
    TEMPLATE_HARD_MAX_LOCAL_SECONDS,
    EvolverTools,
    _transplant_template,
    copy_tree,
)
from ecogym.evolution.experience import (
    VERDICT_LOCAL_TO_HIDDEN_ILLUSION,
    VERDICT_TRADE_OFF_SPECIALIST,
    build_experience_playbook,
    candidate_judge_timeout_info,
)
from ecogym.evolution.fold import evolver_sessions, fold, round_sessions, summary
from ecogym.evolution.loop import (
    INCUMBENT_REUSE_MAX_AGE_ROUNDS,
    Evolution,
    EvolveConfig,
    ServiceDown,
    Snapshot,
)
from ecogym.evolution.relay import effective_relay_candidates, pick_stage_elites
from ecogym.harness import Harness, fork
from ecogym.harness import resolve as resolve_harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome

from .helpers import synthetic_bench, synthetic_frame


def _fake_task(task_id: str, dataset: str = "dsA") -> SimpleNamespace:
    return SimpleNamespace(id=task_id, dataset=dataset, title=task_id, target_names=("y",))


def _fake_harness(name: str, digest_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest_id,
        summary=f"harness {name}",
        root=Path("/nonexistent"),
        agent=AgentSpec(model="deepseek-v4-flash", reasoning_effort="low"),
    )


def _fake_decision(
    *,
    delta: float,
    adopted: bool,
    cand_score: float,
    inc_score: float,
    tasks: list[SimpleNamespace],
    confidence: float = 0.95,
) -> SuiteDecision:
    return SuiteDecision(
        adopted=adopted,
        reason="improved" if adopted else "below_min_delta",
        delta=delta,
        interval=(delta - 0.005, delta + 0.005),
        confidence=confidence,
        task_confidence=0.95,
        basis="tasks_t",
        tasks=tuple(
            {
                "task": t.id,
                "delta": delta,
                "candidate": cand_score,
                "incumbent": inc_score,
                "interval": [delta - 0.005, delta + 0.005],
                "replicates": [1, 1],
                "reason": "ok",
            }
            for t in tasks
        ),
        cells={"y@1": delta, "y@6": delta, "y@24": delta},
    )


class BeamPrimitivesAndConfigEdgeTests(unittest.TestCase):
    def test_config_validation_for_beam_width_and_reuse_incumbent(self) -> None:
        cfg = EvolveConfig(suite="demo", candidates=2, beam_width=2, reuse_incumbent=True)
        self.assertEqual(cfg.beam_width, 2)
        self.assertTrue(cfg.reuse_incumbent)
        self.assertTrue(cfg.early_prune)  # default is now True
        self.assertEqual(EvolveConfig.from_dict(cfg.to_dict()), cfg)

        for bad in (0, -1, MAX_BEAM_WIDTH + 1, True, False):
            with self.assertRaises(ValueError, msg=f"beam_width={bad!r}"):
                EvolveConfig(suite="demo", beam_width=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EvolveConfig(suite="demo", reuse_incumbent="yes")  # type: ignore[arg-type]

        # episodes_per_round drops the incumbent arm when reuse_incumbent=True
        c_no_reuse = EvolveConfig(suite="demo", candidates=2, repeats=2, reuse_incumbent=False)
        c_reuse = EvolveConfig(suite="demo", candidates=2, repeats=2, reuse_incumbent=True)
        self.assertEqual(c_no_reuse.episodes_per_round(8), (16, 48))  # (2+1)*8*2 = 48
        self.assertEqual(c_reuse.episodes_per_round(8), (16, 32))  # 2*8*2 = 32

    def test_allocate_beam_slots_strict_budget_invariant_and_edge_cases(self) -> None:
        frontier = [{"digest": f"d{i}", "label": f"e{i}"} for i in range(4)]
        # Strict invariant: sum(quotas) == total_candidates for all (K, C) pairs, NEVER K * C
        for k in range(1, 5):
            for total in range(1, 7):
                plan = allocate_beam_slots(frontier[:k], total)
                self.assertEqual(sum(q for _, q in plan), total)
                self.assertLessEqual(len(plan), min(k, total))
                self.assertTrue(all(q >= 1 for _, q in plan))
        self.assertEqual(allocate_beam_slots([], 4), [])
        brief = render_beam_brief(
            generation=2, branch_index=1, total_branches=2,
            parent=frontier[1], frontier=frontier[:2], branch_quota=2, beam_width=2,
        )
        self.assertIn("Top-2 束进化", brief)
        self.assertIn("分支 2/2", brief)

    def test_select_top_k_frontier_bounds_prunes_negatives_and_evicts_lagging_elites(self) -> None:
        prev = [
            {"digest": "d_old_inc", "behavior": "b_old", "label": "g0", "score": 0.20, "delta": 0.0, "generation": 0},
            {"digest": "d_stale", "behavior": "b_stale", "label": "g1x", "score": 0.205, "delta": 0.005,
             "generation": 1, "passed": False},
        ]
        # 1) All candidates negative -> frontier shrinks cleanly to [incumbent] (width 1)
        all_neg = select_top_k_frontier(
            [{"digest": "d_old_inc", "behavior": "b_old", "label": "seed", "score": 0.20}],
            incumbent_digest="d_old_inc", incumbent_behavior="b_old", incumbent_score=0.20,
            generation=1,
            round_candidates=[
                {"name": "a", "digest": "da", "behavior": "ba", "decision": {"adopted": False, "delta": -0.01,
                 "reason": "worse", "tasks": [{"task": "t0", "delta": -0.01, "candidate": 0.19}]}},
            ],
            beam_width=3,
        )
        self.assertEqual([item["digest"] for item in all_neg], ["d_old_inc"])

        # 2) Incumbent jumps to 0.25 (+0.05); sibling b is 0.242 (within ELITE_LAG_TOLERANCE=0.02);
        #    d_stale (0.205, -0.045 behind new incumbent) is evicted!
        after = select_top_k_frontier(
            prev,
            incumbent_digest="d_new_inc", incumbent_behavior="b_new", incumbent_label="g2a", incumbent_score=0.25,
            generation=2,
            round_candidates=[
                {"name": "a", "digest": "d_new_inc", "behavior": "b_new", "status": "adopted",
                 "decision": {"adopted": True, "delta": 0.05, "reason": "improved",
                              "tasks": [{"task": "t0", "delta": 0.05, "candidate": 0.25}]}},
                {"name": "b", "digest": "d_sib", "behavior": "b_sib", "status": "not_adopted",
                 "decision": {"adopted": False, "delta": 0.042, "reason": "task_veto",
                              "tasks": [{"task": "t0", "delta": 0.042, "candidate": 0.242}]}},
                {"name": "c", "digest": "d_dup", "behavior": "b_sib", "status": "not_adopted",
                 "decision": {"adopted": False, "delta": 0.041, "reason": "task_veto",
                              "tasks": [{"task": "t0", "delta": 0.041, "candidate": 0.241}]}},
                {"name": "d", "digest": "d_third", "behavior": "b_third", "status": "not_adopted",
                 "decision": {"adopted": False, "delta": 0.035, "reason": "task_veto",
                              "tasks": [{"task": "t0", "delta": 0.035, "candidate": 0.235}]}},
            ],
            beam_width=2,
        )
        self.assertEqual(len(after), 2)
        self.assertEqual([item["digest"] for item in after], ["d_new_inc", "d_sib"])
        self.assertGreaterEqual(after[1]["delta"], -ELITE_LAG_TOLERANCE)

    def test_pick_stage_elites_bounded_and_deduplicated(self) -> None:
        ranked = [
            {"name": "r1a", "label": "g1r1a", "digest": "d1", "behavior": "b1",
             "beats_incumbent": True, "mean_delta": 0.03},
            {"name": "r1b", "label": "g1r1b", "digest": "d1_dup", "behavior": "b1",
             "beats_incumbent": True, "mean_delta": 0.025},
            {"name": "r1c", "label": "g1r1c", "digest": "d2", "behavior": "b2",
             "beats_incumbent": True, "mean_delta": 0.02},
            {"name": "r1d", "label": "g1r1d", "digest": "d3", "behavior": "b3",
             "beats_incumbent": True, "mean_delta": 0.01},
        ]
        elites = pick_stage_elites(ranked, k=2)
        self.assertEqual([e["digest"] for e in elites], ["d1", "d2"])
        # When only 1 candidate beats incumbent in a stage, top up remaining k-1 slots from distinct fallback_elites
        # so relay Stage 2 never collapses beam width down to 1.
        only_one = [ranked[0], {**ranked[2], "beats_incumbent": False}]
        topped = pick_stage_elites(
            only_one,
            k=2,
            fallback_elites=[{"digest": "d_inc", "behavior": "b_inc", "label": "incumbent", "delta": 0.0}],
        )
        self.assertEqual([e["digest"] for e in topped], ["d1", "d_inc"])
        self.assertTrue(topped[0]["advanced"])
        self.assertFalse(topped[1]["advanced"])

    def test_render_beam_brief_relay_stage2_stepping_stone_and_incumbent_fallback(self) -> None:
        g1_ranked = [
            {"name": "r1c", "label": "g1r1c", "digest": "d_r1c_abcdef", "behavior": "b_r1c",
             "beats_incumbent": False, "paired": 4, "better": 2, "total_tasks": 4,
             "mean_delta": 0.002323, "hl_delta": 0.002323, "robust_delta": -0.025229,
             "min_delta": -0.028052, "win_rate": 0.5},
        ]
        fallback = [
            {"digest": "seed_inc_1234", "behavior": "b_seed", "label": "incumbent",
             "role": "incumbent", "score": 0.1426, "delta": 0.0},
            {"digest": "d_prev_elite", "behavior": "b_prev", "label": "g0e1",
             "role": "elite", "score": 0.1400, "delta": -0.0026},
        ]
        elites = pick_stage_elites(g1_ranked, k=2, fallback_elites=fallback, allow_stepping_stone=True)
        self.assertEqual([e["digest"] for e in elites], ["d_r1c_abcdef", "seed_inc_1234"])
        self.assertTrue(elites[0].get("stepping_stone"))
        self.assertEqual(elites[1].get("role"), "incumbent")
        self.assertAlmostEqual(elites[1].get("score"), 0.1426, places=4)

        # Branch 0 is Stage 1 stepping stone (NOT incumbent!) under fast_track_active=True
        brief_b0 = render_beam_brief(
            generation=2, branch_index=0, total_branches=2,
            parent=elites[0], frontier=elites, branch_quota=1, beam_width=2,
            fast_track_active=True, incumbent_digest="seed_inc_1234",
        )
        self.assertIn(
            "`g1r1c`（`d_r1c_abcdef`，上段踏脚石（待跨批复核））（相对在任 +0.0023，上段 2/4 胜） ← 本分支起点",
            brief_b0,
        )
        self.assertIn("`incumbent`（`seed_inc_123`，在任主干）（均分 +0.1426）", brief_b0)
        self.assertNotIn("`g1r1c`（`d_r1c_abcdef`，在任主干", brief_b0)
        self.assertNotIn("精英分支 #2", brief_b0)
        self.assertIn("移植了 `g1r1c` 的 `template/`", brief_b0)
        self.assertIn("上段暂行踏脚石，须跨批达标才可进终审", brief_b0)

        # Branch 1 is incumbent fallback at idx=1 under fast_track_active=True -> full copy, NOT template transplant
        brief_b1 = render_beam_brief(
            generation=2, branch_index=1, total_branches=2,
            parent=elites[1], frontier=elites, branch_quota=1, beam_width=2,
            fast_track_active=True, incumbent_digest="seed_inc_1234",
        )
        self.assertIn("均已初始化为该版本的完整副本", brief_b1)
        self.assertNotIn("移植了 `incumbent`", brief_b1)
        self.assertIn("`incumbent`（`seed_inc_123`，在任主干）（均分 +0.1426） ← 本分支起点", brief_b1)

        # Even without explicit incumbent_digest, role="incumbent" & stepping_stone/advanced still label accurately
        brief_no_dig = render_beam_brief(
            generation=2, branch_index=0, total_branches=2,
            parent=elites[0], frontier=elites, branch_quota=1, beam_width=2,
            fast_track_active=True,
        )
        self.assertIn("`g1r1c`（`d_r1c_abcdef`，上段踏脚石（待跨批复核））", brief_no_dig)
        self.assertIn("`incumbent`（`seed_inc_123`，在任主干）", brief_no_dig)
        self.assertIn("移植了 `g1r1c` 的 `template/`", brief_no_dig)

        # Strict Stage 1 winner + incumbent fallback labels idx=0 as 上段胜出分支 #1 and idx=1 as 在任主干
        strict_elites = pick_stage_elites(
            [{"name": "r1w", "label": "g1r1w", "digest": "d_win_123456", "behavior": "b_win",
              "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.031}],
            k=2, fallback_elites=fallback,
        )
        brief_win = render_beam_brief(
            generation=2, branch_index=0, total_branches=2,
            parent=strict_elites[0], frontier=strict_elites, branch_quota=1, beam_width=2,
            incumbent_digest="seed_inc_1234",
        )
        self.assertIn("`g1r1w`（`d_win_123456`，上段胜出分支 #1）（相对在任 +0.0310，上段 4/4 胜）", brief_win)
        self.assertIn("`incumbent`（`seed_inc_123`，在任主干）", brief_win)

        # When 0 candidates advance in Stage 1, incumbent keeps its own accurate delta (0.0) while storing top's
        # summary in best_candidate_delta, and fallback slot #2 keeps its own delta instead of failing top's delta
        zero_adv = pick_stage_elites(
            [{"name": "r1bad", "label": "g1r1bad", "digest": "d_bad", "behavior": "b_bad",
              "beats_incumbent": False, "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.05}],
            k=2, fallback_elites=fallback, allow_stepping_stone=False,
        )
        self.assertEqual([e["digest"] for e in zero_adv], ["seed_inc_1234", "d_prev_elite"])
        self.assertAlmostEqual(zero_adv[0]["mean_delta"], 0.0, places=6)
        self.assertEqual(zero_adv[0]["better"], 0)
        self.assertAlmostEqual(zero_adv[0]["best_candidate_delta"], -0.05, places=6)
        self.assertEqual(zero_adv[0]["best_candidate_better"], 1)
        self.assertAlmostEqual(zero_adv[1]["mean_delta"], -0.0026, places=6)

        # 3-stage relay: Stage 2 has 0 winners & 0 stepping stones, falling back to Stage 1 stepping stone + incumbent.
        # Stage 1 stepping stone MUST preserve stepping_stone=True, MUST NOT inherit unrelated failing top's delta,
        # and if re-evaluated in Stage 2 (as r2_lead) uses its own Stage 2 delta instead of another candidate's delta.
        s2_ranked_unrelated = [
            {"name": "r2bad", "label": "g2r2bad", "digest": "d_r2bad", "behavior": "b_r2bad",
             "beats_incumbent": False, "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.05},
        ]
        s3_elites_unseen = pick_stage_elites(
            s2_ranked_unrelated, k=2, fallback_elites=elites, allow_stepping_stone=True,
        )
        self.assertTrue(s3_elites_unseen[0].get("stepping_stone"))
        self.assertEqual(s3_elites_unseen[0].get("role"), "stepping_stone")
        self.assertAlmostEqual(s3_elites_unseen[0]["mean_delta"], 0.002323, places=6)
        s3_brief = render_beam_brief(
            generation=2, branch_index=0, total_branches=2,
            parent=s3_elites_unseen[0], frontier=s3_elites_unseen, branch_quota=1, beam_width=2,
        )
        self.assertIn("`g1r1c`（`d_r1c_abcdef`，上段踏脚石（待跨批复核））（相对在任 +0.0023，上段 2/4 胜）", s3_brief)
        self.assertIn("`incumbent`（`seed_inc_123`，在任主干）", s3_brief)

        s2_ranked_with_carried = [
            {"name": "r2_lead", "label": "g1r1c", "digest": "d_r1c_abcdef", "behavior": "b_r1c",
             "beats_incumbent": False, "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.012},
            {"name": "r2bad", "label": "g2r2bad", "digest": "d_r2bad", "behavior": "b_r2bad",
             "beats_incumbent": False, "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.05},
        ]
        s3_elites_carried = pick_stage_elites(
            s2_ranked_with_carried, k=2, fallback_elites=elites, allow_stepping_stone=True,
        )
        self.assertTrue(s3_elites_carried[0].get("stepping_stone"))
        self.assertAlmostEqual(s3_elites_carried[0]["mean_delta"], -0.012, places=6)
        self.assertEqual(s3_elites_carried[0]["better"], 1)

        # Stage 2 zero-advance after Stage 1 strict winner preserves stage_winner role (never mislabeled as 在任主干)
        s3_after_win = pick_stage_elites(
            s2_ranked_unrelated, k=2, fallback_elites=strict_elites, allow_stepping_stone=False,
        )
        self.assertEqual(s3_after_win[0].get("role"), "stage_winner")
        self.assertAlmostEqual(s3_after_win[0]["mean_delta"], 0.031, places=6)
        s3_win_brief = render_beam_brief(
            generation=2, branch_index=0, total_branches=2,
            parent=s3_after_win[0], frontier=s3_after_win, branch_quota=1, beam_width=2,
        )
        self.assertIn("`g1r1w`（`d_win_123456`，上段胜出分支 #1）（相对在任 +0.0310，上段 4/4 胜）", s3_win_brief)
        self.assertIn("`incumbent`（`seed_inc_123`，在任主干）", s3_win_brief)

        # Zero incumbents in frontier (2 Stage-1 winners) with fast_track_active=True: BOTH branches transplant template
        two_winners = pick_stage_elites(
            [
                {"name": "r1w1", "label": "g1r1w1", "digest": "d_w1_1234567", "behavior": "b_w1",
                 "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.035},
                {"name": "r1w2", "label": "g1r1w2", "digest": "d_w2_1234567", "behavior": "b_w2",
                 "beats_incumbent": True, "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.022},
            ],
            k=2, fallback_elites=fallback,
        )
        for b_idx, lbl in ((0, "g1r1w1"), (1, "g1r1w2")):
            b_txt = render_beam_brief(
                generation=2, branch_index=b_idx, total_branches=2,
                parent=two_winners[b_idx], frontier=two_winners, branch_quota=1, beam_width=2,
                fast_track_active=True, incumbent_digest="seed_inc_1234",
            )
            self.assertIn(f"移植了 `{lbl}` 的 `template/`", b_txt)
            self.assertNotIn("在任主干", b_txt)
            self.assertIn("上段胜出分支 #1", b_txt)
            self.assertIn("上段胜出分支 #2", b_txt)

        # evolver.brief() also labels non-beam Stage-2 stepping stones accurately and reflects fast-track transplant
        from ecogym.evaluation import Bench
        from ecogym.evolution.evolver import brief as evolver_brief
        from ecogym.evolution.relay import render_relay_brief

        bench_brief = Bench.open("microcosm.b2.community@1")
        fake_task = bench_brief.task
        fake_inc = SimpleNamespace(digest="seed_inc_1234", agent=AgentSpec(model="m", reasoning_effort="low"))
        fake_suite = SimpleNamespace(
            id="demo", title="Demo",
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
        )
        ss_relay_md = render_relay_brief(
            generation=1, stage=2, total_stages=2, stage_tasks=[fake_task],
            prior_stages=[{
                "stage": 1, "tasks": [fake_task.id],
                "leader": {"advanced": True, "stepping_stone": True, "label": "g1r1c", "digest": "d_r1c_abcdef",
                           "mean_delta": 0.0023, "better": 2, "paired": 4},
                "ranking": g1_ranked,
            }],
            starting_label="g1r1c", starting_digest="d_r1c_abcdef",
            incumbent_digest="seed_inc_1234", final_limit=2,
        )
        ev_ss_md = evolver_brief(
            generation=1, suite=fake_suite, tasks=[fake_task], benches={fake_task.id: bench_brief},
            names=["a"], repeats=1, episode_minutes=10.0, episode_tokens=100_000, model=None,
            incumbent=fake_inc, limits=Limits(30, 10, 60), forbidden=(), minutes=10.0, tokens=100_000,
            deadline=1e12, archived={"g1r1c": fake_inc}, relay_note=ss_relay_md, starting_label="g1r1c",
        )
        self.assertIn("上一阶段暂行踏脚石 `g1r1c`", ev_ss_md)
        self.assertNotIn("上一阶段胜出版本 `g1r1c`", ev_ss_md)
        ev_ft_md = evolver_brief(
            generation=2, suite=fake_suite, tasks=[fake_task], benches={fake_task.id: bench_brief},
            names=["a"], repeats=1, episode_minutes=10.0, episode_tokens=100_000, model=None,
            incumbent=fake_inc, limits=Limits(30, 10, 60), forbidden=(), minutes=10.0, tokens=100_000,
            deadline=1e12, archived={"g1r1c": fake_inc}, relay_note="## 束进化\n", starting_label="g1r1c",
            fast_track_note="快速通道激活",
        )
        self.assertIn("保留在任版本非模板外壳并移植了本分支进化起点 `g1r1c`", ev_ft_md)
        self.assertNotIn("每个都已是", ev_ft_md)

    def test_select_top_k_frontier_never_locks_seed_or_stale_passed_elites(self) -> None:
        # 1) Gen 0 seed (0.146, passed=True on inc_entry) -> Gen 1 adopts g1a (0.184) and g1b (0.182, passed=False).
        #    Superseded baseline seed MUST NOT hijack slot #2 over g1b!
        f0 = select_top_k_frontier(
            [], incumbent_digest="seed", incumbent_behavior="beh:seed", incumbent_label="seed",
            incumbent_score=0.146, generation=0, beam_width=2, seed_digest="seed",
        )
        f1 = select_top_k_frontier(
            f0, incumbent_digest="d_g1a", incumbent_behavior="beh:g1a", incumbent_label="g1a",
            incumbent_score=0.184, generation=1, beam_width=2, seed_digest="seed",
            round_candidates=[
                {"name": "a", "digest": "d_g1a", "behavior": "beh:g1a", "status": "adopted",
                 "decision": {"adopted": True, "delta": 0.038, "reason": "improved",
                              "tasks": [{"task": "t0", "delta": 0.038, "candidate": 0.184}]}},
                {"name": "b", "digest": "d_g1b", "behavior": "beh:g1b", "status": "not_adopted",
                 "decision": {"adopted": False, "delta": 0.036, "reason": "p_value",
                              "tasks": [{"task": "t0", "delta": 0.036, "candidate": 0.182}]}},
            ],
        )
        self.assertEqual([x["digest"] for x in f1], ["d_g1a", "d_g1b"])

        # 2) Stale passed=True Gen-1 runner-up (0.1995) MUST be evicted once incumbent jumps to 0.224 (-0.0245 < -0.02)
        #    and a Gen-5 higher-scoring challenger (0.2265, passed=False) MUST outrank any older lower-scoring elite!
        prev_g1 = [
            {"digest": "d_inc", "behavior": "b_inc", "label": "g1a", "score": 0.224, "delta": 0.0,
             "generation": 1, "role": "incumbent", "passed": True},
            {"digest": "d_stale_pass", "behavior": "b_stale", "label": "g1b", "score": 0.1995, "delta": -0.0245,
             "generation": 1, "role": "elite", "passed": True},
        ]
        f5 = select_top_k_frontier(
            prev_g1, incumbent_digest="d_inc", incumbent_behavior="b_inc", incumbent_label="g1a",
            incumbent_score=0.224, generation=5, beam_width=2, seed_digest="seed",
            round_candidates=[
                {"name": "b", "digest": "d_g5b", "behavior": "b_g5b", "status": "not_adopted",
                 "decision": {"adopted": False, "delta": 0.0025, "reason": "below_min_delta",
                              "tasks": [{"task": "t0", "delta": 0.0025, "candidate": 0.2265}]}},
            ],
        )
        self.assertEqual([x["digest"] for x in f5], ["d_inc", "d_g5b"])
        # Unchanged incumbent preserves its original generation (1, not overwritten to 5)
        self.assertEqual(f5[0]["generation"], 1)

        # 3) Kept Gen 1 (seed stays incumbent) followed by Gen 2 adoption: seed stays generation=0 and is never kept!
        f1_kept = select_top_k_frontier(
            f0, incumbent_digest="seed", incumbent_behavior="beh:seed", incumbent_label="seed",
            incumbent_score=0.155, generation=1, beam_width=2, seed_digest="seed",
            round_candidates=[
                {"name": "a", "digest": "d_g1a_hi", "behavior": "b_g1a_hi", "status": "not_adopted",
                 "decision": {"adopted": False, "delta": 0.025, "reason": "p_value",
                              "tasks": [{"task": "t0", "delta": 0.025, "candidate": 0.180}]}},
            ],
        )
        self.assertEqual(f1_kept[0]["generation"], 0)
        f2_adopt = select_top_k_frontier(
            f1_kept, incumbent_digest="d_g2a", incumbent_behavior="b_g2a", incumbent_label="g2a",
            incumbent_score=0.178, generation=2, beam_width=2, seed_digest="seed",
            round_candidates=[
                {"name": "a", "digest": "d_g2a", "behavior": "b_g2a", "status": "adopted",
                 "decision": {"adopted": True, "delta": 0.023, "reason": "improved",
                              "tasks": [{"task": "t0", "delta": 0.023, "candidate": 0.178}]}},
            ],
        )
        self.assertEqual([x["digest"] for x in f2_adopt], ["d_g2a", "d_g1a_hi"])


class MultiGenBeamRelayAndReuseTests(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.ledger_path = self.root / "ledger.sqlite3"
        self.tasks = [_fake_task(f"t{i}", "dsA" if i < 2 else "dsB") for i in range(4)]
        self.suite = SimpleNamespace(
            id="synthetic.beam",
            title="Synthetic Beam",
            train=[t.id for t in self.tasks],
            holdout=[],
            digest="suite-beam",
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
            tasks=lambda _: list(self.tasks),
        )

    def _init_run(self, run_id: str, config: EvolveConfig) -> None:
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "evolve_started", {
                "config": config.to_dict(),
                "suite": {"id": self.suite.id, "train": list(self.suite.train), "digest": self.suite.digest},
                "seed": {"digest": "seed", "behavior": "beh:seed", "name": "seed"},
            })

    def test_four_generations_top_k_beam_flat_episodes_independent_branches_and_cross_branch_dedup(self) -> None:
        config = EvolveConfig(
            suite="synthetic.beam", generations=4, candidates=4, repeats=1,
            concurrency=2, beam_width=2, reuse_incumbent=True,
        )
        run_id = "evo:beam4"
        self._init_run(run_id, config)
        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        harnesses: dict[str, SimpleNamespace] = {"seed": _fake_harness("seed", "seed")}
        scores: dict[str, float] = {"seed": 0.10}
        behavior_map: dict[str, str] = {"seed": "beh:seed"}

        def reg(dig: str, score: float, beh: str | None = None) -> SimpleNamespace:
            h = _fake_harness(dig, dig)
            harnesses[dig] = h
            scores[dig] = score
            behavior_map[dig] = beh or f"beh:{dig}"
            return h

        # Gen 1: 4 candidates from seed; g1a (0.14) adopted, g1b (0.135) runner-up -> frontier=[g1a, g1b]
        reg("g1_a", 0.140)
        reg("g1_b", 0.135)
        reg("g1_c", 0.110)
        reg("g1_d", 0.090)
        # Gen 2: branch 1 (g1_a) proposes 2; branch 2 (g1_b) proposes 1 unique winner + 1 cross-branch duplicate!
        reg("g2_b1_a", 0.145)
        reg("g2_b1_b", 0.142)
        reg("g2_b2_win", 0.165)  # child of elite g1_b leapfrogs incumbent g1_a!
        reg("g2_b2_dup", 0.145, beh="beh:g2_b1_a")  # duplicate of branch 1's candidate -> filtered!
        # Gen 3: branch 1 (from g2_b2_win) + branch 2 (from g2_b1_a) -> total 4 candidates
        reg("g3_b1_a", 0.172)
        reg("g3_b1_b", 0.168)
        reg("g3_b2_a", 0.170)
        reg("g3_b2_b", 0.155)
        # Gen 4: branch 1 (from g3_b1_a) + branch 2 (from g3_b2_a) -> total 4 candidates
        reg("g4_b1_a", 0.180)
        reg("g4_b1_b", 0.176)
        reg("g4_b2_a", 0.175)
        reg("g4_b2_b", 0.171)

        evolver_invocations: list[dict] = []
        ep_counts_by_gen: dict[int, int] = {}
        ep_counter = {"n": 0}

        def fake_run_evolver(**kwargs):
            gen = kwargs["generation"]
            starting = kwargs.get("starting")
            s_dig = starting.digest if starting is not None else kwargs["incumbent"].digest
            tag = kwargs.get("stage_tag") or ""
            evolver_invocations.append({
                "gen": gen,
                "starting": s_dig,
                "stage_tag": tag,
                "quota": kwargs["settings"].candidates,
                "extra_archived": sorted((kwargs.get("extra_archived") or {}).keys()),
                "relay_note": kwargs.get("relay_note") or "",
            })
            if gen == 1:
                picks = ["g1_a", "g1_b", "g1_c", "g1_d"]
            elif gen == 2:
                picks = ["g2_b1_a", "g2_b1_b"] if tag == "-b1" else ["g2_b2_win", "g2_b2_dup"]
            elif gen == 3:
                picks = ["g3_b1_a", "g3_b1_b"] if tag == "-b1" else ["g3_b2_a", "g3_b2_b"]
            else:
                picks = ["g4_b1_a", "g4_b1_b"] if tag == "-b1" else ["g4_b2_a", "g4_b2_b"]
            cands = [
                {
                    "name": "abcd"[i], "status": "proposed", "ok": True, "digest": dig,
                    "harness": harnesses[dig], "summary": dig, "proposal": "p" * 100,
                    "agent": asdict(harnesses[dig].agent), "changes": [], "problems": [], "warnings": [],
                }
                for i, dig in enumerate(picks)
            ]
            return {
                "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                            "llm_calls": 2, "answered_calls": 2, "failed_calls": 0, "final_text": "ok"},
                "candidates": cands,
            }

        def fake_episode(rid, generation, harness, role, name, task, replicate, snapshot, plan_id,
                         first_attempt, *, relay_stage=None):
            ep_counter["n"] += 1
            ep_counts_by_gen[generation] = ep_counts_by_gen.get(generation, 0) + 1
            ep_id = f"ep:g{generation}-{ep_counter['n']}"
            return {
                "episode": ep_id, "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": snapshot.guidance[task.id],
                "status": "finished", "score": scores[harness.digest],
                "predictions": str(self.root / f"{ep_id}.npz"), "predictions_digest": "sha",
                "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
            }

        def fake_compare(pairs, gates, meta, confidence=0.95, **kwargs):
            # Extract scores from fake_evals stored on evo._evaluations via harness score lookup
            cand_score = float(pairs[0].candidate[0])
            inc_score = float(pairs[0].incumbent[0])
            delta = round(cand_score - inc_score, 6)
            return _fake_decision(
                delta=delta, adopted=(delta >= 0.005), cand_score=cand_score,
                inc_score=inc_score, tasks=self.tasks, confidence=confidence,
            )

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: behavior_map[h.digest]),
            patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
            patch("ecogym.evolution.loop.compare_suite", side_effect=fake_compare),
            patch("ecogym.evolution.loop.expert.guidance", return_value=[]),
            patch.object(evo, "_measurement", return_value="m-beam"),
            patch.object(evo, "_episode", side_effect=fake_episode),
            patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            for _ in range(5):  # G0, G1, G2, G3, G4
                view = evo.view(run_id)
                evo._round(run_id, view, evo.state(view))

        final_view = evo.view(run_id)
        # 1) Strict episode cap: G0 = 4 (incumbent), G1..G4 NEVER exceed 4*4 = 16 (and incumbent is reused!)
        self.assertEqual(ep_counts_by_gen[0], 4)
        self.assertEqual(ep_counts_by_gen[1], 16)  # 4 candidates * 4 tasks, 0 incumbent (reused from G0)
        self.assertEqual(ep_counts_by_gen[2], 12)  # 3 unique candidates (1 cross-branch dup dropped!) * 4 tasks
        self.assertEqual(ep_counts_by_gen[3], 16)  # 4 candidates * 4 tasks, strictly flat!
        self.assertEqual(ep_counts_by_gen[4], 16)  # 4 candidates * 4 tasks, strictly flat!
        # G0 never sets incumbent_reused; G1..G4 propagate incumbent_reused=True directly on round.plan!
        self.assertFalse(final_view["rounds"][0]["plan"].get("incumbent_reused"))
        for g in (1, 2, 3, 4):
            self.assertTrue(final_view["rounds"][g]["plan"].get("incumbent_reused"))
            self.assertTrue(final_view["rounds"][g].get("incumbent_reused"))

        # 2) Frontier stayed strictly <= K=2 in EVERY generation and restored identically via extract_frontier
        for r in final_view["rounds"]:
            self.assertLessEqual(len(r["frontier"]), 2)
        self.assertEqual(final_view["incumbent"], "g4_b1_a")
        self.assertEqual(
            [f["digest"] for f in extract_frontier(final_view, beam_width=2)],
            [f["digest"] for f in final_view["frontier"]],
        )

        # 3) Independent per-parent branches ran in G2, G3, G4 with sum(quotas) == 4
        for gen in (2, 3, 4):
            gen_calls = [c for c in evolver_invocations if c["gen"] == gen]
            self.assertEqual(len(gen_calls), 2)
            self.assertEqual(sum(c["quota"] for c in gen_calls), 4)
            self.assertEqual(len({c["starting"] for c in gen_calls}), 2)
            self.assertEqual({c["stage_tag"] for c in gen_calls}, {"-b1", "-b2"})
        # G2 branch 2 specifically started from elite g1_b (not incumbent g1_a) and leapfrogged to become G2 incumbent!
        g2_b2 = next(c for c in evolver_invocations if c["gen"] == 2 and c["stage_tag"] == "-b2")
        self.assertEqual(g2_b2["starting"], "g1_b")
        self.assertIn("Top-2 束进化", g2_b2["relay_note"])
        self.assertEqual(final_view["rounds"][2]["incumbent_after"], "g2_b2_win")

        # 4) All 7 evolver sessions (1 in G1 + 2 each in G2, G3, G4) are accounted by fold.evolver_sessions
        self.assertEqual(len(evolver_sessions(final_view)), 7)

    def test_beam_relay_stage2_never_inflates_above_stage_cands(self) -> None:
        config = EvolveConfig(
            suite="synthetic.beam", generations=1, candidates=2, repeats=1,
            concurrency=2, beam_width=2, relay_stages=2, relay_candidates=4, relay_batch=2,
            evolver_minutes=70, reuse_incumbent=True,
        )
        run_id = "evo:beamrelay"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed",
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {"id": "p0", "measurement": "m-br"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                     "score": 0.10, "predictions": str(self.root / f"g0-{t.id}.npz")}
                    for t in self.tasks
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})

        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        harnesses = {
            dig: _fake_harness(dig, dig)
            for dig in ("seed", "r1_a", "r1_b", "r1_c", "r1_d", "r2_b1_a", "r2_b1_b", "r2_b2_a")
        }
        scores = {
            "seed": 0.10, "r1_a": 0.14, "r1_b": 0.13, "r1_c": 0.11, "r1_d": 0.09,
            "r2_b1_a": 0.17, "r2_b1_b": 0.15, "r2_b2_a": 0.16,
        }
        stage2_requested: list[int] = []
        ep_by_stage: dict[int | None, list[str]] = {}
        ep_n = {"n": 0}

        def fake_run_evolver(**kwargs):
            tag = kwargs.get("stage_tag") or ""
            quota = kwargs["settings"].candidates
            if tag.startswith("-r1"):
                picks = ["r1_a", "r1_b", "r1_c", "r1_d"][:quota]
            elif tag == "-r2-b1":
                stage2_requested.append(quota)
                picks = ["r2_b1_a", "r2_b1_b"][:quota]
            else:
                stage2_requested.append(quota)
                picks = ["r2_b2_a"][:quota]
            return {
                "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                            "llm_calls": 2, "answered_calls": 2, "failed_calls": 0, "final_text": "ok"},
                "candidates": [
                    {"name": "abcd"[i], "status": "proposed", "ok": True, "digest": dig,
                     "harness": harnesses[dig], "summary": dig, "proposal": "p" * 100,
                     "agent": asdict(harnesses[dig].agent), "changes": [], "problems": [], "warnings": []}
                    for i, dig in enumerate(picks)
                ],
            }

        def fake_ep(rid, generation, harness, role, name, task, replicate, snapshot, plan_id,
                    first_attempt, *, relay_stage=None):
            ep_n["n"] += 1
            ep_by_stage.setdefault(relay_stage, []).append(f"{role}:{name}:{task.id}")
            return {
                "episode": f"ep:{ep_n['n']}", "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": snapshot.guidance[task.id],
                "status": "finished", "score": scores[harness.digest],
                "predictions": str(self.root / f"ep{ep_n['n']}.npz"), "predictions_digest": "sha",
                "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
                **({"relay_stage": relay_stage} if relay_stage is not None else {}),
            }

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
            patch("ecogym.evolution.loop.expert.guidance", return_value=[]),
            patch(
                "ecogym.evolution.loop.compare_suite",
                side_effect=lambda p, g, m, confidence=0.95, **kw: _fake_decision(
                    delta=float(p[0].candidate[0]) - float(p[0].incumbent[0]), adopted=True,
                    cand_score=float(p[0].candidate[0]), inc_score=float(p[0].incumbent[0]),
                    tasks=self.tasks, confidence=confidence,
                ),
            ),
            patch.object(evo, "_measurement", return_value="m-br"),
            patch.object(evo, "_episode", side_effect=fake_ep),
            patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view))

        # Stage 2 reserved 1 slot for carried leader r2_lead, so new_budget == 3 (2+1 across 2 beam branches)
        # Total Stage 2 episodes = (3 new + 1 carried) * 2 tasks = 8 == Stage 1's 8 (ZERO inflation!)
        self.assertEqual(sum(stage2_requested), 3)
        self.assertEqual(len(ep_by_stage[1]), 8)
        self.assertEqual(len(ep_by_stage[2]), 8)
        # Final gate reused G0 incumbent episodes -> 0 incumbent episodes run in final gate!
        self.assertFalse(any(x.startswith("incumbent:") for x in ep_by_stage[None]))
        round1 = evo.view(run_id)["rounds"][-1]
        self.assertEqual(len(round1["relay_stages"][0]["elites"]), 2)

    def test_beam_relay_auto_candidates_keeps_stage2_beam_active_and_labels_stepping_stone(self) -> None:
        # 1) Unit checks for effective_relay_candidates with beam_width
        self.assertEqual(effective_relay_candidates(2, 0), 2)  # backwards-compatible default beam_width=1
        self.assertEqual(effective_relay_candidates(2, 0, beam_width=2), 3)
        self.assertEqual(effective_relay_candidates(1, 0, beam_width=2), 3)
        self.assertEqual(effective_relay_candidates(4, 0, beam_width=2), 4)
        self.assertEqual(effective_relay_candidates(2, 0, beam_width=3), 4)
        self.assertEqual(effective_relay_candidates(2, 0, beam_width=4), 5)
        self.assertEqual(effective_relay_candidates(2, 0, beam_width=10), 5)  # clamped to MAX_BEAM_WIDTH=4
        self.assertEqual(effective_relay_candidates(2, 4, beam_width=2), 4)  # manual override respected

        # 2) End-to-end relay generation with candidates=2, beam_width=2, relay_stages=2, relay_candidates=0:
        #    Stage 1 auto-scales to 3 candidates and yields a true stepping stone (2/4 split, mean=+0.0025,
        #    hl=+0.0025, robust=-0.023 <= 0); Stage 2 reserves 1 slot for carried stepping stone and STILL has
        #    new_budget=2 so BOTH beam branches (-r2-b1 stepping stone & -r2-b2 incumbent) run with accurate labels!
        config = EvolveConfig(
            suite="synthetic.beam", generations=1, candidates=2, repeats=1,
            concurrency=2, beam_width=2, relay_stages=2, relay_candidates=0, relay_batch=4,
            evolver_minutes=70, reuse_incumbent=True,
        )
        # V31 Pillar 5: MIN_STAGE_MINUTES=20.0 -> 35m collapses to 1 stage, 60m enables 2 stages
        self.assertEqual(EvolveConfig(suite="synthetic.beam", relay_stages=2, evolver_minutes=35).stages, 1)
        self.assertEqual(EvolveConfig(suite="synthetic.beam", relay_stages=2, evolver_minutes=60).stages, 2)
        # Episode estimator matches auto stage_cands=3: round0=4, later = 4*1*2 (final, reused inc) + 2*4*3 (relay) = 32
        self.assertEqual(config.episodes_per_round(4), (4, 32))
        run_id = "evo:beamrelayauto"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed",
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {"id": "p0", "measurement": "m-auto"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                     "score": 0.14, "predictions": str(self.root / f"g0-{t.id}.npz")}
                    for t in self.tasks
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})

        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        harnesses = {
            dig: _fake_harness(dig, dig)
            for dig in ("seed", "r1_ss", "r1_bad1", "r1_bad2", "r2_b1_a", "r2_b2_a")
        }
        # On 4 tasks vs seed=0.14: deltas [+0.015, +0.023, -0.002, -0.026] ->
        # better=2/4, mean=+0.0025, hl=+0.0025, robust=-0.023 <= 0 -> beats_incumbent=False, stepping_stone=True!
        per_task_scores: dict[tuple[str, str], float] = {
            ("r1_ss", "t0"): 0.155, ("r1_ss", "t1"): 0.163, ("r1_ss", "t2"): 0.138, ("r1_ss", "t3"): 0.114,
            ("r1_bad1", "t0"): 0.10, ("r1_bad1", "t1"): 0.10, ("r1_bad1", "t2"): 0.10, ("r1_bad1", "t3"): 0.10,
            ("r1_bad2", "t0"): 0.11, ("r1_bad2", "t1"): 0.11, ("r1_bad2", "t2"): 0.11, ("r1_bad2", "t3"): 0.11,
            ("r2_b1_a", "t0"): 0.20, ("r2_b1_a", "t1"): 0.20, ("r2_b1_a", "t2"): 0.20, ("r2_b1_a", "t3"): 0.20,
            ("r2_b2_a", "t0"): 0.19, ("r2_b2_a", "t1"): 0.19, ("r2_b2_a", "t2"): 0.19, ("r2_b2_a", "t3"): 0.19,
        }
        calls: list[dict[str, object]] = []
        ep_n = {"n": 0}

        def fake_run_evolver(**kwargs):
            tag = kwargs.get("stage_tag") or ""
            quota = kwargs["settings"].candidates
            calls.append({
                "tag": tag,
                "quota": quota,
                "starting": kwargs["starting"].digest if kwargs.get("starting") is not None else None,
                "relay_note": kwargs.get("relay_note") or "",
            })
            if tag == "-r1":
                picks = ["r1_ss", "r1_bad1", "r1_bad2"][:quota]
            elif tag == "-r2-b1":
                picks = ["r2_b1_a"][:quota]
            else:
                picks = ["r2_b2_a"][:quota]
            return {
                "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                            "llm_calls": 2, "answered_calls": 2, "failed_calls": 0, "final_text": "ok"},
                "candidates": [
                    {"name": "abcd"[i], "status": "proposed", "ok": True, "digest": dig,
                     "harness": harnesses[dig], "summary": dig, "proposal": "p" * 100,
                     "agent": asdict(harnesses[dig].agent), "changes": [], "problems": [], "warnings": []}
                    for i, dig in enumerate(picks)
                ],
            }

        def fake_ep(rid, generation, harness, role, name, task, replicate, snapshot, plan_id,
                    first_attempt, *, relay_stage=None):
            ep_n["n"] += 1
            sc = per_task_scores.get((harness.digest, task.id), 0.14)
            return {
                "episode": f"ep:{ep_n['n']}", "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": snapshot.guidance[task.id],
                "status": "finished", "score": sc,
                "predictions": str(self.root / f"ep_auto{ep_n['n']}.npz"), "predictions_digest": "sha",
                "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
                **({"relay_stage": relay_stage} if relay_stage is not None else {}),
            }

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
            patch("ecogym.evolution.loop.expert.guidance", return_value=[]),
            patch(
                "ecogym.evolution.loop.compare_suite",
                side_effect=lambda p, g, m, confidence=0.95, **kw: _fake_decision(
                    delta=float(p[0].candidate[0]) - float(p[0].incumbent[0]), adopted=True,
                    cand_score=float(p[0].candidate[0]), inc_score=float(p[0].incumbent[0]),
                    tasks=self.tasks, confidence=confidence,
                ),
            ),
            patch.object(evo, "_measurement", return_value="m-auto"),
            patch.object(evo, "_episode", side_effect=fake_ep),
            patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view))

        by_tag = {str(c["tag"]): c for c in calls}
        self.assertEqual(by_tag["-r1"]["quota"], 3)
        # Stage 2 MUST keep BOTH beam branches active (1 slot each + 1 carried stepping stone = 3 total)
        self.assertIn("-r2-b1", by_tag)
        self.assertIn("-r2-b2", by_tag)
        self.assertEqual((by_tag["-r2-b1"]["quota"], by_tag["-r2-b2"]["quota"]), (1, 1))
        self.assertEqual(by_tag["-r2-b1"]["starting"], "r1_ss")
        self.assertEqual(by_tag["-r2-b2"]["starting"], "seed")
        # Beam brief passed to Stage 2 branches MUST label r1_ss as stepping stone (NOT 在任主干) and seed as 在任主干
        note_b1 = str(by_tag["-r2-b1"]["relay_note"])
        note_b2 = str(by_tag["-r2-b2"]["relay_note"])
        self.assertIn(
            "`g1r1a`（`r1_ss`，上段踏脚石（待跨批复核））（相对在任 +0.0025，上段 2/4 胜） ← 本分支起点",
            note_b1,
        )
        self.assertIn("`seed`（`seed`，在任主干）（均分 +0.1400）", note_b1)
        self.assertNotIn("`g1r1a`（`r1_ss`，在任主干", note_b1)
        self.assertIn("`seed`（`seed`，在任主干）（均分 +0.1400） ← 本分支起点", note_b2)
        self.assertNotIn("精英分支 #2", note_b2)
        # Relay brief in beam_mode MUST NOT falsely tell Branch 2 (seed) that candidates/ was copied from g1r1a!
        self.assertIn("本阶段束进化分工", note_b2)
        self.assertIn("上段暂行领跑（踏脚石）", note_b2)
        self.assertNotIn("已经初始化为 `g1r1a` 的完整副本", note_b2)
        self.assertNotIn("已经初始化为 `g1r1a` 的完整副本", note_b1)

    def test_reuse_incumbent_safety_fallbacks_early_prune_and_outage_detection(self) -> None:
        config = EvolveConfig(
            suite="synthetic.beam", generations=6, candidates=2, repeats=2,
            concurrency=2, reuse_incumbent=True, early_prune=True,
        )
        run_id = "evo:reuse"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed",
                                                    "guidance": {t.id: "g1" for t in self.tasks}})
            ledger.append(run_id, "round_planned", {"id": "p0", "measurement": "m1"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}-r{rep}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": rep, "guidance": "g1", "status": "finished",
                     "score": 0.20, "predictions": str(self.root / f"g0-{t.id}-r{rep}.npz")}
                    for t in self.tasks for rep in range(2)
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})

        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)
        seed_h = _fake_harness("seed", "seed")
        view = evo.view(run_id)
        snap_ok = SimpleNamespace(until=0, guidance={t.id: "g1" for t in self.tasks})
        snap_diff_guidance = SimpleNamespace(until=1, guidance={t.id: "g2" for t in self.tasks})

        with patch.object(evo, "_evaluation", return_value=object()):
            # Valid reuse at generation 1
            reused = evo._reusable_incumbent_episodes(view, seed_h, snap_ok, "m1", generation=1)
            self.assertIsNotNone(reused)
            assert reused is not None
            self.assertEqual(len(reused[0]), 8)
            self.assertEqual(reused[1], 0)
            self.assertTrue(all(e["reused"] and e["role"] == "incumbent" for e in reused[0]))
            # Refuses mismatched measurement
            self.assertIsNone(evo._reusable_incumbent_episodes(view, seed_h, snap_ok, "m_other", generation=1))
            # Refuses changed expert guidance
            self.assertIsNone(evo._reusable_incumbent_episodes(view, seed_h, snap_diff_guidance, "m1", generation=1))
            # Refuses stale age (> INCUMBENT_REUSE_MAX_AGE_ROUNDS)
            self.assertIsNone(
                evo._reusable_incumbent_episodes(view, seed_h, snap_ok, "m1",
                                                 generation=INCUMBENT_REUSE_MAX_AGE_ROUNDS + 1)
            )
        # Refuses when prediction file cannot be loaded (_evaluation raises OSError)
        with patch.object(evo, "_evaluation", side_effect=OSError("missing npz")):
            self.assertIsNone(evo._reusable_incumbent_episodes(view, seed_h, snap_ok, "m1", generation=1))

        # Early prune works seamlessly with reused_incumbent: dominated cand 'b' skips replicate 1!
        cand_a = _fake_harness("a", "da")
        cand_b = _fake_harness("b", "db")
        ran_slots: list[tuple[str, str | None, str, int]] = []

        def fake_ep_prune(rid, generation, harness, role, name, task, replicate, snapshot, plan_id, first_attempt):
            ran_slots.append((role, name, task.id, replicate))
            sc = 0.25 if name == "a" else 0.10  # 'b' is -0.10 worse on all 4 tasks -> pruned after rep 0!
            return {
                "episode": f"ep:{name}-{task.id}-{replicate}", "task": task.id, "harness": harness.digest,
                "role": role, "candidate": name, "replicate": replicate, "guidance": "g1",
                "status": "finished", "score": sc, "predictions": "p.npz",
            }

        with patch.object(evo, "_evaluation", return_value=object()), \
                patch.object(evo, "_episode", side_effect=fake_ep_prune):
            reused_entries, _ = evo._reusable_incumbent_episodes(view, seed_h, snap_ok, "m1", generation=1)
            jobs = [(seed_h, "incumbent", None), (cand_a, "candidate", "a"), (cand_b, "candidate", "b")]
            entries = evo._episodes(run_id, 1, jobs, snap_ok, "plan-1", reused_incumbent=reused_entries)

        # 0 incumbent eps run; cand 'a' ran 8 eps (rep 0 + 1); cand 'b' ran 4 eps (rep 0) and pruned rep 1!
        self.assertEqual(sum(1 for r, *_ in ran_slots if r == "incumbent"), 0)
        self.assertEqual(sum(1 for _, n, *_ in ran_slots if n == "a"), 8)
        self.assertEqual(sum(1 for _, n, *_ in ran_slots if n == "b"), 4)
        self.assertEqual(sum(1 for e in entries if e.get("status") == "pruned" and e.get("candidate") == "b"), 4)

        # Outage safety: when ALL fresh candidate episodes are infra_failed, reused incumbent MUST NOT mask ServiceDown!
        with (
            patch("ecogym.evolution.loop.resolve", side_effect={"seed": seed_h, "da": cand_a}.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.expert.guidance", return_value=[]),
            patch.object(evo, "_measurement", return_value="m1"),
            patch.object(evo, "_evaluation", return_value=object()),
            patch.object(evo, "_propose", return_value=[{"name": "a", "digest": "da", "harness": cand_a,
                                                         "template_only": False}]),
            patch.object(evo, "_episode", return_value={
                "episode": "ep:fail", "task": "t0", "harness": "da", "role": "candidate", "candidate": "a",
                "replicate": 0, "guidance": "g1", "status": "infra_failed", "upstream_error": "HTTP 503",
            }),
            patch("ecogym.evolution.loop._guidance_digest", return_value="g1"),self.assertRaises(ServiceDown)
        ):
            evo._round(run_id, view, evo.state(view))


class PlaybookAndEfficiencyFixTests(unittest.TestCase):
    def test_playbook_fixes_bf0c_overfit_poisoning_nonsensical_vs_none_and_relay_timeout(self) -> None:
        # 1) 7 positive TRADE_OFF_SPECIALIST (l2h=7/8=87.5%) + 1 LOCAL_TO_HIDDEN_ILLUSION
        #    MUST NOT be poisoned as overfit_trap and MUST NOT emit "vs 负向 无"!
        recs_bf0c = [
            {
                "generation": g, "name": f"c{g}", "label": f"g{g}c{g}", "digest": f"d{g}",
                "verdict": VERDICT_TRADE_OFF_SPECIALIST, "hidden_delta": 0.025, "local_uq_delta": 0.020,
                "adopted": False, "mechanism_tags": ["linear_residual_model"],
                "horizons": {1: 0.020, 6: 0.024, 24: 0.030}, "groups": {"tomato": 0.025, "cucumber": 0.024},
            }
            for g in range(1, 8)
        ] + [
            {
                "generation": 8, "name": "c8", "label": "g8c8", "digest": "d8",
                "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "hidden_delta": -0.008, "local_uq_delta": 0.015,
                "adopted": False, "mechanism_tags": ["linear_residual_model"],
                "horizons": {1: -0.004, 6: -0.008, 24: -0.010}, "groups": {"tomato": -0.006},
            },
            # Contrast: genuine overfit trap (1 illusion, 0 positive tradeoffs, 0/1 l2h)
            {
                "generation": 2, "name": "trap", "label": "g2trap", "digest": "dtrap",
                "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "hidden_delta": -0.012, "local_uq_delta": 0.022,
                "adopted": False, "mechanism_tags": ["profile_anchor_structure"],
                "horizons": {1: -0.010}, "groups": {"tomato": -0.012},
            },
        ]
        pb = build_experience_playbook({"run_id": "evo:bf0c", "incumbent": "seed", "rounds": []},
                                       attribution_records=recs_bf0c)
        by_mech = {e["mechanism_id"]: e for e in pb["entries"]}
        lin = by_mech["linear_residual_model"]
        self.assertEqual(lin["status"], "contested")
        self.assertEqual(lin["category"], "regime_boundary")
        self.assertNotIn("vs 负向 无", lin["condition"])
        self.assertNotIn("正向 无 vs", lin["condition"])
        # Genuine overfit trap is STILL caught!
        trap = by_mech["profile_anchor_structure"]
        self.assertEqual(trap["status"], "refuted")
        self.assertEqual(trap["category"], "overfit_trap")

        # G1->G2 boundary case (bf0c G1): 1 positive trade-off (+0.0213) + 1 illusion (-0.0552), l2h=1/2
        # MUST NOT prematurely poison Ridge as overfit_trap entering G2!
        recs_g1 = [
            {
                "generation": 1, "name": "a", "label": "g1a", "digest": "dg1a",
                "verdict": VERDICT_TRADE_OFF_SPECIALIST, "hidden_delta": 0.0213, "local_uq_delta": 0.225,
                "adopted": False, "mechanism_tags": ["linear_residual_model"],
                "horizons": {1: 0.02, 6: 0.02, 24: 0.02}, "groups": {"tomato": 0.02},
            },
            {
                "generation": 1, "name": "d", "label": "g1d", "digest": "dg1d",
                "verdict": VERDICT_LOCAL_TO_HIDDEN_ILLUSION, "hidden_delta": -0.0552, "local_uq_delta": 0.225,
                "adopted": False, "mechanism_tags": ["linear_residual_model"],
                "horizons": {1: -0.05, 6: -0.05, 24: -0.05}, "groups": {"tomato": -0.05},
            },
        ]
        pb_g1 = build_experience_playbook({"run_id": "evo:g1", "incumbent": "seed", "rounds": []},
                                          attribution_records=recs_g1)
        lin_g1 = {e["mechanism_id"]: e for e in pb_g1["entries"]}["linear_residual_model"]
        self.assertEqual(lin_g1["status"], "contested")
        self.assertEqual(lin_g1["category"], "regime_boundary")

        # Operator schedule: G1 seed-start and fast-track rounds NEVER waste names[2:] on guardrail-only prose edits
        from ecogym.evolution.pareto import operator_schedule_section

        op_g1 = operator_schedule_section(["a", "b", "c", "d"], generation=1, is_seed_start=True)
        self.assertNotIn("精简消融或护栏加固", op_g1)
        self.assertIn("切勿保留 0 分模板只做文档护栏", op_g1)
        op_ft = operator_schedule_section(["a", "b", "c", "d"], generation=2, fast_track_active=True)
        self.assertNotIn("精简消融或护栏加固", op_ft)
        self.assertIn("仅修改 `template/`", op_ft)
        op_std = operator_schedule_section(["a", "b", "c", "d"], generation=2, fast_track_active=False)
        self.assertEqual(op_std.count("精简消融或护栏加固"), 1)  # at most 1 slot, never eating c & d both!

        # 2) candidate_judge_timeout_info catches timeouts in relay_stages episodes
        relay_round = {
            "episodes": [],
            "relay_stages": [{
                "stage": 1,
                "episodes": [
                    {"role": "candidate", "candidate": "r1a", "harness": "d_r1a",
                     "task": "t0", "score_status": "fit_timeout"},
                    {"role": "candidate", "candidate": "r1a", "harness": "d_r1a", "task": "t1", "score_status": "ok"},
                ],
            }],
        }
        cand = {
            "name": "r1a", "digest": "d_r1a", "status": "not_adopted",
            "decision": {"adopted": False, "tasks": [{"task": "t0", "delta": -0.30}, {"task": "t1", "delta": 0.02}]},
        }
        contaminated, jto, total = candidate_judge_timeout_info(relay_round, cand)
        self.assertTrue(contaminated)
        self.assertEqual((jto, total), (1, 2))

    def test_screen_templates_local_limit_cap_and_fast_track_forfeit_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = resolve_harness("seed")
            cand_dir = root / "work" / "candidates" / "a"
            shutil.copytree(inc.root, cand_dir)
            (root / "work" / "proposals").mkdir(parents=True)
            (root / "work" / "proposals" / "a.md").write_text(
                "# 候选 a\n\n" + "修改模板预测器并测试。" * 20 + "\n", encoding="utf-8"
            )
            tpl_path = cand_dir / "template" / "predictor.py"
            tpl_path.write_text(tpl_path.read_text(encoding="utf-8") + "\n# TEST_EDIT = 1\n", encoding="utf-8")
            # Substantive instructions.md edit (>15 lines) routes to paired stochastic co-evolution with advisory
            inst_path = cand_dir / "instructions.md"
            old_inst = inst_path.read_text(encoding="utf-8")
            extra_lines = "\n".join(f"- Substantive co-evolution workflow step {i}" for i in range(18))
            inst_path.write_text(old_inst + "\n" + extra_lines + "\n", encoding="utf-8")

            bench = SimpleNamespace(digest="b0", task=SimpleNamespace(id="t0"))
            seen_limits: list[Limits] = []

            def fake_judge(b, program, stage, runtime, limits, cancel=None):
                seen_limits.append(limits)
                return {"status": "ok", "score": 0.25, "fit_seconds": 0.5, "seconds": 1.0,
                        "coverage": 1.0, "origins": 10, "errors": [], "stderr": "", "cells": []}, None

            tools = EvolverTools(
                root=root, incumbent=inc, names=("a",), tag="t", smoke=bench, others=(),
                runtime=SimpleNamespace(),
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                forbidden=(), deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2, fast_track_active=True,
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res = tools.check_candidate("a")

            self.assertTrue(res["ok"], res)
            self.assertFalse(res.get("template_only"))
            self.assertFalse(res.get("trivial_doc_edit"))
            self.assertTrue(seen_limits)
            for lim in seen_limits:
                self.assertLessEqual(lim.total_seconds, SCREEN_TASK_TOTAL_SECONDS)
                self.assertLessEqual(lim.fit_seconds, SCREEN_TASK_FIT_SECONDS)
                self.assertLessEqual(lim.forecast_seconds, SCREEN_TASK_FORECAST_SECONDS)
            self.assertTrue(any("协同进化路由提示" in w for w in res.get("warnings", [])), res)

    def test_evidence_materialization_cap_and_ensemble_pairwise_cap(self) -> None:
        # 1) Evidence materialization cap: 10 episodes across 5 rounds with cap=4 only extracts 4 tarballs
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            rounds = []
            with Ledger(lp) as ledger:
                for g in range(5):
                    eps = []
                    for i in range(2):
                        ep_id = f"ep:g{g}-{i}"
                        h_dig = "h_inc" if g == 4 and i == 0 else f"h_g{g}_{i}"
                        ledger.append(ep_id, "episode_started", {
                            "task_id": f"t{i}", "harness": {"digest": h_dig}, "model": "m",
                            "minutes": 10, "tokens": 1000,
                        })
                        ledger.append(
                            ep_id, "episode_finished",
                            {"status": "finished", "trajectory": {"dir": str(root)}},
                        )
                        eps.append({"episode": ep_id, "task": f"t{i}", "harness": h_dig, "role": "candidate",
                                    "candidate": "a", "status": "finished", "score": 0.1 + 0.01 * g})
                    rounds.append({"generation": g, "finished": True, "incumbent": "seed",
                                   "incumbent_after": "h_inc", "episodes": eps, "candidates": [], "notes": []})
                view = {"run_id": "evo:cap", "incumbent": "h_inc", "seed": {"digest": "seed", "name": "seed"},
                        "config": {"local_selection": "walk_forward/1"}, "rounds": rounds, "notes": [], "questions": []}
                sub_calls: list[str] = []
                with (
                    patch("ecogym.evolution.evidence.MAX_MATERIALIZED_EPISODES", 4),
                    patch(
                        "ecogym.evolution.evidence.submission_files",
                        side_effect=lambda t, s: sub_calls.append("x") or {},
                    ),
                    patch("ecogym.evolution.evidence.transcript", return_value=""),
                ):
                    write_evidence(root / "out", ledger=ledger, view=view, tasks=["t0", "t1"], names={}, prior=[])
            self.assertEqual(len(sub_calls), 4)
            # Every episode still got its lightweight summary.md
            self.assertEqual(len(list((root / "out" / "episodes").glob("*/summary.md"))), 10)

        # 2) Ensemble pairwise cap: 20 distinct versions cap pairwise comparisons to <= 16*15/2 = 120
        stage = SimpleNamespace(
            name="model_selection",
            cells=(SimpleNamespace(key="y@1"),),
            weights=np.array([1.0]),
            observed=np.ones((1, 10)),
            baseline=np.zeros((1, 10)),
            blocks=np.zeros(10, dtype=int),
            scales=np.array([1.0]),
            time=np.arange(10),
        )
        rng = np.random.default_rng(7)
        evals_by_path: dict[str, Evaluation] = {}
        rounds_e = []
        for idx in range(20):
            dig = f"ver_{idx:02d}"
            path = f"/fake/{dig}.npz"
            pred = np.ones((1, 10)) - rng.normal(0.0, 0.05 + 0.01 * idx, size=(1, 10))
            evals_by_path[path] = Evaluation(Genome(dig), stage, pred, np.zeros(1, dtype=int))
            rounds_e.append({
                "generation": idx, "finished": True, "incumbent": "ver_00", "incumbent_after": "ver_00",
                "candidates": [{"name": "a", "digest": dig}],
                "episodes": [{
                    "episode": f"ep:{dig}", "task": "t0", "harness": dig, "role": "candidate",
                    "candidate": "a", "status": "finished", "score": 0.2, "predictions": path,
                }],
            })
        view_e = {"incumbent": "ver_00", "seed": {"digest": "seed_0"}, "rounds": rounds_e}
        bench_e = SimpleNamespace(stage=lambda _: stage)
        with patch("ecogym.evolution.ensemble.load_predictions",
                   side_effect=lambda p, *args, **kwargs: evals_by_path[str(p)]):
            div = version_diversity(view_e, lambda _: bench_e, incumbent="ver_00")
        self.assertLessEqual(len(div["pairwise"]), MAX_PAIRWISE_VERSIONS * (MAX_PAIRWISE_VERSIONS - 1) // 2)
        self.assertEqual(len(div["pairwise"]), 120)

    def test_runner_follow_up_strong_template_zero_eval_guard(self) -> None:
        now = clock.now()
        tools = SimpleNamespace(
            start={"healthy": True, "local": {"score": 0.16}},
            evaluations=0, fresh_evaluations=0, submissions=[], notes=[],
            selection_policy="walk_forward/1",
            best_local=lambda: None, final=lambda: None, scored_text=lambda: "起始模板",
        )
        # Spent 65% of 45m (left = 35% = 945s) with 0 evals and 0 subs on strong template -> STOP (None)!
        stuck_deadline = now + (1.0 - STRONG_START_STUCK_ELAPSED_SHARE - 0.05) * 45 * 60
        ask_stuck = _follow_up(tools, deadline=stuck_deadline, minutes=45.0)
        self.assertIsNone(ask_stuck(1, "Still exploring via bash."))
        # Only spent 10% (left = 90%) -> still nudges to evaluate!
        ask_early = _follow_up(tools, deadline=now + 0.90 * 45 * 60, minutes=45.0)
        self.assertIsNotNone(ask_early(1, "Still exploring via bash."))

    def test_client_js_beam_preset_and_reuse_incumbent_episode_estimate(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        client_js = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        script = r"""
const fs = require("fs"), vm = require("vm"), assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const localStorage = {
  getItem: (k) => storage.get(k) ?? null,
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
let stateIdx = 0, states = [];
const resetHooks = () => { stateIdx = 0; states = []; };
const rerender = () => { stateIdx = 0; };
const React = {
  Fragment: Symbol("F"), Component: class {},
  createElement: (type, props, ...children) => ({ type, props: props || {}, children: children.flat() }),
  useState: (init) => {
    const i = stateIdx++;
    if (!(i in states)) states[i] = typeof init === "function" ? init() : init;
    return [states[i], (v) => { states[i] = typeof v === "function" ? v(states[i]) : v; }];
  },
  useEffect: () => {}, useMemo: (fn) => fn(), useRef: (v) => ({ current: v }), useCallback: (fn) => fn,
};
let loadedDef = null;
const apiCalls = [];
const sandbox = {
  window: {
    __ModuleLoader__: { load: (d) => { loadedDef = d; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage,
  },
  document: {
    hidden: false,
    createElement: () => ({
      style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "",
    }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null,
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URLSearchParams,
  fetch: async (url, opts) => {
    apiCalls.push({ url, opts });
    return {
      ok: true, status: 201, headers: { get: () => "application/json" },
      json: async () => ({ run_id: "evo:b" }), text: async () => "{\"run_id\":\"evo:b\"}",
    };
  },
  console, setTimeout, clearTimeout, setInterval, clearInterval,
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox; sandbox.self = sandbox.window;
const patched = src.replace(
  "return module.exports;",
  "exports.__test = { NewEvolutionForm, ConfigCard, SAVED }; return module.exports;",
);
vm.runInNewContext(patched, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;
const renderText = (n) => {
  if (n == null || typeof n === "boolean") return "";
  if (typeof n === "string" || typeof n === "number") return String(n);
  if (Array.isArray(n)) return n.map(renderText).join("");
  if (typeof n.type === "function") return renderText(n.type({ ...n.props, children: n.children }));
  return (n.children || []).map(renderText).join("");
};
const findAll = (n, pred, out = []) => {
  if (!n || typeof n !== "object") return out;
  if (Array.isArray(n)) { n.forEach((x) => findAll(x, pred, out)); return out; }
  if (pred(n)) out.push(n);
  if (typeof n.type === "function") return findAll(n.type({ ...n.props, children: n.children }), pred, out);
  (n.children || []).forEach((x) => findAll(x, pred, out));
  return out;
};
const catalog = {
  suites: [{
    id: "s8", title: "S8", train: ["t0","t1","t2","t3","t4","t5","t6","t7"],
    holdout_tasks: 2, repeats: 2, recommended: true,
    gates: { test: "signed_rank", min_delta: 0.005, confidence: 0.95, task_cap: 0.03 },
  }],
  evolve_defaults: {
    harness: "seed", generations: 3, candidates: 2, repeats: 2, minutes: 45, tokens: 5000000, model: null,
    evolver_minutes: 60, evolver_tokens: 6000000, evolver_model: "deepseek-v4-pro", evolver_models: [],
    concurrency: 4, retries: 1, outage_minutes: 120, auto_resume: true, check_adoptions: false,
    method_research: "autonomous", local_selection: "walk_forward/1", template_fast_track: false,
    auto_fast_track: true, early_prune: true, beam_width: 1, reuse_incumbent: false, use_prior_runs: false,
    relay_stages: 1, relay_batch: 0, relay_candidates: 0,
  },
  models: { providers: [] },
};
(async () => {
  resetHooks();
  let tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  const presetBtn = findAll(tree, (n) => n.type === "button" && renderText(n).includes("高效 Top-2 束进化"))[0];
  assert(presetBtn, "Expected Top-2 beam preset button");
  presetBtn.props.onClick();
  rerender();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  const txt = renderText(tree);
  // 8 tasks * 2 repeats = 16 (G0) + 3 gens * (2 cands * 8 * 2 = 32) = 112 total, <= 32 per gen!
  assert(txt.includes("最多 112 个回合（每代固定 ≤ 32 回合，已复用在任，Top-2 束宽"), txt);
  assert(txt.includes("5 次评审轮次"), txt);  // G1: 1 + G2: 2 + G3: 2 = 5 beam sessions
  assert(txt.includes("~/.dsh/profiles/web/cordis.patch.yml"), txt);
  assert(!txt.includes("~/.dsh/config.yaml"), txt);
  await tree.props.onSubmit({ preventDefault: () => {} });
  const sent = JSON.parse(apiCalls[0].opts.body);
  assert.strictEqual(sent.beam_width, 2);
  assert.strictEqual(sent.reuse_incumbent, true);
  assert.strictEqual(sent.early_prune, true);
  assert.strictEqual(sent.relay_stages, 1);

  // ConfigCard renders active Top-K frontier elites; roundSummary distinguishes actual vs reused/pruned episodes
  const cfgTree = exp.ConfigCard({
    view: {
      config: { ...catalog.evolve_defaults, beam_width: 2, reuse_incumbent: true },
      suite: catalog.suites[0],
      gates: catalog.suites[0].gates,
      frontier: [
        { digest: "aaa111222333", label: "g2a", score: 0.215 },
        { digest: "bbb444555666", label: "g2b", score: 0.212 },
      ],
    },
    catalog,
  });
  const cfgTxt = renderText(cfgTree);
  assert(cfgTxt.includes("Top-2 固定宽度精英束（当前活跃：g2a +0.215、g2b +0.212）"), cfgTxt);

  const rsTxt = exp.roundLine(
    { config: catalog.evolve_defaults },
    {
      generation: 2, incumbent: "aaa111222333", finished: true, adopted: "a",
      candidates: [{
        name: "a", status: "adopted", decision: { adopted: true, delta: 0.02, tasks: [{ delta: 0.02 }] },
      }],
      frontier: [{ digest: "aaa", label: "g2a" }, { digest: "bbb", label: "g2b" }],
      episodes: [
        { role: "incumbent", reused: true, status: "finished" },
        { role: "incumbent", reused: true, status: "finished" },
        { role: "candidate", candidate: "a", status: "finished" },
        { role: "candidate", candidate: "b", status: "pruned" },
      ],
    },
    1,
    catalog,
  );
  assert(rsTxt.includes("1 个实跑回合（复用在任 2、早剪 1）"), rsTxt);
  assert(rsTxt.includes("Top-2 精英束"), rsTxt);
  process.exit(0);
})();
"""
        patched_script = script.replace(
            "exports.__test = { NewEvolutionForm, ConfigCard, SAVED };",
            "exports.__test = { NewEvolutionForm, ConfigCard, roundLine, SAVED };",
        )
        done = subprocess.run([node, "-e", patched_script, str(client_js)], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, msg=f"stderr:\n{done.stderr}\nstdout:\n{done.stdout}")


class BeamRobustnessFastTrackAndAccountingTests(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.ledger_path = self.root / "ledger.sqlite3"
        self.tasks = [_fake_task(f"t{i}", "dsA" if i < 2 else "dsB") for i in range(4)]
        self.suite = SimpleNamespace(
            id="synthetic.beam2",
            title="Synthetic Beam 2",
            train=[t.id for t in self.tasks],
            holdout=[],
            digest="suite-beam2",
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
            tasks=lambda _: list(self.tasks),
        )

    def _init_run(self, run_id: str, config: EvolveConfig) -> None:
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "evolve_started", {
                "config": config.to_dict(),
                "suite": {"id": self.suite.id, "train": list(self.suite.train), "digest": self.suite.digest},
                "seed": {"digest": "seed", "behavior": "beh:seed", "name": "seed"},
            })

    def test_partial_branch_failure_preserves_survivor_and_archives_parent(self) -> None:
        config = EvolveConfig(suite="synthetic.beam2", generations=2, candidates=2, repeats=1,
                              concurrency=2, beam_width=2, reuse_incumbent=True)
        run_id = "evo:partial"
        self._init_run(run_id, config)
        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        inc = _fake_harness("g1a", "d_inc")
        elite = _fake_harness("g1b", "d_elite")
        child = _fake_harness("g2a", "d_child")
        harnesses = {"seed": _fake_harness("seed", "seed"), "d_inc": inc, "d_elite": elite, "d_child": child}
        seen_archived: dict[str, list[str]] = {}

        def fake_session(rid, generation, incumbent, view, snapshot, **kwargs):
            tag = kwargs.get("stage_tag") or ""
            seen_archived[tag] = sorted((kwargs.get("extra_archived") or {}).keys())
            if tag == "-b2":
                raise RuntimeError("branch 2 transient crash")
            return {
                "session": {"status": "finished", "seconds": 3.0, "tokens": 500, "metered_tokens": 250,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "ok"},
                "candidates": [{
                    "name": "a", "status": "proposed", "ok": True, "digest": "d_child", "harness": child,
                    "summary": "child", "proposal": "p" * 80, "agent": asdict(child.agent),
                    "changes": [], "problems": [], "warnings": [],
                }],
            }

        state = SimpleNamespace(
            generation=2, incumbent="d_inc", tried={"beh:seed", "beh:d_inc", "beh:d_elite"},
            frontier=(
                {"digest": "d_inc", "behavior": "beh:d_inc", "label": "g1a", "score": 0.18},
                {"digest": "d_elite", "behavior": "beh:d_elite", "label": "g1b", "score": 0.178},
            ),
        )
        snap = SimpleNamespace(until=0, guidance={t.id: None for t in self.tasks})
        view = evo.view(run_id)
        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch.object(evo, "_run_evolver_session", side_effect=fake_session),
        ):
            found = evo._propose(run_id, 2, inc, view, state, snap)

        # Surviving branch 1 candidate was preserved despite branch 2 crashing!
        self.assertEqual([c["digest"] for c in found], ["d_child"])
        # Branch 2 received its OWN parent label ('g1b') in extra_archived so seed_base_label is never dropped!
        self.assertIn("g1b", seen_archived["-b2"])

        # Cancelled must ALWAYS propagate immediately (never swallowed by partial-branch guard)
        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch.object(evo, "_run_evolver_session", side_effect=Cancelled("user stop")),
            self.assertRaises(Cancelled),
        ):
            evo._propose(run_id, 2, inc, view, state, snap)

    def test_beam_branch2_fast_track_transplant_stays_template_only(self) -> None:
        seed = resolve_harness("seed")
        # Build two real harnesses with DIFFERENT instructions.md and DIFFERENT template/predictor.py
        inc_dir = self.root / "h_inc"
        fork(seed, inc_dir)
        (inc_dir / "instructions.md").write_text("# INCUMBENT INSTRUCTIONS v1\n", encoding="utf-8")
        (inc_dir / "template" / "predictor.py").write_text(
            (seed.root / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# INC_MODEL = 1\n",
            encoding="utf-8",
        )
        inc_h = Harness.load(inc_dir)

        elite_dir = self.root / "h_elite"
        fork(seed, elite_dir)
        (elite_dir / "instructions.md").write_text("# ELITE2 DIFFERENT INSTRUCTIONS\n", encoding="utf-8")
        (elite_dir / "template" / "predictor.py").write_text(
            (seed.root / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# ELITE2_MODEL = 2\n",
            encoding="utf-8",
        )
        elite_h = Harness.load(elite_dir)

        # Transplant elite_h's template onto inc_h's non-template shell (as run_evolver now does in fast_track mode)
        work = self.root / "ev" / "work"
        cand_dir = work / "candidates" / "a"
        _transplant_template(inc_h, elite_h, cand_dir)
        (work / "proposals").mkdir(parents=True, exist_ok=True)
        (work / "proposals" / "a.md").write_text("# 候选 a\n\n" + "基于精英分支2改进模板。" * 15, encoding="utf-8")
        # Branch 2 evolver edits ONLY template/predictor.py
        (cand_dir / "template" / "predictor.py").write_text(
            (cand_dir / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# BRANCH2_IMPROVED = 3\n",
            encoding="utf-8",
        )
        self.assertEqual((cand_dir / "instructions.md").read_text(encoding="utf-8"), "# INCUMBENT INSTRUCTIONS v1\n")

        bench = SimpleNamespace(digest="b0", task=SimpleNamespace(id="t0"))
        tools = EvolverTools(
            root=self.root / "ev", incumbent=inc_h, names=("a",), tag="t", smoke=bench, others=(),
            runtime=SimpleNamespace(),
            limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
            forbidden=(), deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
            generation=2, fast_track_active=True,
        )
        with patch(
            "ecogym.evolution.evolver.judge_program",
            return_value=({"status": "ok", "score": 0.25, "fit_seconds": 0.2, "seconds": 0.5,
                           "coverage": 1.0, "origins": 10, "errors": [], "stderr": "", "cells": []}, None),
        ):
            res = tools.check_candidate("a")
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["template_only"], res)
        self.assertFalse(any("放弃 2 分钟模板直评快速通道" in w for w in res.get("warnings", [])), res)

    def test_reused_and_pruned_accounting_and_crash_resume_dedup(self) -> None:
        config = EvolveConfig(suite="synthetic.beam2", generations=2, candidates=2, repeats=2,
                              concurrency=2, beam_width=2, reuse_incumbent=True, early_prune=True)
        run_id = "evo:acct"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            # Record Gen 0 baseline episode + Gen 1 reusing it + pruning cand b + crash-retry on beam_branch=1
            ledger.append("ep:g0-t0", "episode_started", {
                "task_id": "t0", "harness": {"digest": "seed"}, "model": "m", "minutes": 10, "tokens": 1000,
                "start": {"healthy": True},
            })
            ledger.append("ep:g0-t0", "episode_finished", {"status": "finished", "trajectory": {"dir": str(self.root)}})
            ledger.append("ep:g0-t0", "episode_scored", {
                "status": "ok", "score": 0.20, "start": True, "cells": [{"cell": "y@1", "skill": 0.20}],
            })
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [{
                    "episode": "ep:g0-t0", "task": "t0", "harness": "seed", "role": "incumbent", "candidate": None,
                    "replicate": 0, "status": "finished", "score": 0.20, "tokens": 1000, "metered_tokens": 500,
                    "predictions": "/fake/g0.npz",
                }],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
            ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed"})
            # Branch 1 failed on first attempt, then succeeded on resume along with branch 2!
            ledger.append(run_id, "evolver_finished", {
                "generation": 1, "beam_branch": 1, "status": "error", "tokens": 200, "metered_tokens": 100,
                "candidates": [], "final_text": "err",
            })
            ledger.append(run_id, "evolver_finished", {
                "generation": 1, "beam_branch": 1, "status": "finished", "tokens": 400, "metered_tokens": 200,
                "candidates": [{"name": "a", "status": "proposed"}], "final_text": "ok1",
            })
            ledger.append(run_id, "evolver_finished", {
                "generation": 1, "beam_branch": 2, "status": "finished", "tokens": 400, "metered_tokens": 200,
                "candidates": [{"name": "b", "status": "proposed"}], "final_text": "ok2",
            })
            ledger.append(run_id, "episodes_finished", {
                "generation": 1, "incumbent_reused": True,
                "episodes": [
                    {"episode": "ep:g0-t0", "task": "t0", "harness": "seed", "role": "incumbent", "candidate": None,
                     "replicate": 0, "status": "finished", "score": 0.20, "tokens": 1000, "metered_tokens": 500,
                     "predictions": "/fake/g0.npz", "reused": True, "reused_from_generation": 0},
                    {"episode": "ep:g1-a-0", "task": "t0", "harness": "da", "role": "candidate", "candidate": "a",
                     "replicate": 0, "status": "finished", "score": 0.22, "tokens": 900, "metered_tokens": 450,
                     "predictions": "/fake/g1a.npz"},
                    {"episode": None, "task": "t0", "harness": "db", "role": "candidate", "candidate": "b",
                     "replicate": 1, "status": "pruned"},
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 1, "incumbent": "seed", "outcome": "kept"})
            view = fold(ledger.events(run_id))

            # 1) fold.summary: excludes reused and pruned episodes; no token double-counting!
            s = summary(view)
            self.assertEqual(s["episodes"], 2)  # ep:g0-t0 + ep:g1-a-0 (NOT 4!)
            # tokens = 1000 (g0) + 900 (g1-a) + 200+400+400 (all 3 evolver attempts) = 2900 (NOT 3900!)
            self.assertEqual(s["tokens"], 2900)
            self.assertEqual(s["metered_tokens"], 1450)

            # 2) round_sessions keeps ONLY the 2 latest beam branches (not errored attempt); evolver_sessions keeps 3
            self.assertEqual(len(round_sessions(view["rounds"][1])), 2)
            self.assertEqual([ev["status"] for ev in round_sessions(view["rounds"][1])], ["finished", "finished"])
            self.assertEqual(len(evolver_sessions(view)), 3)

            # 3) evidence overview & contrasts & write_evidence never duplicate reused ep:g0-t0
            rec = {"ep:g0-t0": {"start": {"healthy": True}, "scored": {"status": "ok", "score": 0.20, "start": True,
                                                                       "cells": [{"cell": "y@1", "skill": 0.20}]}}}
            ov = overview(view, rec, ["t0"], {"seed": "seed"})
            self.assertIn("+0.200 (1)", ov)
            self.assertNotIn("+0.200 (2)", ov)
            self.assertEqual(contrast_pairs(view, rec), [])

            # 4) ensemble_scores does NOT form a fake 2-member self-ensemble from 1 episode + 1 reused copy!
            stage = SimpleNamespace(
                name="model_selection", cells=(SimpleNamespace(key="y@1"),), weights=np.array([1.0]),
                observed=np.ones((1, 4)), baseline=np.zeros((1, 4)), blocks=np.zeros(4, dtype=int),
                scales=np.array([1.0]), time=np.arange(4),
            )
            ev_obj = Evaluation(Genome("seed"), stage, np.full((1, 4), 0.5), np.zeros(1, dtype=int))
            bench_e = SimpleNamespace(stage=lambda _: stage)
            with patch("ecogym.evolution.ensemble.load_predictions", return_value=ev_obj):
                ens = ensemble_scores(view, lambda _: bench_e)
            self.assertNotIn("seed", ens)

            # 5) write_evidence keeps original Gen 0 role for reused ep:g0-t0
            out_dir = self.root / "ev_out"
            with (
                patch("ecogym.evolution.evidence.submission_files", return_value={}),
                patch("ecogym.evolution.evidence.transcript", return_value=""),
            ):
                write_evidence(out_dir, ledger=ledger, view=view, tasks=["t0"], names={"seed": "seed"}, prior=[])
            g0_summary = (out_dir / "episodes" / "ep-g0-t0" / "summary.md").read_text(encoding="utf-8")
            self.assertIn("第 0 代，在任", g0_summary)
            self.assertNotIn("第 1 代，在任", g0_summary)

    def test_crash_resume_mid_round_with_reuse_incumbent(self) -> None:
        config = EvolveConfig(suite="synthetic.beam2", generations=2, candidates=1, repeats=1,
                              concurrency=2, beam_width=2, reuse_incumbent=True)
        run_id = "evo:resumereuse"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed",
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {"id": "p0", "measurement": "m-rr"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                     "score": 0.15, "predictions": str(self.root / f"g0-{t.id}.npz")}
                    for t in self.tasks
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
            # Gen 1 crashed AFTER round_planned and AFTER finishing 2 of 4 candidate episodes (t0, t1)!
            plan_id = "p1-interrupted"
            ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed", "expert_until": 0,
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {
                "schema": "ecogym.round-plan/1", "id": plan_id, "generation": 1, "incumbent": "seed",
                "measurement": "m-rr", "expert_until": 0, "guidance": {t.id: None for t in self.tasks},
                "candidates": [{"name": "a", "digest": "d_a"}], "fast_track": False,
            })
            for tid in ("t0", "t1"):
                ep_id = f"ep:g1-{tid}"
                ledger.append(ep_id, "episode_started", {
                    "task_id": tid, "harness": {"digest": "d_a"}, "model": "m", "minutes": 10, "tokens": 1000,
                    "context": {"evolution": run_id, "generation": 1, "round_plan": plan_id, "role": "candidate",
                                "candidate": "a", "replicate": 0, "guidance": None, "attempt": 0},
                })
                ledger.append(ep_id, "episode_finished", {"status": "finished", "seconds": 1.0, "tokens": 100,
                                                          "trajectory": {"dir": str(self.root)}})
                ledger.append(ep_id, "episode_scored", {
                    "status": "ok", "score": 0.20, "predictions": str(self.root / f"g1-{tid}.npz"),
                    "predictions_digest": "sha", "stage": "model_selection",
                })

        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)
        harnesses = {"seed": _fake_harness("seed", "seed"), "d_a": _fake_harness("a", "d_a")}
        ran: list[tuple[str, str]] = []

        def fake_ep(rid, generation, harness, role, name, task, replicate, snapshot, pid, first_attempt):
            ran.append((role, task.id))
            return {
                "episode": f"ep:g1-{task.id}", "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": None, "status": "finished",
                "score": 0.20, "predictions": str(self.root / f"g1-{task.id}.npz"),
            }

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.compare_suite",
                  side_effect=lambda p, g, m, confidence=0.95, **kw: _fake_decision(
                      delta=0.05, adopted=True, cand_score=0.20, inc_score=0.15,
                      tasks=self.tasks, confidence=confidence)),
            patch.object(evo, "_measurement", return_value="m-rr"),
            patch.object(evo, "_episode", side_effect=fake_ep),
            patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view))

        # Only the 2 unfinished candidate tasks (t2, t3) ran; 0 incumbent episodes ran; t0/t1 were recovered!
        self.assertEqual(sorted(ran), [("candidate", "t2"), ("candidate", "t3")])
        final_view = evo.view(run_id)
        self.assertEqual(final_view["incumbent"], "d_a")
        self.assertEqual(final_view["rounds"][-1]["outcome"], "adopted")
        self.assertEqual(len(final_view["rounds"][-1]["episodes"]), 8)  # 4 reused incumbent + 4 candidate
        self.assertEqual(sum(1 for e in final_view["rounds"][-1]["episodes"] if e.get("reused")), 4)

    def test_round_planned_propagates_and_clears_incumbent_reused_on_env_change_resume(self) -> None:
        config = EvolveConfig(suite="synthetic.beam2", generations=2, candidates=1, repeats=1,
                              concurrency=2, reuse_incumbent=True)
        run_id = "evo:envreuse"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed",
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {"id": "p0", "measurement": "m-old"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                     "score": 0.15, "predictions": str(self.root / f"g0-{t.id}.npz")}
                    for t in self.tasks
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
            # Interrupted Gen 1 had incumbent_reused=True under old measurement "m-old"
            ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed", "expert_until": 0,
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {
                "schema": "ecogym.round-plan/1", "id": "p1-old", "generation": 1, "incumbent": "seed",
                "measurement": "m-old", "expert_until": 0, "guidance": {t.id: None for t in self.tasks},
                "candidates": [{"name": "a", "digest": "d_a"}], "fast_track": False, "incumbent_reused": True,
            })

        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)
        harnesses = {"seed": _fake_harness("seed", "seed"), "d_a": _fake_harness("a", "d_a")}
        seen_live_plan: list[dict] = []
        ran_roles: list[str] = []

        def fake_ep(rid, generation, harness, role, name, task, replicate, snapshot, pid, first_attempt):
            if not seen_live_plan:
                seen_live_plan.append(dict(evo.view(rid)["rounds"][-1]["plan"]))
            ran_roles.append(role)
            return {
                "episode": f"ep:g1-{role}-{task.id}", "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": None, "status": "finished",
                "score": 0.20 if role == "candidate" else 0.15,
                "predictions": str(self.root / f"g1-{role}-{task.id}.npz"),
            }

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.compare_suite",
                  side_effect=lambda p, g, m, confidence=0.95, **kw: _fake_decision(
                      delta=0.05, adopted=True, cand_score=0.20, inc_score=0.15,
                      tasks=self.tasks, confidence=confidence)),
            patch.object(evo, "_measurement", return_value="m-new"),  # environment changed!
            patch.object(evo, "_episode", side_effect=fake_ep),
            patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view))

        # Because measurement changed from m-old -> m-new, G0 incumbent is NOT reusable:
        # replacement plan clears incumbent_reused BEFORE episodes run and runs fresh incumbent episodes!
        self.assertTrue(seen_live_plan)
        self.assertFalse(seen_live_plan[0].get("incumbent_reused"))
        self.assertEqual(seen_live_plan[0].get("measurement"), "m-new")
        self.assertEqual(ran_roles.count("incumbent"), 4)
        self.assertEqual(ran_roles.count("candidate"), 4)

    def test_same_measurement_resume_reconciles_incumbent_reused_before_episodes(self) -> None:
        # Case 1: Original plan had incumbent_reused=True, but Gen 0 .npz vanished before same-measurement resume ->
        # round_started MUST clear round["incumbent_reused"] to False BEFORE episodes start, and run fresh incumbent!
        config = EvolveConfig(suite="synthetic.beam2", generations=2, candidates=1, repeats=1,
                              concurrency=2, reuse_incumbent=True)
        run_id = "evo:same-res-drop"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed",
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {"id": "p0", "measurement": "m-same"})
            ledger.append(run_id, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                     "score": 0.15, "predictions": str(self.root / f"missing-{t.id}.npz")}
                    for t in self.tasks
                ],
            })
            ledger.append(run_id, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
            ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed", "expert_until": 0,
                                                    "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id, "round_planned", {
                "schema": "ecogym.round-plan/1", "id": "p1-same", "generation": 1, "incumbent": "seed",
                "measurement": "m-same", "expert_until": 0, "guidance": {t.id: None for t in self.tasks},
                "candidates": [{"name": "a", "digest": "d_a"}], "fast_track": False, "incumbent_reused": True,
            })

        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)
        harnesses = {"seed": _fake_harness("seed", "seed"), "d_a": _fake_harness("a", "d_a")}
        seen_live_flag: list[bool | None] = []
        ran_roles: list[str] = []

        def eval_missing_g0(entry):
            if "missing-" in str(entry.get("predictions") or ""):
                raise OSError("deleted npz")
            return entry["score"]

        def fake_ep(rid, generation, harness, role, name, task, replicate, snapshot, pid, first_attempt):
            if not seen_live_flag:
                seen_live_flag.append(evo.view(rid)["rounds"][-1].get("incumbent_reused"))
            ran_roles.append(role)
            return {
                "episode": f"ep:g1-{role}-{task.id}", "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": None, "status": "finished",
                "score": 0.20 if role == "candidate" else 0.15,
                "predictions": str(self.root / f"fresh-{role}-{task.id}.npz"),
            }

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.compare_suite",
                  side_effect=lambda p, g, m, confidence=0.95, **kw: _fake_decision(
                      delta=0.05, adopted=True, cand_score=0.20, inc_score=0.15,
                      tasks=self.tasks, confidence=confidence)),
            patch.object(evo, "_measurement", return_value="m-same"),
            patch.object(evo, "_episode", side_effect=fake_ep),
            patch.object(evo, "_evaluation", side_effect=eval_missing_g0),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            view = evo.view(run_id)
            evo._round(run_id, view, evo.state(view))

        self.assertTrue(seen_live_flag)
        self.assertEqual(set(seen_live_flag), {False})
        self.assertEqual(ran_roles.count("incumbent"), 4)
        self.assertEqual(ran_roles.count("candidate"), 4)
        self.assertFalse(evo.view(run_id)["rounds"][-1].get("incumbent_reused"))

        # Case 2: Original plan lacked incumbent_reused, resumed on same measurement with reuse_incumbent=True ->
        # round_started MUST set round["incumbent_reused"]=True BEFORE candidate episodes launch!
        run_id2 = "evo:same-res-enable"
        self._init_run(run_id2, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id2, "round_started", {"generation": 0, "incumbent": "seed",
                                                     "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id2, "round_planned", {"id": "p0", "measurement": "m-same"})
            ledger.append(run_id2, "episodes_finished", {
                "generation": 0,
                "episodes": [
                    {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                     "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                     "score": 0.15, "predictions": str(self.root / f"ok-{t.id}.npz")}
                    for t in self.tasks
                ],
            })
            ledger.append(run_id2, "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})
            ledger.append(run_id2, "round_started", {"generation": 1, "incumbent": "seed", "expert_until": 0,
                                                     "guidance": {t.id: None for t in self.tasks}})
            ledger.append(run_id2, "round_planned", {
                "schema": "ecogym.round-plan/1", "id": "p1-noflag", "generation": 1, "incumbent": "seed",
                "measurement": "m-same", "expert_until": 0, "guidance": {t.id: None for t in self.tasks},
                "candidates": [{"name": "a", "digest": "d_a"}], "fast_track": False,
            })

        seen_live_flag2: list[bool | None] = []
        ran_roles2: list[str] = []

        def fake_ep2(rid, generation, harness, role, name, task, replicate, snapshot, pid, first_attempt):
            if not seen_live_flag2:
                seen_live_flag2.append(evo.view(rid)["rounds"][-1].get("incumbent_reused"))
            ran_roles2.append(role)
            return {
                "episode": f"ep:g1b-{role}-{task.id}", "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": None, "status": "finished",
                "score": 0.21, "predictions": str(self.root / f"fresh2-{role}-{task.id}.npz"),
            }

        with (
            patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch("ecogym.evolution.loop.compare_suite",
                  side_effect=lambda p, g, m, confidence=0.95, **kw: _fake_decision(
                      delta=0.06, adopted=True, cand_score=0.21, inc_score=0.15,
                      tasks=self.tasks, confidence=confidence)),
            patch.object(evo, "_measurement", return_value="m-same"),
            patch.object(evo, "_episode", side_effect=fake_ep2),
            patch.object(evo, "_evaluation", side_effect=lambda e: e["score"]),
            patch.object(evo, "_record_template_attribution"),
            patch.object(evo, "_record_round_playbook"),
        ):
            view2 = evo.view(run_id2)
            evo._round(run_id2, view2, evo.state(view2))

        self.assertTrue(seen_live_flag2)
        self.assertEqual(set(seen_live_flag2), {True})
        self.assertEqual(ran_roles2.count("incumbent"), 0)
        self.assertEqual(ran_roles2.count("candidate"), 4)
        self.assertTrue(evo.view(run_id2)["rounds"][-1].get("incumbent_reused"))

    def test_relay_stage_planned_records_incumbent_tasks_when_baseline_incomplete(self) -> None:
        config = EvolveConfig(suite="synthetic.beam2", generations=2, candidates=1, repeats=1,
                              concurrency=2, relay_stages=2, relay_candidates=2, relay_batch=2,
                              evolver_minutes=60.0)
        run_id = "evo:relay-inc-tasks"
        self._init_run(run_id, config)
        with Ledger(self.ledger_path) as ledger:
            ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "seed", "expert_until": 0,
                                                    "guidance": {t.id: None for t in self.tasks}})
        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)
        seed_h = _fake_harness("seed", "seed")
        cand_h = _fake_harness("a", "d_r1a")
        fake_outcome = {
            "session": {"status": "finished", "seconds": 5.0, "tokens": 100, "metered_tokens": 100,
                        "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "ok"},
            "candidates": [{"name": "a", "status": "proposed", "digest": "d_r1a", "harness": cand_h,
                            "summary": "cand a", "proposal": "prop", "agent": asdict(cand_h.agent),
                            "changes": [{"path": "instructions.md", "patch": "+x"}], "problems": [], "warnings": []}],
        }
        view = evo.view(run_id)
        state = evo.state(view)
        snapshot = Snapshot(0, {t.id: None for t in self.tasks})
        with (
            patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            patch.object(evo, "_run_evolver_session", return_value=fake_outcome),
        ):
            _, stage_tasks, _ = evo._plan_relay_stage(
                run_id, 1, 1, 2, seed_h, seed_h, "incumbent", state, snapshot, "m-rel",
                (), {}, set(), stage_cands=2, stage_minutes=30.0, stage_tokens=1_000_000,
                incumbent_baseline={self.tasks[0].id: 0.10},  # only 1 task has a baseline
            )
        folded_stage = evo.view(run_id)["rounds"][-1]["relay_stages"][0]
        expected_missing = [t.id for t in stage_tasks if t.id != self.tasks[0].id]
        self.assertEqual(folded_stage.get("incumbent_tasks"), expected_missing)
        self.assertTrue(len(expected_missing) >= 1)


class ColdStartOverlapRuntimeCapAndPromptTests(unittest.TestCase):
    def _write_paired_baseline(self, path: Path, variant: str) -> None:
        scaffolding = "\n".join(f"    feat_{i} = float({i}) * 0.01" for i in range(45))
        if variant == "ridge":
            tail = "    model = Ridge(alpha=1.0)\n    return model\n"
        elif variant == "ridge_dup_comment":
            tail = "    # dead comment producing identical forecasts\n    model = Ridge(alpha=1.0)\n    return model\n"
        elif variant == "ridge_gbdt":
            tail = (
                "    lin = Ridge(alpha=1.0)\n"
                "    tree = HistGradientBoostingRegressor(max_depth=3)\n"
                "    return (lin, tree)\n"
            )
        else:
            raise ValueError(variant)
        path.write_text(
            "from sklearn.ensemble import HistGradientBoostingRegressor\n"
            "from sklearn.linear_model import Ridge\n"
            "def fit(frame):\n"
            f"{scaffolding}\n"
            f"{tail}",
            encoding="utf-8",
        )

    def _mock_eval(self, bench, predicted: np.ndarray, *, seconds: float = 2.0, status: str = "ok",
                   coverage: float = 1.0, forecast_digest: str | None = None):
        stage = bench.stage("calibration_uq")
        ev = Evaluation(SimpleNamespace(digest="mock"), stage, predicted, np.zeros(len(stage.cells), dtype=int))
        fd = forecast_digest if forecast_digest is not None else f"fd-{float(predicted.sum()):.6f}"
        report = {
            "status": status, "coverage": coverage, "score": ev.score() if status == "ok" else None,
            "fit_seconds": 0.2, "seconds": seconds, "errors": ["timeout"] if status != "ok" else [],
            "stderr": "", "cells": ev.cells() if status == "ok" else [], "forecast_digest": fd,
        }
        return report, ev

    def _make_tools(self, ws: Path, bench, *, generation: int = 1, stagnant_rounds: int = 0,
                    archived: dict[str, Harness] | None = None):
        inc = resolve_harness("seed")
        (ws / "work" / "candidates").mkdir(parents=True, exist_ok=True)
        (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
        for name in ("a", "b"):
            copy_tree(inc.root, ws / "work" / "candidates" / name)
            (ws / "work" / "proposals" / f"{name}.md").write_text(
                f"# 候选 {name}\n\n## 改动\n冷启动外生特征强基线对比实验，比较正则线性与线性+树混合模板。\n" * 3,
                encoding="utf-8",
            )
        return EvolverTools(
            root=ws, incumbent=inc, names=("a", "b"), tag="cold", smoke=bench,
            runtime=SimpleNamespace(), limits=Limits(total_seconds=1800.0), forbidden=(),
            deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
            generation=generation, stagnant_rounds=stagnant_rounds, archived=archived,
        )

    def test_cold_start_overlap_allows_paired_strong_baselines_but_keeps_strict_guards(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage("calibration_uq")
        rng = np.random.default_rng(42)
        actual = stage.observed
        shared_err = rng.normal(0.0, 1.0, size=actual.shape)
        extra_err = rng.normal(0.0, 1.0, size=actual.shape)
        # Incumbent naive score (~0.000 <= COLD_START_NAIVE_LOCAL_SCORE=0.05) vs strong incumbent (> 0.20)
        pred_naive = stage.baseline.copy()
        pred_strong_inc = actual + 0.45 * rng.normal(0.0, 1.0, size=actual.shape)
        # Paired strong baselines: Ridge vs Ridge+HistGBDT with high residual err_corr (~0.992 > 0.985)
        pred_ridge = actual + 0.50 * shared_err
        pred_hybrid = actual + 0.48 * shared_err + 0.06 * extra_err  # distinct predictions, corr ~ 0.992

        def make_judge(inc_pred: np.ndarray):
            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "HistGradientBoostingRegressor(max_depth=3)" in src:
                    return self._mock_eval(b, pred_hybrid, forecast_digest="fd-hybrid")
                if "Ridge(alpha=1.0)" in src:
                    return self._mock_eval(b, pred_ridge, forecast_digest="fd-ridge")
                return self._mock_eval(b, inc_pred, forecast_digest="fd-inc")
            return fake_judge

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Gen 1 non-stagnant cold start from naive seed (score 0.000 <= 0.05):
            #    Ridge vs Ridge+HistGBDT share >=65% scaffolding AND have err_corr ~0.992 -> downgraded to soft warning!
            ws1 = root / "g1_cold"
            tools1 = self._make_tools(ws1, bench, generation=1, stagnant_rounds=0)
            self._write_paired_baseline(ws1 / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge")
            self._write_paired_baseline(ws1 / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt")
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_naive)):
                res_a = tools1.check_candidate("a")
                self.assertTrue(res_a["ok"], res_a)
                edits = {n: tools1._current_edits(n) for n in ("a", "b")}
                raw_share, _ = tools1._overlap_score("b", "a", edits)
                self.assertGreaterEqual(raw_share, HARD_OVERLAP_EDITS)

                res_b = tools1.check_candidate("b")
                self.assertTrue(res_b["ok"], res_b)
                self.assertTrue(any("冷启动放行提醒" in w for w in res_b["warnings"]), res_b["warnings"])
                collected = tools1.collect()
                self.assertEqual([c["status"] for c in collected], ["proposed", "proposed"])

            # 2) Identical predictions (sig_a == sig_b) MUST STILL be hard-rejected even on Gen 1 cold start!
            ws_dup = root / "g1_identical_sig"
            tools_dup = self._make_tools(ws_dup, bench, generation=1, stagnant_rounds=0)
            self._write_paired_baseline(ws_dup / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge")
            self._write_paired_baseline(
                ws_dup / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_dup_comment"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_naive)):
                self.assertTrue(tools_dup.check_candidate("a")["ok"])
                res_dup = tools_dup.check_candidate("b")
                self.assertFalse(res_dup["ok"])
                self.assertEqual(res_dup["status"], "duplicate")
                collected_dup = tools_dup.collect()
                self.assertEqual([c["status"] for c in collected_dup], ["proposed", "duplicate"])

            # 3) Non-template prose-only clones on Gen 1 cold start MUST STILL be hard-rejected!
            ws_prose = root / "g1_prose_clone"
            tools_prose = self._make_tools(ws_prose, bench, generation=1, stagnant_rounds=0)
            shared_prose = "\n".join(f"- prose rule {i}: keep local checks strict" for i in range(25)) + "\n"
            for name in ("a", "b"):
                ins = ws_prose / "work" / "candidates" / name / "instructions.md"
                ins.write_text(ins.read_text(encoding="utf-8") + "\n" + shared_prose, encoding="utf-8")
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_naive)):
                # Cold-start prose-only edits are STILL hard-blocked by 冷启动纯文稿拦截
                res_p = tools_prose.check_candidate("b")
                self.assertFalse(res_p["ok"])
                self.assertTrue(any("冷启动纯文稿拦截" in p for p in res_p["problems"]), res_p["problems"])

            # 4) V31 Pillar 2: Gen 1 starting from an ALREADY-STRONG incumbent demotes textual HARD_OVERLAP_EDITS
            #    to a soft similar() warning for distinct non-clonal models!
            ws_strong = root / "g1_strong_inc"
            tools_strong = self._make_tools(ws_strong, bench, generation=1, stagnant_rounds=0)
            self._write_paired_baseline(ws_strong / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge")
            self._write_paired_baseline(
                ws_strong / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_strong_inc)):
                inc_score = tools_strong._reports_mean_score(tools_strong.incumbent_smoke())
                self.assertIsNotNone(inc_score)
                assert inc_score is not None
                self.assertGreater(inc_score, COLD_START_NAIVE_LOCAL_SCORE)
                self.assertTrue(tools_strong.check_candidate("a")["ok"])
                res_strong = tools_strong.check_candidate("b")
                self.assertTrue(res_strong["ok"], res_strong)
                self.assertTrue(any("新增或改动的行有" in w for w in res_strong["warnings"]), res_strong["warnings"])

            # 5) Gen 2+ still on a naive template allows distinct non-clonal paired baselines,
            #    while STILL hard-rejecting near-clonal twins via _clonal_sibling_problem!
            ws_g2_naive = root / "g2_still_naive"
            tools_g2n = self._make_tools(ws_g2_naive, bench, generation=2, stagnant_rounds=1)
            self._write_paired_baseline(
                ws_g2_naive / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge"
            )
            self._write_paired_baseline(
                ws_g2_naive / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_naive)):
                self.assertTrue(tools_g2n.check_candidate("a")["ok"])
                res_g2n = tools_g2n.check_candidate("b")
                self.assertTrue(res_g2n["ok"], res_g2n)

            # Near-clonal twin (err_corr >= 0.999, tiny score gap) on Gen 2 naive seed MUST STILL be hard-rejected!
            pred_clonal = actual + 0.50 * shared_err + 0.005 * extra_err  # err_corr > 0.9999 with pred_ridge
            ws_g2_clonal = root / "g2_naive_clonal"
            tools_g2c = self._make_tools(ws_g2_clonal, bench, generation=2, stagnant_rounds=1)
            self._write_paired_baseline(
                ws_g2_clonal / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge"
            )
            self._write_paired_baseline(
                ws_g2_clonal / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt"
            )

            def judge_clonal(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "HistGradientBoostingRegressor(max_depth=3)" in src:
                    return self._mock_eval(b, pred_clonal, forecast_digest="fd-clonal")
                if "Ridge(alpha=1.0)" in src:
                    return self._mock_eval(b, pred_ridge, forecast_digest="fd-ridge")
                return self._mock_eval(b, pred_naive, forecast_digest="fd-inc")

            with patch("ecogym.evolution.evolver.judge_program", side_effect=judge_clonal):
                self.assertTrue(tools_g2c.check_candidate("a")["ok"])
                res_g2c = tools_g2c.check_candidate("b")
                self.assertFalse(res_g2c["ok"])
                self.assertTrue(any("停滞期预测克隆硬拦截" in p for p in res_g2c["problems"]), res_g2c["problems"])

            # Gen 2 with an ALREADY-STRONG incumbent allows distinct non-clonal models with similar() warning
            ws_g2_strong = root / "g2_strong_inc"
            tools_g2s = self._make_tools(ws_g2_strong, bench, generation=2, stagnant_rounds=0)
            self._write_paired_baseline(
                ws_g2_strong / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge"
            )
            self._write_paired_baseline(
                ws_g2_strong / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_strong_inc)):
                self.assertTrue(tools_g2s.check_candidate("a")["ok"])
                res_g2s = tools_g2s.check_candidate("b")
                self.assertTrue(res_g2s["ok"], res_g2s)
                self.assertTrue(any("新增或改动的行有" in w for w in res_g2s["warnings"]), res_g2s["warnings"])

            # 6) Identical template-only trees under stagnation are STILL hard-rejected as duplicates;
            #    adding distinct instructions.md edits allows co-evolution with a similar() warning!
            ws_same_tpl = root / "g1_same_tpl"
            tools_same = self._make_tools(ws_same_tpl, bench, generation=2, stagnant_rounds=1)
            self._write_paired_baseline(
                ws_same_tpl / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_naive)):
                self.assertTrue(tools_same.check_candidate("a")["ok"])
                self._write_paired_baseline(
                    ws_same_tpl / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge"
                )
                res_same = tools_same.check_candidate("b")
                self.assertFalse(res_same["ok"])
                self.assertTrue(
                    any(
                        "重复" in p or "停滞期预测克隆硬拦截" in p or "逐时刻预测完全一致" in p
                        for p in res_same["problems"]
                    ),
                    res_same["problems"],
                )
                collected_same = tools_same.collect()
                self.assertEqual([c["status"] for c in collected_same], ["proposed", "duplicate"])

            # 7) Gen 1 Stage 2 sharing a strong archived r1_leader allows distinct models with warning
            leader_dir = root / "r1_leader"
            fork(resolve_harness("seed"), leader_dir)
            (leader_dir / "template" / "predictor.py").write_text(
                "def fit(frame):\n    # STRONG_LEADER\n    return None\n", encoding="utf-8"
            )
            leader_h = Harness.load(leader_dir)
            ws_s2 = root / "g1_stage2_strong_base"
            tools_s2 = self._make_tools(ws_s2, bench, generation=1, stagnant_rounds=0, archived={"g1r1a": leader_h})
            for name, variant in (("a", "ridge"), ("b", "ridge_gbdt")):
                tools_s2.bases[name] = "g1r1a"
                self._write_paired_baseline(ws_s2 / "work" / "candidates" / name / "template" / "predictor.py", variant)

            def judge_s2(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "STRONG_LEADER" in src:
                    return self._mock_eval(b, pred_strong_inc, forecast_digest="fd-leader")
                return make_judge(pred_naive)(b, tpl_dir, stg, runtime, limits=limits, cancel=cancel)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=judge_s2):
                self.assertTrue(tools_s2.check_candidate("a")["ok"])
                res_s2 = tools_s2.check_candidate("b")
                self.assertTrue(res_s2["ok"], res_s2)
                self.assertTrue(any("各自的改动有" in w for w in res_s2["warnings"]), res_s2["warnings"])

            # 8) Identical predictions with comment diff (template-only) STILL hard-rejected as exact duplicate,
            #    while distinct instructions.md co-evolution emits a soft similar() warning instead!
            ws_dup_nt = root / "g1_identical_sig_nontpl"
            tools_dup_nt = self._make_tools(ws_dup_nt, bench, generation=1, stagnant_rounds=0)
            self._write_paired_baseline(ws_dup_nt / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge")
            self._write_paired_baseline(
                ws_dup_nt / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_dup_comment"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=make_judge(pred_naive)):
                self.assertTrue(tools_dup_nt.check_candidate("a")["ok"])
                res_dup_tpl = tools_dup_nt.check_candidate("b")
                self.assertFalse(res_dup_tpl["ok"])
                self.assertTrue(
                    any("逐时刻预测完全一致" in p for p in res_dup_tpl["problems"]), res_dup_tpl["problems"]
                )
                collected_dup_tpl = tools_dup_nt.collect()
                self.assertEqual([c["status"] for c in collected_dup_tpl], ["proposed", "duplicate"])

            # 9) V31 Pillar 2: distinct models (ridge vs ridge_gbdt) from different strong bases emit similar() warning
            #    instead of hard-blocking on textual HARD_OVERLAP_EDITS
            leader2_dir = root / "r1_leader2"
            fork(resolve_harness("seed"), leader2_dir)
            (leader2_dir / "template" / "predictor.py").write_text(
                "def fit(frame):\n    # STRONG_LEADER_2\n    return None\n", encoding="utf-8"
            )
            leader2_h = Harness.load(leader2_dir)

            def judge_s2_multi(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "STRONG_LEADER" in src:
                    return self._mock_eval(b, pred_strong_inc, forecast_digest="fd-leader")
                return make_judge(pred_naive)(b, tpl_dir, stg, runtime, limits=limits, cancel=cancel)

            for case_label, base_b in (("distinct_strong_bases", "g1r1b"), ("mixed_strong_and_inc", None)):
                ws_s2m = root / f"g1_s2_{case_label}"
                tools_s2m = self._make_tools(
                    ws_s2m, bench, generation=1, stagnant_rounds=0,
                    archived={"g1r1a": leader_h, "g1r1b": leader2_h},
                )
                tools_s2m.bases["a"] = "g1r1a"
                if base_b is not None:
                    tools_s2m.bases["b"] = base_b
                self._write_paired_baseline(ws_s2m / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge")
                self._write_paired_baseline(
                    ws_s2m / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt"
                )
                with patch("ecogym.evolution.evolver.judge_program", side_effect=judge_s2_multi):
                    self.assertTrue(tools_s2m.check_candidate("a")["ok"], case_label)
                    res_s2m = tools_s2m.check_candidate("b")
                    self.assertTrue(res_s2m["ok"], (case_label, res_s2m))
                    self.assertTrue(any("新增或改动的行有" in w for w in res_s2m["warnings"]), res_s2m["warnings"])
                    collected_s2m = tools_s2m.collect()
                    self.assertEqual([c["status"] for c in collected_s2m], ["proposed", "proposed"], case_label)

            # 10) _reports_mean_score ignores bool and non-finite (NaN/Inf) scores safely
            self.assertIsNone(EvolverTools._reports_mean_score({
                "t0": {"status": "ok", "score": float("nan")},
                "t1": {"status": "ok", "score": float("-inf")},
                "t2": {"status": "ok", "score": True},
            }))

    def test_runtime_cap_consistency_and_evolver_md_tiers(self) -> None:
        # 1) TEMPLATE_HARD_MAX_LOCAL_SECONDS MUST be strictly below SCREEN_TASK_TOTAL_SECONDS so slow
        #    templates between hard_cap and local judge timeout are caught by the explicit hard-cap diagnostic!
        self.assertLess(TEMPLATE_HARD_MAX_LOCAL_SECONDS, SCREEN_TASK_TOTAL_SECONDS)
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage("calibration_uq")
        pred_ok = stage.observed + 0.2 * np.ones_like(stage.observed)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tools = self._make_tools(ws, bench, generation=1, stagnant_rounds=0)
            self._write_paired_baseline(ws / "work" / "candidates" / "a" / "template" / "predictor.py", "ridge")
            self._write_paired_baseline(ws / "work" / "candidates" / "b" / "template" / "predictor.py", "ridge_gbdt")

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "HistGradientBoostingRegressor(max_depth=3)" in src:
                    return self._mock_eval(
                        b, pred_ok, seconds=SCREEN_TASK_TOTAL_SECONDS, status="timeout", coverage=0.5
                    )
                if "Ridge(alpha=1.0)" in src:
                    # Between TEMPLATE_HARD_MAX_LOCAL_SECONDS (150s) and SCREEN_TASK_TOTAL_SECONDS (180s)
                    return self._mock_eval(b, pred_ok, seconds=TEMPLATE_HARD_MAX_LOCAL_SECONDS + 10.0)
                return self._mock_eval(b, stage.baseline.copy(), seconds=1.0)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res_slow = tools.check_candidate("a")
                self.assertFalse(res_slow["ok"])
                self.assertTrue(any("耗时严重超限" in p for p in res_slow["problems"]), res_slow["problems"])

                res_to = tools.check_candidate("b")
                self.assertFalse(res_to["ok"])
                self.assertTrue(
                    any("状态 timeout" in p and "本地快筛单任务硬超时上限" in p for p in res_to["problems"]),
                    res_to["problems"],
                )

        # 2) evolver.md preserves required markers/headings and prioritizes cold-start vs strong-incumbent tiers
        text = resources.files("ecogym.evolution").joinpath("evolver.md").read_text("utf-8")
        self.assertIn(METHOD_RESEARCH_MARKER, text)
        self.assertIn("## 平台期策略", text)
        self.assertIn("## 公开方法调研", text)
        self.assertIn("冷启动", text)
        self.assertIn("外生驱动", text)
        self.assertIn("强在任", text)


class DualRunForensicOptimizationTests(unittest.TestCase):
    """Regression tests for empirical optimizations derived from evo:f517a068ef03 and evo:c39a4c5eeac0."""

    def test_relay_noise_filter_blocks_50pct_split_and_negative_hl_hijack(self) -> None:
        from ecogym.evolution.relay import rank_stage_candidates, select_finalists

        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(4)]
        baseline = {f"t{i}": 0.18 for i in range(4)}
        cands = [
            {"name": "r1_prose_noise", "label": "g2r1d", "digest": "d_noise", "behavior": "b_noise"},
            {"name": "r1_outlier", "label": "g2r1c", "digest": "d_out", "behavior": "b_out"},
            {"name": "r1_real_win", "label": "g2r1w", "digest": "d_win", "behavior": "b_win"},
        ]

        def _ep(cname: str, tid: str, score: float) -> dict[str, object]:
            return {
                "role": "candidate", "candidate": cname, "task": tid, "status": "finished",
                "score": score, "score_status": "ok", "score_rejudged": False,
            }

        # r1_prose_noise: 2/4 split (+0.0017 mean, negative robust_delta -0.0152) -> MUST NOT beat incumbent
        # r1_outlier: 1/4 huge lucky task (+0.034) and 3/4 losses (-0.006) -> mean > 0 but hl_delta < 0 -> MUST NOT beat
        # r1_real_win: 3/4 wins (+0.015 mean, +0.015 hl) -> MUST beat incumbent
        entries = [
            _ep("r1_prose_noise", "t0", 0.18 - 0.0175),
            _ep("r1_prose_noise", "t1", 0.18 - 0.0079),
            _ep("r1_prose_noise", "t2", 0.18 + 0.0077),
            _ep("r1_prose_noise", "t3", 0.18 + 0.0245),
            _ep("r1_outlier", "t0", 0.18 - 0.003),
            _ep("r1_outlier", "t1", 0.18 - 0.006),
            _ep("r1_outlier", "t2", 0.18 - 0.011),
            _ep("r1_outlier", "t3", 0.18 + 0.034),
            _ep("r1_real_win", "t0", 0.18 + 0.020),
            _ep("r1_real_win", "t1", 0.18 + 0.025),
            _ep("r1_real_win", "t2", 0.18 + 0.020),
            _ep("r1_real_win", "t3", 0.18 - 0.005),
        ]
        ranked = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        by_name = {r["name"]: r for r in ranked}
        self.assertFalse(by_name["r1_prose_noise"]["beats_incumbent"], by_name["r1_prose_noise"])
        self.assertFalse(by_name["r1_outlier"]["beats_incumbent"], by_name["r1_outlier"])
        self.assertTrue(by_name["r1_real_win"]["beats_incumbent"], by_name["r1_real_win"])

        # select_finalists drops noisy candidates completely when no real winner exists (avoids wasted final gate)
        noise_only = [{"stage": 1, "candidates": cands[:2], "ranking": [by_name["r1_prose_noise"],
                                                                        by_name["r1_outlier"]]}]
        self.assertEqual(select_finalists(noise_only, limit=2), [])

        # Real winner advances alone without carrying noisy runner-up
        mixed = [{"stage": 1, "candidates": cands, "ranking": ranked}]
        chosen = select_finalists(mixed, limit=2)
        self.assertEqual([c["digest"] for c in chosen], ["d_win"])

    def test_smart_early_prune_and_relay_auto_fast_track_fairness(self) -> None:
        from ecogym.evolution.loop import _relay_template_keep_rate

        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(4)]
        suite = SimpleNamespace(
            id="s", digest="sdig", title="s",
            tasks=lambda kind="train": list(tasks) if kind == "train" else [],
            gates=SimpleNamespace(min_delta=0.005, confidence=0.95, test="t"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            # 1) High concurrency (16 >= 8 specs) + relay_screened_positive -> single wave (no 2x wall-time split!)
            cfg_hi = EvolveConfig(suite="s", generations=4, repeats=2, concurrency=16, early_prune=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_hi = Evolution(cfg_hi, lp)
            h_a = SimpleNamespace(digest="da", name="a", agent=SimpleNamespace(model="m"))
            snap = Snapshot(1, {t.id: "g1" for t in tasks})
            batch_sizes: list[int] = []

            def fake_pool(batch, *args, **kwargs):
                batch_sizes.append(len(batch))
                return [
                    {"episode": f"ep:{r}:{t.id}", "task": t.id, "harness": h.digest, "role": role,
                     "candidate": cname, "replicate": r, "guidance": "g1", "status": "finished", "score": 0.2}
                    for h, role, cname, t, r in batch
                ]

            with (
                patch.object(evo_hi, "_recover_episodes", return_value=({}, {})),
                patch.object(evo_hi, "_run_episode_pool", side_effect=fake_pool),
            ):
                evo_hi._episodes(
                    "evo:hi", 1, [(h_a, "candidate", "a")], snap, "p1",
                    reused_incumbent=[{"role": "incumbent", "task": t.id, "status": "finished", "score": 0.15}
                                      for t in tasks],
                    relay_screened_positive=True,
                )
            self.assertEqual(batch_sizes, [8])  # all 8 specs in ONE single wave!

            # Unscreened (relay_screened_positive=False) ALSO stays single-wave when len(specs) <= concurrency
            batch_sizes.clear()
            with (
                patch.object(evo_hi, "_recover_episodes", return_value=({}, {})),
                patch.object(evo_hi, "_run_episode_pool", side_effect=fake_pool),
            ):
                evo_hi._episodes(
                    "evo:hi", 1, [(h_a, "candidate", "a")], snap, "p1",
                    reused_incumbent=[{"role": "incumbent", "task": t.id, "status": "finished", "score": 0.15}
                                      for t in tasks],
                    relay_screened_positive=False,
                )
            self.assertEqual(batch_sizes, [8])

            # When len(specs) > concurrency (8 > 4), unscreened early_prune still splits wave1/wave2 [4, 4]
            cfg_lo = EvolveConfig(suite="s", generations=4, repeats=2, concurrency=4, early_prune=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_lo = Evolution(cfg_lo, lp)
            batch_sizes.clear()
            with (
                patch.object(evo_lo, "_recover_episodes", return_value=({}, {})),
                patch.object(evo_lo, "_run_episode_pool", side_effect=fake_pool),
            ):
                evo_lo._episodes(
                    "evo:lo", 1, [(h_a, "candidate", "a")], snap, "p1",
                    reused_incumbent=[{"role": "incumbent", "task": t.id, "status": "finished", "score": 0.15}
                                      for t in tasks],
                    relay_screened_positive=False,
                )
            self.assertEqual(batch_sizes, [4, 4])

            # 2) Relay auto_fast_track triggers safely on strong-template retention without comparing against seed 0.0
            completed = [{
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "template_only": False, "changes": [{"path": "instructions.md"}]},
                    {"name": "r1b", "template_only": True, "changes": [{"path": "template/predictor.py"}]},
                    {"name": "r1c", "template_only": True, "changes": [{"path": "template/predictor.py"}]},
                ],
                "episodes": [
                    # r1a (prose-only) has 0% keep rate -> excluded from template-modified retention calculation
                    *[{"role": "candidate", "candidate": "r1a", "task": f"t{i}", "status": "finished",
                       "predictions": f"/tmp/a{i}.npz", "score": 0.13, "score_status": "ok",
                       "scored_start": False} for i in range(4)],
                    # r1b & r1c (template-modified) kept start template on 7/8 = 87.5% >= 0.75!
                    *[{"role": "candidate", "candidate": "r1b", "task": f"t{i}", "status": "finished",
                       "predictions": f"/tmp/b{i}.npz", "score": 0.18, "score_status": "ok",
                       "scored_start": i != 0} for i in range(4)],
                    *[{"role": "candidate", "candidate": "r1c", "task": f"t{i}", "status": "finished",
                       "predictions": f"/tmp/c{i}.npz", "score": 0.19, "score_status": "ok",
                       "scored_start": True} for i in range(4)],
                ],
            }]
            self.assertAlmostEqual(_relay_template_keep_rate(completed), 7 / 8, places=5)
            view_seed_inc = {
                "incumbent": "seed_dig",
                "rounds": [{
                    "generation": 0, "finished": True,
                    "episodes": [
                        {"role": "incumbent", "harness": "seed_dig", "task": f"t{i}", "status": "finished",
                         "predictions": f"/tmp/s{i}_{r}.npz", "score": 0.14, "score_status": "ok",
                         "scored_start": False}
                        for i in range(4) for r in range(2)
                    ],
                }],
            }
            stage_cands = [{"name": "r2a", "template_only": True}]
            baseline = {t.id: 0.14 for t in tasks}
            use_ft, judge_inc = evo_hi._relay_stage_fast_track(
                2, stage_cands, completed, view_seed_inc, stage_tasks=tasks, incumbent_baseline=baseline,
            )
            self.assertTrue(use_ft)
            # V40 RC-P0-3: naive seed (keep_rate=0) judges incumbent on deterministic template scale
            # for template-vs-template scale parity inside relay stages (outer Final Round stays stochastic!).
            self.assertTrue(judge_inc)

            # If a candidate edited non-template files (template_only=False), relay fast-track stays OFF
            use_ft_nt, _ = evo_hi._relay_stage_fast_track(
                2, [{"name": "r2a", "template_only": False}], completed, view_seed_inc,
                stage_tasks=tasks, incumbent_baseline=baseline,
            )
            self.assertFalse(use_ft_nt)

    def test_parallel_screen_templates_and_cross_base_overlap_with_stale_check(self) -> None:
        import threading
        import time as _time
        from dataclasses import replace

        from ecogym.evolution.evolver import template_digest

        bench0 = synthetic_bench(frame=synthetic_frame(days=45))
        bench0.task = replace(bench0.task, id="g1:a", dataset="g1")
        bench1 = synthetic_bench(frame=synthetic_frame(days=45))
        bench1.task = replace(bench1.task, id="g2:b", dataset="g2")
        stage0 = bench0.stage("calibration_uq")
        stage1 = bench1.stage("calibration_uq")
        inc = resolve_harness("seed")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            for cname in ("a", "b"):
                shutil.copytree(inc.root, ws / "work" / "candidates" / cname)
            (ws / "work" / "proposals").mkdir(parents=True)
            for vname in ("v1", "v2", "v3", "v4"):
                vdir = ws / "work" / "variants" / vname
                shutil.copytree(inc.root / "template", vdir)
                p = vdir / "predictor.py"
                p.write_text(p.read_text(encoding="utf-8") + f"\n# VARIANT={vname}\n", encoding="utf-8")

            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="par", smoke=bench0, others=(bench1,),
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2, workers=8,
            )
            active = 0
            peak = 0
            lock = threading.Lock()

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                _time.sleep(0.05)
                with lock:
                    active -= 1
                s_obj = b.stage(stg)
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                shift = 0.05 if "VARIANT=v" in src else 0.0
                pred = s_obj.baseline + shift * (s_obj.observed - s_obj.baseline)
                ev = Evaluation(Genome(src[-12:]), s_obj, pred, np.zeros(len(s_obj.cells), dtype=int))
                rep = {
                    "status": "ok", "coverage": 1.0, "score": ev.score(), "fit_seconds": 0.05, "seconds": 0.05,
                    "errors": [], "stderr": "", "cells": ev.cells(), "forecast_digest": f"fd:{stg}:{shift}",
                }
                return rep, ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res = tools.screen_templates(["v1", "v2", "v3", "v4"], scope="fast")

            self.assertEqual(len(res["variants"]), 4)
            self.assertTrue(all(v["status"] == "ok" for v in res["variants"]))
            self.assertGreaterEqual(peak, 4)  # ran variants concurrently across >= 4 threads!
            self.assertLessEqual(peak, 8)     # never exceeded workers=8 cap!

            # Cross-base overlap: distinct archived ancestors with orthogonal incremental edits are NOT blocked
            shared_anc = {f"template/predictor.py:anc_{i}" for i in range(40)}
            own_a = {f"template/predictor.py:a_{i}" for i in range(10)}
            own_b = {f"template/predictor.py:b_{i}" for i in range(10)}
            tools.bases["a"] = "g1a"
            tools.bases["b"] = "g1r1c"
            edits = {"a": (shared_anc | own_a, own_a), "b": (shared_anc | own_b, own_b)}
            share, _ = tools._overlap_score("a", "b", edits)
            self.assertEqual(share, 0.0)

            # Stale sibling check: editing b after a prior check no longer blocks checking a before b is re-checked
            tools.bases.clear()
            pred_a = stage0.observed + 0.2 * np.ones_like(stage0.observed)
            ev_a = Evaluation(Genome("a"), stage0, pred_a, np.zeros(len(stage0.cells), dtype=int))
            ev_a1 = Evaluation(Genome("a1"), stage1, stage1.observed + 0.2, np.zeros(len(stage1.cells), dtype=int))
            p_a = ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            p_b = ws / "work" / "candidates" / "b" / "template" / "predictor.py"
            p_a.write_text(p_a.read_text(encoding="utf-8") + "\n# MODEL_A\n", encoding="utf-8")
            p_b.write_text(p_b.read_text(encoding="utf-8") + "\n# MODEL_B_NEW\n", encoding="utf-8")
            dig_a = template_digest(ws / "work" / "candidates" / "a" / "template")
            tools.checks["b"] = {"ok": True}
            tools._checked_template_digests["b"] = "old_stale_digest"
            with patch.object(tools, "_get_cached_evals", side_effect=lambda st, d, *a, **kw:
                              {"g1:a": ev_a, "g2:b": ev_a1} if d == dig_a else None):
                is_orth, corr, _ = tools._functional_orthogonality("a", "b", edits=edits, use_collected=False)
            self.assertTrue(is_orth)
            self.assertIsNone(corr)

    def test_relay_blocks_subthreshold_tail_crash_and_unverified_neg_calibrated_stage1_runner_up(self) -> None:
        from ecogym.evolution.relay import rank_stage_candidates, select_finalists

        # 1) Exact evo:c3261d4cc844 g1r1b replay: 3/4 wins but mean_delta=+0.0046 < 0.005 AND -0.0411 crash drives
        #    robust_delta = -0.0309 <= 0 -> MUST NOT beat incumbent or steal a Stage-1 elite beam slot.
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(4)]
        baseline = {"t0": 0.0865, "t1": 0.1188, "t2": 0.1403, "t3": 0.1259}
        cands = [
            {"name": "r1a", "label": "g1r1a", "digest": "d_r1a", "behavior": "b_r1a"},
            {"name": "r1b", "label": "g1r1b", "digest": "d_r1b", "behavior": "b_r1b"},
        ]

        def _ep(cname: str, tid: str, score: float) -> dict[str, object]:
            return {
                "role": "candidate", "candidate": cname, "task": tid, "status": "finished",
                "score": score, "score_status": "ok", "score_rejudged": False,
            }

        entries = [
            _ep("r1a", "t0", 0.0891), _ep("r1a", "t1", 0.1072), _ep("r1a", "t2", 0.1463), _ep("r1a", "t3", 0.1521),
            _ep("r1b", "t0", 0.1188), _ep("r1b", "t1", 0.1401), _ep("r1b", "t2", 0.0993), _ep("r1b", "t3", 0.1317),
        ]
        ranked = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        by_name = {r["name"]: r for r in ranked}
        self.assertTrue(by_name["r1a"]["beats_incumbent"], by_name["r1a"])
        self.assertFalse(by_name["r1b"]["beats_incumbent"], by_name["r1b"])

        # 2) Even when an earlier-stage runner-up cleared mean >= 0.005 (+0.006) with a tail crash (robust_norm <= 0),
        #    if Stage-2 cross-checking drags its calibrated_delta <= 0 and it was never verified on Stage 2,
        #    select_finalists MUST drop it instead of wasting a full final gate.
        stages_unverified_tail = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1b", "label": "g1r1b", "digest": "d_weak", "behavior": "b_weak"},
                ],
                "ranking": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": True,
                     "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.008, "win_rate": 0.75,
                     "task_deltas": [
                         {"task": "t0", "incumbent": 0.12, "delta": 0.012},
                         {"task": "t1", "incumbent": 0.12, "delta": 0.012},
                         {"task": "t2", "incumbent": 0.12, "delta": 0.012},
                         {"task": "t3", "incumbent": 0.12, "delta": -0.004},
                     ]},
                    {"name": "r1b", "label": "g1r1b", "digest": "d_weak", "beats_incumbent": True,
                     "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.006, "win_rate": 0.75,
                     "task_deltas": [
                         {"task": "t0", "incumbent": 0.12, "delta": 0.024},
                         {"task": "t1", "incumbent": 0.12, "delta": 0.022},
                         {"task": "t2", "incumbent": 0.12, "delta": 0.018},
                         {"task": "t3", "incumbent": 0.12, "delta": -0.040},
                     ]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2_lead", "label": "g1r1a", "digest": "d_lead", "behavior": "b_lead",
                     "carried_leader": True},
                    {"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a"},
                ],
                "ranking": [
                    {"name": "r2_lead", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": False,
                     "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.030, "win_rate": 0.25,
                     "task_deltas": [
                         {"task": "t4", "incumbent": 0.15, "delta": -0.025},
                         {"task": "t5", "incumbent": 0.15, "delta": -0.035},
                         {"task": "t6", "incumbent": 0.15, "delta": 0.010},
                         {"task": "t7", "incumbent": 0.15, "delta": -0.070},
                     ]},
                    {"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "beats_incumbent": False,
                     "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": 0.004, "win_rate": 0.50,
                     "task_deltas": [
                         {"task": "t4", "incumbent": 0.15, "delta": -0.009},
                         {"task": "t5", "incumbent": 0.15, "delta": 0.043},
                         {"task": "t6", "incumbent": 0.15, "delta": 0.019},
                         {"task": "t7", "incumbent": 0.15, "delta": -0.037},
                     ]},
                ],
            },
        ]
        self.assertEqual(select_finalists(stages_unverified_tail, limit=2), [])


class ColabV4V5ForensicOptimizationTests(unittest.TestCase):
    """Regression tests for empirical fixes from Colab V4 (evo:c3261d4cc844) and V5 (evo:79607e36aac1)."""

    def test_keep_rate_uses_agent_round_winner_after_fast_track_adoption(self) -> None:
        from ecogym.evolution.loop import _recent_template_keep_rate

        def _ep(harness: str, kept: bool) -> dict[str, object]:
            return {
                "status": "finished", "predictions": "p.npz", "score": 0.18,
                "score_status": "ok", "score_rejudged": False,
                "harness": harness, "scored_start": kept, "fast_track": False,
            }

        # Replay V4 R2 -> R3(fast_track adopted g3a) -> R4 keep-rate check:
        # R2 had seed (0/16), g2a (16/16), g2b (16/16) with incumbent_after=g2b.
        # R3 adopted g3a via fast_track (no agent episodes). R4 MUST read g2b's 16/16 = 1.0, NOT all-48 (66.7%)!
        v4_view = {
            "incumbent": "g3a",
            "rounds": [
                {
                    "generation": 2, "finished": True, "incumbent_after": "g2b",
                    "episodes": (
                        [_ep("seed", False) for _ in range(16)]
                        + [_ep("g2a", True) for _ in range(16)]
                        + [_ep("g2b", True) for _ in range(16)]
                    ),
                },
                {
                    "generation": 3, "finished": True, "incumbent_after": "g3a",
                    "episodes": [{"fast_track": True, "harness": "g3a", "status": "finished", "score": 0.181}],
                },
            ],
        }
        self.assertAlmostEqual(_recent_template_keep_rate(v4_view), 1.0, places=4)

        # Replay V5 R3 -> R4(fast_track adopted g4a) -> R5 keep-rate check:
        # R3 had seed (0/16), g3a (15/16), g3b (10/16) with incumbent_after=g3a -> MUST return 15/16 = 0.9375!
        v5_view = {
            "incumbent": "g4a",
            "rounds": [
                {
                    "generation": 3, "finished": True, "incumbent_after": "g3a",
                    "episodes": (
                        [_ep("seed", False) for _ in range(16)]
                        + [_ep("g3a", True) for _ in range(15)] + [_ep("g3a", False)]
                        + [_ep("g3b", True) for _ in range(10)] + [_ep("g3b", False) for _ in range(6)]
                    ),
                },
                {
                    "generation": 4, "finished": True, "incumbent_after": "g4a",
                    "episodes": [{"fast_track": True, "harness": "g4a", "status": "finished", "score": 0.172}],
                },
            ],
        }
        self.assertAlmostEqual(_recent_template_keep_rate(v5_view), 15 / 16, places=4)

        # Safety guard: if that agent round's winner (incumbent_after) was agent-dependent (1/4 kept in relay),
        # high-keep rejected candidates MUST NOT pull it over AUTO_FAST_TRACK_KEEP!
        agent_dep_view = {
            "incumbent": "g2_ft",
            "rounds": [
                {
                    "generation": 1, "finished": True, "incumbent_after": "g1_agent_dep",
                    "episodes": [{"fast_track": True, "harness": "g1_agent_dep", "status": "finished", "score": 0.2}],
                    "relay_stages": [{
                        "stage": 1,
                        "episodes": (
                            [_ep("g1_agent_dep", True)] + [_ep("g1_agent_dep", False) for _ in range(3)]
                            + [_ep("g1_rejected", True) for _ in range(12)]
                        ),
                    }],
                },
            ],
        }
        self.assertEqual(_recent_template_keep_rate(agent_dep_view), 0.0)

    def test_select_local_finalists_caps_n8_bonferroni_and_preserves_beam_diversity(self) -> None:
        from dataclasses import asdict

        from ecogym.evaluation.suite import SuiteGates
        from ecogym.evolution.relay import select_local_finalists

        def _smoke(deltas: list[float]) -> dict[str, object]:
            return {
                "tasks": {
                    f"t{i}": {"status": "ok", "score": 0.18 + d, "incumbent_score": 0.18, "coverage": 1.0}
                    for i, d in enumerate(deltas)
                }
            }

        # Case 1 (V4 R5 pattern): Branch 1 has a (+0.004) & b (degraded -0.031, 0/8);
        # Branch 2 has c (+0.002) & d (+0.011). Cap=2 must drop b (degraded) and c, keeping [a, d] (1 per branch)!
        cands_v4 = [
            {"name": "a", "beam_branch": 1, "smoke": _smoke([0.004, 0.005, 0.003, 0.006, 0.002, 0.007, -0.001, 0.006])},
            {"name": "b", "beam_branch": 1, "smoke": _smoke([-0.031] * 8)},
            {"name": "c", "beam_branch": 2, "smoke": _smoke([0.002, 0.003, 0.001, 0.002, 0.004, -0.002, 0.003, 0.003])},
            {"name": "d", "beam_branch": 2, "smoke": _smoke([0.011, 0.012, 0.010, 0.009, 0.014, 0.011, 0.008, 0.013])},
        ]
        kept_1, pruned_1 = select_local_finalists(cands_v4, limit=2, total_tasks=8)
        self.assertEqual([c["name"] for c in kept_1], ["a", "d"])
        self.assertEqual([c["name"] for c, _ in pruned_1], ["b", "c"])
        # V31 Pillar 2: local_smoke_degraded is a ranking tie-breaker when len > cap (both pruned under Bonferroni cap)
        self.assertIn("Bonferroni 检验力", pruned_1[0][1])
        self.assertIn("Bonferroni 检验力", pruned_1[1][1])

        # Case 2 (V5 R7 pattern): Branch 1 a & b are BOTH locally degraded; Branch 2 c & d are both strong.
        # Both a & b must be pruned, letting BOTH strong Branch 2 candidates [c, d] enter hidden evaluation!
        cands_v5 = [
            {
                "name": "a", "beam_branch": 1,
                "smoke": _smoke([-0.008, -0.007, -0.009, -0.006, -0.008, -0.010, 0.001, 0.001]),
            },
            {
                "name": "b", "beam_branch": 1,
                "smoke": _smoke([-0.012, -0.011, -0.015, -0.010, -0.012, -0.014, 0.002, 0.001]),
            },
            {"name": "c", "beam_branch": 2, "smoke": _smoke([0.008, 0.009, 0.007, 0.006, 0.010, 0.009, -0.001, 0.008])},
            {"name": "d", "beam_branch": 2, "smoke": _smoke([0.012, 0.013, 0.011, 0.010, 0.014, 0.012, 0.009, 0.015])},
        ]
        kept_2, pruned_2 = select_local_finalists(cands_v5, limit=2, total_tasks=8)
        self.assertEqual([c["name"] for c in kept_2], ["c", "d"])
        self.assertEqual([c["name"] for c, _ in pruned_2], ["a", "b"])

        # Case 3: End-to-end _collect_beam_candidates on N=8 signed_rank (95%, candidates=4, beam_width=2)
        # verifies local_pruned candidates are logged as candidate_rejected and ONLY k=2 advance to candidate_proposed,
        # AND Branch-2 sibling slot warnings (`候选 a 和 b`) are cleanly remapped to `候选 c（分支 2） 和 d（分支 2）`!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            tasks_8 = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(8)]
            suite_8 = SimpleNamespace(
                id="s8", title="s8", train=[t.id for t in tasks_8], holdout=[], digest="sd8",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="signed_rank"),
                tasks=lambda _: tasks_8,
            )
            cfg = EvolveConfig(suite="s8", generations=4, candidates=4, beam_width=2, relay_stages=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite_8):
                evo = Evolution(cfg, lp)

            agent = resolve_harness("seed").agent
            h_inc = SimpleNamespace(name="inc", digest="d_inc", root=root / "none", agent=agent)
            h_el2 = SimpleNamespace(name="el2", digest="d_el2", root=root / "none", agent=agent)
            h_c = {
                lbl: SimpleNamespace(name=lbl, digest=f"d_{lbl}", root=root / "none", agent=agent)
                for lbl in ("a1", "b1", "a2", "b2")
            }
            run_id = "evo:beam_local_screen"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(), "suite": {"id": "s8", "train": [t.id for t in tasks_8], "digest": "sd8"},
                    "seed": {"digest": "d_inc", "behavior": "beh:d_inc", "name": "inc"},
                })
                ledger.append(run_id, "round_started", {"generation": 5, "incumbent": "d_inc"})

            out1 = {
                "session": {"status": "finished", "seconds": 2.0, "tokens": 100, "metered_tokens": 50,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "b1"},
                "candidates": [
                    {
                        "name": "a", "status": "proposed", "ok": True, "digest": "d_a1", "harness": h_c["a1"],
                        "summary": "b1-good", "proposal": "# 候选 a\n\n" + "x" * 90, "agent": asdict(agent),
                        "changes": [{"path": "template/predictor.py", "patch": "+a"}], "problems": [], "warnings": [],
                        "smoke": cands_v4[0]["smoke"],
                    },
                    {
                        "name": "b", "status": "proposed", "ok": True, "digest": "d_b1", "harness": h_c["b1"],
                        "summary": "b1-degraded", "proposal": "# 候选 b\n\n" + "y" * 90, "agent": asdict(agent),
                        "changes": [{"path": "template/predictor.py", "patch": "+b"}], "problems": [], "warnings": [],
                        "smoke": cands_v4[1]["smoke"],
                    },
                ],
            }
            out2 = {
                "session": {"status": "finished", "seconds": 2.0, "tokens": 100, "metered_tokens": 50,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "b2"},
                "candidates": [
                    {
                        "name": "a", "status": "proposed", "ok": True, "digest": "d_a2", "harness": h_c["a2"],
                        "summary": "b2-mid", "proposal": "# 候选 a\n\n" + "z" * 90, "agent": asdict(agent),
                        "changes": [{"path": "template/predictor.py", "patch": "+c"}], "problems": [],
                        "warnings": ["候选 a 和 b 都从 g4a 出发，改动有 55% 相同"],
                        "smoke": cands_v4[2]["smoke"],
                    },
                    {
                        "name": "b", "status": "proposed", "ok": True, "digest": "d_b2", "harness": h_c["b2"],
                        "summary": "b2-best", "proposal": "# 候选 b\n\n" + "w" * 90, "agent": asdict(agent),
                        "changes": [{"path": "template/predictor.py", "patch": "+d"}], "problems": [],
                        "warnings": ["候选 b 与 a 共享较多模板骨架代码（行重叠 70%），属功能正交模型"],
                        "smoke": cands_v4[3]["smoke"],
                    },
                ],
            }
            with patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"):
                found, _ = evo._collect_beam_candidates(
                    run_id, 5, h_inc,
                    [(0, {"label": "g4inc"}, h_inc, out1), (1, {"label": "g4el2"}, h_el2, out2)],
                    {"beh:d_inc", "beh:d_el2"}, budget=4, chosen_model="m",
                )
            self.assertEqual([c["name"] for c in found], ["a", "d"])
            view = evo.view(run_id)
            by_name = {c["name"]: c for c in view["rounds"][-1]["candidates"]}
            self.assertEqual(by_name["a"]["status"], "proposed")
            self.assertEqual(by_name["d"]["status"], "proposed")
            self.assertEqual(by_name["b"]["status"], "local_pruned")
            self.assertEqual(by_name["c"]["status"], "local_pruned")
            # Branch-2 sibling slot warning remapping: both slots accurately renamed to c and d!
            self.assertIn("候选 c（分支 2） 和 d（分支 2）", by_name["c"]["warnings"][0])
            self.assertIn("候选 d（分支 2） 与 c（分支 2）", by_name["d"]["warnings"][0])

    def test_tightened_runtime_caps_sort_index_diagnostic_and_ecotk_helper_detection(self) -> None:
        from ecogym.episodes.tools import template_structure_warnings
        from ecogym.evolution.evolver import (
            SCREEN_TASK_FIT_SECONDS,
            SCREEN_TASK_TOTAL_SECONDS,
            TEMPLATE_HARD_MAX_LOCAL_SECONDS,
            template_warnings,
        )
        from ecogym.evolution.relay import SEVERE_SLOW_RUNTIME_SECONDS

        # 1) Tightened runtime caps preserve strict ordering
        self.assertEqual(TEMPLATE_HARD_MAX_LOCAL_SECONDS, 90.0)
        self.assertEqual(SCREEN_TASK_TOTAL_SECONDS, 120.0)
        self.assertEqual(SCREEN_TASK_FIT_SECONDS, 90.0)
        self.assertEqual(SEVERE_SLOW_RUNTIME_SECONDS, 75.0)
        self.assertLess(TEMPLATE_HARD_MAX_LOCAL_SECONDS, SCREEN_TASK_TOTAL_SECONDS)

        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            (tpl / "ecotk").mkdir(parents=True)
            # Built-in ecotk files do NOT count as user-split helpers
            for builtin in ("__init__.py", "backtest.py", "features.py", "models.py"):
                (tpl / "ecotk" / builtin).write_text("# builtin\n", encoding="utf-8")

            # 2) Static AST O(T^2) heuristics were replaced by runtime black-box quadratic_probe telemetry
            from ecogym.episodes.tools import runtime_blackbox_warnings

            self.assertEqual(template_structure_warnings(tpl), [])
            rt_warns = runtime_blackbox_warnings(
                {"quadratic_probe": {"is_quadratic": True, "ms_short": 2.0, "ms_long": 20.0, "ratio": 10.0}}
            )
            self.assertTrue(any("O(T²)" in w for w in rt_warns), rt_warns)
            self.assertEqual(
                runtime_blackbox_warnings(
                    {"quadratic_probe": {"is_quadratic": False, "ms_short": 2.0, "ms_long": 2.4, "ratio": 1.2}}
                ),
                [],
            )

            # 3) Custom helper module under template/ecotk/ suppresses false "未拆分辅助模块" warning,
            #    while >500-line monolith still receives a targeted reminder naming the helper count.
            dummy_rep = {"t0": {"status": "ok", "score": 0.2, "coverage": 1.0, "seconds": 5.0, "cells": []}}
            dummy_ref = {"t0": {"status": "ok", "score": 0.19}}
            (tpl / "predictor.py").write_text("\n".join(f"x_{i} = {i}" for i in range(300)) + "\n", encoding="utf-8")
            w_no_helper = template_warnings(dummy_rep, dummy_ref, main="t0", template_dir=tpl)
            self.assertTrue(any("且未拆分辅助模块" in w for w in w_no_helper), w_no_helper)

            (tpl / "ecotk" / "phase_member.py").write_text("def member(): return 0.0\n", encoding="utf-8")
            w_with_helper_300 = template_warnings(dummy_rep, dummy_ref, main="t0", template_dir=tpl)
            self.assertFalse(any("可编辑性提醒" in w for w in w_with_helper_300), w_with_helper_300)

            (tpl / "predictor.py").write_text("\n".join(f"x_{i} = {i}" for i in range(550)) + "\n", encoding="utf-8")
            w_with_helper_550 = template_warnings(dummy_rep, dummy_ref, main="t0", template_dir=tpl)
            self.assertTrue(any("已拆分 1 个辅助模块" in w for w in w_with_helper_550), w_with_helper_550)
            self.assertFalse(any("且未拆分辅助模块" in w for w in w_with_helper_550), w_with_helper_550)


class ColabV6ForensicOptimizationTests(unittest.TestCase):
    """Regression tests for V6 Colab runs (evo:9d5878ec4d29 Greenhouse & evo:462bb7b7b6f8 Microcosm)."""

    def test_winners_curse_guard_blocks_stochastic_adopting_round_reuse_and_baseline(self) -> None:
        from ecogym.evaluation.suite import SuiteGates
        from ecogym.evolution.loop import INCUMBENT_REUSE_MAX_AGE_ROUNDS, STOCHASTIC_INCUMBENT_REUSE_MAX_AGE

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(4)]
            suite = SimpleNamespace(
                id="s4", title="s4", train=[t.id for t in tasks], holdout=[], digest="sd4",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="t"),
                tasks=lambda _: tasks,
            )
            # V31 Pillar 5: concurrency=8 (>= 2 * 4 tasks) keeps full STOCHASTIC_INCUMBENT_MIN_POOL_REPS=4
            cfg = EvolveConfig(
                suite="s4", generations=8, candidates=2, repeats=2, concurrency=8, reuse_incumbent=True
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            snap = SimpleNamespace(until=0, guidance={t.id: "g1" for t in tasks})
            h_g1b = _fake_harness("g1b", "d_g1b")
            h_g6a = _fake_harness("g6a", "d_g6a")

            def _make_eps(
                harness: str, role: str, kept_n: int, score: float, gen: int, reps: int = 2
            ) -> list[dict[str, object]]:
                eps = []
                idx = 0
                for t in tasks:
                    for rep in range(reps):
                        eps.append({
                            "episode": f"ep:g{gen}:{harness}:{t.id}:{rep}",
                            "task": t.id, "harness": harness, "role": role,
                            "candidate": "b" if role == "candidate" else None,
                            "replicate": rep, "guidance": "g1", "status": "finished",
                            "score": score, "score_status": "ok", "score_rejudged": False,
                            "scored_start": idx < kept_n, "predictions": "p.npz",
                        })
                        idx += 1
                return eps

            # 1) Stochastic adopting round (R1 g1b: role="candidate", kept=2/8=25% < 85%) -> MUST NOT be reused
            #    as incumbent OR frozen as relay baseline (prevents 4-round Winner's Curse poisoning!)
            view_r1 = {
                "rounds": [{
                    "generation": 1, "finished": True, "plan": {"measurement": "m1"},
                    "episodes": _make_eps("d_g1b", "candidate", kept_n=2, score=0.2109, gen=1),
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                self.assertIsNone(evo._reusable_incumbent_episodes(view_r1, h_g1b, snap, "m1", generation=2))
            self.assertEqual(evo._incumbent_baseline(view_r1, h_g1b, snap), {})

            # 2) Once R2 runs unbiased role="incumbent" episodes (still stochastic kept=2/8):
            #    - V21 under-pooled n=2/task (< STOCHASTIC_INCUMBENT_MIN_POOL_REPS=4) blocks blind reuse at gen=3
            #      so the loop triggers incremental top-up to n>=4 before blind reuse.
            #    - Once pooled to n>=4/task, blind reuse unlocks up to STOCHASTIC_INCUMBENT_REUSE_MAX_AGE
            #      and expires at +1!
            view_r2 = {
                "rounds": [
                    *view_r1["rounds"],
                    {
                        "generation": 2, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": _make_eps("d_g1b", "incumbent", kept_n=2, score=0.1915, gen=2, reps=2),
                    },
                ]
            }
            view_r2_pooled = {
                "rounds": [
                    *view_r1["rounds"],
                    {
                        "generation": 2, "finished": True, "plan": {"measurement": "m1"},
                        "episodes": _make_eps("d_g1b", "incumbent", kept_n=4, score=0.1915, gen=2, reps=4),
                    },
                ]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                self.assertIsNone(evo._reusable_incumbent_episodes(view_r2, h_g1b, snap, "m1", generation=3))
                self.assertIsNotNone(evo._reusable_incumbent_episodes(view_r2_pooled, h_g1b, snap, "m1", generation=3))
                self.assertIsNotNone(
                    evo._reusable_incumbent_episodes(
                        view_r2_pooled, h_g1b, snap, "m1", generation=2 + STOCHASTIC_INCUMBENT_REUSE_MAX_AGE
                    )
                )
                self.assertIsNone(
                    evo._reusable_incumbent_episodes(
                        view_r2_pooled, h_g1b, snap, "m1", generation=2 + STOCHASTIC_INCUMBENT_REUSE_MAX_AGE + 1
                    )
                )
            bl_r2 = evo._incumbent_baseline(view_r2, h_g1b, snap)
            self.assertEqual(len(bl_r2), 4)
            self.assertAlmostEqual(bl_r2["t0"], 0.1915, places=4)

            # 3) Deterministic template-kept adopting round (R6 g6a: role="candidate", kept=8/8=100% >= 85%)
            #    has zero Winner's Curse -> full INCUMBENT_REUSE_MAX_AGE_ROUNDS (4 rounds) reuse & baseline!
            view_r6 = {
                "rounds": [{
                    "generation": 6, "finished": True, "plan": {"measurement": "m1"},
                    "episodes": _make_eps("d_g6a", "candidate", kept_n=8, score=0.1784, gen=6),
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                self.assertIsNotNone(
                    evo._reusable_incumbent_episodes(
                        view_r6, h_g6a, snap, "m1", generation=6 + INCUMBENT_REUSE_MAX_AGE_ROUNDS
                    )
                )
            self.assertEqual(len(evo._incumbent_baseline(view_r6, h_g6a, snap)), 4)

    def test_local_finalists_protects_fast_track_and_positive_template_over_unscreened_candidate(self) -> None:
        from ecogym.evolution.relay import select_local_finalists

        def _smoke(deltas: list[float]) -> dict[str, object]:
            return {
                "tasks": {
                    f"t{i}": {"status": "ok", "score": 0.18 + d, "incumbent_score": 0.18, "coverage": 1.0}
                    for i, d in enumerate(deltas)
                }
            }

        # Exact replay of V6 evo:9d5878ec4d29 R7:
        # a: template_only=True, +0.0033 (6/8 better, 1 noisy local dip -0.0040)
        # b: template_only=False (hooks/instructions only, smoke=None)
        # c: template_only=True, +0.0019 (6/8 better); d: template_only=True, +0.0013 (6/8 better)
        r7_cands = [
            {
                "name": "a", "beam_branch": 1, "template_only": True,
                "smoke": _smoke([0.006, 0.005, 0.004, 0.006, 0.005, 0.005, -0.0006, -0.0040]),
            },
            {"name": "b", "beam_branch": 1, "template_only": False, "smoke": None},
            {
                "name": "c", "beam_branch": 2, "template_only": True,
                "smoke": _smoke([0.003, 0.003, 0.002, 0.003, 0.002, 0.003, -0.0002, -0.0003]),
            },
            {
                "name": "d", "beam_branch": 2, "template_only": True,
                "smoke": _smoke([0.002, 0.002, 0.002, 0.002, 0.001, 0.002, -0.0001, -0.0009]),
            },
        ]
        # Both with prefer_template_only=True (fast-track active) AND False, positive template 'a' MUST beat 'b'!
        for pref in (True, False):
            kept, pruned = select_local_finalists(r7_cands, limit=2, total_tasks=8, prefer_template_only=pref)
            self.assertEqual([c["name"] for c in kept], ["a", "c"], f"prefer_template_only={pref}")
            self.assertEqual([c["name"] for c, _ in pruned], ["b", "d"], f"prefer_template_only={pref}")

    def test_aimd_429_pacing_escalates_and_decays_smoothly(self) -> None:
        from ecogym.episodes.gateway import _UpstreamLimiter

        clk = [100.0]
        lim = _UpstreamLimiter(max_inflight=8, min_inflight=2, clock_fn=lambda: clk[0])
        # 1st 429 -> 0.15s; 2nd -> 0.225s; 3rd -> 0.3375s
        for expected in (0.15, 0.225, 0.3375):
            lim.inflight = 1
            lim.release(ok=False, now=clk[0], retry_after=2.0)
            self.assertAlmostEqual(lim._pace_step, expected, places=4)
        # Single ok=True MUST NOT slam _pace_step back to 0.0 (eliminates 429 thundering-herd storms!)
        lim.inflight = 1
        lim.release(ok=True, now=clk[0] + 3.0)
        self.assertAlmostEqual(lim._pace_step, 0.3375, places=4)
        # After 4 consecutive ok=True, _pace_step decays smoothly by 0.75x
        for i in range(3):
            lim.inflight = 1
            lim.release(ok=True, now=clk[0] + 4.0 + i)
        self.assertAlmostEqual(lim._pace_step, round(0.3375 * 0.75, 4), places=4)

    def test_promote_relay_finalists_avoids_self_referential_sibling_warning(self) -> None:
        from ecogym.evaluation.suite import SuiteGates

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            tasks = [SimpleNamespace(id="t0", dataset="g")]
            suite = SimpleNamespace(
                id="s1", title="s1", train=["t0"], holdout=[], digest="sd1",
                gates=SuiteGates(min_delta=0.005, confidence=0.95, test="t"),
                tasks=lambda _: tasks,
            )
            cfg = EvolveConfig(suite="s1", generations=2, candidates=2, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            h_inc = _fake_harness("inc", "d_inc")
            h_a = _fake_harness("a", "d_a")
            h_b = _fake_harness("b", "d_b")
            run_id = "evo:warn_remap"
            with Ledger(lp) as ledger:
                ledger.append(run_id, "evolve_started", {
                    "config": cfg.to_dict(), "suite": {"id": "s1", "train": ["t0"], "digest": "sd1"},
                    "seed": {"digest": "d_inc", "behavior": "beh:d_inc", "name": "inc"},
                })
                ledger.append(run_id, "round_started", {"generation": 1, "incumbent": "d_inc"})
            stages = [{
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "local_name": "a", "label": "g1r1a", "digest": "d_a", "behavior": "beh:d_a",
                     "summary": "s1", "proposal": "# 候选 a\n\n" + "x" * 90,
                     "warnings": ["候选 a 与 b 共享较多模板骨架代码（行重叠 96%）", "候选 a 耗时偏高"]},
                    {"name": "r1b", "local_name": "b", "label": "g1r1b", "digest": "d_b", "behavior": "beh:d_b",
                     "summary": "s2", "proposal": "# 候选 b\n\n" + "y" * 90, "warnings": []},
                ],
                "ranking": [
                    {"name": "r1b", "label": "g1r1b", "digest": "d_b", "beats_incumbent": True,
                     "paired": 1, "better": 1, "total_tasks": 1, "mean_delta": 0.02, "win_rate": 1.0,
                     "task_deltas": [{"task": "t0", "incumbent": 0.14, "delta": 0.02}]},
                    {"name": "r1a", "label": "g1r1a", "digest": "d_a", "beats_incumbent": True,
                     "paired": 1, "better": 1, "total_tasks": 1, "mean_delta": 0.01, "win_rate": 1.0,
                     "task_deltas": [{"task": "t0", "incumbent": 0.14, "delta": 0.01}]},
                ],
            }]
            with (
                patch("ecogym.evolution.loop.resolve", side_effect={"d_a": h_a, "d_b": h_b}.get),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
            ):
                evo._promote_relay_finalists(run_id, 1, h_inc, stages)
            view = evo.view(run_id)
            cand_b = next(c for c in view["rounds"][-1]["candidates"] if c["name"] == "b")
            # V27 [P2-6b]: stale relay-stage sibling-overlap warnings are stripped on promotion (never rewritten
            # into self-referential or stale "原同段槽位" warnings), while non-sibling warnings rebind cleanly.
            self.assertEqual(cand_b["warnings"], ["候选 b（g1r1a） 耗时偏高"])


if __name__ == "__main__":
    unittest.main()
