from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes.agent import AgentSpec, Cancelled
from ecogym.evaluation.suite import SuiteDecision
from ecogym.evolution.evidence import overview
from ecogym.evolution.fold import evolver_sessions
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.evolution.relay import (
    effective_relay_batch,
    effective_relay_candidates,
    effective_relay_finalists,
    pick_stage_leader,
    rank_stage_candidates,
    render_relay_brief,
    select_finalists,
    select_stage_tasks,
)
from ecogym.kernel.ledger import Ledger
from ecogym.service import Service

from .helpers import synthetic_bench

_BASE_TASK = synthetic_bench().task


def _fake_task(task_id: str, dataset: str):
    return replace(_BASE_TASK, id=task_id, dataset=dataset)


def _fake_harness(name: str, digest: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest,
        summary=f"summary {name}",
        agent=AgentSpec(model="deepseek-chat"),
        root=Path("/tmp"),
    )


class RelayHelpersTests(unittest.TestCase):
    def test_select_stage_tasks_stratified_and_complementary(self):
        tasks = [
            _fake_task("a1", "dsA"),
            _fake_task("a2", "dsA"),
            _fake_task("a3", "dsA"),
            _fake_task("a4", "dsA"),
            _fake_task("b1", "dsB"),
            _fake_task("b2", "dsB"),
            _fake_task("b3", "dsB"),
            _fake_task("b4", "dsB"),
        ]
        s1 = select_stage_tasks(tasks, generation=1, stage=1, total_stages=2)
        s2 = select_stage_tasks(tasks, generation=1, stage=2, total_stages=2)
        self.assertEqual(len(s1), 4)
        self.assertEqual(len(s2), 4)
        # Stratified: 2 from dsA and 2 from dsB in each stage
        self.assertEqual(sum(t.dataset == "dsA" for t in s1), 2)
        self.assertEqual(sum(t.dataset == "dsB" for t in s1), 2)
        self.assertEqual(sum(t.dataset == "dsA" for t in s2), 2)
        self.assertEqual(sum(t.dataset == "dsB" for t in s2), 2)
        # Strictly complementary (disjoint union == full suite)
        self.assertEqual({t.id for t in s1} & {t.id for t in s2}, set())
        self.assertEqual({t.id for t in s1} | {t.id for t in s2}, {t.id for t in tasks})

        # 3-stage covers all 8 tasks with batch size 3
        tri = [select_stage_tasks(tasks, generation=1, stage=s, total_stages=3) for s in (1, 2, 3)]
        self.assertEqual([len(chunk) for chunk in tri], [3, 3, 3])
        self.assertEqual({t.id for chunk in tri for t in chunk}, {t.id for t in tasks})

        # Generation 2 rotates offset deterministically
        g2_s1 = select_stage_tasks(tasks, generation=2, stage=1, total_stages=2)
        self.assertNotEqual([t.id for t in g2_s1], [t.id for t in s1])

    def test_select_stage_tasks_prioritizes_high_regret_difficulty(self):
        tasks = [
            _fake_task("a1", "dsA"),
            _fake_task("a2", "dsA"),
            _fake_task("a3", "dsA"),
            _fake_task("a4", "dsA"),
            _fake_task("b1", "dsB"),
            _fake_task("b2", "dsB"),
            _fake_task("b3", "dsB"),
            _fake_task("b4", "dsB"),
        ]
        # Make a4, a3 hardest in dsA and b3, b4 hardest in dsB
        difficulty = {"a1": 0.01, "a2": 0.02, "a3": 0.15, "a4": 0.25, "b1": 0.01, "b2": 0.03, "b3": 0.30, "b4": 0.18}
        s1 = select_stage_tasks(tasks, generation=2, stage=1, total_stages=2, task_difficulty=difficulty)
        s2 = select_stage_tasks(tasks, generation=2, stage=2, total_stages=2, task_difficulty=difficulty)
        self.assertEqual({t.id for t in s1}, {"a4", "a3", "b3", "b4"})
        self.assertEqual({t.id for t in s2}, {"a1", "a2", "b1", "b2"})
        self.assertEqual({t.id for t in s1} & {t.id for t in s2}, set())

    def test_rank_stage_candidates_and_outlier_guard(self):
        tasks = [_fake_task(f"t{i}", "dsA") for i in range(4)]
        cands = [
            {"name": "r1a", "label": "g1r1a", "digest": "da", "behavior": "ba", "summary": "consistent"},
            {"name": "r1b", "label": "g1r1b", "digest": "db", "behavior": "bb", "summary": "fluke outlier"},
            {"name": "r1c", "label": "g1r1c", "digest": "dc", "behavior": "bc", "summary": "worse"},
        ]
        baseline = {"t0": 0.10, "t1": 0.10, "t2": 0.10, "t3": 0.10}
        entries = [
            # r1a: wins 3/4 (+0.03, +0.02, +0.02, -0.01) => mean +0.015, beats=True
            {"role": "candidate", "candidate": "r1a", "task": "t0", "status": "finished", "score": 0.13},
            {"role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished", "score": 0.12},
            {"role": "candidate", "candidate": "r1a", "task": "t2", "status": "finished", "score": 0.12},
            {"role": "candidate", "candidate": "r1a", "task": "t3", "status": "finished", "score": 0.09},
            # r1b: 1 huge fluke (+0.20) and 3 losses (-0.01 each) => mean +0.0425, better=1/4 < half => beats=False!
            {"role": "candidate", "candidate": "r1b", "task": "t0", "status": "finished", "score": 0.30},
            {"role": "candidate", "candidate": "r1b", "task": "t1", "status": "finished", "score": 0.09},
            {"role": "candidate", "candidate": "r1b", "task": "t2", "status": "finished", "score": 0.09},
            {"role": "candidate", "candidate": "r1b", "task": "t3", "status": "finished", "score": 0.09},
            # r1c: loses all 4
            {"role": "candidate", "candidate": "r1c", "task": "t0", "status": "finished", "score": 0.05},
            {"role": "candidate", "candidate": "r1c", "task": "t1", "status": "finished", "score": 0.06},
            {"role": "candidate", "candidate": "r1c", "task": "t2", "status": "finished", "score": 0.07},
            {"role": "candidate", "candidate": "r1c", "task": "t3", "status": "finished", "score": 0.08},
        ]
        ranked = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        self.assertEqual(ranked[0]["name"], "r1a")
        self.assertTrue(ranked[0]["beats_incumbent"])
        self.assertFalse(next(r for r in ranked if r["name"] == "r1b")["beats_incumbent"])

        leader = pick_stage_leader(ranked, fallback_digest="seed", fallback_label="incumbent")
        self.assertTrue(leader["advanced"])
        self.assertEqual(leader["digest"], "da")
        self.assertEqual(leader["label"], "g1r1a")

        # If only r1b and r1c ran, neither beats incumbent consistently -> stay on fallback!
        only_bad = rank_stage_candidates(cands[1:], entries, tasks, incumbent_baseline=baseline)
        kept = pick_stage_leader(only_bad, fallback_digest="seed", fallback_label="incumbent")
        self.assertFalse(kept["advanced"])
        self.assertEqual(kept["digest"], "seed")

    def test_select_finalists_falls_back_to_stage1_when_stage2_regresses(self):
        stages = [
            {
                "stage": 1,
                "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d1", "behavior": "b1"}],
                "ranking": [{"name": "r1a", "label": "g1r1a", "digest": "d1", "beats_incumbent": True,
                             "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.045, "win_rate": 1.0,
                             "mean_score": 0.15}],
            },
            {
                "stage": 2,
                "candidates": [{"name": "r2a", "label": "g1r2a", "digest": "d2", "behavior": "b2"}],
                "ranking": [{"name": "r2a", "label": "g1r2a", "digest": "d2", "beats_incumbent": False,
                             "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.012, "win_rate": 0.25,
                             "mean_score": 0.09}],
            },
        ]
        finalists = select_finalists(stages, limit=1)
        self.assertEqual(len(finalists), 1)
        self.assertEqual(finalists[0]["digest"], "d1")
        self.assertEqual(finalists[0]["relay_origin"]["stage"], 1)
        self.assertEqual(finalists[0]["relay_origin"]["label"], "g1r1a")

    def test_select_finalists_merges_cross_stage_deltas_and_prunes_all_worse(self):
        stages = [
            {
                "stage": 1,
                "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d1", "behavior": "b1"}],
                "ranking": [{
                    "name": "r1a", "label": "g1r1a", "digest": "d1", "beats_incumbent": True,
                    "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.05, "win_rate": 1.0,
                    "mean_score": 0.15,
                    "task_deltas": [{"task": "t0", "delta": 0.05}, {"task": "t1", "delta": 0.05}],
                }],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2a", "label": "g1r2a", "digest": "d2", "behavior": "b2"},
                    {"name": "r2_lead", "label": "g1r1a", "digest": "d1", "behavior": "b1", "carried_leader": True},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d1", "beats_incumbent": True,
                        "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.03, "win_rate": 1.0,
                        "mean_score": 0.13,
                        "task_deltas": [{"task": "t2", "delta": 0.03}, {"task": "t3", "delta": 0.03}],
                    },
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "d2", "beats_incumbent": False,
                        "paired": 2, "better": 1, "total_tasks": 2, "mean_delta": 0.0175, "win_rate": 0.5,
                        "mean_score": 0.12,
                        "task_deltas": [{"task": "t2", "delta": 0.045}, {"task": "t3", "delta": -0.01}],
                    },
                ],
            },
        ]
        finalists = select_finalists(stages, limit=1)
        self.assertEqual(len(finalists), 1)
        self.assertEqual(finalists[0]["digest"], "d1")
        origin = finalists[0]["relay_origin"]
        self.assertEqual(origin["paired"], 4)
        self.assertEqual(origin["better"], 4)
        self.assertAlmostEqual(origin["mean_delta"], 0.04, places=5)

        # a candidate no better than the incumbent on its screening tasks never goes on, whatever the settings
        all_worse = [{
            "stage": 1,
            "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d_bad", "behavior": "b_bad"}],
            "ranking": [{
                "name": "r1a", "label": "g1r1a", "digest": "d_bad", "beats_incumbent": False,
                "paired": 2, "better": 0, "total_tasks": 2, "mean_delta": -0.04, "win_rate": 0.0,
                "mean_score": 0.06,
                "task_deltas": [{"task": "t0", "delta": -0.04}, {"task": "t1", "delta": -0.04}],
            }],
        }]
        self.assertEqual(select_finalists(all_worse, limit=1), [])
        # ... a slightly worse one neither (until 0.6.0 it went on unless every candidate lost over min_delta)
        neutral = [{
            "stage": 1,
            "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d_neu", "behavior": "b_neu"}],
            "ranking": [{
                "name": "r1a", "label": "g1r1a", "digest": "d_neu", "beats_incumbent": False,
                "paired": 2, "better": 1, "total_tasks": 2, "mean_delta": -0.001, "win_rate": 0.5,
                "mean_score": 0.099,
                "task_deltas": [{"task": "t0", "delta": 0.002}, {"task": "t1", "delta": -0.004}],
            }],
        }]
        self.assertEqual(select_finalists(neutral, limit=1), [])
        # one the screening could not measure (its episodes all failed) goes on: the gate is its first measurement
        unmeasured = [{**neutral[0], "ranking": [{**neutral[0]["ranking"][0], "paired": 0, "better": 0,
                                                  "mean_delta": None, "task_deltas": []}]}]
        self.assertEqual([item["digest"] for item in select_finalists(unmeasured, limit=1)], ["d_neu"])

    def test_select_finalists_prunes_superseded_ancestor_and_slow_runtime_runner_up(self):
        # 1) Gen 2 scenario: Stage-2 r2d explicitly branched from Stage-1 r1b and outranked it ->
        #    do not waste a final-gate slot & Bonferroni power promoting r1b alongside r2d.
        stages_ancestor = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g2r1a", "digest": "d_r1a", "behavior": "b_r1a"},
                    {"name": "r1b", "label": "g2r1b", "digest": "d_r1b", "behavior": "b_r1b"},
                ],
                "ranking": [
                    {"name": "r1a", "label": "g2r1a", "digest": "d_r1a", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.018, "win_rate": 1.0,
                     "mean_score": 0.168,
                     "task_deltas": [{"task": "t0", "delta": 0.018}, {"task": "t1", "delta": 0.018}]},
                    {"name": "r1b", "label": "g2r1b", "digest": "d_r1b", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.015, "win_rate": 1.0,
                     "mean_score": 0.165,
                     "task_deltas": [{"task": "t0", "delta": 0.015}, {"task": "t1", "delta": 0.015}]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2d", "label": "g2r2d", "digest": "d_r2d", "behavior": "b_r2d",
                     "base": {"digest": "d_r1b", "label": "g2r1b"}},
                    {"name": "r2c", "label": "g2r2c", "digest": "d_r2c", "behavior": "b_r2c"},
                ],
                "ranking": [
                    {"name": "r2d", "label": "g2r2d", "digest": "d_r2d", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.025, "win_rate": 1.0,
                     "mean_score": 0.175,
                     "task_deltas": [{"task": "t2", "delta": 0.025}, {"task": "t3", "delta": 0.025}]},
                    {"name": "r2c", "label": "g2r2c", "digest": "d_r2c", "behavior": "b_r2c", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.020, "win_rate": 1.0,
                     "mean_score": 0.170,
                     "task_deltas": [{"task": "t2", "delta": 0.020}, {"task": "t3", "delta": 0.020}]},
                ],
            },
        ]
        chosen = select_finalists(stages_ancestor, limit=4)
        self.assertEqual([c["digest"] for c in chosen], ["d_r2d", "d_r2c", "d_r1a"])

        # 2) Gen 1 scenario: slow O(T^2) runner-up r1a (warnings + smoke.seconds=243s) must be dropped
        #    when faster viable finalist r2a already beat it, but kept when it is the #1 candidate.
        stages_slow = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_slow", "behavior": "b_slow",
                     "warnings": ["本地检验耗时偏长：单任务最高耗时 381.8s（O(T²)）"],
                     "smoke": {"status": "ok", "seconds": 243.0}},
                ],
                "ranking": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_slow", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.015, "win_rate": 1.0,
                     "mean_score": 0.165,
                     "task_deltas": [{"task": "t0", "delta": 0.015}, {"task": "t1", "delta": 0.015}]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2a", "label": "g1r2a", "digest": "d_fast", "behavior": "b_fast",
                     "warnings": [], "smoke": {"status": "ok", "seconds": 3.6}},
                ],
                "ranking": [
                    {"name": "r2a", "label": "g1r2a", "digest": "d_fast", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.025, "win_rate": 1.0,
                     "mean_score": 0.175,
                     "task_deltas": [{"task": "t2", "delta": 0.025}, {"task": "t3", "delta": 0.025}]},
                ],
            },
        ]
        self.assertEqual([c["digest"] for c in select_finalists(stages_slow, limit=4)], ["d_fast"])
        # When slow candidate is the sole/top viable candidate, never drop it
        self.assertEqual([c["digest"] for c in select_finalists([stages_slow[0]], limit=4)], ["d_slow"])

        # 3) Healthy 35s ML template (above 25s advisory warning, well below 180s severe timeout risk)
        #    must NOT be falsely pruned, while a candidate with a stage judge timeout IS pruned.
        stages_runtime_distinction = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1_ml", "label": "g1r1a", "digest": "d_ml35", "behavior": "b_ml35",
                     "warnings": ["本地检验耗时偏长：单任务最高耗时 35.0s（`t0`）。请检查是否存在 O(T²)"],
                     "smoke": {"status": "ok", "seconds": 35.0}},
                    {"name": "r1_jto", "label": "g1r1b", "digest": "d_jto", "behavior": "b_jto",
                     "warnings": [], "smoke": {"status": "ok", "seconds": 12.0}},
                ],
                "episodes": [
                    {"role": "candidate", "candidate": "r1_jto", "harness": "d_jto", "score_status": "timeout"},
                ],
                "ranking": [
                    {"name": "r1_ml", "label": "g1r1a", "digest": "d_ml35", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.020, "win_rate": 1.0,
                     "mean_score": 0.170,
                     "task_deltas": [{"task": "t0", "delta": 0.020}, {"task": "t1", "delta": 0.020}]},
                    {"name": "r1_jto", "label": "g1r1b", "digest": "d_jto", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.018, "win_rate": 1.0,
                     "mean_score": 0.168,
                     "task_deltas": [{"task": "t0", "delta": 0.018}, {"task": "t1", "delta": 0.018}]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2_fast", "label": "g1r2a", "digest": "d_fast2", "behavior": "b_fast2",
                     "warnings": [], "smoke": {"status": "ok", "seconds": 4.0}},
                ],
                "ranking": [
                    {"name": "r2_fast", "label": "g1r2a", "digest": "d_fast2", "beats_incumbent": True,
                     "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.025, "win_rate": 1.0,
                     "mean_score": 0.175,
                     "task_deltas": [{"task": "t2", "delta": 0.025}, {"task": "t3", "delta": 0.025}]},
                ],
            },
        ]
        self.assertEqual([c["digest"] for c in select_finalists(stages_runtime_distinction, limit=4)],
                         ["d_fast2", "d_ml35"])

    def test_select_finalists_unbiased_anchor_offset_transitive_ancestors_and_negative_robust_pruning(self):
        # 1) Anchor single-task crash in Stage 2 must NOT poison Stage 1's additive difficulty offset by -0.20,
        #    and negative-robust runner-ups (mean>0 via noisy spikes, robust<=0) must be dropped once a
        #    positive-robust finalist is chosen.
        stages_crash = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g2r1a", "digest": "d_anchor", "behavior": "b_anchor"},
                    {"name": "r1b", "label": "g2r1b", "digest": "d_orth", "behavior": "b_orth"},
                ],
                "ranking": [
                    {"name": "r1a", "label": "g2r1a", "digest": "d_anchor", "beats_incumbent": True,
                     "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.030, "win_rate": 1.0,
                     "task_deltas": [
                         {"task": "t0", "incumbent": 0.15, "delta": 0.030},
                         {"task": "t1", "incumbent": 0.15, "delta": 0.030},
                         {"task": "t2", "incumbent": 0.15, "delta": 0.030},
                         {"task": "t3", "incumbent": 0.15, "delta": 0.030},
                     ]},
                    {"name": "r1b", "label": "g2r1b", "digest": "d_orth", "beats_incumbent": True,
                     "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.020, "win_rate": 0.75,
                     "task_deltas": [
                         {"task": "t0", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t1", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t2", "incumbent": 0.15, "delta": 0.020},
                         {"task": "t3", "incumbent": 0.15, "delta": 0.010},
                     ]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2d", "label": "g2r2d", "digest": "d_win", "behavior": "b_win"},
                    {"name": "r2c", "label": "g2r2c", "digest": "d_noisy", "behavior": "b_noisy"},
                    {"name": "r2_lead", "label": "g2r1a", "digest": "d_anchor", "behavior": "b_anchor",
                     "carried_leader": True},
                ],
                "ranking": [
                    {"name": "r2d", "label": "g2r2d", "digest": "d_win", "beats_incumbent": True,
                     "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.025, "win_rate": 1.0,
                     "task_deltas": [
                         {"task": "t4", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t5", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t6", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t7", "incumbent": 0.15, "delta": 0.025},
                     ]},
                    # Noisy runner-up: mean_delta > 0 (+0.010), but single-task -0.060 crash -> robust_norm_delta < 0!
                    {"name": "r2c", "label": "g2r2c", "digest": "d_noisy", "beats_incumbent": True,
                     "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.010, "win_rate": 0.75,
                     "task_deltas": [
                         {"task": "t4", "incumbent": 0.15, "delta": 0.035},
                         {"task": "t5", "incumbent": 0.15, "delta": 0.035},
                         {"task": "t6", "incumbent": 0.15, "delta": 0.030},
                         {"task": "t7", "incumbent": 0.15, "delta": -0.060},
                     ]},
                    # Carried anchor crashes on 1 task (-0.13) while 3 tasks are +0.02..+0.03
                    {"name": "r2_lead", "label": "g2r1a", "digest": "d_anchor", "beats_incumbent": False,
                     "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": -0.015, "win_rate": 0.75,
                     "task_deltas": [
                         {"task": "t4", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t5", "incumbent": 0.15, "delta": 0.025},
                         {"task": "t6", "incumbent": 0.15, "delta": 0.020},
                         {"task": "t7", "incumbent": 0.15, "delta": -0.130},
                     ]},
                ],
            },
        ]
        chosen = select_finalists(stages_crash, limit=4)
        # d_noisy (robust < 0) and d_anchor (crashed) are pruned; d_orth (positive robust, uncorrupted offset) survives!
        self.assertEqual([c["digest"] for c in chosen], ["d_win", "d_orth"])
        # Offset uses pure HL location (not -0.15 crash tail penalty), so d_orth calibrated_delta stays positive!
        self.assertGreater(chosen[1]["relay_origin"]["calibrated_delta"], 0.0)

        # 2) Transitive 2-hop ancestor pruning (r3 -> r2 -> r1) and cycle safety
        stages_chain = [
            {
                "stage": 1,
                "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d1", "behavior": "b1",
                                "base": {"digest": "d3"}}],  # adversarial cycle back to d3
                "ranking": [{
                    "name": "r1a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                    "mean_delta": 0.010,
                    "task_deltas": [{"task": "t0", "delta": 0.010}, {"task": "t1", "delta": 0.010}],
                }],
            },
            {
                "stage": 2,
                "candidates": [{"name": "r2a", "label": "g1r2a", "digest": "d2", "behavior": "b2",
                                "base": {"digest": "d1"}}],
                "ranking": [{
                    "name": "r2a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                    "mean_delta": 0.020,
                    "task_deltas": [{"task": "t2", "delta": 0.020}, {"task": "t3", "delta": 0.020}],
                }],
            },
            {
                "stage": 3,
                "candidates": [{"name": "r3a", "label": "g1r3a", "digest": "d3", "behavior": "b3",
                                "base": {"digest": "d2"}}],
                "ranking": [{
                    "name": "r3a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                    "mean_delta": 0.030,
                    "task_deltas": [{"task": "t4", "delta": 0.030}, {"task": "t5", "delta": 0.030}],
                }],
            },
        ]
        self.assertEqual([c["digest"] for c in select_finalists(stages_chain, limit=4)], ["d3"])

        # 3) If ALL viable candidates have robust_norm_delta <= 0, the #1 candidate is still preserved
        stages_only_neg_rob = [{
            "stage": 1,
            "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d_only", "behavior": "b_only"}],
            "ranking": [{"name": "r1a", "beats_incumbent": True, "paired": 4, "better": 3, "total_tasks": 4,
                         "mean_delta": 0.010, "task_deltas": [
                             {"task": "t0", "delta": 0.035}, {"task": "t1", "delta": 0.035},
                             {"task": "t2", "delta": 0.030}, {"task": "t3", "delta": -0.060},
                         ]}],
        }]
        self.assertEqual([c["digest"] for c in select_finalists(stages_only_neg_rob, limit=2)], ["d_only"])

    def test_select_finalists_v12_greenhouse_gen1_same_scale_h2h_and_unverified_gate(self):
        # Exact replay of V12 evo:8ce8a128f481 Gen 1 greenhouse relay failure:
        # Stage 1: g1r1c (+0.0249, 3/4, loc=+0.0297), g1r1a (+0.0215, 2/4, loc=+0.0261), g1r1b (+0.0069, 3/4).
        # Stage 2: g1r2a (child of g1r1c, +0.0051, 3/4, loc=+0.0091, min=-0.0352) beat carried g1r1c
        # (+0.0001, 2/4, loc=+0.0041, min=-0.0400, beats=False) head-to-head, while g1r2b (child of g1r1a)
        # crashed -0.0143 (0/4).
        # Must select ONLY [g1r2a] (same-scale calibration + active h2h_champion priority + ancestor dedup
        # dropping g1r1c + tightened unverified earlier-stage gate dropping g1r1a & g1r1b).
        d_r1c = "3155a44ab40ba8be696ad62332d086072a7055f7f73bb1bd40c743d72c947477"
        d_r1a = "a37ddc4b6a598f70229cf42d27b5622a97ae87d8ae80d1e2ba77a4a67a65b5e0"
        d_r1b = "6b97460f47b282b383554705501be860c5bb6fcdc1bd4a87c409b0901f4b7152"
        d_r2a = "fffe1917bcbf6740fb43b3d17b19369716bc2d3b1e58d8ad2708aa4cfaa8a7f1"
        d_r2b = "fad7cbb44c85e9827bf42608967386acf6656566a8f269ec7348c9cde3fce0d0"
        stages_v12 = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": d_r1a, "behavior": "b_r1a"},
                    {"name": "r1b", "label": "g1r1b", "digest": d_r1b, "behavior": "b_r1b"},
                    {"name": "r1c", "label": "g1r1c", "digest": d_r1c, "behavior": "b_r1c"},
                ],
                "ranking": [
                    {
                        "name": "r1c", "label": "g1r1c", "digest": d_r1c, "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.024895, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "iGrow", "incumbent": 0.130195, "candidate": 0.162572, "delta": 0.032377},
                            {"task": "Digilog", "incumbent": 0.176226, "candidate": 0.190476, "delta": 0.014250},
                            {"task": "DeepGreens", "incumbent": 0.193180, "candidate": 0.191427, "delta": -0.001752},
                            {"task": "TheAutomators", "incumbent": 0.176268, "candidate": 0.230974, "delta": 0.054706},
                        ],
                    },
                    {
                        "name": "r1a", "label": "g1r1a", "digest": d_r1a, "beats_incumbent": True,
                        "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": 0.021527, "win_rate": 0.50,
                        "task_deltas": [
                            {"task": "iGrow", "incumbent": 0.130195, "candidate": 0.128769, "delta": -0.001426},
                            {"task": "Digilog", "incumbent": 0.176226, "candidate": 0.214940, "delta": 0.038714},
                            {"task": "DeepGreens", "incumbent": 0.193180, "candidate": 0.185855, "delta": -0.007325},
                            {"task": "TheAutomators", "incumbent": 0.176268, "candidate": 0.232412, "delta": 0.056144},
                        ],
                    },
                    {
                        "name": "r1b", "label": "g1r1b", "digest": d_r1b, "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.006879, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "iGrow", "incumbent": 0.130195, "candidate": 0.124156, "delta": -0.006039},
                            {"task": "Digilog", "incumbent": 0.176226, "candidate": 0.200835, "delta": 0.024609},
                            {"task": "DeepGreens", "incumbent": 0.193180, "candidate": 0.201072, "delta": 0.007893},
                            {"task": "TheAutomators", "incumbent": 0.176268, "candidate": 0.177320, "delta": 0.001052},
                        ],
                    },
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2a", "label": "g1r2a", "digest": d_r2a, "behavior": "b_r2a",
                     "base": {"digest": d_r1c, "label": "g1r1c"}},
                    {"name": "r2b", "label": "g1r2b", "digest": d_r2b, "behavior": "b_r2b",
                     "base": {"digest": d_r1a, "label": "g1r1a"}},
                    {"name": "r2_lead", "label": "g1r1c", "digest": d_r1c, "behavior": "b_r1c",
                     "carried_leader": True},
                ],
                "ranking": [
                    {
                        "name": "r2a", "label": "g1r2a", "digest": d_r2a, "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.005113, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "cuc", "incumbent": 0.154776, "candidate": 0.156547, "delta": 0.001771},
                            {"task": "Automatoes", "incumbent": 0.173745, "candidate": 0.198466, "delta": 0.024721},
                            {"task": "Croperators", "incumbent": 0.157550, "candidate": 0.122388, "delta": -0.035162},
                            {"task": "tom", "incumbent": 0.184252, "candidate": 0.213374, "delta": 0.029121},
                        ],
                    },
                    {
                        "name": "r2_lead", "label": "g1r1c", "digest": d_r1c, "beats_incumbent": False,
                        "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": 0.000142, "win_rate": 0.50,
                        "task_deltas": [
                            {"task": "cuc", "incumbent": 0.154776, "candidate": 0.154656, "delta": -0.000120},
                            {"task": "Automatoes", "incumbent": 0.173745, "candidate": 0.200770, "delta": 0.027025},
                            {"task": "Croperators", "incumbent": 0.157550, "candidate": 0.117559, "delta": -0.039991},
                            {"task": "tom", "incumbent": 0.184252, "candidate": 0.197908, "delta": 0.013655},
                        ],
                    },
                    {
                        "name": "r2b", "label": "g1r2b", "digest": d_r2b, "beats_incumbent": False,
                        "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.014284, "win_rate": 0.0,
                        "task_deltas": [
                            {"task": "cuc", "incumbent": 0.154776, "candidate": 0.123826, "delta": -0.030950},
                            {"task": "Automatoes", "incumbent": 0.173745, "candidate": 0.168586, "delta": -0.005158},
                            {"task": "Croperators", "incumbent": 0.157550, "candidate": 0.140244, "delta": -0.017307},
                            {"task": "tom", "incumbent": 0.184252, "candidate": 0.180533, "delta": -0.003720},
                        ],
                    },
                ],
            },
        ]
        chosen = select_finalists(stages_v12, limit=2)
        self.assertEqual([c["digest"] for c in chosen], [d_r2a])
        self.assertEqual(chosen[0]["relay_origin"]["label"], "g1r2a")
        self.assertTrue(chosen[0]["relay_origin"]["h2h_champion"])
        self.assertAlmostEqual(chosen[0]["relay_origin"]["calibrated_delta"], 0.009051, places=5)

        # Verify each tightened unverified earlier-stage gate condition independently:
        # (1) calibrated_delta >= 0.005 WITHOUT a failed Stage-2 child survives, while
        # (2) calibrated_delta >= 0.005 WITH a failed Stage-2 child is rejected, and
        # (3) calibrated_delta < 0.005 (e.g. +0.003) WITHOUT a Stage-2 child is rejected.
        stages_gate = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1_lead", "label": "g1r1l", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1_good", "label": "g1r1g", "digest": "d_good", "behavior": "b_good"},
                    {"name": "r1_badchild", "label": "g1r1bc", "digest": "d_bc", "behavior": "b_bc"},
                    {"name": "r1_tiny", "label": "g1r1t", "digest": "d_tiny", "behavior": "b_tiny"},
                ],
                "ranking": [
                    {"name": "r1_lead", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                     "mean_delta": 0.030, "task_deltas": [
                         {"task": f"t{i}", "incumbent": 0.0, "delta": 0.030} for i in range(4)]},
                    {"name": "r1_good", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                     "mean_delta": 0.025, "task_deltas": [
                         {"task": f"t{i}", "incumbent": 0.0, "delta": 0.025} for i in range(4)]},
                    {"name": "r1_badchild", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                     "mean_delta": 0.028, "task_deltas": [
                         {"task": f"t{i}", "incumbent": 0.0, "delta": 0.028} for i in range(4)]},
                    {"name": "r1_tiny", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                     "mean_delta": 0.013, "task_deltas": [
                         {"task": f"t{i}", "incumbent": 0.0, "delta": 0.013} for i in range(4)]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2_win", "label": "g1r2w", "digest": "d_win", "behavior": "b_win",
                     "base": {"digest": "d_lead"}},
                    {"name": "r2_lead", "label": "g1r1l", "digest": "d_lead", "behavior": "b_lead",
                     "carried_leader": True},
                    {"name": "r2_fail", "label": "g1r2f", "digest": "d_fail", "behavior": "b_fail",
                     "base": {"digest": "d_bc"}},
                ],
                "ranking": [
                    # offset[1] = 0.020 - 0.030 = -0.010:
                    # d_good cal = +0.015 (>= 0.005, no failed child -> KEEP)
                    # d_bc   cal = +0.018 (>= 0.005, failed child d_fail -> REJECT)
                    # d_tiny cal = +0.003 (< 0.005 -> REJECT)
                    {"name": "r2_win", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                     "mean_delta": 0.022, "task_deltas": [
                         {"task": f"t{i+4}", "incumbent": 0.0, "delta": 0.022} for i in range(4)]},
                    {"name": "r2_lead", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                     "mean_delta": 0.020, "task_deltas": [
                         {"task": f"t{i+4}", "incumbent": 0.0, "delta": 0.020} for i in range(4)]},
                    {"name": "r2_fail", "beats_incumbent": False, "paired": 4, "better": 0, "total_tasks": 4,
                     "mean_delta": -0.010, "task_deltas": [
                         {"task": f"t{i+4}", "incumbent": 0.0, "delta": -0.010} for i in range(4)]},
                ],
            },
        ]
        chosen_gate = select_finalists(stages_gate, limit=4)
        self.assertEqual([c["digest"] for c in chosen_gate], ["d_win", "d_good"])
        self.assertTrue(chosen_gate[0]["relay_origin"]["h2h_champion"])

    def test_effective_relay_finalists_monotonic_and_avoids_bonferroni_cliff(self):
        # Continuous signed-rank power criterion: signed_rank_critical(N, (1 - conf) / k) >= ceil(N / 2).
        # N=8 @ 0.95: c(1)=5 >= 4, c(2)=3 < 4 -> 1 finalist; N=8 @ 0.90: c(1..3)=[8,5,4] >= 4 -> up to 3.
        self.assertEqual(
            [effective_relay_finalists(k, tasks=8, test="signed_rank", confidence=0.95) for k in range(1, 7)],
            [1, 1, 1, 1, 1, 1],
        )
        self.assertEqual(
            [effective_relay_finalists(k, tasks=8, test="signed_rank", confidence=0.90) for k in range(1, 7)],
            [1, 2, 3, 3, 3, 3],
        )
        # N=9 @ 0.95: ceil(9/2)=5; c(1)=8, c(2)=5 >= 5, c(3)=4 < 5 -> capped smoothly at 2
        self.assertEqual(
            [effective_relay_finalists(k, tasks=9, test="signed_rank", confidence=0.95) for k in range(1, 7)],
            [1, 2, 2, 2, 2, 2],
        )
        # N=10 @ 0.95: ceil(10/2)=5; c(1..5) >= 5, c(6)=4 < 5 -> capped at 5
        self.assertEqual(
            [effective_relay_finalists(k, tasks=10, test="signed_rank", confidence=0.95) for k in range(1, 7)],
            [1, 2, 3, 4, 5, 5],
        )
        # N=11 @ 0.95: ceil(11/2)=6; c(1..6) >= 6 -> untouched
        self.assertEqual(
            [effective_relay_finalists(k, tasks=11, test="signed_rank", confidence=0.95) for k in range(1, 7)],
            [1, 2, 3, 4, 5, 6],
        )
        # N=7 @ 0.95: c(1)=3 < 4 -> promotes 1 finalist
        self.assertEqual(
            [effective_relay_finalists(k, tasks=7, test="signed_rank", confidence=0.95) for k in range(1, 5)],
            [1, 1, 1, 1],
        )
        # Non-signed_rank ("t") or <3 tasks -> untouched
        self.assertEqual(effective_relay_finalists(4, tasks=8, test="t", confidence=0.95), 4)
        self.assertEqual(effective_relay_finalists(4, tasks=2, test="signed_rank", confidence=0.95), 4)

    def test_render_relay_brief_and_auto_defaults(self):
        self.assertEqual(effective_relay_candidates(1, 0), 2)
        self.assertEqual(effective_relay_candidates(3, 0), 3)
        self.assertEqual(effective_relay_candidates(1, 4), 4)
        self.assertEqual(effective_relay_batch(8, total_stages=2, batch_size=0), 4)
        self.assertEqual(effective_relay_batch(8, total_stages=3, batch_size=0), 3)
        text = render_relay_brief(
            generation=1,
            stage=2,
            total_stages=2,
            stage_tasks=[_fake_task("t2", "dsA"), _fake_task("t3", "dsB")],
            prior_stages=[{
                "stage": 1, "tasks": ["t0", "t1"],
                "leader": {"advanced": True, "label": "g1r1a", "mean_delta": 0.03, "better": 2, "paired": 2},
                "ranking": [{"label": "g1r1a", "digest": "d1" * 10, "beats_incumbent": True,
                             "mean_delta": 0.03, "better": 2, "paired": 2, "summary": "better model",
                             "task_deltas": [{"task": "t0", "delta": 0.04}, {"task": "t1", "delta": 0.02}]}],
            }],
            starting_label="g1r1a",
            starting_digest="d1" * 10,
            incumbent_digest="d0" * 10,
            final_limit=1,
        )
        self.assertIn("阶段 2/2", text)
        self.assertIn("g1r1a", text)
        self.assertIn("前序接力阶段结果", text)


class RelayLoopTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ledger_path = self.root / "ledger.sqlite3"
        self.tasks = [
            _fake_task("t0", "dsA"),
            _fake_task("t1", "dsA"),
            _fake_task("t2", "dsB"),
            _fake_task("t3", "dsB"),
        ]
        self.suite = SimpleNamespace(
            id="synthetic.relay",
            title="Synthetic Relay",
            train=[t.id for t in self.tasks],
            holdout=[],
            digest="suite-digest",
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
            tasks=lambda _: list(self.tasks),
        )
        self.harnesses = {
            "seed": _fake_harness("seed", "seed"),
            "h_r1a": _fake_harness("r1a", "h_r1a"),
            "h_r1b": _fake_harness("r1b", "h_r1b"),
            "h_r2a": _fake_harness("r2a", "h_r2a"),
            "h_r2b": _fake_harness("r2b", "h_r2b"),
        }
        self.scores = {
            "seed": 0.10,
            "h_r1a": 0.11,
            "h_r1b": 0.14,  # wins Stage 1
            "h_r2a": 0.19,  # wins Stage 2 & Final Gate
            "h_r2b": 0.12,
        }

    def _seed_gen0(self, config: EvolveConfig) -> None:
        with Ledger(self.ledger_path) as ledger:
            ledger.append("evo:relay", "evolve_started", {
                "config": config.to_dict(),
                "suite": {"id": self.suite.id, "train": list(self.suite.train), "digest": self.suite.digest},
                "seed": {"digest": "seed", "behavior": "beh:seed", "name": "seed"},
            })
            ledger.append("evo:relay", "round_started", {"generation": 0, "incumbent": "seed",
                                                          "guidance": {t.id: None for t in self.tasks}})
            gen0_eps = [
                {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                 "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                 "score": self.scores["seed"], "predictions": str(self.root / f"g0-{t.id}.npz")}
                for t in self.tasks
            ]
            ledger.append("evo:relay", "episodes_finished", {"generation": 0, "episodes": gen0_eps})
            ledger.append("evo:relay", "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"})

    def test_two_stage_relay_end_to_end_and_resume(self):
        config = EvolveConfig(
            suite="synthetic.relay", generations=1, candidates=1, repeats=1,
            concurrency=2, relay_stages=2, relay_candidates=2, relay_batch=2, evolver_minutes=70,
        )
        self._seed_gen0(config)
        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        evolver_calls: list[dict] = []
        episode_calls: list[tuple[str, str | None, str, int | None]] = []

        def fake_run_evolver(**kwargs):
            evolver_calls.append({
                "starting": kwargs.get("starting").digest if kwargs.get("starting") else None,
                "starting_label": kwargs.get("starting_label"),
                "extra_archived": sorted((kwargs.get("extra_archived") or {}).keys()),
                "allow_discovery": kwargs.get("allow_discovery"),
                "stage_tag": kwargs.get("stage_tag"),
                "relay_note": kwargs.get("relay_note"),
                "candidates_requested": kwargs["settings"].candidates,
                "minutes": kwargs["settings"].minutes,
                "inherited": kwargs.get("inherited_discovery"),
            })
            stage_tag = kwargs.get("stage_tag") or ""
            if stage_tag == "-r1":
                cands = [
                    {"name": "a", "status": "proposed", "ok": True, "digest": "h_r1a",
                     "harness": self.harnesses["h_r1a"], "summary": "r1a", "proposal": "p" * 100,
                     "agent": asdict(self.harnesses["h_r1a"].agent), "changes": [], "problems": [], "warnings": []},
                    {"name": "b", "status": "proposed", "ok": True, "digest": "h_r1b",
                     "harness": self.harnesses["h_r1b"], "summary": "r1b", "proposal": "p" * 100,
                     "agent": asdict(self.harnesses["h_r1b"].agent), "changes": [], "problems": [], "warnings": []},
                ]
            else:
                cands = [
                    {"name": "a", "status": "proposed", "ok": True, "digest": "h_r2a",
                     "harness": self.harnesses["h_r2a"], "summary": "r2a refined", "proposal": "p" * 100,
                     "base": {"label": kwargs.get("starting_label"), "digest": kwargs["starting"].digest},
                     "agent": asdict(self.harnesses["h_r2a"].agent), "changes": [], "problems": [], "warnings": []},
                    {"name": "b", "status": "proposed", "ok": True, "digest": "h_r2b",
                     "harness": self.harnesses["h_r2b"], "summary": "r2b", "proposal": "p" * 100,
                     "base": {"label": kwargs.get("starting_label"), "digest": kwargs["starting"].digest},
                     "agent": asdict(self.harnesses["h_r2b"].agent), "changes": [], "problems": [], "warnings": []},
                ]
            research = {"mode": "autonomous", "web_search_calls": 0, "probes": [],
                        "records": [{"name": f"method{stage_tag}"}]}
            if stage_tag == "-r1":
                research["discovery"] = {"status": "partial", "records": [{"source": "https://example.test/m"}],
                                         "search_leads": [], "session": {"seconds": 60.0, "stalled_seconds": 0.0}}
            else:
                research["inherited_discovery"] = kwargs["inherited_discovery"]
            return {
                "session": {"status": "finished", "seconds": 12.0, "tokens": 5000, "metered_tokens": 2500,
                            "llm_calls": 3, "answered_calls": 3, "failed_calls": 0, "final_text": "done"},
                "candidates": cands, "method_research": research,
            }

        ep_counter = {"n": 0}

        def fake_episode(run_id, generation, harness, role, name, task, replicate, snapshot, plan_id,
                         first_attempt, *, relay_stage=None):
            ep_counter["n"] += 1
            episode_calls.append((role, name, task.id, relay_stage))
            ep_id = f"ep:sim-{ep_counter['n']}"
            return {
                "episode": ep_id, "task": task.id, "harness": harness.digest, "role": role,
                "candidate": name, "replicate": replicate, "guidance": snapshot.guidance[task.id],
                "status": "finished", "score": self.scores[harness.digest],
                "predictions": str(self.root / f"{ep_id}.npz"), "predictions_digest": "sha",
                "tokens": 1000, "metered_tokens": 500, "seconds": 5.0,
                **({"relay_stage": relay_stage} if relay_stage is not None else {}),
            }

        def fake_compare(pairs, gates, meta, confidence=0.95, **_kw):
            return SuiteDecision(
                adopted=True, reason="improved", delta=0.09, interval=(0.06, 0.12),
                confidence=confidence, task_confidence=0.95, basis="tasks_t",
                tasks=tuple({"task": p.task, "delta": 0.09, "candidate": 0.19, "incumbent": 0.10,
                             "interval": [0.06, 0.12], "replicates": [1, 1], "reason": "ok"} for p in pairs),
                cells={},
            )

        with patch("ecogym.evolution.loop.resolve", side_effect=self.harnesses.get), \
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"), \
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver), \
                patch("ecogym.evolution.loop.compare_suite", side_effect=fake_compare), \
                patch.object(evo, "_measurement", return_value="m1"), \
                patch.object(evo, "_episode", side_effect=fake_episode), \
                patch.object(evo, "_evaluation", return_value=object()), \
                patch.object(evo, "_record_template_attribution"):
            view = evo.view("evo:relay")
            evo._round("evo:relay", view, evo.state(view))

        # 2 evolver sessions: Stage 1 (from seed, discovery allowed) -> Stage 2 (from g1r1b, discovery off)
        self.assertEqual(len(evolver_calls), 2)
        self.assertEqual(evolver_calls[0]["starting"], "seed")
        self.assertTrue(evolver_calls[0]["allow_discovery"])
        self.assertEqual(evolver_calls[0]["candidates_requested"], 2)

        self.assertEqual(evolver_calls[1]["starting"], "h_r1b")
        self.assertEqual(evolver_calls[1]["starting_label"], "g1r1b")
        self.assertEqual(evolver_calls[1]["extra_archived"], ["g1r1a", "g1r1b"])
        self.assertFalse(evolver_calls[1]["allow_discovery"])
        self.assertIn("g1r1b", evolver_calls[1]["relay_note"])
        # V31 Pillar 5: 70 evolver minutes front-loaded 56%/44% across two stages ([39.2, 30.8]);
        # stage 2 reads the research stage 1 handed over
        self.assertEqual([call["minutes"] for call in evolver_calls], [39.2, 30.8])
        self.assertIsNone(evolver_calls[0]["inherited"])
        self.assertEqual(evolver_calls[1]["inherited"]["records"], [{"source": "https://example.test/m"}])

        # Screening reused Gen 0 incumbent baseline:
        # Stage 1 = 4 cand eps (r1a, r1b x 2 tasks)
        # Stage 2 = 6 cand eps (r2a, r2b, + carried leader g1r1b as r2_lead on complementary batch x 2 tasks)
        # Final = 8 paired eps (incumbent + finalist 'a' on all 4 tasks)
        stage1_eps = [c for c in episode_calls if c[3] == 1]
        stage2_eps = [c for c in episode_calls if c[3] == 2]
        final_eps = [c for c in episode_calls if c[3] is None]
        self.assertEqual(len(stage1_eps), 4)
        self.assertEqual(len(stage2_eps), 6)
        self.assertEqual(sum(name == "r2_lead" for _, name, *_ in stage2_eps), 2)
        self.assertTrue(all(role == "candidate" for role, *_ in stage1_eps + stage2_eps))
        # Stage 1 and Stage 2 screened complementary task subsets
        self.assertEqual({t for _, _, t, _ in stage1_eps} & {t for _, _, t, _ in stage2_eps}, set())
        self.assertEqual(
            {t for _, _, t, _ in stage1_eps} | {t for _, _, t, _ in stage2_eps},
            {t.id for t in self.tasks},
        )
        # Final gate ran fresh contemporary paired episodes (incumbent + finalist 'a' on all 4 tasks)
        self.assertEqual(len(final_eps), 8)
        self.assertEqual(sum(role == "incumbent" for role, *_ in final_eps), 4)
        self.assertEqual(sum(role == "candidate" and name == "a" for role, name, *_ in final_eps), 4)

        # Ledger fold, evolver_sessions accounting, per-stage evolver API, and adoption
        final_view = evo.view("evo:relay")
        self.assertEqual(final_view["incumbent"], "h_r2a")
        round1 = final_view["rounds"][-1]
        self.assertTrue(round1["finished"])
        self.assertEqual(round1["adopted"], "a")
        self.assertEqual(len(round1["relay_stages"]), 2)
        self.assertEqual(round1["relay_stages"][0]["leader"]["label"], "g1r1b")
        self.assertEqual(round1["relay_stages"][1]["leader"]["label"], "g1r2a")
        self.assertTrue(any(c.get("carried_leader") and c["digest"] == "h_r1b"
                            for c in round1["relay_stages"][1]["candidates"]))
        self.assertEqual(round1["candidates"][0]["relay_origin"]["label"], "g1r2a")
        self.assertEqual(len(evolver_sessions(final_view)), 2)
        # the round's research holds both stages': the last stage's session alone hid stage 1's discovery
        self.assertEqual(round1["evolver"]["method_research"].get("discovery"), None)
        self.assertEqual(round1["method_research"]["discovery"]["status"], "partial")
        self.assertEqual([item["name"] for item in round1["method_research"]["records"]],
                         ["method-r1", "method-r2"])
        self.assertNotIn("inherited_discovery", round1["method_research"])

        svc = Service(self.ledger_path)
        s1_view = svc.evolver_session("evo:relay", "1", steps="0", stage="1")
        s2_view = svc.evolver_session("evo:relay", "1", steps="0", stage="2")
        self.assertEqual(s1_view["stage"], 1)
        self.assertEqual(s2_view["stage"], 2)
        self.assertTrue(any(c.get("status") == "carried" for c in s2_view["candidates"]))

        # Evidence overview includes relay episodes
        fake_records = {
            ep["episode"]: {"scored": {"score": ep["score"], "cells": []}}
            for st in round1["relay_stages"] for ep in st["episodes"]
        }
        ov = overview(final_view, fake_records, [t.id for t in self.tasks],
                      {"seed": "seed", "h_r1b": "g1r1b", "h_r2a": "g1r2a"})
        self.assertIn("g1r1b", ov)

    def test_relay_resume_after_stage1_reuses_stage1_from_ledger(self):
        config = EvolveConfig(
            suite="synthetic.relay", generations=1, candidates=1, repeats=1,
            concurrency=2, relay_stages=2, relay_candidates=2, relay_batch=2, evolver_minutes=70,
        )
        self._seed_gen0(config)
        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        seen_stages: list[str] = []

        def interrupt_stage2(**kwargs):
            tag = kwargs.get("stage_tag") or ""
            seen_stages.append(tag)
            if tag == "-r2" and len(seen_stages) == 2:
                raise Cancelled("interrupted before stage 2")
            if tag == "-r1":
                return {
                    "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                                "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "s1"},
                    "candidates": [
                        {"name": "a", "status": "proposed", "ok": True, "digest": "h_r1b",
                         "harness": self.harnesses["h_r1b"], "summary": "r1b", "proposal": "p" * 100,
                         "agent": asdict(self.harnesses["h_r1b"].agent), "changes": [], "problems": [], "warnings": []},
                    ],
                }
            return {
                "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "s2"},
                "candidates": [
                    {"name": "a", "status": "proposed", "ok": True, "digest": "h_r2a",
                     "harness": self.harnesses["h_r2a"], "summary": "r2a", "proposal": "p" * 100,
                     "agent": asdict(self.harnesses["h_r2a"].agent), "changes": [], "problems": [], "warnings": []},
                ],
            }

        def fake_episode(run_id, generation, harness, role, name, task, replicate, snapshot, plan_id,
                         first_attempt, *, relay_stage=None):
            return {
                "episode": f"ep:{role}-{name}-{task.id}-{relay_stage}", "task": task.id, "harness": harness.digest,
                "role": role, "candidate": name, "replicate": replicate, "guidance": snapshot.guidance[task.id],
                "status": "finished", "score": self.scores[harness.digest],
                "predictions": str(self.root / "p.npz"), "predictions_digest": "sha",
                "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
            }

        def fake_compare(pairs, gates, meta, confidence=0.95, **_kw):
            return SuiteDecision(
                adopted=True, reason="improved", delta=0.09, interval=(0.06, 0.12),
                confidence=confidence, task_confidence=0.95, basis="tasks_t",
                tasks=tuple({"task": p.task, "delta": 0.09, "candidate": 0.19, "incumbent": 0.10,
                             "interval": [0.06, 0.12], "replicates": [1, 1], "reason": "ok"} for p in pairs),
                cells={},
            )

        with patch("ecogym.evolution.loop.resolve", side_effect=self.harnesses.get), \
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"), \
                patch("ecogym.evolution.loop.run_evolver", side_effect=interrupt_stage2), \
                patch("ecogym.evolution.loop.compare_suite", side_effect=fake_compare), \
                patch.object(evo, "_measurement", return_value="m1"), \
                patch.object(evo, "_episode", side_effect=fake_episode), \
                patch.object(evo, "_evaluation", return_value=object()), \
                patch.object(evo, "_record_template_attribution"):
            view = evo.view("evo:relay")
            with self.assertRaises(Cancelled):
                evo._round("evo:relay", view, evo.state(view))
            # Resume: Stage 1 must NOT be called again!
            resumed_view = evo.view("evo:relay")
            self.assertEqual(len(resumed_view["rounds"]), 2)
            self.assertEqual(len(resumed_view["rounds"][-1]["relay_stages"]), 1)
            evo._round("evo:relay", resumed_view, evo.state(resumed_view))

        # Called: -r1 once, -r2 (interrupted), -r2 (resumed) -> never re-ran -r1!
        self.assertEqual(seen_stages, ["-r1", "-r2", "-r2"])
        final_view = evo.view("evo:relay")
        self.assertEqual(len(final_view["rounds"]), 2)
        self.assertEqual(final_view["incumbent"], "h_r2a")

    def test_relay_all_worse_early_exit_skips_final_gate(self):
        config = EvolveConfig(
            suite="synthetic.relay", generations=1, candidates=1, repeats=1,
            concurrency=2, relay_stages=2, relay_candidates=2, relay_batch=2, evolver_minutes=70,
        )
        self._seed_gen0(config)
        with patch("ecogym.evolution.loop.suite_spec", return_value=self.suite):
            evo = Evolution(config, self.ledger_path)

        worse_scores = {"seed": 0.10, "h_r1a": 0.02, "h_r1b": 0.03, "h_r2a": 0.01, "h_r2b": 0.04}
        episode_calls: list[int | None] = []

        def fake_run_evolver(**kwargs):
            tag = kwargs.get("stage_tag") or ""
            keys = ("h_r1a", "h_r1b") if tag == "-r1" else ("h_r2a", "h_r2b")
            return {
                "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                            "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "bad"},
                "candidates": [
                    {"name": name, "status": "proposed", "ok": True, "digest": key,
                     "harness": self.harnesses[key], "summary": key, "proposal": "p" * 100,
                     "agent": asdict(self.harnesses[key].agent), "changes": [], "problems": [], "warnings": []}
                    for name, key in zip(("a", "b"), keys, strict=True)
                ],
            }

        def fake_episode(run_id, generation, harness, role, name, task, replicate, snapshot, plan_id,
                         first_attempt, *, relay_stage=None):
            episode_calls.append(relay_stage)
            return {
                "episode": f"ep:{role}-{name}-{task.id}-{relay_stage}", "task": task.id, "harness": harness.digest,
                "role": role, "candidate": name, "replicate": replicate, "guidance": snapshot.guidance[task.id],
                "status": "finished", "score": worse_scores[harness.digest],
                "predictions": str(self.root / "p.npz"), "predictions_digest": "sha",
                "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
            }

        with patch("ecogym.evolution.loop.resolve", side_effect=self.harnesses.get), \
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"), \
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver), \
                patch.object(evo, "_measurement", return_value="m1"), \
                patch.object(evo, "_episode", side_effect=fake_episode), \
                patch.object(evo, "_evaluation", return_value=object()), \
                patch.object(evo, "_record_template_attribution"):
            view = evo.view("evo:relay")
            evo._round("evo:relay", view, evo.state(view))

        # Final gate (relay_stage=None) must be skipped completely!
        self.assertNotIn(None, episode_calls)
        final_view = evo.view("evo:relay")
        round1 = final_view["rounds"][-1]
        self.assertTrue(round1["finished"])
        self.assertEqual(round1["outcome"], "relay_no_viable_candidate")
        self.assertEqual(final_view["incumbent"], "seed")

    def test_config_validation_and_service_catalog_defaults(self):
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s", relay_stages=0)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s", relay_stages=4)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s", relay_batch=-1)
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s", relay_candidates=7)
        restored = EvolveConfig.from_dict({"suite": "s"})
        self.assertEqual((restored.relay_stages, restored.relay_batch, restored.relay_candidates), (1, 0, 0))
        # V31 Pillar 5: MIN_STAGE_MINUTES=20.0 -> 39m collapses cleanly to 1 stage, 40m->2, 60m->3
        self.assertEqual([EvolveConfig(suite="s", relay_stages=3, evolver_minutes=minutes).stages
                          for minutes in (19, 39, 40, 59, 60)], [1, 1, 2, 2, 3])
        self.assertEqual(EvolveConfig(suite="s", relay_stages=2, evolver_minutes=35).episodes_per_round(8),
                         EvolveConfig(suite="s").episodes_per_round(8))
        self.assertEqual(EvolveConfig(suite="s", relay_stages=2, evolver_minutes=60, candidates=2,
                                      repeats=2).episodes_per_round(8), (16, 8 * 2 * 3 + 2 * 4 * 2))
        service = Service(self.ledger_path)
        defaults = service.catalog()["evolve_defaults"]
        self.assertEqual(defaults["relay_stages"], 1)
        self.assertEqual(defaults["relay_batch"], 0)
        self.assertEqual(defaults["relay_candidates"], 0)


if __name__ == "__main__":
    unittest.main()
