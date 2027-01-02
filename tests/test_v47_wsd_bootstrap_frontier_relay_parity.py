"""Comprehensive unit tests for V47 WS-D:
1. V47-RC-3: Split-lane relay incumbent parity (cross-lane ``feasibility_dominates_incumbent``
   neutralization + full ``1.0 * incumbent_voi_offset`` reconciliation in both
   ``_merge_split_lane_rankings`` and ``select_finalists``, preserving V41 prose-only
   anti-boost and ``protected_fast_track_finalist``).
2. V47-RC-6: Bootstrap frontier ``graduation_eligible`` specialist slot reservation in
   ``_select_bootstrap_frontier`` and full ``evaluated_records`` scanning in ``_pick_graduatable``.
3. V47-RC-12 (V46-ZHI-1): ``_episode_attribution`` attribution of pure ``zvp_compute_skip``
   tasks via ``paired_incumbent_episode`` so VOI, ``template_attribution`` completeness, and
   ``_auto_fast_track_status`` remain unbiased while preserving V35 real-over-ZVP invariants.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import JUDGE_PROTOCOL
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.loop import (
    BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
    SCORED_STAGE,
    Evolution,
    EvolveConfig,
    State,
    _auto_fast_track_status,
    _bootstrap_graduation_gate,
    _merge_split_lane_rankings,
    _select_bootstrap_frontier,
    digest,
)
from ecogym.evolution.records import build_zvp_compute_skip_entry
from ecogym.evolution.relay import (
    is_prose_or_memory_only_candidate,
    select_finalists,
)
from ecogym.harness import Harness, resolve
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_stage_eval(stage, score: float, *, seed: int = 0) -> Evaluation:
    """Create a deterministic ``Evaluation`` whose ``score()`` matches ``score``."""

    del seed
    obs = stage.observed
    base = stage.baseline
    err_base = base - obs
    raw_target = max(0.05, 1.0 - float(score))
    pred = obs + err_base * raw_target
    ev = Evaluation(Genome("m", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))
    cur = ev.score()
    if np.isfinite(cur) and abs(cur - score) > 1e-6:
        cur_ratio = max(1e-6, 1.0 - cur)
        scale = raw_target / cur_ratio
        pred2 = obs + (pred - obs) * scale
        ev = Evaluation(Genome("m", {}), stage, pred2, np.zeros(len(stage.cells), dtype=int))
    return ev


def _gh1_mode_b_live_stage_records() -> list[dict]:
    """Exact live replay fixture from ``v46_gh1_mode_b`` #278 (Stage 1) and #348 (Stage 2)."""

    s1_tasks = ["t_tom_1", "t_tom_2", "t_cuc_1", "t_cuc_2"]
    s2_tasks = ["t_tom_3", "t_tom_4", "t_cuc_3", "t_cuc_4"]
    r1a_cand = {
        "name": "r1a",
        "label": "g1r1a",
        "digest": "dig_r1a_cpu",
        "behavior": "beh_r1a_cpu",
        "template_only": True,
        "changes": [{"path": "template/predictor.py", "status": "modified"}],
    }
    r1b_cand = {
        "name": "r1b",
        "label": "g1r1b",
        "digest": "dig_r1b_cpu",
        "behavior": "beh_r1b_cpu",
        "template_only": True,
        "changes": [{"path": "template/predictor.py", "status": "modified"}],
    }
    r1c_cand = {
        "name": "r1c",
        "label": "g1r1c",
        "digest": "dig_r1c_tsfm",
        "behavior": "beh_r1c_tsfm",
        "template_only": False,
        "changes": [
            {"path": "template/predictor.py", "status": "modified"},
            {"path": "instructions.md", "status": "modified"},
        ],
    }
    r2_lead_cand = {
        **r1a_cand,
        "name": "r2_lead",
        "carried_leader": True,
    }
    r2a_cand = {
        "name": "r2a",
        "label": "g1r2a",
        "digest": "dig_r2a_tsfm",
        "behavior": "beh_r2a_tsfm",
        "base": {"digest": "dig_r1a_cpu"},
        "template_only": False,
        "changes": [
            {"path": "template/predictor.py", "status": "modified"},
            {"path": "skills/tsfm/SKILL.md", "status": "added"},
        ],
    }
    r2b_cand = {
        "name": "r2b",
        "label": "g1r2b",
        "digest": "dig_r2b_tsfm",
        "behavior": "beh_r2b_tsfm",
        "base": {"digest": "dig_r1c_tsfm"},
        "template_only": False,
        "changes": [
            {"path": "template/predictor.py", "status": "modified"},
            {"path": "skills/tsfm/SKILL.md", "status": "added"},
        ],
    }

    ft_inc_probes_s1 = {t: {"probe_pass_rate": 0.0, "probe_passed": False} for t in s1_tasks}
    ag_inc_probes_s1 = {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s1_tasks}
    ft_inc_probes_s2 = {t: {"probe_pass_rate": 0.0, "probe_passed": False} for t in s2_tasks}
    ag_inc_probes_s2 = {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s2_tasks}

    stage1 = {
        "stage": 1,
        "tasks": s1_tasks,
        "fast_track": False,
        "split_lane": True,
        "candidates": [r1a_cand, r1b_cand, r1c_cand],
        "episodes": [
            *[
                {
                    "role": "incumbent",
                    "task": t,
                    "status": "finished",
                    "score": 0.0,
                    "score_status": "ok",
                    "fast_track": True,
                    "scored_start": True,
                    "probes": {"probe_pass_rate": 0.0, "probe_passed": False},
                }
                for t in s1_tasks
            ],
            *[
                {
                    "role": "incumbent",
                    "task": t,
                    "status": "finished",
                    "score": sc,
                    "score_status": "ok",
                    "fast_track": False,
                    "probes": {"probe_pass_rate": 1.0, "probe_passed": True},
                }
                for t, sc in zip(s1_tasks, (0.3661, -0.1193, 0.1999, 0.1122), strict=True)
            ],
        ],
        "ranking": [
            {
                "name": "r1a",
                "label": "g1r1a",
                "digest": "dig_r1a_cpu",
                "behavior": "beh_r1a_cpu",
                "eval_lane": "fast_track",
                "paired": 4,
                "total_tasks": 4,
                "better": 4,
                "mean_score": 0.20084,
                "incumbent_mean": 0.0,
                "mean_delta": 0.20084,
                "hl_delta": 0.201157,
                "robust_delta": 0.201157,
                "min_delta": 0.017366,
                "win_rate": 1.0,
                "beats_incumbent": True,
                "feasibility_dominates_incumbent": True,
                "incumbent_feasible": False,
                "feasible": True,
                "probe_feasible": True,
                "diag_feasible": True,
                "probe_deficit": 0.0,
                "probe_pass_rate": 0.85,
                "candidate_replicates": 1,
                "incumbent_task_probes": ft_inc_probes_s1,
                "task_probes": {t: {"probe_pass_rate": 0.85, "probe_passed": True} for t in s1_tasks},
                "task_deltas": [
                    {"task": "t_tom_1", "incumbent": 0.0, "candidate": 0.3632, "delta": 0.3632},
                    {"task": "t_tom_2", "incumbent": 0.0, "candidate": 0.0174, "delta": 0.0174},
                    {"task": "t_cuc_1", "incumbent": 0.0, "candidate": 0.2318, "delta": 0.2318},
                    {"task": "t_cuc_2", "incumbent": 0.0, "candidate": 0.1909, "delta": 0.1909},
                ],
            },
            {
                "name": "r1c",
                "label": "g1r1c",
                "digest": "dig_r1c_tsfm",
                "behavior": "beh_r1c_tsfm",
                "eval_lane": "agent",
                "paired": 4,
                "total_tasks": 4,
                "better": 4,
                "mean_score": 0.379546,
                "incumbent_mean": 0.139727,
                "mean_delta": 0.239819,
                "hl_delta": 0.190785,
                "robust_delta": 0.190785,
                "min_delta": 0.141416,
                "win_rate": 1.0,
                "beats_incumbent": True,
                "incumbent_feasible": True,
                "feasible": True,
                "probe_feasible": True,
                "diag_feasible": True,
                "probe_deficit": 0.0,
                "probe_pass_rate": 0.80,
                "candidate_replicates": 1,
                "changes": r1c_cand["changes"],
                "incumbent_task_probes": ag_inc_probes_s1,
                "task_probes": {t: {"probe_pass_rate": 0.80, "probe_passed": True} for t in s1_tasks},
                "task_deltas": [
                    {"task": "t_tom_1", "incumbent": 0.3661, "candidate": 0.5672, "delta": 0.2011},
                    {"task": "t_tom_2", "incumbent": -0.1193, "candidate": 0.3375, "delta": 0.4568},
                    {"task": "t_cuc_1", "incumbent": 0.1999, "candidate": 0.3599, "delta": 0.1600},
                    {"task": "t_cuc_2", "incumbent": 0.1122, "candidate": 0.2536, "delta": 0.1414},
                ],
            },
            {
                "name": "r1b",
                "label": "g1r1b",
                "digest": "dig_r1b_cpu",
                "behavior": "beh_r1b_cpu",
                "eval_lane": "fast_track",
                "paired": 4,
                "total_tasks": 4,
                "better": 3,
                "mean_score": 0.176948,
                "incumbent_mean": 0.0,
                "mean_delta": 0.176948,
                "hl_delta": 0.17234,
                "robust_delta": 0.17234,
                "min_delta": -0.043707,
                "win_rate": 0.75,
                "beats_incumbent": True,
                "feasibility_dominates_incumbent": True,
                "incumbent_feasible": False,
                "feasible": True,
                "probe_feasible": True,
                "diag_feasible": True,
                "probe_deficit": 0.0,
                "probe_pass_rate": 0.85,
                "candidate_replicates": 1,
                "incumbent_task_probes": ft_inc_probes_s1,
                "task_probes": {t: {"probe_pass_rate": 0.85, "probe_passed": True} for t in s1_tasks},
                "task_deltas": [
                    {"task": "t_tom_1", "incumbent": 0.0, "candidate": 0.3507, "delta": 0.3507},
                    {"task": "t_tom_2", "incumbent": 0.0, "candidate": -0.0437, "delta": -0.0437},
                    {"task": "t_cuc_1", "incumbent": 0.0, "candidate": 0.2203, "delta": 0.2203},
                    {"task": "t_cuc_2", "incumbent": 0.0, "candidate": 0.1805, "delta": 0.1805},
                ],
            },
        ],
    }

    stage2 = {
        "stage": 2,
        "tasks": s2_tasks,
        "fast_track": False,
        "split_lane": True,
        "candidates": [r2_lead_cand, r2a_cand, r2b_cand],
        "episodes": [
            *[
                {
                    "role": "incumbent",
                    "task": t,
                    "status": "finished",
                    "score": 0.0,
                    "score_status": "ok",
                    "fast_track": True,
                    "scored_start": True,
                    "probes": {"probe_pass_rate": 0.0, "probe_passed": False},
                }
                for t in s2_tasks
            ],
            *[
                {
                    "role": "incumbent",
                    "task": t,
                    "status": "finished",
                    "score": sc,
                    "score_status": "ok",
                    "fast_track": False,
                    "probes": {"probe_pass_rate": 1.0, "probe_passed": True},
                }
                for t, sc in zip(s2_tasks, (0.0908, 0.0809, 0.2042, 0.1895), strict=True)
            ],
        ],
        "ranking": [
            {
                "name": "r2_lead",
                "label": "g1r1a",
                "digest": "dig_r1a_cpu",
                "behavior": "beh_r1a_cpu",
                "eval_lane": "fast_track",
                "paired": 4,
                "total_tasks": 4,
                "better": 4,
                "mean_score": 0.238477,
                "incumbent_mean": 0.0,
                "mean_delta": 0.238477,
                "hl_delta": 0.230998,
                "robust_delta": 0.230998,
                "min_delta": 0.219263,
                "win_rate": 1.0,
                "beats_incumbent": True,
                "feasibility_dominates_incumbent": True,
                "incumbent_feasible": False,
                "feasible": True,
                "probe_feasible": True,
                "diag_feasible": True,
                "probe_deficit": 0.0,
                "probe_pass_rate": 0.85,
                "candidate_replicates": 1,
                "incumbent_task_probes": ft_inc_probes_s2,
                "task_probes": {t: {"probe_pass_rate": 0.85, "probe_passed": True} for t in s2_tasks},
                "task_deltas": [
                    {"task": "t_tom_3", "incumbent": 0.0, "candidate": 0.2300, "delta": 0.2300},
                    {"task": "t_tom_4", "incumbent": 0.0, "candidate": 0.2193, "delta": 0.2193},
                    {"task": "t_cuc_3", "incumbent": 0.0, "candidate": 0.2733, "delta": 0.2733},
                    {"task": "t_cuc_4", "incumbent": 0.0, "candidate": 0.2313, "delta": 0.2313},
                ],
            },
            {
                "name": "r2b",
                "label": "g1r2b",
                "digest": "dig_r2b_tsfm",
                "behavior": "beh_r2b_tsfm",
                "eval_lane": "agent",
                "paired": 4,
                "total_tasks": 4,
                "better": 4,
                "mean_score": 0.336047,
                "incumbent_mean": 0.14136,
                "mean_delta": 0.194687,
                "hl_delta": 0.194687,
                "robust_delta": 0.194687,
                "min_delta": 0.128104,
                "win_rate": 1.0,
                "beats_incumbent": True,
                "incumbent_feasible": True,
                "feasible": True,
                "probe_feasible": True,
                "diag_feasible": True,
                "probe_deficit": 0.0,
                "probe_pass_rate": 1.0,
                "candidate_replicates": 1,
                "changes": r2b_cand["changes"],
                "incumbent_task_probes": ag_inc_probes_s2,
                "task_probes": {t: {"probe_pass_rate": 1.0, "probe_passed": True} for t in s2_tasks},
                "task_deltas": [
                    {"task": "t_tom_3", "incumbent": 0.0908, "candidate": 0.3056, "delta": 0.2148},
                    {"task": "t_tom_4", "incumbent": 0.0809, "candidate": 0.3296, "delta": 0.2487},
                    {"task": "t_cuc_3", "incumbent": 0.2042, "candidate": 0.3914, "delta": 0.1872},
                    {"task": "t_cuc_4", "incumbent": 0.1895, "candidate": 0.3176, "delta": 0.1281},
                ],
            },
            {
                "name": "r2a",
                "label": "g1r2a",
                "digest": "dig_r2a_tsfm",
                "behavior": "beh_r2a_tsfm",
                "eval_lane": "agent",
                "paired": 4,
                "total_tasks": 4,
                "better": 4,
                "mean_score": 0.364791,
                "incumbent_mean": 0.14136,
                "mean_delta": 0.223431,
                "hl_delta": 0.223431,
                "robust_delta": 0.223431,
                "min_delta": 0.081469,
                "win_rate": 1.0,
                "beats_incumbent": True,
                "incumbent_feasible": True,
                "feasible": True,
                "probe_feasible": True,
                "diag_feasible": True,
                "probe_deficit": 0.0,
                "probe_pass_rate": 0.90,
                "candidate_replicates": 1,
                "changes": r2a_cand["changes"],
                "incumbent_task_probes": ag_inc_probes_s2,
                "task_probes": {t: {"probe_pass_rate": 0.90, "probe_passed": True} for t in s2_tasks},
                "task_deltas": [
                    {"task": "t_tom_3", "incumbent": 0.0908, "candidate": 0.2532, "delta": 0.1624},
                    {"task": "t_tom_4", "incumbent": 0.0809, "candidate": 0.4850, "delta": 0.4041},
                    {"task": "t_cuc_3", "incumbent": 0.2042, "candidate": 0.2857, "delta": 0.0815},
                    {"task": "t_cuc_4", "incumbent": 0.1895, "candidate": 0.4353, "delta": 0.2458},
                ],
            },
        ],
    }
    return [stage1, stage2]


class TestV47RC3SplitLaneRelayIncumbentParity(unittest.TestCase):
    """V47-RC-3: Split-lane cross-lane feas_dom neutralization & full 1.0 * incumbent_voi_offset parity."""

    def test_merge_split_lane_rankings_gh1_mode_b_s1_and_s2_replay(self) -> None:
        stage1, stage2 = _gh1_mode_b_live_stage_records()
        s1_ft = [r for r in stage1["ranking"] if r["eval_lane"] == "fast_track"]
        s1_ag = [r for r in stage1["ranking"] if r["eval_lane"] == "agent"]
        merged_s1 = _merge_split_lane_rankings(
            s1_ft,
            s1_ag,
            constraints_active=True,
            task_cap=0.03,
            incumbent_voi_offset=0.139727,
            protected_workflow_slot=True,
        )
        # Mode B r1c (0.3795, +0.2398 vs 0.140) MUST outrank pure-CPU r1a (0.2008 vs 0.0, feas_dom=True)
        self.assertEqual(merged_s1[0]["name"], "r1c")
        self.assertEqual(merged_s1[1]["name"], "r1a")

        s2_ft = [r for r in stage2["ranking"] if r["eval_lane"] == "fast_track"]
        s2_ag = [r for r in stage2["ranking"] if r["eval_lane"] == "agent"]
        merged_s2 = _merge_split_lane_rankings(
            s2_ft,
            s2_ag,
            constraints_active=True,
            task_cap=0.03,
            incumbent_voi_offset=0.14136,
            protected_workflow_slot=True,
        )
        # BOTH Mode B winners r2b (0.3360, Pr 100%) and r2a (0.3648, Pr 90%) MUST outrank pure-CPU r2_lead!
        self.assertEqual([r["name"] for r in merged_s2[:2]], ["r2b", "r2a"])
        self.assertEqual(merged_s2[2]["name"], "r2_lead")

    def test_merge_split_lane_preserves_v41_prose_only_anti_boost_and_infeasible_veto(self) -> None:
        ft_row = {
            "name": "ft_strong",
            "eval_lane": "fast_track",
            "paired": 4,
            "total_tasks": 4,
            "beats_incumbent": True,
            "feasibility_dominates_incumbent": True,
            "feasible": True,
            "probe_deficit": 0.0,
            "robust_delta": 0.220,
            "mean_delta": 0.220,
            "min_delta": 0.150,
            "mean_score": 0.220,
            "win_rate": 1.0,
        }
        prose_agent = {
            "name": "ag_prose_only",
            "eval_lane": "agent",
            "paired": 4,
            "total_tasks": 4,
            "beats_incumbent": True,
            "feasible": True,
            "probe_deficit": 0.0,
            "robust_delta": 0.015,
            "mean_delta": 0.015,
            "min_delta": 0.005,
            "mean_score": 0.156,
            "win_rate": 1.0,
            "candidate_replicates": 1,
            "changes": [{"path": "memory/lessons.md", "status": "modified", "added": 6, "removed": 0}],
            "task_deltas": [
                {"task": f"t{i}", "incumbent": 0.141, "candidate": 0.156, "delta": 0.015}
                for i in range(4)
            ],
        }
        self.assertTrue(is_prose_or_memory_only_candidate(prose_agent))
        merged = _merge_split_lane_rankings(
            [ft_row],
            [prose_agent],
            constraints_active=True,
            incumbent_voi_offset=0.141,
            protected_workflow_slot=True,
        )
        # Pure prose/memory edit receives ZERO voi_offset boost -> ft_strong wins!
        self.assertEqual(merged[0]["name"], "ft_strong")

        # Even against a smaller FT template (+0.020), a noisy prose-only edit (+0.0104) must NOT get boosted
        small_ft = {**ft_row, "name": "ft_small", "robust_delta": 0.020, "mean_delta": 0.020}
        merged_small = _merge_split_lane_rankings(
            [small_ft],
            [prose_agent],
            constraints_active=True,
            incumbent_voi_offset=0.141,
        )
        self.assertEqual(merged_small[0]["name"], "ft_small")

        # Infeasible agent_lane candidate MUST still lose to feasible ft_lane even with large voi_offset
        infeas_agent = {
            "name": "ag_infeas",
            "eval_lane": "agent",
            "paired": 4,
            "total_tasks": 4,
            "beats_incumbent": True,
            "feasible": False,
            "probe_deficit": 0.25,
            "robust_delta": 0.300,
            "mean_delta": 0.300,
            "min_delta": 0.200,
            "mean_score": 0.441,
            "win_rate": 1.0,
            "changes": [{"path": "template/predictor.py", "status": "modified"}],
        }
        merged_inf = _merge_split_lane_rankings(
            [ft_row],
            [infeas_agent],
            constraints_active=True,
            incumbent_voi_offset=0.200,
        )
        self.assertEqual(merged_inf[0]["name"], "ft_strong")

        # Single-lane (non-mixed) retains feas_dom lexicographic ordering intact
        ft_dom = {**ft_row, "name": "ft_dom", "robust_delta": 0.050, "mean_delta": 0.050}
        ft_nodom = {
            **ft_row,
            "name": "ft_nodom",
            "feasibility_dominates_incumbent": False,
            "robust_delta": 0.100,
            "mean_delta": 0.100,
        }
        single_ft = _merge_split_lane_rankings([ft_nodom, ft_dom], [], constraints_active=True)
        self.assertEqual(single_ft[0]["name"], "ft_dom")

    def test_select_finalists_gh1_mode_b_replay_promotes_mode_b_and_preserves_protected_ft(self) -> None:
        stages = _gh1_mode_b_live_stage_records()

        # 1) Explicit incumbent_voi_offset=0.140544 with limit=1
        sel1 = select_finalists(
            stages,
            limit=1,
            min_delta=0.005,
            task_cap=0.03,
            required_probe_pass_rate=0.70,
            incumbent_is_naive_template=True,
            incumbent_voi_offset=0.140544,
        )
        self.assertEqual(len(sel1), 1)
        self.assertEqual(sel1[0]["digest"], "dig_r2b_tsfm")
        self.assertEqual(sel1[0]["relay_origin"]["eval_lane"], "agent")
        self.assertTrue(sel1[0]["relay_origin"]["h2h_champion"])
        self.assertGreater(sel1[0]["relay_origin"]["voi_aligned_delta"], 0.30)
        # Protected zero-regression FT companion (r1a) MUST ride along at zero agent cost!
        self.assertEqual(len(sel1.protected_fast_track_finalists), 1)
        ft_comp = sel1.protected_fast_track_finalists[0]
        self.assertEqual(ft_comp["digest"], "dig_r1a_cpu")
        self.assertTrue(ft_comp["fast_track_only_gate"])
        self.assertTrue(ft_comp["protected_fast_track_finalist"])

        # 2) Auto-inference without explicit incumbent_voi_offset (naive seed template 0.0 vs agent 0.141)
        sel2_auto = select_finalists(
            stages,
            limit=2,
            min_delta=0.005,
            task_cap=0.03,
            required_probe_pass_rate=0.70,
            incumbent_is_naive_template=True,
        )
        self.assertEqual([c["digest"] for c in sel2_auto], ["dig_r2b_tsfm", "dig_r2a_tsfm"])
        self.assertEqual(
            [c["digest"] for c in sel2_auto.protected_fast_track_finalists],
            ["dig_r1a_cpu"],
        )

        # 3) include_protected_fast_track=True at limit=1 yields [Mode B winner, protected FT companion]
        sel_inc = select_finalists(
            stages,
            limit=1,
            min_delta=0.005,
            task_cap=0.03,
            required_probe_pass_rate=0.70,
            incumbent_is_naive_template=True,
            include_protected_fast_track=True,
        )
        self.assertEqual([c["digest"] for c in sel_inc], ["dig_r2b_tsfm", "dig_r1a_cpu"])

    def test_select_finalists_prose_only_anti_boost_under_large_voi_offset(self) -> None:
        tasks = ["t0", "t1", "t2", "t3"]
        stage = {
            "stage": 1,
            "tasks": tasks,
            "split_lane": True,
            "candidates": [
                {
                    "name": "c_ft",
                    "label": "g1c_ft",
                    "digest": "dig_ft",
                    "behavior": "beh_ft",
                    "template_only": True,
                    "changes": [{"path": "template/predictor.py", "status": "modified"}],
                },
                {
                    "name": "c_prose",
                    "label": "g1c_prose",
                    "digest": "dig_prose",
                    "behavior": "beh_prose",
                    "template_only": False,
                    "changes": [{"path": "memory/lessons.md", "status": "modified"}],
                },
            ],
            "episodes": [],
            "ranking": [
                {
                    "name": "c_ft",
                    "label": "g1c_ft",
                    "digest": "dig_ft",
                    "behavior": "beh_ft",
                    "eval_lane": "fast_track",
                    "paired": 4,
                    "total_tasks": 4,
                    "better": 4,
                    "mean_score": 0.250,
                    "incumbent_mean": 0.0,
                    "mean_delta": 0.250,
                    "hl_delta": 0.250,
                    "robust_delta": 0.250,
                    "min_delta": 0.220,
                    "beats_incumbent": True,
                    "feasibility_dominates_incumbent": True,
                    "feasible": True,
                    "probe_feasible": True,
                    "diag_feasible": True,
                    "probe_deficit": 0.0,
                    "task_deltas": [
                        {"task": t, "incumbent": 0.0, "candidate": 0.250, "delta": 0.250}
                        for t in tasks
                    ],
                },
                {
                    "name": "c_prose",
                    "label": "g1c_prose",
                    "digest": "dig_prose",
                    "behavior": "beh_prose",
                    "eval_lane": "agent",
                    "paired": 4,
                    "total_tasks": 4,
                    "better": 4,
                    "mean_score": 0.150,
                    "incumbent_mean": 0.141,
                    "mean_delta": 0.009,
                    "hl_delta": 0.009,
                    "robust_delta": 0.009,
                    "min_delta": 0.007,
                    "beats_incumbent": True,
                    "feasible": True,
                    "probe_feasible": True,
                    "diag_feasible": True,
                    "probe_deficit": 0.0,
                    "candidate_replicates": 1,
                    "changes": [{"path": "memory/lessons.md", "status": "modified"}],
                    "task_deltas": [
                        {"task": t, "incumbent": 0.141, "candidate": 0.150, "delta": 0.009}
                        for t in tasks
                    ],
                },
            ],
        }
        sel = select_finalists(
            [stage],
            limit=1,
            incumbent_is_naive_template=True,
            incumbent_voi_offset=0.141,
        )
        self.assertEqual([c["digest"] for c in sel], ["dig_ft"])
        self.assertNotIn("voi_aligned_delta", sel[0]["relay_origin"])

    def test_promote_relay_finalists_wires_incumbent_voi_offset_end_to_end(self) -> None:
        stages = _gh1_mode_b_live_stage_records()
        all_tids = [*stages[0]["tasks"], *stages[1]["tasks"]]
        probe_decl = (SimpleNamespace(name="p0"),)
        tasks = [
            SimpleNamespace(id=tid, dataset="tom" if "tom" in tid else "cuc", probes=probe_decl, diagnostics=())
            for tid in all_tids
        ]
        suite = SimpleNamespace(
            id="s_wsd_rc3",
            title="s_wsd_rc3",
            train=all_tids,
            holdout=[],
            digest="sd_rc3",
            gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, min_delta=0.005, task_cap=0.03),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        seed = resolve("seed")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = EvolveConfig(suite="s_wsd_rc3", candidates=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            fake_harnesses = {}
            for dig, nm in (
                (seed.digest, "seed"),
                ("dig_r1a_cpu", "r1a"),
                ("dig_r2a_tsfm", "r2a"),
                ("dig_r2b_tsfm", "r2b"),
            ):
                fake_harnesses[dig] = SimpleNamespace(digest=dig, name=nm, root=seed.root)

            view = {
                "seed": {"digest": seed.digest, "smoke": {"score": 0.0}},
                "incumbent": seed.digest,
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "template_attribution": {
                            "arms": {
                                "incumbent": {
                                    "harness": seed.digest,
                                    "tasks": {
                                        tid: {
                                            "episode_mean": sc,
                                            "template": {"status": "ok", "score": 0.0},
                                        }
                                        for tid, sc in zip(
                                            all_tids,
                                            (0.3661, -0.1193, 0.1999, 0.1122, 0.0908, 0.0809, 0.2042, 0.1895),
                                            strict=True,
                                        )
                                    },
                                }
                            }
                        },
                    }
                ],
            }
            computed_voi = evo._split_lane_incumbent_voi_offset(view, seed, stages)
            self.assertIsNotNone(computed_voi)
            self.assertAlmostEqual(computed_voi, 0.140538, places=4)

            with (
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: fake_harnesses[d]),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"),
                patch("ecogym.evolution.loop._recompute_finalist_overlap_warnings", return_value={}),
            ):
                promoted = evo._promote_relay_finalists("evo:rc3", 1, seed, stages, view=view)

            # Slot a = Mode B r2b (agent winner); Slot b = protected zero-regression FT companion r1a!
            self.assertEqual([p["digest"] for p in promoted], ["dig_r2b_tsfm", "dig_r1a_cpu"])
            self.assertFalse(promoted[0].get("fast_track_only_gate", False))
            self.assertTrue(promoted[1].get("fast_track_only_gate"))


class TestV47RC6BootstrapFrontierGraduationSlot(unittest.TestCase):
    """V47-RC-6: Reserve a graduation_eligible slot in _select_bootstrap_frontier & scan evaluated_records."""

    def _gh1_mode_b_bootstrap_candidates(self) -> tuple[list[dict], dict[str, float]]:
        group_inc_agent = {"agc_cucumber_2018_v2": 0.175, "agc_tomato_2019_v2": 0.106}
        b2a = {
            "label": "b2a",
            "digest": "dig_b2a",
            "behavior": "beh_b2a",
            "det_score": 0.195591,
            "probe_pass_rate": 0.90,
            "probe_passed": True,
            "diag_passed": True,
            "hard_gates_passed": True,
            "group_balanced": True,
            "task_scores": {"t0": 0.25, "t1": 0.22, "t2": 0.28, "t3": -0.069333},
            "group_scores": {"agc_cucumber_2018_v2": 0.225, "agc_tomato_2019_v2": 0.166},
        }
        b3b = {
            "label": "b3b",
            "digest": "dig_b3b",
            "behavior": "beh_b3b",
            "det_score": 0.185804,
            "probe_pass_rate": 0.90,
            "probe_passed": True,
            "diag_passed": True,
            "hard_gates_passed": True,
            "group_balanced": True,
            "task_scores": {"t0": 0.24, "t1": 0.21, "t2": 0.26, "t3": -0.062849},
            "group_scores": {"agc_cucumber_2018_v2": 0.215489, "agc_tomato_2019_v2": 0.156119},
        }
        b3a = {
            "label": "b3a",
            "digest": "dig_b3a",
            "behavior": "beh_b3a",
            "det_score": 0.182604,
            "probe_pass_rate": 0.90,
            "probe_passed": True,
            "diag_passed": True,
            "hard_gates_passed": True,
            "group_balanced": True,
            "task_scores": {"t0": 0.23, "t1": 0.20, "t2": 0.24, "t3": -0.02005},
            "group_scores": {"agc_cucumber_2018_v2": 0.208989, "agc_tomato_2019_v2": 0.15622},
        }
        return [b2a, b3b, b3a], group_inc_agent

    def test_select_bootstrap_frontier_reserves_graduation_eligible_slot_gh1_mode_b_replay(self) -> None:
        cands, group_inc = self._gh1_mode_b_bootstrap_candidates()
        inc_tpl = 0.0
        inc_agent = 0.140544

        def _rank(it):
            return (1 if it.get("hard_gates_passed") else 0, it.get("det_score") or -1e9)

        def _grad_ok(it):
            if not it.get("hard_gates_passed"):
                return False
            ok, _ = _bootstrap_graduation_gate(
                it,
                inc_tpl_score=inc_tpl,
                inc_agent_score=inc_agent,
                group_inc_agent=group_inc,
                max_group_deficit=BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
                reason_prefix="frontier",
            )
            return ok

        # Confirm b2a & b3b fail task_collapse while b3a passes
        self.assertFalse(_grad_ok(cands[0]))
        self.assertFalse(_grad_ok(cands[1]))
        self.assertTrue(_grad_ok(cands[2]))

        # Even at max_saved=2, b3a MUST be preserved alongside overall leader b2a!
        frontier_2 = _select_bootstrap_frontier(
            cands,
            rank_fn=_rank,
            inc_tpl_score=inc_tpl,
            group_names=tuple(sorted(group_inc)),
            base_width=2,
            max_saved=2,
            graduation_eligible_fn=_grad_ok,
        )
        self.assertEqual([c["label"] for c in frontier_2], ["b2a", "b3a"])
        self.assertEqual(frontier_2[0]["frontier_role"], "overall")
        self.assertEqual(frontier_2[1]["frontier_role"], "graduation_eligible")

        # When overall leader IS already graduation-eligible, do not consume a redundant graduation slot
        cands_ok = [
            {**cands[2], "label": "b_top", "digest": "d_top", "behavior": "beh_top", "det_score": 0.25},
            cands[1],
        ]
        frontier_ok = _select_bootstrap_frontier(
            cands_ok,
            rank_fn=_rank,
            inc_tpl_score=inc_tpl,
            group_names=tuple(sorted(group_inc)),
            base_width=2,
            max_saved=2,
            graduation_eligible_fn=_grad_ok,
        )
        self.assertEqual([c["frontier_role"] for c in frontier_ok], ["overall", "runner_up"])

    def test_bootstrap_template_graduates_b3a_instead_of_evicting_for_collapsed_b2a_b3b(self) -> None:
        """Full _bootstrap_template replay of gh1_mode_b #181 -> #190 (and strict max_saved=1 scan)."""

        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="cuc0", dataset="cuc", probes=()),
            SimpleNamespace(id="cuc1", dataset="cuc", probes=()),
            SimpleNamespace(id="tom0", dataset="tom", probes=()),
            SimpleNamespace(id="tom1", dataset="tom", probes=()),
        ]
        suite = SimpleNamespace(
            id="s_boot_rc6",
            title="s_boot_rc6",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_boot_rc6",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda _: tasks,
        )
        seed = resolve("seed")

        def _make_score_eval(target_sc: float) -> SimpleNamespace:
            return SimpleNamespace(
                score=lambda s=target_sc: s,
                predicted=np.ones_like(stage.observed),
                observed=stage.observed,
                baseline=stage.baseline,
                stage=stage,
            )

        def _run_bootstrap_case(*, cap_override: int | None = None) -> tuple[dict | None, dict]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                lp = root / "ledger.sqlite3"
                cfg = EvolveConfig(
                    suite="s_boot_rc6",
                    generations=1,
                    candidates=2,
                    repeats=2,
                    concurrency=2,
                    bootstrap_max_steps=2,
                    auto_fast_track=True,
                )
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, lp)
                evo.benches = {t.id: bench for t in tasks}

                # Create 3 distinct real harnesses so resolve() works cleanly
                harnesses: dict[str, Harness] = {seed.digest: seed}
                for tag in ("b1_collapsed", "b2_collapsed", "b2_grad"):
                    hdir = root / tag
                    shutil.copytree(seed.root, hdir)
                    (hdir / "template" / "predictor.py").write_text(
                        (hdir / "template" / "predictor.py").read_text(encoding="utf-8") + f"\n# {tag}\n",
                        encoding="utf-8",
                    )
                    hobj = Harness.load(hdir)
                    harnesses[tag] = hobj
                    harnesses[hobj.digest] = hobj

                score_table = {
                    seed.digest: {"cuc0": 0.0, "cuc1": 0.0, "tom0": 0.0, "tom1": 0.0},
                    # Step 1 leader: high mean 0.1956, task collapse on tom1 = -0.0693
                    harnesses["b1_collapsed"].digest: {
                        "cuc0": 0.250, "cuc1": 0.210, "tom0": 0.3917, "tom1": -0.069333,
                    },
                    # Step 2 runner-up: mean 0.1858, task collapse on tom1 = -0.0628
                    harnesses["b2_collapsed"].digest: {
                        "cuc0": 0.240, "cuc1": 0.200, "tom0": 0.3661, "tom1": -0.062849,
                    },
                    # Step 2 sole graduatable: mean 0.1826, min_task = -0.02005 (PASSES gate!)
                    harnesses["b2_grad"].digest: {
                        "cuc0": 0.230, "cuc1": 0.195, "tom0": 0.3255, "tom1": -0.02005,
                    },
                }

                run_id = "evo:v47:boot_rc6"
                with Ledger(lp) as ledger:
                    ledger.append(run_id, "evolve_started", {
                        "config": cfg.to_dict(),
                        "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                        "seed": {"digest": seed.digest, "behavior": "beh_seed", "name": "seed"},
                    })
                    ledger.append(run_id, "round_started", {"generation": 0, "incumbent": seed.digest})
                    ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                    ledger.append(
                        run_id,
                        "round_finished",
                        {"generation": 0, "incumbent": seed.digest, "outcome": "baseline"},
                    )
                    ledger.append(run_id, "template_attribution_checked", {
                        "generation": 0,
                        "round_plan": "p0",
                        "arms": {
                            "incumbent": {
                                "harness": seed.digest,
                                "tasks": {
                                    t.id: {
                                        "episode_count": 4,
                                        "episode_mean": 0.16 if t.dataset == "cuc" else 0.12,
                                        "template": {"status": "ok", "score": 0.0},
                                    }
                                    for t in tasks
                                },
                            }
                        },
                    })

                step_call = {"n": 0}

                def _fake_evolver_session(*_a, **_kw):
                    step_call["n"] += 1
                    if step_call["n"] == 1:
                        h1 = harnesses["b1_collapsed"]
                        return {
                            "candidates": [{
                                "name": "a",
                                "status": "proposed",
                                "ok": True,
                                "digest": h1.digest,
                                "behavior": "beh_b1_collapsed",
                                "harness": h1,
                                "agent": asdict(h1.agent),
                                "problems": [],
                                "warnings": [],
                                "changes": [{"path": "template/predictor.py", "patch": "+# b1_collapsed"}],
                            }],
                            "session": {"status": "finished", "model": "m"},
                        }
                    h2c = harnesses["b2_collapsed"]
                    h2g = harnesses["b2_grad"]
                    return {
                        "candidates": [
                            {
                                "name": "a",
                                "status": "proposed",
                                "ok": True,
                                "digest": h2g.digest,
                                "behavior": "beh_b2_grad",
                                "harness": h2g,
                                "agent": asdict(h2g.agent),
                                "problems": [],
                                "warnings": [],
                                "changes": [{"path": "template/predictor.py", "patch": "+# b2_grad"}],
                            },
                            {
                                "name": "b",
                                "status": "proposed",
                                "ok": True,
                                "digest": h2c.digest,
                                "behavior": "beh_b2_collapsed",
                                "harness": h2c,
                                "agent": asdict(h2c.agent),
                                "problems": [],
                                "warnings": [],
                                "changes": [{"path": "template/predictor.py", "patch": "+# b2_collapsed"}],
                            },
                        ],
                        "session": {"status": "finished", "model": "m"},
                    }

                def _fake_ft(_rid, _gen, jobs, _snap, _pid, **_kw):
                    out = []
                    for h, role, cname in jobs:
                        for t in tasks:
                            sc = score_table[h.digest][t.id]
                            ep_id = f"ft:{step_call['n']}:{role}:{cname or 'inc'}:{t.id}"
                            evo._evaluations[ep_id] = _make_score_eval(sc)
                            out.append({
                                "episode": ep_id,
                                "task": t.id,
                                "harness": h.digest,
                                "role": role,
                                "candidate": cname,
                                "replicate": 0,
                                "status": "finished",
                                "score": sc,
                                "score_status": "ok",
                                "fast_track": True,
                                "predictions": str(root / f"{ep_id}.npz"),
                                "predictions_digest": digest({"ep": ep_id}),
                            })
                    return out

                fake_det = SimpleNamespace(
                    delta=0.18,
                    reason="improved",
                    diagnostic_violations={},
                    diagnostic_errors={},
                )
                fake_probe = SimpleNamespace(passed=True, candidate_pass_rate=0.90)
                state = State(
                    generation=1,
                    incumbent=seed.digest,
                    tried={seed.digest},
                    frontier=({"digest": seed.digest, "label": "seed", "generation": 0, "role": "incumbent"},),
                )
                patch_kw = {}
                if cap_override is not None:
                    patch_kw["BOOTSTRAP_FRONTIER_WIDTH"] = cap_override
                    patch_kw["BOOTSTRAP_FRONTIER_MAX_SAVED"] = cap_override

                cap_patch = (
                    patch.multiple("ecogym.evolution.loop", **patch_kw)
                    if patch_kw
                    else patch("ecogym.evolution.loop.BOOTSTRAP_FRONTIER_WIDTH", 2)
                )
                with (
                    cap_patch,
                    patch("ecogym.episodes.expert.guidance", return_value=[]),
                    patch.object(evo, "_measurement", return_value="m1"),
                    patch.object(evo, "_base_measurement", return_value=None),
                    patch.object(evo, "_orchestration_digest", return_value="orch1"),
                    patch.object(evo, "_run_evolver_session", side_effect=_fake_evolver_session),
                    patch.object(evo, "_fast_track_templates", side_effect=_fake_ft),
                    patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                    patch.object(
                        evo,
                        "_task_pair_v2_metadata",
                        return_value={
                            "probe_passed": True,
                            "probe_pass_rate": 0.90,
                            "diagnostic_violation_rate": 0.0,
                            "failed_probes": (),
                            "probe_status": "passed",
                            "diagnostic_status": "ok",
                        },
                    ),
                    patch("ecogym.evolution.loop.compare_suite", return_value=fake_det),
                    patch("ecogym.evolution.loop.evaluate_probe_gate", return_value=fake_probe),
                    patch("ecogym.evolution.loop.resolve", side_effect=lambda d: harnesses[d]),
                ):
                    grad = evo._run_bootstrap(run_id, evo.view(run_id), state)

                with Ledger(lp) as ledger:
                    boot_evs = [ev.body for ev in ledger.events(run_id, "bootstrap_step_finished")]
                return grad, boot_evs[-1]

        # Case 1: Normal frontier (width=2, max_saved=4): b2a preserved in frontier + graduates cleanly
        grad_normal, last_normal = _run_bootstrap_case(cap_override=None)
        self.assertIsNotNone(grad_normal)
        self.assertEqual(grad_normal["label"], "b2a")
        self.assertTrue(last_normal["graduated"])
        self.assertIn("b2a", [f["label"] for f in last_normal["frontier"]])

        # Case 2: Tightly capped frontier (width=max_saved=1): _pick_graduatable STILL scans evaluated_records!
        grad_capped, last_capped = _run_bootstrap_case(cap_override=1)
        self.assertIsNotNone(grad_capped)
        self.assertEqual(grad_capped["label"], "b2a")
        self.assertTrue(last_capped["graduated"])


class TestV47RC12ZvpComputeSkipAttribution(unittest.TestCase):
    """V47-RC-12 (V46-ZHI-1): Attribute pure zvp_compute_skip tasks via paired_incumbent_episode."""

    def setUp(self) -> None:
        self.task = synthetic_task(id="syn:tom@1", dataset="tom")
        self.bench = synthetic_bench(self.task, frame=synthetic_frame(days=40, seed=42))
        self.stage = self.bench.stage(SCORED_STAGE)

    def _make_ep(
        self,
        ep_id: str,
        task_id: str,
        score: float,
        *,
        harness: str = "inc",
        role: str = "incumbent",
        candidate: str | None = None,
        replicate: int = 0,
        scored_start: bool = False,
        fast_track: bool = False,
    ) -> dict:
        return {
            "episode": ep_id,
            "task": task_id,
            "harness": harness,
            "role": role,
            "candidate": candidate,
            "replicate": replicate,
            "status": "finished",
            "score": score,
            "scored_start": scored_start,
            "fast_track": fast_track,
            "score_stage": SCORED_STAGE,
            "judge_protocol": JUDGE_PROTOCOL,
            "score_status": "ok",
            "score_rejudged": False,
            "score_limits_match": True,
            "program_digest": "prog_inc",
            "predictions": f"/tmp/{ep_id}.npz",
            "predictions_digest": digest({"ep": ep_id, "sc": score}),
        }

    def test_episode_attribution_pure_zvp_task_dedup_fast_track_guard_and_v35_real_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = SimpleNamespace(
                id="s_zvp",
                title="s_zvp",
                train=[self.task.id],
                holdout=[],
                digest="sd_zvp",
                gates=SuiteGates(),
                tasks=lambda _: [self.task],
            )
            cfg = EvolveConfig(suite="s_zvp", generations=2, repeats=2, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {self.task.id: self.bench}

            ev0 = _make_stage_eval(self.stage, 0.214169, seed=1)
            ev1 = _make_stage_eval(self.stage, 0.233538, seed=2)
            ev_real = _make_stage_eval(self.stage, 0.250, seed=3)
            evo._evaluations["ep:inc0"] = ev0
            evo._evaluations["ep:inc1"] = ev1
            evo._evaluations["ep:real0"] = ev_real

            inc0 = self._make_ep("ep:inc0", self.task.id, float(ev0.score()), replicate=0, scored_start=False)
            inc1 = self._make_ep("ep:inc1", self.task.id, float(ev1.score()), replicate=1, scored_start=True)
            zvp0 = build_zvp_compute_skip_entry(
                cand_name="a",
                cand_digest="cand_a",
                task_id=self.task.id,
                rep_idx=0,
                incumbent_entry=inc0,
                provenance={"candidate_program_digest": "prog_c"},
                guidance="g0",
                default_score_stage=SCORED_STAGE,
                default_judge_protocol=JUDGE_PROTOCOL,
            )
            zvp1 = build_zvp_compute_skip_entry(
                cand_name="a",
                cand_digest="cand_a",
                task_id=self.task.id,
                rep_idx=1,
                incumbent_entry=inc1,
                provenance={"candidate_program_digest": "prog_c"},
                guidance="g0",
                default_score_stage=SCORED_STAGE,
                default_judge_protocol=JUDGE_PROTOCOL,
            )

            # 1) Pure ZVP task (exact gh1_mode_a G3 #1168 structure): attributes both paired incumbent episodes
            row_pure, starts_pure = evo._episode_attribution([zvp0, zvp1], "prog_c", expected_repeats=2)
            self.assertEqual(row_pure["episode_count"], 2)
            self.assertEqual(row_pure["scored_start_count"], 1)
            self.assertTrue(row_pure.get("zvp_attributed"))
            self.assertNotIn("partial", row_pure)
            self.assertEqual(starts_pure, [])
            expected_mean = 0.5 * (float(ev0.score()) + float(ev1.score()))
            self.assertAlmostEqual(row_pure["episode_mean"], expected_mean, places=6)

            # 2) Duplicate ZVP entries pointing to the same paired_incumbent_episode are deduplicated
            zvp0_dup = {**zvp0, "replicate": 1}
            row_dup, _ = evo._episode_attribution([zvp0, zvp0_dup], "prog_c", expected_repeats=2)
            self.assertEqual(row_dup["episode_count"], 1)
            self.assertTrue(row_dup.get("partial"))

            # 3) Fast-track-backed ZVP (no real paired_incumbent_episode) is NEVER attributed as agent episode
            inc_ft = self._make_ep("fast:inc0", self.task.id, 0.22, fast_track=True)
            zvp_ft = build_zvp_compute_skip_entry(
                cand_name="a",
                cand_digest="cand_a",
                task_id=self.task.id,
                rep_idx=0,
                incumbent_entry=inc_ft,
                provenance={"candidate_program_digest": "prog_c"},
                guidance="g0",
                default_score_stage=SCORED_STAGE,
                default_judge_protocol=JUDGE_PROTOCOL,
            )
            self.assertIsNone(zvp_ft["paired_incumbent_episode"])
            row_ft, _ = evo._episode_attribution([zvp_ft], "prog_c", expected_repeats=2)
            self.assertEqual(row_ft["episode_count"], 0)
            self.assertIsNone(row_ft["episode_mean"])

            # 4) V35 invariant preserved: when a real candidate episode exists alongside ZVP, real strictly wins
            real_ep = self._make_ep(
                "ep:real0",
                self.task.id,
                float(ev_real.score()),
                harness="cand_a",
                role="candidate",
                candidate="a",
                scored_start=False,
            )
            row_mixed, starts_mixed = evo._episode_attribution([real_ep, zvp1], "prog_c", expected_repeats=2)
            self.assertEqual(row_mixed["episode_count"], 1)
            self.assertEqual(row_mixed["scored_start_count"], 0)
            self.assertNotIn("zvp_attributed", row_mixed)
            self.assertEqual(starts_mixed, [])

    def test_template_attribution_and_auto_fast_track_unbiased_gh1_mode_a_g3_replay(self) -> None:
        """Exact 8-task gh1_mode_a G3 #1168/#1172 replay: attributing ZVP tomato@1 flips
        template_attribution to complete (16/16) and unlocks auto_fast_track cleanly."""

        # Exact per-task template scores and episode_over_template from gh1_mode_a G3 arm=a (05d491db)
        # 7 real tasks + 1 ZVP-skipped task (t7 = tomato@1 with true over = -0.010242)
        task_specs = [
            ("cuc0", "cuc", 0.23710, 0.23807, False),   # over = +0.00097
            ("cuc1", "cuc", 0.27682, 0.27682, True),    # over = +0.00000
            ("cuc2", "cuc", 0.27410, 0.27633, False),   # over = +0.00223
            ("cuc3", "cuc", 0.18398, 0.18495, False),   # over = +0.00097
            ("tom0", "tom", 0.23102, 0.23234, False),   # over = +0.00132
            ("tom1", "tom", 0.07529, 0.09264, False),   # over = +0.01735 (max single)
            ("tom2", "tom", 0.39518, 0.39248, True),    # over = -0.00270
            ("tom3", "tom", 0.23410, 0.22385, False),   # ZVP compute-skipped (true over = -0.01025!)
        ]
        tasks = [synthetic_task(id=tid, dataset=grp) for tid, grp, _, _, _ in task_specs]
        suite = SimpleNamespace(
            id="s_gh1a_zvp",
            title="s_gh1a_zvp",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_gh1a",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda _: tasks,
        )
        seed = resolve("seed")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = EvolveConfig(suite="s_gh1a_zvp", generations=4, repeats=2, concurrency=1, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")

            h_inc_dir = root / "h_inc"
            h_cand_dir = root / "h_cand"
            shutil.copytree(seed.root, h_inc_dir)
            shutil.copytree(seed.root, h_cand_dir)
            (h_cand_dir / "template" / "predictor.py").write_text(
                (h_cand_dir / "template" / "predictor.py").read_text(encoding="utf-8") + "\n# g3a\n",
                encoding="utf-8",
            )
            h_inc = Harness.load(h_inc_dir)
            h_cand = Harness.load(h_cand_dir)

            entries: list[dict] = []
            tpl_score_by_task: dict[str, float] = {}
            for idx, (tid, _grp, tpl_sc, ep_sc, is_start) in enumerate(task_specs):
                b = synthetic_bench(tasks[idx], frame=synthetic_frame(days=30, seed=100 + idx))
                evo.benches[tid] = b
                st = b.stage(SCORED_STAGE)
                tpl_score_by_task[tid] = tpl_sc

                for rep in range(2):
                    inc_ep_id = f"ep:inc:{tid}:{rep}"
                    ev_inc = SimpleNamespace(
                        score=lambda s=ep_sc: s,
                        predicted=np.ones_like(st.observed),
                        stage=st,
                    )
                    evo._evaluations[inc_ep_id] = ev_inc
                    inc_entry = self._make_ep(
                        inc_ep_id, tid, ep_sc, harness=h_inc.digest, role="incumbent",
                        replicate=rep, scored_start=is_start,
                    )
                    entries.append(inc_entry)

                    if tid == "tom3":
                        # Pure ZVP compute-skip on tomato@1
                        entries.append(
                            build_zvp_compute_skip_entry(
                                cand_name="a",
                                cand_digest=h_cand.digest,
                                task_id=tid,
                                rep_idx=rep,
                                incumbent_entry=inc_entry,
                                provenance={"candidate_program_digest": "prog_cand"},
                                guidance="g",
                                default_score_stage=SCORED_STAGE,
                                default_judge_protocol=JUDGE_PROTOCOL,
                            )
                        )
                    else:
                        cand_ep_id = f"ep:cand:{tid}:{rep}"
                        ev_cand = SimpleNamespace(
                            score=lambda s=ep_sc: s,
                            predicted=np.ones_like(st.observed),
                            stage=st,
                        )
                        evo._evaluations[cand_ep_id] = ev_cand
                        entries.append(
                            self._make_ep(
                                cand_ep_id, tid, ep_sc, harness=h_cand.digest, role="candidate",
                                candidate="a", replicate=rep, scored_start=(is_start and rep == 0),
                            )
                        )

            def _fake_replay(pending, references, _started):
                bench_to_tid = {b.digest: tid for tid, b in evo.benches.items()}
                for key, (b, _tpl) in pending.items():
                    tid = bench_to_tid[b.digest]
                    references[key].update({
                        "status": "ok",
                        "source": "fixed_replay",
                        "score": tpl_score_by_task[tid],
                        "forecast_digest": f"fd:{tid}",
                        "horizons": {"1": tpl_score_by_task[tid]},
                    })

            with (
                patch.object(evo, "_replay_templates", side_effect=_fake_replay),
                patch("ecogym.evolution.loop._horizon_scores", return_value={"1": 0.2}),
            ):
                attr = evo._template_attribution(
                    [(h_inc, "incumbent", None), (h_cand, "candidate", "a")],
                    entries,
                    "m1",
                    rounds=[],
                )

            self.assertEqual(attr["status"], "complete")
            self.assertEqual(attr["matched_arm_tasks"], 16)
            self.assertEqual(attr["expected_arm_tasks"], 16)
            tom3_row = attr["arms"]["a"]["tasks"]["tom3"]
            self.assertEqual(tom3_row["episode_count"], 2)
            self.assertTrue(tom3_row.get("zvp_attributed"))
            self.assertAlmostEqual(tom3_row["episode_over_template"], -0.01025, places=5)

            view = {
                "incumbent": h_cand.digest,
                "rounds": [{
                    "generation": 3,
                    "finished": True,
                    "incumbent": h_inc.digest,
                    "incumbent_after": h_cand.digest,
                    "adopted": "a",
                    "episodes": entries,
                    "template_attribution": attr,
                }],
            }
            ft_ok, ft_reason = _auto_fast_track_status(view, min_delta=0.005, task_cap=0.03)
            self.assertTrue(ft_ok, f"Expected auto_fast_track True after ZVP attribution, got {(ft_ok, ft_reason)}")
            self.assertIn("内循环已饱和", ft_reason)

            # Symmetric check: if the ZVP-skipped task instead had large POSITIVE VOI (+0.04),
            # attributing it MUST keep auto_fast_track=False (never falsely lock fast-track)!
            attr_pos = {
                **attr,
                "arms": {
                    **attr["arms"],
                    "a": {
                        **attr["arms"]["a"],
                        "tasks": {
                            **attr["arms"]["a"]["tasks"],
                            "tom3": {
                                **tom3_row,
                                "episode_mean": tpl_score_by_task["tom3"] + 0.04,
                                "episode_over_template": 0.04,
                            },
                        },
                    },
                },
            }
            view_pos = {
                **view,
                "rounds": [{**view["rounds"][0], "template_attribution": attr_pos}],
            }
            ft_pos_ok, _ = _auto_fast_track_status(view_pos, min_delta=0.005, task_cap=0.03)
            self.assertFalse(ft_pos_ok)

    def test_episode_attribution_rejects_fast_and_zvp_prefixed_paired_incumbent_episode(self) -> None:
        """[V47-P2-1] _episode_attribution delegates to source_incumbent_episode_id() so synthetic
        'fast:' or 'zvp:' paired_incumbent_episode IDs are strictly rejected (never attributed)."""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = SimpleNamespace(
                id="s_zvp_prefix",
                title="s_zvp_prefix",
                train=[self.task.id],
                holdout=[],
                digest="sd_zvp_prefix",
                gates=SuiteGates(),
                tasks=lambda _: [self.task],
            )
            cfg = EvolveConfig(suite="s_zvp_prefix", generations=2, repeats=1, concurrency=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, root / "ledger.sqlite3")
            evo.benches = {self.task.id: self.bench}

            ev_fake = _make_stage_eval(self.stage, 0.25, seed=9)
            evo._evaluations["fast:inc0"] = ev_fake
            evo._evaluations["zvp:inc0"] = ev_fake

            inc_base = self._make_ep("ep:real_base", self.task.id, 0.25, replicate=0)
            zvp_base = build_zvp_compute_skip_entry(
                cand_name="a",
                cand_digest="cand_a",
                task_id=self.task.id,
                rep_idx=0,
                incumbent_entry=inc_base,
                provenance={"candidate_program_digest": "prog_c"},
                guidance="g0",
                default_score_stage=SCORED_STAGE,
                default_judge_protocol=JUDGE_PROTOCOL,
            )
            zvp_fast_paired = {
                **zvp_base,
                "paired_incumbent_episode": "fast:inc0",
                "source_incumbent_episode": "fast:inc0",
            }
            zvp_nested_paired = {
                **zvp_base,
                "paired_incumbent_episode": "zvp:inc0",
                "source_incumbent_episode": "zvp:inc0",
            }

            row_fast, starts_fast = evo._episode_attribution([zvp_fast_paired], "prog_c", expected_repeats=1)
            self.assertEqual(row_fast["episode_count"], 0)
            self.assertIsNone(row_fast["episode_mean"])
            self.assertFalse(row_fast.get("zvp_attributed", False))
            self.assertEqual(starts_fast, [])

            row_nested, starts_nested = evo._episode_attribution([zvp_nested_paired], "prog_c", expected_repeats=1)
            self.assertEqual(row_nested["episode_count"], 0)
            self.assertIsNone(row_nested["episode_mean"])
            self.assertFalse(row_nested.get("zvp_attributed", False))
            self.assertEqual(starts_nested, [])


class TestV47WSDCorePurity(unittest.TestCase):
    def test_validate_core_purity_clean(self) -> None:
        from scripts.build_colab_release import validate_core_purity

        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
