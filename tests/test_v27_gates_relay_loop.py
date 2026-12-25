"""V27 Wave 1 regression & offline ledger replay tests for gates.py, relay.py, and loop.py.

Covers:
1. [P0-1] Strict hidden-vs-smoke probe separation & clean constraint-first ranking in ``relay.py``
   (including offline replay of ``cd1_mode_a`` Gen 6 & Gen 7 where ``705e0020`` stays ``feasible=True``).
2. [P0-2a] Active-control metadata extraction & threading across all 3 outer-loop ``TaskPair`` builders
   in ``loop.py`` + fail-closed active-control drop/collapse guards in ``gates.py``.
3. [P0-2b] Removal of ``stat.st_mtime_ns`` VM-restart bomb & clean split between episode/judge
   ``measurement`` digest vs ``orchestration_digest`` in ``loop.py``.
4. [P1-5/P1-6] Outlier-robust ``auto_fast_track`` VOI saturation (``cd1_b`` G7/G8, ``gh1_b`` G1),
   shrinkage-stall / VOI-reprobe decoupling from 2-stage relay, per-task same-gen relay incumbent
   crediting + high-extension outlier filtering, and relay missing incumbent slot recovery.
5. [P2-6b] Stripping stale relay sibling-Bonferroni warnings on promotion & recomputing overlap solely
   across actual promoted finalists.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.gates import GatePolicy, evaluate_candidate_gates
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution import loop as loop_mod
from ecogym.evolution import relay
from ecogym.evolution.fold import fold
from ecogym.evolution.loop import (
    FAST_TRACK_STALL_RESET,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _auto_fast_track_status,
    _episode_health_fields,
    _fast_track_stall_is_shrinkage,
    _is_high_extension_relay_outlier,
    _is_sibling_overlap_warning,
    measured_sources,
    orchestration_sources,
)
from ecogym.harness import AgentOptions
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

_V26_AUDIT_ROOT = Path(
    "/Users/jiezhou/.gemini/antigravity/brain/2b60f15a-9d35-4472-a6ff-293f2f96dd74/scratch/v26_audit"
)
_CD1_MODE_A_LEDGER = _V26_AUDIT_ROOT / "cd1_mode_a" / "ledger.sqlite3"
_CD1_MODE_B_LEDGER = _V26_AUDIT_ROOT / "cd1_mode_b" / "ledger.sqlite3"
_GH1_MODE_B_LEDGER = _V26_AUDIT_ROOT / "gh1_mode_b" / "ledger.sqlite3"


def _fake_harness(digest_str: str, name: str | None = None, *, root: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        digest=digest_str,
        name=name or digest_str,
        summary=f"summary-{digest_str}",
        root=root or Path("/nonexistent"),
        agent=AgentOptions(
            model="test/model",
            reasoning_effort="high",
            web_search=False,
            subagent_depth=1,
            parallel_tool_calls=4,
        ),
    )


def _eval_with_score(stage, target_score: float, *, label: str = "x") -> Evaluation:
    alpha = 1.0 - float(target_score)
    predicted = stage.observed + alpha * (stage.baseline - stage.observed)
    unscored = np.zeros(len(stage.cells), dtype=int)
    return Evaluation(Genome(f"{label}_{target_score:.6f}"), stage, predicted, unscored)


def _make_ep(
    ep_id: str,
    task_id: str,
    score: float,
    *,
    harness: str = "seed",
    role: str = "incumbent",
    candidate: str | None = None,
    rep: int = 0,
    guidance: str | None = "g0",
    status: str = "finished",
    scored_start: bool = False,
    fast_track: bool = False,
    relay_stage: int | None = None,
    probes: dict | None = None,
    diagnostics: dict | None = None,
    extra: dict | None = None,
) -> dict:
    item: dict = {
        "episode": ep_id,
        "task": task_id,
        "harness": harness,
        "role": role,
        "candidate": candidate,
        "replicate": rep,
        "guidance": guidance,
        "status": status,
        "score": score,
        "predictions": f"/tmp/{ep_id.replace(':', '_')}.npz",
        "predictions_digest": f"pd_{ep_id}",
        "score_status": "ok",
        "score_stage": "model_selection",
        "score_limits_match": True,
        "scored_start": scored_start,
        "fast_track": fast_track,
        "exit_code": 0,
        "local_evaluations": 2,
        "submissions": 1,
        "uncompensated_lost_seconds": 0.0,
        "budget_seconds": 1800.0,
        "tokens": 100,
        "metered_tokens": 100,
        "seconds": 30.0,
    }
    if relay_stage is not None:
        item["relay_stage"] = relay_stage
    if probes is not None:
        item["probes"] = probes
    if diagnostics is not None:
        item["diagnostics"] = diagnostics
    if extra:
        item.update(extra)
    return item


# ---------------------------------------------------------------------------
# 1. [P0-1] Relay Hidden-vs-Smoke Probe Separation & Clean Feasibility Ranking
# ---------------------------------------------------------------------------


class TestP01RelaySmokeSeparationAndFeasibility(unittest.TestCase):
    def _cross_domain_groups(self) -> dict[str, str]:
        return {
            "gh.cuc@1": "agc_cucumber_2018_v2",
            "gh.cuc@1:DeepGreens": "agc_cucumber_2018_v2",
            "gh.tom@1": "agc_tomato_2019_v2",
            "gh.tom@1:Digilog": "agc_tomato_2019_v2",
            "mc.b1@1": "microcosm_b1",
            "mc.b1@1:OOD": "microcosm_b1",
            "mc.b2@1": "microcosm_b2",
            "mc.b2@1:OOD": "microcosm_b2",
        }

    def test_select_finalists_never_backfills_untested_smoke_tasks_cd1_a_g7_fixture(self) -> None:
        """Exact cd1_mode_a G7 replay fixture: 705e0020 evaluated on Stage 2 stays feasible=True (0.9486)
        despite local smoke having gh.tom@1=0.3333 on an untested Stage 1 task, and blocks infeasible b0c0b422."""
        groups = self._cross_domain_groups()
        s2_tasks = ["gh.cuc@1:DeepGreens", "gh.tom@1:Digilog", "mc.b1@1", "mc.b2@1:OOD"]
        local_smoke_all_8 = {
            "tasks": {
                "gh.cuc@1": {"probes": {"probe_pass_rate": 1.0, "probe_status": "passed"}},
                "gh.cuc@1:DeepGreens": {"probes": {"probe_pass_rate": 1.0, "probe_status": "passed"}},
                "gh.tom@1": {"probes": {"probe_pass_rate": 0.3333, "probe_status": "failed"}},
                "gh.tom@1:Digilog": {"probes": {"probe_pass_rate": 1.0, "probe_status": "passed"}},
                "mc.b1@1": {"probes": {"probe_pass_rate": 0.9375, "probe_status": "failed"}},
                "mc.b1@1:OOD": {"probes": {"probe_pass_rate": 0.75, "probe_status": "failed"}},
                "mc.b2@1": {"probes": {"probe_pass_rate": 0.8571, "probe_status": "failed"}},
                "mc.b2@1:OOD": {"probes": {"probe_pass_rate": 0.8571, "probe_status": "failed"}},
            }
        }
        cands_s2 = [
            {"name": "r2b", "label": "g7r2b", "digest": "705e0020", "smoke": local_smoke_all_8},
            {"name": "r2c", "label": "g7r2c", "digest": "b0c0b422", "smoke": local_smoke_all_8},
        ]
        # Hidden Stage 2 probes: 705e0020 gets [1.0, 1.0, 0.9375, 0.8571] -> mean 0.9486 >= 0.90 (feasible=True)
        # b0c0b422 gets [1.0, 0.80, 0.9375, 0.80] -> mean 0.8844 < 0.90 (feasible=False) even with higher delta!
        s2_probes_705e = {
            "gh.cuc@1:DeepGreens": {"probe_pass_rate": 1.0, "probe_status": "passed"},
            "gh.tom@1:Digilog": {"probe_pass_rate": 1.0, "probe_status": "passed"},
            "mc.b1@1": {"probe_pass_rate": 0.9375, "probe_status": "failed"},
            "mc.b2@1:OOD": {"probe_pass_rate": 0.8571, "probe_status": "failed"},
        }
        s2_probes_b0c0 = {
            "gh.cuc@1:DeepGreens": {"probe_pass_rate": 1.0, "probe_status": "passed"},
            "gh.tom@1:Digilog": {"probe_pass_rate": 0.80, "probe_status": "failed"},
            "mc.b1@1": {"probe_pass_rate": 0.9375, "probe_status": "failed"},
            "mc.b2@1:OOD": {"probe_pass_rate": 0.80, "probe_status": "failed"},
        }
        episodes_s2 = []
        for tid in s2_tasks:
            episodes_s2.append({
                "role": "candidate", "candidate": "r2b", "task": tid, "status": "finished",
                "score": 0.3626, "probes": s2_probes_705e[tid],
                "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            })
            episodes_s2.append({
                "role": "candidate", "candidate": "r2c", "task": tid, "status": "finished",
                "score": 0.3638, "probes": s2_probes_b0c0[tid],
                "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            })
        ranking_s2 = [
            {
                "name": "r2b", "label": "g7r2b", "digest": "705e0020", "beats_incumbent": True,
                "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.0626, "hl_delta": 0.0626,
                "robust_delta": 0.0626, "min_delta": 0.020, "win_rate": 1.0, "feasible": True,
                "probe_feasible": True, "diag_feasible": True, "probe_deficit": 0.0,
                "probe_pass_rate": 0.9486, "min_group_probe_pass_rate": 0.8571,
                "task_probes": s2_probes_705e, "task_groups": {t: groups[t] for t in s2_tasks},
                "task_deltas": [
                    {"task": t, "candidate": 0.3626, "incumbent": 0.30, "delta": 0.0626} for t in s2_tasks
                ],
            },
            {
                "name": "r2c", "label": "g7r2c", "digest": "b0c0b422", "beats_incumbent": True,
                "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.0638, "hl_delta": 0.0638,
                "robust_delta": 0.0638, "min_delta": 0.025, "win_rate": 1.0, "feasible": False,
                "probe_feasible": False, "diag_feasible": True, "probe_deficit": 0.0156,
                "probe_pass_rate": 0.8844, "min_group_probe_pass_rate": 0.80,
                "task_probes": s2_probes_b0c0, "task_groups": {t: groups[t] for t in s2_tasks},
                "task_deltas": [
                    {"task": t, "candidate": 0.3638, "incumbent": 0.30, "delta": 0.0638} for t in s2_tasks
                ],
            },
        ]
        stages = [{
            "stage": 2, "tasks": s2_tasks, "candidates": cands_s2, "episodes": episodes_s2, "ranking": ranking_s2,
        }]
        fins = relay.select_finalists(
            stages, limit=2, min_delta=0.005, task_cap=0.03,
            required_probe_pass_rate=0.90, max_diagnostic_violation_rate=0.05, task_groups=groups,
        )
        self.assertEqual([f["digest"] for f in fins], ["705e0020"])
        self.assertTrue(fins[0]["feasible"])
        self.assertAlmostEqual(fins[0]["probe_pass_rate"], 0.9486, places=4)
        self.assertAlmostEqual(fins[0]["relay_origin"]["min_group_probe_pass_rate"], 0.8571, places=4)
        self.assertEqual(fins[0]["probe_deficit"], 0.0)

    def test_select_finalists_never_averages_stage1_smoke_with_stage2_hidden_probes_cd1_a_g6_fixture(self) -> None:
        """Exact cd1_mode_a G6 cross-stage bug: carried leader's Stage 2 hidden tomato=0.80 must NOT be averaged
        with Stage 1 local smoke tomato=0.3333."""
        groups = self._cross_domain_groups()
        s1_tasks = ["gh.cuc@1:DeepGreens", "gh.tom@1:Digilog", "mc.b1@1", "mc.b2@1:OOD"]
        s2_tasks = ["gh.cuc@1", "gh.tom@1", "mc.b1@1:OOD", "mc.b2@1"]
        smoke = {
            "tasks": {
                "gh.tom@1": {"probes": {"probe_pass_rate": 0.3333, "probe_status": "failed"}},
                "gh.cuc@1": {"probes": {"probe_pass_rate": 0.80, "probe_status": "failed"}},
                "gh.cuc@1:DeepGreens": {"probes": {"probe_pass_rate": 1.0, "probe_status": "passed"}},
                "gh.tom@1:Digilog": {"probes": {"probe_pass_rate": 1.0, "probe_status": "passed"}},
                "mc.b1@1": {"probes": {"probe_pass_rate": 0.9375, "probe_status": "failed"}},
                "mc.b1@1:OOD": {"probes": {"probe_pass_rate": 0.75, "probe_status": "failed"}},
                "mc.b2@1": {"probes": {"probe_pass_rate": 0.7857, "probe_status": "failed"}},
                "mc.b2@1:OOD": {"probes": {"probe_pass_rate": 0.8571, "probe_status": "failed"}},
            }
        }
        s1_probes = {
            "gh.cuc@1:DeepGreens": {"probe_pass_rate": 1.0, "probe_status": "passed"},
            "gh.tom@1:Digilog": {"probe_pass_rate": 0.80, "probe_status": "failed"},
            "mc.b1@1": {"probe_pass_rate": 0.9375, "probe_status": "failed"},
            "mc.b2@1:OOD": {"probe_pass_rate": 0.8571, "probe_status": "failed"},
        }
        s2_probes = {
            "gh.cuc@1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
            "gh.tom@1": {"probe_pass_rate": 0.80, "probe_status": "failed"},
            "mc.b1@1:OOD": {"probe_pass_rate": 0.9375, "probe_status": "failed"},
            "mc.b2@1": {"probe_pass_rate": 0.8571, "probe_status": "failed"},
        }
        stages = [
            {
                "stage": 1, "tasks": s1_tasks,
                "candidates": [{"name": "r1a", "label": "g6r1a", "digest": "a0f70064", "smoke": smoke}],
                "episodes": [
                    {"role": "candidate", "candidate": "r1a", "task": t, "status": "finished",
                     "score": 0.35, "probes": s1_probes[t]}
                    for t in s1_tasks
                ],
                "ranking": [{
                    "name": "r1a", "label": "g6r1a", "digest": "a0f70064", "beats_incumbent": True,
                    "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.05, "hl_delta": 0.05,
                    "task_probes": s1_probes,
                    "task_deltas": [{"task": t, "candidate": 0.35, "incumbent": 0.30, "delta": 0.05} for t in s1_tasks],
                }],
            },
            {
                "stage": 2, "tasks": s2_tasks,
                "candidates": [{"name": "r2_lead", "label": "g6r1a", "digest": "a0f70064", "carried_leader": True,
                                "smoke": smoke}],
                "episodes": [
                    {"role": "candidate", "candidate": "r2_lead", "task": t, "status": "finished",
                     "score": 0.32, "probes": s2_probes[t]}
                    for t in s2_tasks
                ],
                "ranking": [{
                    "name": "r2_lead", "label": "g6r1a", "digest": "a0f70064", "beats_incumbent": True,
                    "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.02, "hl_delta": 0.02,
                    "task_probes": s2_probes,
                    "task_deltas": [{"task": t, "candidate": 0.32, "incumbent": 0.30, "delta": 0.02} for t in s2_tasks],
                }],
            },
        ]
        fins = relay.select_finalists(
            stages, limit=1, required_probe_pass_rate=0.88, task_groups=groups,
        )
        self.assertEqual(len(fins), 1)
        # Pure 8-task hidden average = (1.0 + 0.8 + 0.9375 + 0.8571) / 4 = 0.89865 -> 0.8986, min_group = 0.80!
        self.assertTrue(fins[0]["feasible"])
        self.assertAlmostEqual(fins[0]["probe_pass_rate"], 0.8986, places=3)
        self.assertAlmostEqual(fins[0]["relay_origin"]["min_group_probe_pass_rate"], 0.80, places=4)

    def test_feasible_stepping_stone_and_diag_guard_outrank_infeasible_beats_even_at_limit_1(self) -> None:
        tasks = ["t1", "t2", "t3", "t4"]
        cands = [
            {"name": "r1_infeas", "label": "g1r1a", "digest": "infeas_high"},
            {"name": "r1_feas_ss", "label": "g1r1b", "digest": "feas_ss"},
            {"name": "r1_diag_bad", "label": "g1r1c", "digest": "diag_viol"},
        ]
        # infeas_high beats incumbent (+0.08) but probe=0.50 < 0.80;
        # feas_ss is feasible (0.95) and positive stepping stone (+0.015, 3/4 better, slight dip -0.045);
        # diag_viol fails hard diagnostic cap (violation_rate=0.20 > 0.05).
        stages = [{
            "stage": 1, "tasks": tasks, "candidates": cands,
            "episodes": [
                *[{"role": "candidate", "candidate": "r1_infeas", "task": t, "status": "finished", "score": 0.38,
                   "probes": {"probe_pass_rate": 0.50, "probe_status": "failed"},
                   "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"}} for t in tasks],
                *[{"role": "candidate", "candidate": "r1_feas_ss", "task": t, "status": "finished",
                   "score": 0.30 + d, "probes": {"probe_pass_rate": 0.95, "probe_status": "failed"},
                   "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"}}
                  for t, d in zip(tasks, [0.035, 0.035, 0.035, -0.045], strict=True)],
                *[{"role": "candidate", "candidate": "r1_diag_bad", "task": t, "status": "finished", "score": 0.40,
                   "probes": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                   "diagnostics": {"violation_rate": 0.20, "diagnostic_status": "ok"}} for t in tasks],
            ],
            "ranking": [
                {
                    "name": "r1_infeas", "label": "g1r1a", "digest": "infeas_high", "beats_incumbent": True,
                    "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.08, "hl_delta": 0.08, "min_delta": 0.08,
                    "task_deltas": [{"task": t, "candidate": 0.38, "incumbent": 0.30, "delta": 0.08} for t in tasks],
                },
                {
                    "name": "r1_feas_ss", "label": "g1r1b", "digest": "feas_ss", "beats_incumbent": False,
                    "paired": 4, "total_tasks": 4, "better": 3, "mean_delta": 0.015, "hl_delta": 0.035,
                    "min_delta": -0.045,
                    "task_deltas": [
                        {"task": t, "candidate": 0.30 + d, "incumbent": 0.30, "delta": d}
                        for t, d in zip(tasks, [0.035, 0.035, 0.035, -0.045], strict=True)
                    ],
                },
                {
                    "name": "r1_diag_bad", "label": "g1r1c", "digest": "diag_viol", "beats_incumbent": True,
                    "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.10, "hl_delta": 0.10, "min_delta": 0.10,
                    "task_deltas": [{"task": t, "candidate": 0.40, "incumbent": 0.30, "delta": 0.10} for t in tasks],
                },
            ],
        }]
        fins_1 = relay.select_finalists(
            stages, limit=1, required_probe_pass_rate=0.80, max_diagnostic_violation_rate=0.05,
        )
        self.assertEqual([f["digest"] for f in fins_1], ["feas_ss"])
        self.assertTrue(fins_1[0]["feasible"])

        # Also check pick_stage_leader (limit=1, allow_stepping_stone=True) picks feasible positive stepping stone!
        ranked_rows = [
            {**stages[0]["ranking"][0], "feasible": False, "probe_feasible": False, "diag_feasible": True,
             "probe_deficit": 0.30, "probe_pass_rate": 0.50},
            {**stages[0]["ranking"][1], "feasible": True, "probe_feasible": True, "diag_feasible": True,
             "probe_deficit": 0.0, "probe_pass_rate": 0.95},
        ]
        leader = relay.pick_stage_leader(
            ranked_rows, fallback_digest="seed", fallback_label="seed", allow_stepping_stone=True,
        )
        self.assertEqual(leader["digest"], "feas_ss")
        self.assertTrue(leader["feasible"])

    @unittest.skipUnless(_CD1_MODE_A_LEDGER.is_file(), "V26 cd1_mode_a audit ledger not present")
    def test_offline_replay_cd1_mode_a_g6_and_g7_real_ledger(self) -> None:
        """Offline replay of real V26 cd1_mode_a ledger: G7 winner 705e0020 stays feasible=True (0.9486)
        and advances #1 while infeasible b0c0b422 is excluded; G6 a0f70064 loses smoke pollution."""
        with Ledger(_CD1_MODE_A_LEDGER) as ledger:
            rid = [r for r in ledger.runs() if r.startswith("evo:")][-1]
            view = fold(ledger.events(rid))
        g6 = next(r for r in view["rounds"] if r["generation"] == 6 and r["finished"])
        g7 = next(r for r in view["rounds"] if r["generation"] == 7 and r["finished"])

        fins_g6 = relay.select_finalists(
            g6["relay_stages"], limit=1, min_delta=0.005, task_cap=0.03, required_probe_pass_rate=0.90
        )
        self.assertEqual(len(fins_g6), 1)
        self.assertTrue(fins_g6[0]["digest"].startswith("a0f70064"))
        # Previously polluted to 0.8083 / min_group 0.6833; now pure hidden 0.8587 / min_group 0.80!
        self.assertGreater(fins_g6[0]["probe_pass_rate"], 0.85)
        self.assertAlmostEqual(fins_g6[0]["relay_origin"]["min_group_probe_pass_rate"], 0.80, places=3)

        fins_g7 = relay.select_finalists(
            g7["relay_stages"], limit=2, min_delta=0.005, task_cap=0.03, required_probe_pass_rate=0.90
        )
        self.assertTrue(fins_g7)
        self.assertTrue(fins_g7[0]["digest"].startswith("705e0020"))
        self.assertTrue(fins_g7[0]["feasible"])
        self.assertAlmostEqual(fins_g7[0]["probe_pass_rate"], 0.9486, places=4)
        self.assertAlmostEqual(fins_g7[0]["relay_origin"]["min_group_probe_pass_rate"], 0.8571, places=4)
        self.assertEqual(fins_g7[0]["probe_deficit"], 0.0)
        # Infeasible b0c0b422 MUST NOT be promoted alongside feasible 705e0020!
        self.assertFalse(any(f["digest"].startswith("b0c0b422") for f in fins_g7))


# ---------------------------------------------------------------------------
# 2. [P0-2a] Active-Control TaskPair Threading + Fail-Closed Guards in gates.py
# ---------------------------------------------------------------------------


class TestP02aActiveControlThreadingAndFailClosedGates(unittest.TestCase):
    def test_task_pair_v2_metadata_extracts_active_control_and_compare_suite_enforces_zero_collapse(self) -> None:
        frame = synthetic_frame(days=20, seed=13)
        t1 = synthetic_task(id="gh.cuc@1", dataset="gh")
        t2 = synthetic_task(id="gh.tom@1", dataset="gh")
        # Mark probes declared on tasks so _task_pair_v2_metadata inspects entry["probes"]
        t1_p = replace(t1, probes=({"name": "p1"}, {"name": "p2"}), diagnostics={})
        t2_p = replace(t2, probes=({"name": "p1"}, {"name": "p2"}), diagnostics={})
        b1 = synthetic_bench(t1, frame=frame)
        b2 = synthetic_bench(t2, frame=frame)
        st1 = b1.stage("model_selection")
        st2 = b2.stage("model_selection")
        gates = SuiteGates(min_delta=0.005, confidence=0.95, require_probes=True, min_probe_pass_rate=0.70)
        suite = SimpleNamespace(
            id="s_ac", title="s_ac", train=[t1.id, t2.id], holdout=[], digest="sd_ac",
            gates=gates, tasks=lambda _: [t1_p, t2_p],
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite="s_ac", generations=1, candidates=1, repeats=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            evo.benches = {t1.id: b1, t2.id: b2}

            # Case A: healthy active_control_pass_rate threaded non-null through _build_task_pair -> compare_suite!
            own_t1 = [
                _make_ep("ep:c1:0", t1.id, 0.40, role="candidate", candidate="a", probes={
                    "probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed",
                    "active_control_total": 4, "active_control_passed": 4, "active_control_pass_rate": 1.0,
                }),
                _make_ep("ep:c1:1", t1.id, 0.40, role="candidate", candidate="a", probes={
                    "probe_passed": False, "probe_pass_rate": 0.80, "probe_status": "failed",
                    "active_control_total": 4, "active_control_passed": 3, "active_control_pass_rate": 0.75,
                }),
            ]
            own_t2_collapse = [
                _make_ep("ep:c2:0", t2.id, 0.40, role="candidate", candidate="a", probes={
                    # Invariance probes pass (0.50 overall), yet active directional probes = 0/3 (0.0)!
                    "probe_passed": False, "probe_pass_rate": 0.50, "probe_status": "failed",
                    "active_control_total": 3, "active_control_passed": 0, "active_control_pass_rate": 0.0,
                }),
            ]
            inc_t1 = [_make_ep("ep:i1:0", t1.id, 0.20, probes={"probe_pass_rate": 0.70, "probe_status": "failed"})]
            inc_t2 = [_make_ep("ep:i2:0", t2.id, 0.20, probes={"probe_pass_rate": 0.70, "probe_status": "failed"})]

            m1 = evo._task_pair_v2_metadata(
                t1_p, own_t1, (_eval_with_score(st1, 0.40), _eval_with_score(st1, 0.40)), None,
                run_id="evo:t", generation=1, incumbent_entries=inc_t1,
            )
            self.assertEqual(m1["active_control_total"], 4)
            self.assertAlmostEqual(m1["active_control_pass_rate"], 0.875, places=4)

            m2 = evo._task_pair_v2_metadata(
                t2_p, own_t2_collapse, (_eval_with_score(st2, 0.40),), None,
                run_id="evo:t", generation=1, incumbent_entries=inc_t2,
            )
            self.assertEqual(m2["active_control_total"], 3)
            self.assertEqual(m2["active_control_pass_rate"], 0.0)

            pair1 = evo._build_task_pair(
                t1_p, (_eval_with_score(st1, 0.40), _eval_with_score(st1, 0.40)),
                (_eval_with_score(st1, 0.20), _eval_with_score(st1, 0.20)), m1,
            )
            pair2 = evo._build_task_pair(
                t2_p, (_eval_with_score(st2, 0.40), _eval_with_score(st2, 0.40)),
                (_eval_with_score(st2, 0.20), _eval_with_score(st2, 0.20)), m2,
            )
            self.assertEqual(pair1.active_control_total, 4)
            self.assertAlmostEqual(pair1.active_control_pass_rate or 0.0, 0.875, places=4)
            self.assertEqual(pair2.active_control_total, 3)
            self.assertEqual(pair2.active_control_pass_rate, 0.0)

            # Overall probe pass rate = (0.90 + 0.50)/2 = 0.70 >= 0.70, YET compare_suite MUST VETO
            # because t2 collapsed to active_control_pass_rate == 0.0!
            dec = compare_suite([pair1, pair2], gates, "ac-veto-seed", deterministic=True)
            self.assertFalse(dec.adopted, dec)
            self.assertIn("probe_gate_failed", dec.reason)
            self.assertIsNotNone(dec.active_control_pass_rate)
            self.assertAlmostEqual(dec.active_control_pass_rate or 0.0, 0.4375, places=4)

            # And _any_fast_track_passes threads active_control too (returns False on active-control collapse)!
            inc_p = {"probe_pass_rate": 0.70, "probe_status": "failed"}
            ft_entries = [
                _make_ep("fast:i1", t1.id, 0.20, fast_track=True, probes=inc_p),
                _make_ep("fast:i2", t2.id, 0.20, fast_track=True, probes=inc_p),
                _make_ep("fast:c1", t1.id, 0.40, role="candidate", candidate="a", fast_track=True, probes={
                    "probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed",
                    "active_control_total": 4, "active_control_pass_rate": 1.0,
                }),
                _make_ep("fast:c2", t2.id, 0.40, role="candidate", candidate="a", fast_track=True, probes={
                    "probe_passed": False, "probe_pass_rate": 0.50, "probe_status": "failed",
                    "active_control_total": 3, "active_control_pass_rate": 0.0,
                }),
            ]
            with patch.object(
                evo, "_evaluation",
                side_effect=lambda e: _eval_with_score(st1 if e["task"] == t1.id else st2, float(e["score"])),
            ):
                self.assertFalse(
                    evo._any_fast_track_passes("evo:t", 1, [{"name": "a", "harness": None}], ft_entries)
                )

    def test_gates_fail_closed_when_active_control_dropped_or_zero_without_total(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70)

        # 1) Breakdown declares active directional probes (expected_sign != 0), yet active_control_total corrupted to 0
        v_dropped = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.80,
                    "probe_status": "failed",
                    "active_control_total": 0,
                    "probes": [
                        {"name": "heat_to_temp", "expected_sign": 1, "passed": False},
                        {"name": "co2_neutral", "expected_sign": 0, "passed": True},
                    ],
                }
            },
            None,
            policy,
        )
        self.assertFalse(v_dropped.ok)
        self.assertFalse(v_dropped.probe_passed)
        self.assertTrue(any("probe_active_control_dropped:t1" in b for b in v_dropped.blockers), v_dropped.blockers)

        # 2) TaskPair has active_control_total=3 but active_control_pass_rate=None (dropped!) -> fail closed
        frame = synthetic_frame(days=20, seed=3)
        t1 = synthetic_task(id="t1", dataset="g1")
        ev = _eval_with_score(synthetic_bench(t1, frame=frame).stage("model_selection"), 0.40)
        pair_dropped = TaskPair(
            "t1", (ev,), (ev,), group="g1",
            probe_passed=False, probe_pass_rate=0.80, probe_status="failed",
            active_control_total=3, active_control_pass_rate=None,
        )
        v_pair_dropped = evaluate_candidate_gates([pair_dropped], None, policy)
        self.assertFalse(v_pair_dropped.ok)
        self.assertTrue(any("probe_active_control_dropped:t1" in b for b in v_pair_dropped.blockers))

        # 3) TaskPair has active_control_pass_rate=0.0 with active_control_total=None -> STILL triggers zero collapse!
        pair_zero_no_tot = TaskPair(
            "t1", (ev,), (ev,), group="g1",
            probe_passed=False, probe_pass_rate=0.80, probe_status="failed",
            active_control_total=None, active_control_pass_rate=0.0,
        )
        v_zero = evaluate_candidate_gates([pair_zero_no_tot], None, policy)
        self.assertFalse(v_zero.ok)
        self.assertTrue(any("probe_zero_task_collapse:t1" in b for b in v_zero.blockers))
        self.assertTrue(any("active_control_total_missing:t1" in w for w in v_zero.warnings))

        # 4) Minimal legacy dict (no breakdown, no active_control fields) remains backward-compatible + warns
        v_legacy = evaluate_candidate_gates(
            {"t1": {"probe_pass_rate": 0.90, "probe_status": "failed"}},
            None,
            policy,
        )
        self.assertTrue(v_legacy.ok)
        self.assertIn("active_control_metadata_missing", v_legacy.warnings)


# ---------------------------------------------------------------------------
# 3. [P0-2b] Measurement Invariance Across mtime & Pure Orchestration Changes
# ---------------------------------------------------------------------------


class TestP02bMeasurementDigestSplitAndMtimeInvariance(unittest.TestCase):
    def test_measurement_invariant_to_mtime_and_orchestration_but_sensitive_to_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_py = root / "python_stub"
            fake_py.write_text("#!/bin/sh\necho stub\n", encoding="utf-8")
            fake_dsh = root / "dsh_stub"
            fake_dsh.write_text("#!/bin/sh\necho dsh\n", encoding="utf-8")
            (root / "package.json").write_text('{"name": "dsh", "version": "1.2.3"}\n', encoding="utf-8")
            fake_mpy = root / "mpy_stub"
            fake_mpy.write_text("#!/bin/sh\necho mpy\n", encoding="utf-8")
            m_root = root / "mvenv"
            sp = m_root / "lib" / "python3.12" / "site-packages"
            (sp / "torch-2.6.0.dist-info").mkdir(parents=True)

            # Build a fake package tree with both MEASURED_LAYERS and ORCHESTRATION_SOURCES
            pkg = root / "fake_ecogym"
            (pkg / "evolution").mkdir(parents=True)
            (pkg / "episodes").mkdir(parents=True)
            (pkg / "evaluation").mkdir(parents=True)
            (pkg / "domains" / "gh").mkdir(parents=True)
            (pkg / "evolution" / "loop.py").write_text("# loop v1\n", encoding="utf-8")
            (pkg / "evolution" / "evolver.py").write_text("# evolver v1\n", encoding="utf-8")
            (pkg / "episodes" / "judge.py").write_text("# judge v1\n", encoding="utf-8")
            (pkg / "evaluation" / "gates.py").write_text("# gates v1\n", encoding="utf-8")
            (pkg / "domains" / "gh" / "knowledge.md").write_text("# knowledge v1\n", encoding="utf-8")

            # Verify measured_sources vs orchestration_sources partition cleanly
            m_srcs = {str(p.relative_to(pkg)) for p in measured_sources(pkg)}
            o_srcs = {str(p.relative_to(pkg)) for p in orchestration_sources(pkg)}
            self.assertIn("episodes/judge.py", m_srcs)
            self.assertIn("evaluation/gates.py", m_srcs)
            self.assertIn("domains/gh/knowledge.md", m_srcs)
            self.assertNotIn("evolution/loop.py", m_srcs)
            self.assertNotIn("evolution/evolver.py", m_srcs)
            self.assertIn("evolution/loop.py", o_srcs)
            self.assertIn("evolution/evolver.py", o_srcs)

            runtime = SimpleNamespace(
                python=fake_py,
                dsh=fake_dsh,
                python_roots=(),
                model_python=fake_mpy,
                model_python_roots=(m_root,),
            )
            suite = SimpleNamespace(
                id="demo", title="Demo", digest="sd1", train=("t1",), holdout=(),
                gates=SuiteGates(), tasks=lambda _: [SimpleNamespace(id="t1")],
            )
            loop_mod._EXEC_IDENTITY_CACHE.clear()
            with (
                patch.object(loop_mod, "suite_spec", return_value=suite),
                patch.object(loop_mod, "discover_runtime", return_value=runtime),
                patch.object(loop_mod, "measured_sources", side_effect=lambda _p: measured_sources(pkg)),
                patch.object(loop_mod, "orchestration_sources", side_effect=lambda _p: orchestration_sources(pkg)),
            ):
                evo1 = Evolution(
                    EvolveConfig(suite="demo", generations=5, candidates=2, relay_stages=2, model_tools_enabled=True),
                    root / "l.sqlite3",
                )
                evo1.benches = {"t1": SimpleNamespace(identity="b1")}
                m0 = evo1._measurement()
                base0 = evo1._base_measurement()
                orch0 = evo1._orchestration_digest()

                # 1) Simulate Colab VM restart: change st_mtime_ns on python, dsh, AND model_python!
                for p in (fake_py, fake_dsh, fake_mpy):
                    os.utime(p, ns=(1_700_000_000_000_000_000, 1_750_123_456_789_000_000))
                loop_mod._EXEC_IDENTITY_CACHE.clear()
                self.assertEqual(evo1._measurement(), m0, "mtime change MUST NOT invalidate measurement!")
                self.assertEqual(evo1._base_measurement(), base0, "mtime change MUST NOT invalidate base_measurement!")

                # 2) Pure outer-loop orchestration edits (evolver.py / loop.py) MUST NOT invalidate measurement,
                #    while orchestration_digest MUST change!
                (pkg / "evolution" / "evolver.py").write_text("# evolver v27 fix\n", encoding="utf-8")
                (pkg / "evolution" / "loop.py").write_text("# loop v27 fix\n", encoding="utf-8")
                self.assertEqual(evo1._measurement(), m0)
                self.assertEqual(evo1._base_measurement(), base0)
                orch1 = evo1._orchestration_digest()
                self.assertNotEqual(orch1, orch0)

                # 3) Pure outer-loop orchestration config changes (generations, relay_stages, beam_width,
                #    auto_fast_track) MUST NOT invalidate measurement, while flipping orchestration_digest!
                evo2 = Evolution(
                    EvolveConfig(
                        suite="demo", generations=12, candidates=4, beam_width=3, relay_stages=3,
                        auto_fast_track=False, model_tools_enabled=True,
                    ),
                    root / "l.sqlite3",
                )
                evo2.benches = {"t1": SimpleNamespace(identity="b1")}
                self.assertEqual(evo2._measurement(), m0)
                self.assertEqual(evo2._base_measurement(), base0)
                self.assertNotEqual(evo2._orchestration_digest(), orch1)

                # 4) Semantic episode/judge/domain edit MUST invalidate BOTH measurement & base_measurement!
                (pkg / "episodes" / "judge.py").write_text("# judge v2 semantic change\n", encoding="utf-8")
                self.assertNotEqual(evo1._measurement(), m0)
                self.assertNotEqual(evo1._base_measurement(), base0)

                # 5) Legacy plans without orchestration_digest still match via _plan_measurement_matches
                m_now = evo1._measurement()
                self.assertTrue(evo1._plan_measurement_matches({"measurement": m_now}, measurement=m_now))


# ---------------------------------------------------------------------------
# 4. [P1-5/P1-6] VOI Saturation, Shrinkage Decoupling, Relay Credit & Slot Recovery
# ---------------------------------------------------------------------------


class TestP15P16VoiSaturationStallDecouplingAndRelayRecovery(unittest.TestCase):
    def _voi_round(
        self,
        gen: int,
        inc: str,
        overs: list[float],
        *,
        kept: int,
        total: int,
        tpl_score: float = 0.2876,
        cand_arm: dict | None = None,
    ) -> dict:
        n = len(overs)
        eps = [
            _make_ep(f"ep:g{gen}:{i}", f"t{i % n}", tpl_score + overs[i % n], harness=inc, scored_start=(i < kept))
            for i in range(total)
        ]
        arms: dict = {
            "incumbent": {
                "harness": inc,
                "tasks": {
                    f"t{i}": {
                        "template": {"status": "ok", "score": tpl_score},
                        "episode_mean": tpl_score + ov,
                        "episode_over_template": ov,
                        "episode_count": max(1, total // n),
                        "scored_start_count": max(0, min(total // n, kept // n)),
                    }
                    for i, ov in enumerate(overs)
                },
            }
        }
        cands = []
        if cand_arm is not None:
            arms["a"] = cand_arm["arm"]
            cands.append(cand_arm["cand"])
            eps.extend(cand_arm["eps"])
        return {
            "generation": gen, "finished": True, "incumbent": inc, "incumbent_after": inc,
            "adopted": None, "plan": {"fast_track": False}, "episodes": eps, "candidates": cands,
            "template_attribution": {"arms": arms},
        }

    def test_auto_fast_track_unlocks_cd1_b_g7_cd1_b_g8_and_gh1_b_g1_without_false_positives(self) -> None:
        # 1) Exact cd1_b G7: 6/8 tasks over=0.0, 2 noisy tasks (0.0203, 0.0150), mean_over=0.0044, keep=81.25%
        # V30 replaced V27's ad-hoc 5-rule exceptions with 3 clean sign-honest rules (boot_ucb < min_delta,
        # low-lift saturation mean<=0.25*min_delta & median<=0.5*min_delta & hl<min_delta & max<cap,
        # high-retention eff_keep>=0.85 & mean<0.5*min_delta & max<cap, plus candidate-arm saturation):
        # 1) High-retention cd1_b G7-like profile (keep=14/16=87.5% >= 0.85, mean_over=0.0020 < 0.0025, max=0.016)
        #    unlocks cleanly via Rule 3! (While real cd1_b G7 mean_over=+0.0044 stays full-episode.)
        r_cd1_g7_orig = self._voi_round(
            7, "4b795aca", [0.0, 0.0203, 0.0150, 0.0, 0.0, 0.0, 0.0, 0.0], kept=13, total=16, tpl_score=0.2876,
        )
        self.assertFalse(
            _auto_fast_track_status({"incumbent": "4b795aca", "rounds": [r_cd1_g7_orig]}, min_delta=0.005)[0]
        )
        r_cd1_g7_sat = self._voi_round(
            7, "4b795aca", [0.0, 0.0100, 0.0060, 0.0, 0.0, 0.0, 0.0, 0.0], kept=14, total=16, tpl_score=0.2876,
        )
        ok_cd1_g7, why_cd1_g7 = _auto_fast_track_status(
            {"incumbent": "4b795aca", "rounds": [r_cd1_g7_sat]}, min_delta=0.005
        )
        self.assertTrue(ok_cd1_g7, why_cd1_g7)

        # 2) V30 gh1_b G1 (low-lift saturation): mean_over=+0.0007 <= 0.00125, median<=0.0025, hl<0.005, max<0.03
        #    unlocks cleanly via Rule 2 (while outlier max_over=+0.0447 >= task_cap=0.03 stays full-episode!).
        r_gh1_g1_big_max = self._voi_round(
            1, "6f157ff5", [0.0053, 0.0, -0.0161, 0.0447, 0.0049, -0.0518, 0.0224, -0.0081],
            kept=4, total=16, tpl_score=0.1742,
        )
        self.assertFalse(
            _auto_fast_track_status({"incumbent": "6f157ff5", "rounds": [r_gh1_g1_big_max]}, min_delta=0.005)[0]
        )
        r_gh1_g1_v30 = self._voi_round(
            1, "6f157ff5", [0.0021, 0.0, -0.0263, 0.0129, 0.0021, 0.0, 0.0127, 0.0021],
            kept=7, total=16, tpl_score=0.2224,
        )
        ok_gh1_g1, why_gh1_g1 = _auto_fast_track_status(
            {"incumbent": "6f157ff5", "rounds": [r_gh1_g1_v30]}, min_delta=0.005
        )
        self.assertTrue(ok_gh1_g1, why_gh1_g1)
        self.assertIn("低增益饱和", why_gh1_g1)

        # 3) Exact cd1_b G8: incumbent mean_over=0.0082 (catch-up), candidate template_only tpl=0.2994 (+0.0118),
        #    candidate keep=13/16=81.25%, candidate mean_over=+0.0001 -> unlocks via candidate+incumbent saturation!
        cand_overs = [0.0, 0.0, -0.0068, 0.0076, 0.0, 0.0, 0.0, 0.0]
        r_cd1_g8 = self._voi_round(
            8, "4b795aca", [0.0005, 0.0085, 0.0045, 0.0192, 0.0137, 0.0148, 0.0, 0.0043],
            kept=11, total=23, tpl_score=0.2876,
            cand_arm={
                "cand": {"name": "a", "digest": "89f944c3", "template_only": True},
                "arm": {
                    "harness": "89f944c3",
                    "tasks": {
                        f"t{i}": {
                            "template": {"status": "ok", "score": 0.2994},
                            "episode_mean": 0.2994 + ov,
                            "episode_over_template": ov,
                            "episode_count": 2,
                            "scored_start_count": 2 if i not in (2, 3) else 0,
                        }
                        for i, ov in enumerate(cand_overs)
                    },
                },
                "eps": [
                    _make_ep(f"ep:g8c:{i}", f"t{i % 8}", 0.2994, harness="89f944c3", role="candidate",
                             candidate="a", scored_start=(i < 13))
                    for i in range(16)
                ],
            },
        )
        ok_cd1_g8, why_cd1_g8 = _auto_fast_track_status(
            {"incumbent": "4b795aca", "rounds": [r_cd1_g8]}, min_delta=0.005
        )
        self.assertTrue(ok_cd1_g8, why_cd1_g8)
        self.assertIn("模板前沿内循环已饱和", why_cd1_g8)

        # 4) Broad real upside (<75% saturated, mean_over >= min_delta) stays False!
        r_upside = self._voi_round(
            2, "inc_up", [0.0, 0.0, 0.0, 0.0, 0.0, 0.010, 0.015, 0.020], kept=14, total=16, tpl_score=0.30,
        )
        self.assertFalse(_auto_fast_track_status({"incumbent": "inc_up", "rounds": [r_upside]}, min_delta=0.005)[0])

    @unittest.skipUnless(_CD1_MODE_B_LEDGER.is_file() and _GH1_MODE_B_LEDGER.is_file(), "V26 ledgers not present")
    def test_offline_replay_cd1_b_and_gh1_b_auto_fast_track_real_ledgers(self) -> None:
        # V30's 3 clean rules avoid unlocking on cd1_b G7 (mean_over=+0.0044) or gh1_b G1 (max_over=+0.0447 > 0.03),
        # while cleanly unlocking cd1_b G8 via candidate-arm saturation (89f944c3 keep=81.25%, mean_over=+0.0001)!
        with Ledger(_CD1_MODE_B_LEDGER) as l_cd1:
            rid = [r for r in l_cd1.runs() if r.startswith("evo:")][-1]
            v_cd1 = fold(l_cd1.events(rid))
        sub_g8 = {**v_cd1, "rounds": [r for r in v_cd1["rounds"] if r["generation"] < 8]}
        sub_g8["incumbent"] = sub_g8["rounds"][-1]["incumbent_after"]
        self.assertFalse(_auto_fast_track_status(sub_g8, min_delta=0.005, task_cap=0.03)[0])
        sub_g9 = {**v_cd1, "rounds": [r for r in v_cd1["rounds"] if r["generation"] < 9]}
        sub_g9["incumbent"] = sub_g9["rounds"][-1]["incumbent_after"]
        ok9, why9 = _auto_fast_track_status(sub_g9, min_delta=0.005, task_cap=0.03)
        self.assertTrue(ok9, f"cd1_mode_b before G9 must unlock via candidate-arm saturation: {why9}")

        with Ledger(_GH1_MODE_B_LEDGER) as l_gh1:
            rid = [r for r in l_gh1.runs() if r.startswith("evo:")][-1]
            v_gh1 = fold(l_gh1.events(rid))
        sub_g2 = {**v_gh1, "rounds": [r for r in v_gh1["rounds"] if r["generation"] <= 1]}
        sub_g2["incumbent"] = sub_g2["rounds"][-1]["incumbent_after"]
        # V26 gh1_mode_b G1 had max_over=+0.0447 > task_cap=0.03 -> V30 preserves full-episode mode!
        self.assertFalse(_auto_fast_track_status(sub_g2, min_delta=0.005, task_cap=0.03)[0])

    def test_shrinkage_stall_preserves_fast_track_and_voi_reprobe_never_reenters_relay(self) -> None:
        r_agent = self._voi_round(2, "inc1", [-0.001, -0.001, 0.0, -0.002], kept=14, total=16, tpl_score=0.20)
        # 3 unadopted fast-track rounds with strong local gain (+0.008) shrinking >50% on holdout (+0.0014)
        shrink_fts = []
        for g in range(3, 3 + FAST_TRACK_STALL_RESET):
            shrink_fts.append({
                "generation": g, "finished": True, "incumbent": "inc1", "incumbent_after": "inc1",
                "adopted": None, "plan": {"fast_track": True},
                "episodes": [
                    _make_ep(f"fast:g{g}:{i}", f"t{i}", 0.20, harness="inc1", fast_track=True) for i in range(4)
                ],
                "candidates": [{
                    "name": "a", "digest": f"cand_{g}",
                    "decision": {"adopted": False, "reason": "below_practical_delta", "delta": 0.0014},
                    "smoke": {"tasks": {
                        f"t{i}": {"status": "ok", "score": 0.208, "incumbent_score": 0.200} for i in range(4)
                    }},
                }],
            })
        v_shrink = {"incumbent": "inc1", "rounds": [r_agent, *shrink_fts]}
        self.assertTrue(_fast_track_stall_is_shrinkage(v_shrink, min_delta=0.005))
        ok_shrink, why_shrink = _auto_fast_track_status(v_shrink, min_delta=0.005)
        self.assertTrue(ok_shrink, why_shrink)
        self.assertIn("缩水", why_shrink)

        # Even when VOI_REPROBE_INTERVAL triggers a periodic VOI reprobe, _round_impl MUST NOT re-enter 2-stage relay!
        tasks = [synthetic_task(id=f"t{i}", dataset="g0") for i in range(4)]
        suite = SimpleNamespace(
            id="s_reprobe", title="s_reprobe", train=[t.id for t in tasks], holdout=[], digest="sd_rp",
            gates=SuiteGates(min_delta=0.005), tasks=lambda _: tasks,
        )
        from ecogym.evolution.loop import VOI_REPROBE_INTERVAL

        n_ft = VOI_REPROBE_INTERVAL
        ft_adopted = [
            {
                "generation": g, "finished": True, "incumbent": f"h{g - 1}", "incumbent_after": f"h{g}",
                "adopted": "a", "plan": {"fast_track": True},
                "candidates": [{"name": "a", "digest": f"h{g}", "decision": {"adopted": True, "delta": 0.004}}],
                "episodes": [
                    _make_ep(f"fast:g{g}:{i}", f"t{i}", 0.22, harness=f"h{g}", fast_track=True) for i in range(4)
                ],
            }
            for g in range(3, 3 + n_ft)
        ]
        last_h = f"h{2 + n_ft}"
        next_gen = 3 + n_ft
        view_reprobe = {
            "seed": {"digest": "seed", "name": "seed"}, "incumbent": last_h,
            "rounds": [{**r_agent, "incumbent_after": "h2"}, *ft_adopted],
        }
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "l.sqlite3"
            cfg = EvolveConfig(
                suite="s_reprobe", generations=12, candidates=2, repeats=2,
                relay_stages=2, evolver_minutes=60.0, auto_fast_track=True,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            h6 = _fake_harness(last_h)
            relay_called = False
            propose_called = False

            def _fail_relay(*a, **kw):
                nonlocal relay_called
                relay_called = True
                return []

            def _ok_propose(*a, **kw):
                nonlocal propose_called
                propose_called = True
                return []

            with (
                Ledger(lp) as db,
            ):
                db.append("evo:rp", "evolve_started", {
                    "config": cfg.to_dict(), "suite": {"id": "s_reprobe", "train": [t.id for t in tasks]},
                    "seed": {"digest": "seed", "behavior": "b_seed", "name": "seed"},
                })
            live_reprobe_view = {
                **view_reprobe,
                "rounds": [*view_reprobe["rounds"], {"generation": next_gen, "finished": False}],
            }
            with (
                patch("ecogym.evolution.loop.resolve", return_value=h6),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_measurement", return_value="m1"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o1"),
                patch.object(evo, "_relay_propose", side_effect=_fail_relay),
                patch.object(evo, "_propose", side_effect=_ok_propose),
                patch.object(evo, "view", return_value=live_reprobe_view),
            ):
                evo._round("evo:rp", view_reprobe, State(next_gen, last_h, set(), ()))
            self.assertFalse(relay_called, "Periodic VOI reprobe MUST NOT re-enter 2-stage 32-episode relay!")
            self.assertTrue(propose_called)

    def test_partial_same_gen_relay_incumbent_crediting_and_high_extension_outlier_exclusion(self) -> None:
        """Exact cd1_b Gen 8 scenario: 7/8 healthy same-gen relay incumbent eps + 1 unhealthy -> schedules 1 rep
        on those 7 tasks and 2 on the 1 missing task (9 instead of 16), while excluding high-extension outliers."""
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(8)]
        suite = SimpleNamespace(
            id="s_cred", title="s_cred", train=[t.id for t in tasks], holdout=[], digest="sd_c",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite="s_cred", generations=9, repeats=2, reuse_incumbent=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            inc_h = _fake_harness("inc_4b79")
            snap = Snapshot(0, {t.id: None for t in tasks})

            # Stage 1+2: t0..t5 healthy, t6 high-extension outlier (900s > 0.40*1800s), t7 uncompensated loss (692s)
            relay_eps = [
                _make_ep(f"ep:r:{i}", f"t{i}", 0.30, harness="inc_4b79", role="incumbent", guidance=None, relay_stage=1)
                for i in range(6)
            ] + [
                _make_ep("ep:r:6", "t6", 0.38, harness="inc_4b79", role="incumbent", guidance=None, relay_stage=2,
                         extra={"extended_seconds": 900.0, "budget_seconds": 1800.0}),
                _make_ep("ep:r:7", "t7", 0.30, harness="inc_4b79", role="incumbent", guidance=None, relay_stage=2,
                         extra={"uncompensated_lost_seconds": 692.0, "budget_seconds": 1800.0}),
            ]
            self.assertTrue(_is_high_extension_relay_outlier(relay_eps[6]))
            self.assertFalse(_is_high_extension_relay_outlier(relay_eps[0]))

            view = {
                "rounds": [{
                    "generation": 8, "finished": False,
                    "relay_stages": [
                        {"stage": 1, "finished": True, "measurement": "m8", "episodes": relay_eps[:4]},
                        {"stage": 2, "finished": True, "measurement": "m8", "episodes": relay_eps[4:]},
                    ],
                }]
            }
            with patch.object(evo, "_evaluation", return_value=object()):
                self.assertIsNone(evo._incremental_incumbent_refresh_repeats(view, inc_h, snap, "m8", generation=8))
                per_task = evo._incremental_incumbent_refresh_tasks(view, inc_h, snap, "m8", generation=8)
            self.assertIsNotNone(per_task)
            assert per_task is not None
            # t0..t5 credited -> 1 final rep each; t6 (high-extension outlier) & t7 (unhealthy) -> 2 final reps each!
            for i in range(6):
                self.assertEqual(per_task[f"t{i}"], 1)
            self.assertEqual(per_task["t6"], 2)
            self.assertEqual(per_task["t7"], 2)

            # Verify _episode_health_fields respects V27 hard_stall_compensated_seconds contract
            hf = _episode_health_fields(
                {
                    "lost_seconds": 900.0,
                    "stalled_seconds": 900.0,
                    "extended_seconds": 600.0,
                    "hard_stall_compensated_seconds": 100.0,
                    "slow_wait_compensated_seconds": 500.0,
                    "exit_code": 1,
                },
                budget_seconds=1800.0,
            )
            self.assertEqual(hf["uncompensated_lost_seconds"], 800.0)
            self.assertEqual(hf["extended_seconds"], 600.0)
            self.assertEqual(hf["slow_wait_compensated_seconds"], 500.0)

    def test_relay_missing_incumbent_slot_recovery_retries_crashed_incumbent_gh1_b_g2_s1(self) -> None:
        """Exact gh1_b Gen 2 Stage 1 scenario: 2 incumbent tasks crash; _relay_episodes retries them before scoring."""
        tasks = [SimpleNamespace(id=f"t{i}", dataset="gh") for i in range(4)]
        suite = SimpleNamespace(
            id="s_rec", title="s_rec", train=[t.id for t in tasks], holdout=[], digest="sd_r",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite="s_rec", generations=2, repeats=2, retries=1, concurrency=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "l.sqlite3")
            inc_h = _fake_harness("inc_g1")
            cand_h = _fake_harness("cand_a")
            snap = Snapshot(0, {t.id: "g0" for t in tasks})

            calls: list[tuple[str, str, int]] = []

            def fake_episode(run_id, gen, harness, role, name, task, rep, snapshot, plan_id, first_attempt, **kw):
                calls.append((role, task.id, first_attempt))
                # Incumbent t0 & t1 crash on attempt 0, succeed on retry attempt 1!
                if role == "incumbent" and task.id in ("t0", "t1") and first_attempt == 0:
                    return {
                        "episode": f"ep:crash:{task.id}", "task": task.id, "harness": harness.digest,
                        "role": "incumbent", "candidate": None, "replicate": 0, "guidance": "g0",
                        "attempt": 0, "status": "crashed", "score": None, "score_status": "error",
                    }
                return _make_ep(
                    f"ep:ok:{role}:{task.id}:{first_attempt}", task.id,
                    0.25 if role == "candidate" else 0.20,
                    harness=harness.digest, role=role, candidate=name, relay_stage=1,
                    extra={"attempt": first_attempt},
                )

            with (
                patch.object(evo, "_recover_episodes", return_value=({}, {})),
                patch.object(evo, "_episode", side_effect=fake_episode),
            ):
                entries = evo._relay_episodes(
                    "evo:rec", 2, 1, [{"name": "r1a", "harness": cand_h}], inc_h, tasks, tasks, snap, "plan1"
                )
            inc_entries = [e for e in entries if e["role"] == "incumbent"]
            self.assertEqual(len(inc_entries), 4)
            self.assertTrue(all(e["status"] == "finished" for e in inc_entries))
            # t0 and t1 were retried once at attempt 1; t2 and t3 were NOT redundantly retried!
            self.assertIn(("incumbent", "t0", 1), calls)
            self.assertIn(("incumbent", "t1", 1), calls)
            self.assertNotIn(("incumbent", "t2", 1), calls)
            self.assertNotIn(("incumbent", "t3", 1), calls)


# ---------------------------------------------------------------------------
# 5. [P2-6b] Drop Stale Relay Sibling-Bonferroni Warnings on Promotion
# ---------------------------------------------------------------------------


class TestP26bStaleBonferroniWarningCleanup(unittest.TestCase):
    def _make_harness_dir(self, base: Path, name: str, predictor_body: str) -> SimpleNamespace:
        root = base / name
        (root / "template").mkdir(parents=True, exist_ok=True)
        (root / "harness.toml").write_text(
            f'name = "{name}"\nsummary = "{name}"\n[agent]\nmodel = "test/model"\n',
            encoding="utf-8",
        )
        (root / "template" / "predictor.py").write_text(predictor_body, encoding="utf-8")
        return _fake_harness(f"dig_{name}", name=name, root=root)

    def test_single_finalist_drops_stale_relay_bonferroni_warnings_and_multi_finalist_recomputes(self) -> None:
        tasks = [SimpleNamespace(id=f"t{i}", dataset="g") for i in range(4)]
        suite = SimpleNamespace(
            id="s_bonf", title="s_bonf", train=[t.id for t in tasks], holdout=[], digest="sd_b",
            gates=SuiteGates(min_delta=0.005, test="t"), tasks=lambda _: tasks,
        )
        stale_warn = (
            "候选 b 和 a 都从 g3a 出发，在 g3a 之上各自的改动有 65% 相同："
            "两次比较测到的大部分是同一个方向，会分走同一代的检验力（区间按候选数做 Bonferroni 调整）。"
            "请让其中一个换一个正交方向。"
        )
        non_sibling_warn = "本地检验耗时偏长：单任务最高耗时 37.3s。"
        self.assertTrue(_is_sibling_overlap_warning(stale_warn))
        self.assertFalse(_is_sibling_overlap_warning(non_sibling_warn))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "l.sqlite3"
            inc_h = self._make_harness_dir(root, "inc", "def predict(x):\n    return 0.0\n")
            f1_h = self._make_harness_dir(
                root, "f1",
                "def predict(x):\n    a = x * 2\n    b = a + 1\n    c = b * 3\n    return c\n",
            )
            f2_same_h = self._make_harness_dir(
                root, "f2_same",
                "def predict(x):\n    a = x * 2\n    b = a + 1\n    c = b * 4\n    return c\n",
            )
            f2_orth_h = self._make_harness_dir(
                root, "f2_orth",
                "def predict(x):\n    z = sum(x) / len(x)\n    w = z - 0.5\n    return w\n",
            )
            harnesses = {h.digest: h for h in (inc_h, f1_h, f2_same_h, f2_orth_h)}

            # 1) Single-finalist promotion: zero Bonferroni warnings emitted, non-sibling warning preserved!
            cfg1 = EvolveConfig(suite="s_bonf", generations=2, candidates=1, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo1 = Evolution(cfg1, lp)
            logged1: list[dict] = []
            stage_single = [{
                "stage": 2, "tasks": [t.id for t in tasks],
                "candidates": [{
                    "name": "r2b", "label": "g7r2b", "local_name": "b", "digest": f1_h.digest,
                    "behavior": "beh_f1", "warnings": [non_sibling_warn, stale_warn],
                }],
                "episodes": [],
                "ranking": [{
                    "name": "r2b", "label": "g7r2b", "digest": f1_h.digest, "beats_incumbent": True,
                    "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.05, "hl_delta": 0.05,
                    "task_deltas": [{"task": t.id, "candidate": 0.35, "incumbent": 0.30, "delta": 0.05} for t in tasks],
                }],
            }]
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo1, "_log", side_effect=lambda _r, _k, b: logged1.append(b)),
            ):
                evo1._promote_relay_finalists("evo:b", 7, inc_h, stage_single, view={})
            self.assertEqual(len(logged1), 1)
            self.assertEqual(logged1[0]["warnings"], [non_sibling_warn])
            self.assertFalse(any("Bonferroni" in w or "原同段槽位" in w for w in logged1[0]["warnings"]))

            # 2) Two orthogonal finalists: zero Bonferroni warnings emitted (stale warning dropped!)
            cfg2 = EvolveConfig(suite="s_bonf", generations=2, candidates=2, relay_stages=2)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo2 = Evolution(cfg2, lp)
            logged_orth: list[dict] = []
            td_06 = [{"task": t.id, "candidate": 0.36, "incumbent": 0.30, "delta": 0.06} for t in tasks]
            td_05 = [{"task": t.id, "candidate": 0.35, "incumbent": 0.30, "delta": 0.05} for t in tasks]
            stage_orth = [{
                "stage": 2, "tasks": [t.id for t in tasks],
                "candidates": [
                    {"name": "r2a", "label": "g7r2a", "local_name": "a", "digest": f1_h.digest,
                     "behavior": "beh_f1", "warnings": [stale_warn]},
                    {"name": "r2b", "label": "g7r2b", "local_name": "b", "digest": f2_orth_h.digest,
                     "behavior": "beh_f2o", "warnings": [stale_warn]},
                ],
                "episodes": [],
                "ranking": [
                    {"name": "r2a", "label": "g7r2a", "digest": f1_h.digest, "beats_incumbent": True,
                     "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.06, "hl_delta": 0.06,
                     "task_deltas": td_06},
                    {"name": "r2b", "label": "g7r2b", "digest": f2_orth_h.digest, "beats_incumbent": True,
                     "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.05, "hl_delta": 0.05,
                     "task_deltas": td_05},
                ],
            }]
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo2, "_log", side_effect=lambda _r, _k, b: logged_orth.append(b)),
            ):
                evo2._promote_relay_finalists("evo:b", 7, inc_h, stage_orth, view={})
            self.assertEqual(len(logged_orth), 2)
            self.assertEqual(logged_orth[0]["warnings"], [])
            self.assertEqual(logged_orth[1]["warnings"], [])

            # 3) Two overlapping promoted finalists: freshly recomputed warning names promoted finalists a & b!
            logged_ov: list[dict] = []
            stage_ov = [{
                "stage": 2, "tasks": [t.id for t in tasks],
                "candidates": [
                    {"name": "r2a", "label": "g7r2a", "local_name": "a", "digest": f1_h.digest,
                     "behavior": "beh_f1", "warnings": [stale_warn]},
                    {"name": "r2b", "label": "g7r2b", "local_name": "b", "digest": f2_same_h.digest,
                     "behavior": "beh_f2s", "warnings": [stale_warn]},
                ],
                "episodes": [],
                "ranking": [
                    {"name": "r2a", "label": "g7r2a", "digest": f1_h.digest, "beats_incumbent": True,
                     "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.06, "hl_delta": 0.06,
                     "task_deltas": td_06},
                    {"name": "r2b", "label": "g7r2b", "digest": f2_same_h.digest, "beats_incumbent": True,
                     "paired": 4, "total_tasks": 4, "better": 4, "mean_delta": 0.05, "hl_delta": 0.05,
                     "task_deltas": td_05},
                ],
            }]
            with (
                patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get),
                patch.object(evo2, "_log", side_effect=lambda _r, _k, b: logged_ov.append(b)),
            ):
                evo2._promote_relay_finalists("evo:b", 7, inc_h, stage_ov, view={})
            self.assertEqual(len(logged_ov), 2)
            self.assertTrue(any("Bonferroni" in w and "候选 b（g7r2b）" in w for w in logged_ov[0]["warnings"]))
            self.assertFalse(any("原同段槽位" in w for w in logged_ov[0]["warnings"]))


if __name__ == "__main__":
    unittest.main()
