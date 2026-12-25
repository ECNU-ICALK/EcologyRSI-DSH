"""Comprehensive V20 regression tests for outer evolution loop (``loop.py``) and relay scheduler (``relay.py``).

Covers all 4 V20 root-cause fixes:
1. ``_gen0_repeats()`` no-op fix at ``concurrency >= n_tasks`` (``C=8`` on ``K=4, 8``).
2. Forced ``max_steps`` bootstrap graduation gate against sub-baseline / task-collapsing / group-lopsided templates.
3. Relay majority-win tail-loss cap + cross-stage ``select_finalists`` tail guard + ``MIN_STAGE_MINUTES >= 35.0``
   + SD-aware ``R=1`` stepping-stone tail tolerance.
4. Crash-outlier reuse filter (``tool_loop_aborted``, 0-eval/0-sub ``auto_ratchet``, non-probe peer crash outliers)
   + sticky ``auto_fast_track`` defaulting ``force_template_only=True`` unless explicitly overridden.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.evaluation.harness import Evaluation
from ecogym.evolution.loop import (
    BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT,
    BOOTSTRAP_MAX_STEPS_MIN_AGENT_SHARE,
    BOOTSTRAP_MAX_STEPS_MIN_TASK_SCORE,
    Evolution,
    EvolveConfig,
    Snapshot,
    State,
    _bootstrap_max_steps_graduation_reason,
    _episode_health_fields,
    _episode_healthy_for_reuse,
)
from ecogym.evolution.relay import (
    MIN_STAGE_MINUTES,
    _relay_beats_incumbent,
    _relay_stepping_stone,
    effective_relay_stages,
    effective_stage_minutes,
    pick_stage_elites,
    pick_stage_leader,
    rank_stage_candidates,
    select_finalists,
)
from ecogym.harness import AgentOptions
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench


def _eval_with_score(stage, target_score: float) -> Evaluation:
    """Build an Evaluation whose ``score()`` equals ``target_score`` (skill relative to baseline)."""

    base_err = stage.observed - stage.baseline
    scale = max(0.0, 1.0 - float(target_score))
    pred = stage.observed - scale * base_err
    return Evaluation(
        Genome("v20-test", {}),
        stage,
        pred,
        np.zeros(len(stage.cells), dtype=int),
    )


def _fake_harness(name: str, digest_val: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest_val,
        root=None,
        summary="",
        agent=AgentOptions(model="m", reasoning_effort="low"),
    )


class TestV20Gen0AutoRepeats(unittest.TestCase):
    """Req 1 [P0]: ``_gen0_repeats()`` scales to R=4 on C=8 (K=4 and K=8) instead of no-oping."""

    def _make_evo(self, n_tasks: int, *, repeats: int = 2, concurrency: int = 8, gen0_auto: bool = True) -> Evolution:
        tasks = [SimpleNamespace(id=f"t{i}", dataset=f"g{i % 2}") for i in range(n_tasks)]
        suite = SimpleNamespace(
            id=f"s{n_tasks}",
            title=f"s{n_tasks}",
            train=[t.id for t in tasks],
            holdout=[],
            digest=f"sd{n_tasks}",
            gates=SuiteGates(),
            tasks=lambda _, _t=tasks: _t,
        )
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(
                suite=suite.id,
                repeats=repeats,
                concurrency=concurrency,
                gen0_auto_repeats=gen0_auto,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                return Evolution(cfg, lp)

    def test_c8_scales_to_4_on_k8_and_k4(self) -> None:
        # V29 [P1-2]: Requires concurrency >= 2 * n_tasks (<= 2 waves) to auto-scale Gen 0 to R=4;
        # c=8 on K=8 stays at base repeats=2, while c=8 on K=4 and c>=16 on K=8 scale to R=4.
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=8)._gen0_repeats(), 2)
        self.assertEqual(self._make_evo(4, repeats=2, concurrency=8)._gen0_repeats(), 4)
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=16)._gen0_repeats(), 4)
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=24)._gen0_repeats(), 4)
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=32)._gen0_repeats(), 4)

    def test_honors_explicit_repeats_above_4_and_respects_guards(self) -> None:
        # Explicit repeats > 4 MUST NOT be clamped down to 4
        self.assertEqual(self._make_evo(8, repeats=5, concurrency=8)._gen0_repeats(), 5)
        self.assertEqual(self._make_evo(4, repeats=6, concurrency=32)._gen0_repeats(), 6)
        # gen0_auto_repeats=False keeps base_repeats
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=8, gen0_auto=False)._gen0_repeats(), 2)
        self.assertEqual(self._make_evo(4, repeats=2, concurrency=8, gen0_auto=False)._gen0_repeats(), 2)
        # concurrency < n_tasks keeps base_repeats
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=6)._gen0_repeats(), 2)
        self.assertEqual(self._make_evo(8, repeats=2, concurrency=4)._gen0_repeats(), 2)
        # Small concurrency (<= 4) keeps base_repeats so lightweight/unit runs stay fast
        self.assertEqual(self._make_evo(2, repeats=2, concurrency=4)._gen0_repeats(), 2)
        self.assertEqual(self._make_evo(4, repeats=2, concurrency=4)._gen0_repeats(), 2)
        self.assertEqual(self._make_evo(1, repeats=1, concurrency=1)._gen0_repeats(), 1)
        # Large suite (> 8 tasks) only scales when concurrency >= 2 * n_tasks
        self.assertEqual(self._make_evo(10, repeats=2, concurrency=10)._gen0_repeats(), 2)
        self.assertEqual(self._make_evo(10, repeats=2, concurrency=30)._gen0_repeats(), 3)
        self.assertEqual(self._make_evo(10, repeats=2, concurrency=40)._gen0_repeats(), 4)
        self.assertEqual(self._make_evo(10, repeats=6, concurrency=40)._gen0_repeats(), 6)
        # Empty task list is safe
        self.assertEqual(self._make_evo(0, repeats=2, concurrency=8)._gen0_repeats(), 2)


class TestV20BootstrapMaxStepsGate(unittest.TestCase):
    """Req 2 [P0]: Forced ``max_steps`` bootstrap graduation blocks sub-baseline / collapsing / lopsided templates."""

    def test_max_steps_graduation_helper_enforces_all_three_gates(self) -> None:
        # Threshold constants match V20 spec
        self.assertAlmostEqual(BOOTSTRAP_MAX_STEPS_MIN_AGENT_SHARE, 0.85, places=6)
        self.assertAlmostEqual(BOOTSTRAP_MAX_STEPS_MIN_TASK_SCORE, -0.05, places=6)
        self.assertAlmostEqual(BOOTSTRAP_MAX_STEPS_MAX_GROUP_DEFICIT, 0.12, places=6)

        # 1) Exact Run #2 b3b replay: 0.2109 << 0.85 * 0.2627 (0.2233) -> DECLINED
        ok_b3b, reason_b3b = _bootstrap_max_steps_graduation_reason(
            {
                "det_score": 0.2109,
                "task_scores": {"gh.dig": -0.041, "gh.cuc": 0.22, "mc.b1": 0.30, "mc.b2": 0.365},
                "group_scores": {"gh": 0.090, "mc": 0.306},
            },
            inc_tpl_score=0.0,
            inc_agent_score=0.2627,
            group_inc_agent={"gh": 0.1290, "mc": 0.3965},
        )
        self.assertFalse(ok_b3b)
        self.assertEqual(reason_b3b, "max_steps_below_agent_baseline")

        # 2) Passes 0.85 * inc_agent_score (0.24 >= 0.2233), but catastrophic negative task (-0.06 < -0.05) -> DECLINED
        ok_collapse, reason_collapse = _bootstrap_max_steps_graduation_reason(
            {
                "det_score": 0.240,
                "task_scores": {"t0": -0.060, "t1": 0.30, "t2": 0.35, "t3": 0.37},
                "group_scores": {"gh": 0.120, "mc": 0.360},
            },
            inc_tpl_score=0.0,
            inc_agent_score=0.2627,
            group_inc_agent={"gh": 0.1290, "mc": 0.3965},
        )
        self.assertFalse(ok_collapse)
        self.assertEqual(reason_collapse, "max_steps_task_collapse")

        # 3) Passes score floor & task non-collapse, but domain group trails incumbent by 0.146 > 0.12 -> DECLINED
        ok_grp, reason_grp = _bootstrap_max_steps_graduation_reason(
            {
                "det_score": 0.250,
                "task_scores": {"t0": 0.25, "t1": 0.25, "t2": 0.25, "t3": 0.25},
                "group_scores": {"gh": 0.250, "mc": 0.250},
            },
            inc_tpl_score=0.0,
            inc_agent_score=0.2627,
            group_inc_agent={"gh": 0.1290, "mc": 0.3965},
        )
        self.assertFalse(ok_grp)
        self.assertEqual(reason_grp, "max_steps_group_deficit")

        # 4) Meets all 3 gates: >= 0.85 * 0.2627, min_task >= -0.05, max_group_deficit <= 0.12 -> GRADUATES
        ok_good, reason_good = _bootstrap_max_steps_graduation_reason(
            {
                "det_score": 0.240,
                "task_scores": {"t0": -0.02, "t1": 0.26, "t2": 0.34, "t3": 0.38},
                "group_scores": {"gh": 0.120, "mc": 0.360},
            },
            inc_tpl_score=0.0,
            inc_agent_score=0.2627,
            group_inc_agent={"gh": 0.1290, "mc": 0.3965},
        )
        self.assertTrue(ok_good)
        self.assertEqual(reason_good, "max_steps_hard_gates_passed")

        # 5) Low incumbent agent baseline (<= 0.05) falls back to bh_score > 0.0
        ok_low_pos, reason_low_pos = _bootstrap_max_steps_graduation_reason(
            {"det_score": 0.02},
            inc_tpl_score=-0.05,
            inc_agent_score=0.03,
        )
        self.assertTrue(ok_low_pos)
        self.assertEqual(reason_low_pos, "max_steps_hard_gates_passed")

        ok_low_zero, reason_low_zero = _bootstrap_max_steps_graduation_reason(
            {"det_score": 0.0},
            inc_tpl_score=-0.05,
            inc_agent_score=0.03,
        )
        self.assertFalse(ok_low_zero)
        self.assertEqual(reason_low_zero, "max_steps_below_agent_baseline")

        # 6) No hard-gate-passing candidate at all -> hard_gates_not_passed
        ok_none, reason_none = _bootstrap_max_steps_graduation_reason(
            None, inc_tpl_score=0.0, inc_agent_score=0.26
        )
        self.assertFalse(ok_none)
        self.assertEqual(reason_none, "hard_gates_not_passed")

    def test_end_to_end_bootstrap_declines_sub_baseline_and_proceeds_with_incumbent(self) -> None:
        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        tasks = [
            SimpleNamespace(id="g0_t0", dataset="g0"),
            SimpleNamespace(id="g0_t1", dataset="g0"),
            SimpleNamespace(id="g1_t0", dataset="g1"),
            SimpleNamespace(id="g1_t1", dataset="g1"),
        ]
        suite = SimpleNamespace(
            id="cd_boot",
            title="cd_boot",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_boot",
            gates=SuiteGates(min_delta=0.005, min_probe_pass_rate=0.70),
            tasks=lambda _: tasks,
        )
        for case_name, c2_task_scores, expect_grad, expect_reason in (
            (
                "run2_b3b_sub_baseline",
                {"g0_t0": -0.04, "g0_t1": 0.24, "g1_t0": 0.30, "g1_t1": 0.34},  # mean=0.210 < 0.85*0.265
                False,
                "max_steps_below_agent_baseline",
            ),
            (
                "catastrophic_task_collapse",
                {"g0_t0": -0.08, "g0_t1": 0.36, "g1_t0": 0.36, "g1_t1": 0.36},  # mean=0.250, min=-0.08 < -0.05
                False,
                "max_steps_task_collapse",
            ),
            (
                "group_deficit_exceeded",
                {"g0_t0": 0.32, "g0_t1": 0.32, "g1_t0": 0.20, "g1_t1": 0.20},  # g1=0.20 vs inc 0.40 (def=0.20>0.12)
                False,
                "max_steps_group_deficit",
            ),
            (
                "healthy_graduation",
                {"g0_t0": 0.14, "g0_t1": 0.16, "g1_t0": 0.34, "g1_t1": 0.36},  # mean=0.250, g0=0.15, g1=0.35
                True,
                "max_steps_hard_gates_passed",
            ),
        ):
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                lp = Path(tmp) / "ledger.sqlite3"
                cfg = EvolveConfig(
                    suite="cd_boot",
                    generations=1,
                    candidates=1,
                    repeats=2,
                    concurrency=2,
                    bootstrap_max_steps=2,
                    auto_fast_track=True,
                )
                with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                    evo = Evolution(cfg, lp)
                evo.benches = {t.id: bench for t in tasks}

                run_id = f"evo:boot:{case_name}"
                with Ledger(lp) as ledger:
                    ledger.append(run_id, "evolve_started", {
                        "config": cfg.to_dict(),
                        "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                        "seed": {"digest": "seed", "behavior": "beh_seed", "name": "seed"},
                    })
                    ledger.append(run_id, "round_started", {"generation": 0, "incumbent": "seed"})
                    ledger.append(run_id, "round_planned", {"id": "p0", "generation": 0, "measurement": "m1"})
                    ledger.append(run_id, "round_finished", {
                        "generation": 0, "incumbent": "seed", "outcome": "baseline",
                    })
                    ledger.append(run_id, "template_attribution_checked", {
                        "generation": 0,
                        "round_plan": "p0",
                        "arms": {
                            "incumbent": {
                                "harness": "seed",
                                "tasks": {
                                    "g0_t0": {
                                        "episode_count": 2, "episode_mean": 0.13,
                                        "template": {"status": "ok", "score": 0.0},
                                    },
                                    "g0_t1": {
                                        "episode_count": 2, "episode_mean": 0.13,
                                        "template": {"status": "ok", "score": 0.0},
                                    },
                                    "g1_t0": {
                                        "episode_count": 2, "episode_mean": 0.40,
                                        "template": {"status": "ok", "score": 0.0},
                                    },
                                    "g1_t1": {
                                        "episode_count": 2, "episode_mean": 0.40,
                                        "template": {"status": "ok", "score": 0.0},
                                    },
                                },
                            }
                        },
                    })

                harnesses = {
                    "seed": _fake_harness("seed", "seed"),
                    "c1": _fake_harness("c1", "c1"),
                    "c2": _fake_harness("c2", "c2"),
                }
                c1_scores = {t.id: 0.18 for t in tasks}
                task_score_table = {
                    "seed": {t.id: 0.0 for t in tasks},
                    "c1": c1_scores,
                    "c2": c2_task_scores,
                }
                grad_seen: list[str | None] = []

                def fake_ev(rid, gen, inc, view, snap, _h=harnesses, **kwargs):
                    st = kwargs["bootstrap_step"]
                    dig = "c1" if st == 1 else "c2"
                    return {
                        "session": {"status": "finished", "seconds": 3.0, "tokens": 50, "final_text": ""},
                        "candidates": [{
                            "name": "a", "status": "proposed", "ok": True, "digest": dig,
                            "harness": _h[dig], "agent": asdict(_h[dig].agent),
                            "changes": [{"path": "template/predictor.py", "patch": f"+# {dig}"}],
                            "summary": dig, "proposal": "", "problems": [], "warnings": [],
                        }],
                    }

                def fake_ft(rid, gen, jobs, snap, plan_id, *, bootstrap_step=None, _ts=task_score_table, **kw):
                    return [
                        {
                            "episode": f"fast:b{bootstrap_step}:{h.digest}:{t.id}",
                            "task": t.id, "harness": h.digest, "role": role, "candidate": name,
                            "replicate": 0, "status": "finished", "score": _ts[h.digest][t.id],
                            "fast_track": True, "scored_start": True, "predictions": "p.npz",
                            "predictions_digest": f"pd_{h.digest}_{t.id}",
                            "probes": {
                                "probe_passed": True, "probe_pass_rate": 0.90,
                                "probe_status": "passed", "failed_probes": [],
                            },
                            "diagnostics": {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"},
                        }
                        for h, role, name in jobs
                        for t in tasks
                    ]

                def fake_round(rid, v, st, *, graduated_candidate=None, _evo=evo, _sink=grad_seen):
                    _sink.append(graduated_candidate["digest"] if graduated_candidate else None)
                    _evo._log(rid, "round_started", {"generation": 1, "incumbent": "seed"})
                    _evo._log(rid, "round_finished", {"generation": 1, "incumbent": "seed", "outcome": "kept"})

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
                    patch.object(
                        evo, "_evaluation",
                        side_effect=lambda e, _ts=task_score_table: _eval_with_score(
                            stage, _ts[e["harness"]][e["task"]]
                        ),
                    ),
                    patch.object(evo, "_round", side_effect=fake_round),
                ):
                    evo._rounds(run_id, stop=None)

                view = evo.view(run_id)
                self.assertTrue(view["bootstrap_completed"])
                self.assertEqual(view["bootstrap_graduated"], expect_grad)
                self.assertEqual(view["bootstrap_exit_reason"], expect_reason)
                self.assertEqual(grad_seen, ["c2"] if expect_grad else [None])


class TestV20RelayTailGuardStageFloorAndSdTolerance(unittest.TestCase):
    """Req 3 [P0]: Majority-win tail-loss guard, cross-stage finalist guard, MIN_STAGE_MINUTES>=35, SD-aware R=1."""

    def test_majority_win_tail_loss_guard_closes_g3r1b_loophole(self) -> None:
        # 1) Exact Run #1 g3r1b replay: 3/4 wins (+0.06, +0.07, +0.07, -0.1571) -> worst_loss=5.2x task_cap -> REJECT
        self.assertFalse(
            _relay_beats_incumbent(
                paired=4,
                better=3,
                mean_delta=0.0112,
                hl_delta=0.030,
                robust_delta=-0.1266,
                total_tasks=4,
                min_delta=-0.1571,
                practical_delta=0.005,
                task_cap=0.03,
            )
        )

        # 2) Catastrophic single-task crash (> 3.5 * task_cap = 0.105) ALWAYS rejected, even if hl_delta > 0.5*loss
        self.assertFalse(
            _relay_beats_incumbent(
                paired=4,
                better=3,
                mean_delta=0.095,
                hl_delta=0.140,
                robust_delta=0.030,  # even positive robust_delta!
                total_tasks=4,
                min_delta=-0.110,  # 3.67 * 0.03 > 3.5 * 0.03
                practical_delta=0.005,
                task_cap=0.03,
            )
        )

        # 3) Deep tail loss (> 2.0 * task_cap = 0.06) rejected when hl_delta < 0.5 * worst_loss
        self.assertFalse(
            _relay_beats_incumbent(
                paired=4,
                better=3,
                mean_delta=0.015,
                hl_delta=0.030,  # < 0.5 * 0.075 = 0.0375
                robust_delta=-0.0445,
                total_tasks=4,
                min_delta=-0.075,
                practical_delta=0.005,
                task_cap=0.03,
            )
        )

        # 4) Same tail loss (-0.075 <= 3.5*0.03) ACCEPTED when strong median lift covers >= 0.5 * worst_loss
        self.assertTrue(
            _relay_beats_incumbent(
                paired=4,
                better=3,
                mean_delta=0.035,
                hl_delta=0.045,  # >= 0.5 * 0.075 = 0.0375
                robust_delta=-0.0295,
                total_tasks=4,
                min_delta=-0.075,
                practical_delta=0.005,
                task_cap=0.03,
            )
        )

        # 5) Normal majority win with bounded tail loss (<= 2.0 * task_cap) still passes
        self.assertTrue(
            _relay_beats_incumbent(
                paired=4,
                better=3,
                mean_delta=0.020,
                hl_delta=0.022,
                robust_delta=-0.0225,
                total_tasks=4,
                min_delta=-0.045,
                practical_delta=0.005,
                task_cap=0.03,
            )
        )

        # 6) Scale invariance check across custom task_cap scales
        for scale in (0.2, 1.0, 5.0):
            with self.subTest(scale=scale):
                self.assertFalse(
                    _relay_beats_incumbent(
                        paired=4,
                        better=3,
                        mean_delta=0.015 * scale,
                        hl_delta=0.030 * scale,
                        robust_delta=-0.044 * scale,
                        total_tasks=4,
                        min_delta=-0.075 * scale,
                        practical_delta=0.005 * scale,
                        task_cap=0.03 * scale,
                    )
                )
                self.assertTrue(
                    _relay_beats_incumbent(
                        paired=4,
                        better=3,
                        mean_delta=0.035 * scale,
                        hl_delta=0.045 * scale,
                        robust_delta=-0.029 * scale,
                        total_tasks=4,
                        min_delta=-0.075 * scale,
                        practical_delta=0.005 * scale,
                        task_cap=0.03 * scale,
                    )
                )

    def test_select_finalists_blocks_crashing_cross_stage_and_fallback_candidates(self) -> None:
        # 1) Exact Run #1 g3r1b cross-stage replay: Stage 1 has -0.1571 crash, Stage 2 carries it on complementary tasks
        s1 = {
            "stage": 1,
            "tasks": ["gh0", "gh1", "mc0", "mc1"],
            "candidates": [{"name": "r1b", "label": "g3r1b", "digest": "d_g3r1b", "behavior": "b_g3r1b"}],
            "ranking": [{
                "name": "r1b", "label": "g3r1b", "digest": "d_g3r1b", "beats_incumbent": True,
                "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0112,
                "task_deltas": [
                    {"task": "gh0", "incumbent": 0.14, "candidate": 0.21, "delta": 0.070},
                    {"task": "gh1", "incumbent": 0.15, "candidate": 0.22, "delta": 0.070},
                    {"task": "mc0", "incumbent": 0.35, "candidate": 0.412, "delta": 0.062},
                    {"task": "mc1", "incumbent": 0.40, "candidate": 0.2429, "delta": -0.1571},
                ],
            }],
        }
        s2 = {
            "stage": 2,
            "tasks": ["gh2", "gh3", "mc2", "mc3"],
            "candidates": [
                {"name": "r2_lead", "label": "g3r1b", "digest": "d_g3r1b", "behavior": "b_g3r1b",
                 "carried_leader": True},
            ],
            "ranking": [{
                "name": "r2_lead", "label": "g3r1b", "digest": "d_g3r1b", "beats_incumbent": False,
                "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": 0.006,
                "task_deltas": [
                    {"task": "gh2", "incumbent": 0.14, "candidate": 0.195, "delta": 0.055},
                    {"task": "gh3", "incumbent": 0.15, "candidate": 0.202, "delta": 0.052},
                    {"task": "mc2", "incumbent": 0.35, "candidate": 0.304, "delta": -0.046},
                    {"task": "mc3", "incumbent": 0.36, "candidate": 0.323, "delta": -0.037},
                ],
            }],
        }
        self.assertEqual(select_finalists([s1, s2], limit=2, min_delta=0.005, task_cap=0.03), [])

        # 2) Even if a candidate wins 4/4 in Stage 2, a -0.080 Stage-1 loss with merged HL < 0.04 is still blocked
        s1_deep = {
            "stage": 1,
            "tasks": ["t0", "t1", "t2", "t3"],
            "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d_deep", "behavior": "b_deep"}],
            "ranking": [{
                "name": "r1a", "label": "g1r1a", "digest": "d_deep", "beats_incumbent": False,
                "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.005,
                "task_deltas": [
                    {"task": "t0", "incumbent": 0.2, "candidate": 0.23, "delta": 0.030},
                    {"task": "t1", "incumbent": 0.2, "candidate": 0.23, "delta": 0.030},
                    {"task": "t2", "incumbent": 0.2, "candidate": 0.24, "delta": 0.040},
                    {"task": "t3", "incumbent": 0.2, "candidate": 0.12, "delta": -0.080},
                ],
            }],
        }
        s2_ok = {
            "stage": 2,
            "tasks": ["t4", "t5", "t6", "t7"],
            "candidates": [
                {"name": "r2_lead", "label": "g1r1a", "digest": "d_deep", "behavior": "b_deep",
                 "carried_leader": True},
                {"name": "r2b", "label": "g1r2b", "digest": "d_clean", "behavior": "b_clean"},
            ],
            "ranking": [
                {
                    "name": "r2_lead", "label": "g1r1a", "digest": "d_deep", "beats_incumbent": True,
                    "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.025,
                    "task_deltas": [
                        {"task": f"t{i}", "incumbent": 0.2, "candidate": 0.225, "delta": 0.025}
                        for i in range(4, 8)
                    ],
                },
                {
                    "name": "r2b", "label": "g1r2b", "digest": "d_clean", "beats_incumbent": True,
                    "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.020,
                    "task_deltas": [
                        {"task": "t4", "incumbent": 0.2, "candidate": 0.23, "delta": 0.030},
                        {"task": "t5", "incumbent": 0.2, "candidate": 0.23, "delta": 0.030},
                        {"task": "t6", "incumbent": 0.2, "candidate": 0.23, "delta": 0.030},
                        {"task": "t7", "incumbent": 0.2, "candidate": 0.19, "delta": -0.010},
                    ],
                },
            ],
        }
        chosen = select_finalists([s1_deep, s2_ok], limit=2, min_delta=0.005, task_cap=0.03)
        self.assertEqual([c["digest"] for c in chosen], ["d_clean"])

        # 3) Legacy fallback ranking row lacking task_deltas but carrying min_delta=-0.1571 is ALSO blocked
        fb_stage = {
            "stage": 1,
            "tasks": ["t0", "t1", "t2", "t3"],
            "candidates": [{"name": "r1x", "label": "g1r1x", "digest": "d_fb", "behavior": "b_fb"}],
            "ranking": [{
                "name": "r1x", "label": "g1r1x", "digest": "d_fb", "beats_incumbent": True,
                "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.015,
                "hl_delta": 0.025, "robust_delta": -0.13, "min_delta": -0.1571,
            }],
        }
        self.assertEqual(select_finalists([fb_stage], limit=1, min_delta=0.005, task_cap=0.03), [])

        # 4) End-to-end rank_stage_candidates -> pick_stage_leader -> select_finalists blocks Run #1 g3r1b crash
        g3_tasks = [SimpleNamespace(id=tid) for tid in ("gh0", "gh1", "mc0", "mc1")]
        g3_cands = [{"name": "r1b", "label": "g3r1b", "digest": "d_g3r1b", "behavior": "b_g3r1b"}]
        g3_base = {"gh0": 0.14, "gh1": 0.15, "mc0": 0.35, "mc1": 0.40}
        g3_entries = [
            {"role": "candidate", "candidate": "r1b", "task": "gh0", "status": "finished", "score": 0.21},
            {"role": "candidate", "candidate": "r1b", "task": "gh1", "status": "finished", "score": 0.22},
            {"role": "candidate", "candidate": "r1b", "task": "mc0", "status": "finished", "score": 0.412},
            {"role": "candidate", "candidate": "r1b", "task": "mc1", "status": "finished", "score": 0.2429},
        ]
        g3_ranked = rank_stage_candidates(
            g3_cands, g3_entries, g3_tasks, incumbent_baseline=g3_base, min_delta=0.005, task_cap=0.03
        )
        self.assertFalse(g3_ranked[0]["beats_incumbent"])
        g3_lead = pick_stage_leader(
            g3_ranked, fallback_digest="seed", fallback_label="incumbent", allow_stepping_stone=True
        )
        self.assertFalse(g3_lead["advanced"])
        self.assertEqual(
            select_finalists(
                [{"stage": 1, "tasks": [t.id for t in g3_tasks], "candidates": g3_cands, "ranking": g3_ranked}],
                limit=1,
            ),
            [],
        )

    def test_min_stage_minutes_prevents_stage2_starvation(self) -> None:
        # V31 Pillar 5: MIN_STAGE_MINUTES = 20.0 unlocks 2-stage relay at 60m while still preventing <40m starvation!
        self.assertAlmostEqual(MIN_STAGE_MINUTES, 20.0, places=4)
        self.assertEqual(effective_relay_stages(2, 35.0), 1)
        self.assertEqual(EvolveConfig(suite="s", relay_stages=2, evolver_minutes=35.0).stages, 1)
        self.assertEqual(effective_relay_stages(2, 60.0), 2)
        self.assertEqual(EvolveConfig(suite="s", relay_stages=2, evolver_minutes=60.0).stages, 2)
        self.assertEqual(effective_relay_stages(3, 60.0), 3)
        s1_60 = effective_stage_minutes(60.0, 2, 1, front_load=True)
        s2_60 = effective_stage_minutes(60.0, 2, 2, front_load=True)
        self.assertGreater(s1_60, s2_60)
        self.assertGreaterEqual(s2_60, MIN_STAGE_MINUTES)
        self.assertAlmostEqual(s1_60 + s2_60, 60.0, places=1)
        s1_85 = effective_stage_minutes(85.0, 2, 1, front_load=True)
        s2_85 = effective_stage_minutes(85.0, 2, 2, front_load=True)
        self.assertGreater(s1_85, s2_85)
        self.assertGreaterEqual(s2_85, MIN_STAGE_MINUTES)
        self.assertAlmostEqual(s1_85 + s2_85, 85.0, places=1)

    def test_sd_aware_r1_stepping_stone_tail_tolerance(self) -> None:
        # Exact Run #1 g2r1a-like R=1 candidate: 3/4 wins (+0.029, +0.029, +0.0286, -0.0734)
        tasks = [SimpleNamespace(id=f"t{i}") for i in range(4)]
        cands = [{"name": "r1a", "label": "g2r1a", "digest": "d_g2r1a", "behavior": "b_g2r1a"}]
        baseline = {"t0": 0.15, "t1": 0.15, "t2": 0.35, "t3": 0.35}
        entries = [
            {"role": "candidate", "candidate": "r1a", "task": "t0", "status": "finished", "score": 0.179},
            {"role": "candidate", "candidate": "r1a", "task": "t1", "status": "finished", "score": 0.179},
            {"role": "candidate", "candidate": "r1a", "task": "t2", "status": "finished", "score": 0.3786},
            {"role": "candidate", "candidate": "r1a", "task": "t3", "status": "finished", "score": 0.2766},
        ]
        # High incumbent replicate SD on t3 (~0.038, matching seed Microcosm SD)
        noisy_priors = {
            "t0": [0.11, 0.19, 0.14, 0.16],
            "t1": [0.12, 0.18, 0.15, 0.15],
            "t2": [0.33, 0.37, 0.34, 0.36],
            "t3": [0.31, 0.39, 0.32, 0.38],  # sample SD = 0.03916
        }
        # Low incumbent replicate SD on t3 (~0.010, matching clean evolved incumbent)
        clean_priors = {tid: [v - 0.008, v + 0.008, v - 0.006, v + 0.006] for tid, v in baseline.items()}

        # 1) With noisy incumbent SD (~0.039): V30 unified _robust_stage_delta aligns rank_stage_candidates
        #    with select_finalists so beats_incumbent AND stepping_stone BOTH pass cleanly!
        ranked_noisy = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline=baseline, incumbent_prior_scores=noisy_priors
        )
        self.assertTrue(ranked_noisy[0]["beats_incumbent"])
        self.assertAlmostEqual(ranked_noisy[0]["min_delta"], -0.0734, places=4)
        self.assertEqual(ranked_noisy[0]["candidate_replicates"], 1)
        self.assertTrue(_relay_stepping_stone(ranked_noisy[0]))
        lead_ss = pick_stage_leader(
            ranked_noisy, fallback_digest="seed", fallback_label="incumbent", allow_stepping_stone=True
        )
        self.assertTrue(lead_ss["advanced"])
        self.assertEqual(lead_ss["digest"], "d_g2r1a")
        # Under clean low SD, beats_incumbent stays False and strict mode refuses promotion!
        ranked_clean_strict = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline=baseline, incumbent_prior_scores=clean_priors
        )
        self.assertFalse(ranked_clean_strict[0]["beats_incumbent"])
        lead_strict = pick_stage_leader(
            ranked_clean_strict, fallback_digest="seed", fallback_label="incumbent", allow_stepping_stone=False
        )
        self.assertFalse(lead_strict["advanced"])

        # 2) With low incumbent SD (~0.008) or no SD (e.g. deterministic fast-track): -0.0734 < -0.06 -> REJECTED
        ranked_clean = rank_stage_candidates(
            cands, entries, tasks, incumbent_baseline=baseline, incumbent_prior_scores=clean_priors
        )
        self.assertFalse(_relay_stepping_stone(ranked_clean[0]))
        ranked_no_sd = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        self.assertFalse(_relay_stepping_stone(ranked_no_sd[0]))

        # 3) Genuine crash > 2.5 * task_cap (-0.078 < -0.075) is STILL REJECTED even with huge incumbent SD!
        crash_row = {
            **ranked_noisy[0],
            "min_delta": -0.078,
            "min_delta_task_sd": 0.12,
        }
        self.assertFalse(_relay_stepping_stone(crash_row))
        self.assertFalse(_relay_stepping_stone(crash_row, incumbent_task_sd=0.12))

        # 4) Only applies when better >= 0.75 * paired (2/4 split does NOT widen beyond 2.0 * task_cap)
        split_row = {
            **ranked_noisy[0],
            "better": 2,
            "min_delta": -0.068,
            "min_delta_task_sd": 0.05,
        }
        self.assertFalse(_relay_stepping_stone(split_row))

        # 5) Only applies on R=1 single-replicate screening (R=2 does NOT widen beyond 2.0 * task_cap)
        r2_row = {**ranked_noisy[0], "candidate_replicates": 2}
        self.assertFalse(_relay_stepping_stone(r2_row))
        self.assertFalse(_relay_stepping_stone(ranked_noisy[0], single_replicate=False))

        # 6) pick_stage_elites forwards incumbent_task_sd cleanly
        elites = pick_stage_elites(
            ranked_no_sd,
            k=2,
            fallback_elites=[{"digest": "seed", "label": "incumbent"}],
            allow_stepping_stone=True,
            incumbent_task_sd={"t3": 0.04},
        )
        self.assertEqual([e["digest"] for e in elites], ["d_g2r1a", "seed"])
        self.assertTrue(elites[0].get("stepping_stone"))


class TestV20ReuseFilterAndStickyFastTrack(unittest.TestCase):
    """Req 4 [P1]: Crash-outlier reuse filter & sticky ``auto_fast_track`` defaulting ``force_template_only=True``."""

    def test_episode_healthy_for_reuse_rejects_tool_loop_aborted_and_zero_eval_ratchet_outliers(self) -> None:
        # 1) _episode_health_fields persists tool_loop_aborted (direct flag or termination_reason)
        h1 = _episode_health_fields({"exit_code": 1, "tool_loop_aborted": True, "submissions": 0})
        self.assertTrue(h1["tool_loop_aborted"])
        h2 = _episode_health_fields({"exit_code": 1, "termination_reason": "tool_loop_aborted", "submissions": 0})
        self.assertTrue(h2["tool_loop_aborted"])
        h3 = _episode_health_fields({"exit_code": 0, "submissions": 1})
        self.assertFalse(h3["tool_loop_aborted"])

        # 2) Direct tool_loop_aborted=True episode is ALWAYS rejected from reuse pool
        self.assertFalse(
            _episode_healthy_for_reuse({
                "episode": "ep:loop_abort",
                "status": "timeout",
                "exit_code": 1,
                "local_evaluations": 2,
                "submissions": 1,
                "tool_loop_aborted": True,
                "score": 0.20,
            })
        )

        # 3) Exact Run #3 ep:9381 replay: exit_code=1, 0 eval/0 sub, auto_ratchet=True, score=0.0181, probes=1.0
        ep_9381_round = {
            "episode": "ep:938125f6f49c",
            "task": "mc.b2",
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 0,
            "submissions": 0,
            "auto_ratchet": True,
            "auto_workspace_ratchet": True,
            "kept_start": False,
            "scored_start": False,
            "start_local_score": 0.0,
            "score": 0.018064,
            "probes": {"probe_status": "passed", "probe_pass_rate": 1.0, "probe_passed": True},
        }
        # V30 strict ex-ante validity: auto_workspace_ratchet=True (without tool_loop_aborted / provider_starved)
        # is valid regardless of hidden score Y, while unrecovered tool_loop_aborted (auto_workspace_ratchet=False)
        # is rejected even when auto_ratchet=True or score is high!
        self.assertTrue(_episode_healthy_for_reuse(ep_9381_round))
        self.assertFalse(
            _episode_healthy_for_reuse({
                **ep_9381_round,
                "auto_workspace_ratchet": False,
                "auto_ratchet": False,
                "tool_loop_aborted": True,
                "score": 0.15,
            })
        )

        # Legacy ledger backfill catches tool_loop_aborted=True from episode_finished even on higher score
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with Ledger(lp) as ledger:
                ledger.append("ep:legacy_loop", "episode_started", {"task_id": "t0", "minutes": 30.0})
                ledger.append("ep:legacy_loop", "episode_scored", {"start": True, "score": 0.18})
                ledger.append("ep:legacy_loop", "episode_finished", {
                    "status": "timeout",
                    "exit_code": 1,
                    "local_evaluations": 1,
                    "submissions": 0,
                    "auto_ratchet": False,
                    "tool_loop_aborted": True,
                })
                self.assertFalse(
                    _episode_healthy_for_reuse(
                        {
                            "episode": "ep:legacy_loop",
                            "status": "timeout",
                            "exit_code": 1,
                            "local_evaluations": 1,
                            "submissions": 0,
                            "auto_ratchet": False,
                            "score": 0.18,
                        },
                        ledger=ledger,
                    )
                )

        # Healthy productive post-timeout workspace ratchet (tool_loop_aborted=False) stays valid ex-ante
        # regardless of peer score spread (V30 deleted outcome-conditioned peer crash pruning!).
        healthy_ws_ratchet = {
            "episode": "ep:good_ws_ratchet",
            "task": "mc.b2",
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 0,
            "submissions": 0,
            "auto_ratchet": True,
            "auto_workspace_ratchet": True,
            "tool_loop_aborted": False,
            "score": 0.1772,
        }
        self.assertTrue(_episode_healthy_for_reuse(healthy_ws_ratchet))
        self.assertTrue(
            _episode_healthy_for_reuse(
                {**healthy_ws_ratchet, "score": 0.08},
                peers=[{"episode": "ep:peer", "task": "mc.b2", "status": "finished", "exit_code": 0, "score": 0.28}],
            )
        )

    def test_non_probe_peer_crash_outlier_filter_and_pool_exclusion(self) -> None:
        crash_no_probe = {
            "episode": "ep:crash",
            "task": "b1",
            "harness": "seed",
            "role": "incumbent",
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 2,
            "score": -0.7049,
            "predictions": "p1.npz",
            "score_status": "ok",
            "score_limits_match": True,
            "guidance": None,
        }
        healthy_peer = {
            "episode": "ep:ok",
            "task": "b1",
            "harness": "seed",
            "role": "incumbent",
            "status": "finished",
            "exit_code": 0,
            "local_evaluations": 3,
            "submissions": 2,
            "score": 0.1367,
            "predictions": "p2.npz",
            "score_status": "ok",
            "score_limits_match": True,
            "guidance": None,
        }
        # V30 Invariant 1 (Strict Ex-Ante Validity): cleanly finished episodes are NEVER pruned based on
        # hidden score Y or peer score spread (symmetric retention on both arms!).
        self.assertTrue(_episode_healthy_for_reuse(crash_no_probe))
        self.assertTrue(_episode_healthy_for_reuse(crash_no_probe, peers=[crash_no_probe, healthy_peer]))
        self.assertTrue(_episode_healthy_for_reuse(healthy_peer, peers=[crash_no_probe, healthy_peer]))
        # Ex-ante invalid timeout (no accepted submission) IS rejected regardless of peers!
        self.assertFalse(
            _episode_healthy_for_reuse(
                {**crash_no_probe, "status": "timeout", "exit_code": 1, "submissions": 0, "scored_start": True},
                peers=[healthy_peer],
            )
        )
        # Unhealthy peer does NOT trigger crash-outlier rejection
        self.assertTrue(
            _episode_healthy_for_reuse(
                crash_no_probe,
                peers=[{**healthy_peer, "tool_loop_aborted": True}],
            )
        )

        # Verify _unbiased_incumbent_pool_entries excludes BOTH non-probe crash outlier & ep:9381 from pool
        tasks = [SimpleNamespace(id="b1", dataset="g0"), SimpleNamespace(id="b2", dataset="g1")]
        suite = SimpleNamespace(
            id="s_pool", title="s_pool", train=["b1", "b2"], holdout=[], digest="sd",
            gates=SuiteGates(), tasks=lambda _: tasks,
        )
        ep_9381 = {
            **crash_no_probe,
            "episode": "ep:9381",
            "task": "b2",
            "status": "timeout",
            "exit_code": 1,
            "local_evaluations": 0,
            "submissions": 0,
            "auto_ratchet": True,
            "auto_workspace_ratchet": True,
            "score": 0.0181,
            "probes": {"probe_status": "passed", "probe_pass_rate": 1.0, "probe_passed": True},
        }
        b2_good = {**healthy_peer, "episode": "ep:b2_ok", "task": "b2", "score": 0.25}
        view = {
            "rounds": [{
                "generation": 0,
                "finished": True,
                "plan": {"measurement": "m1"},
                "episodes": [crash_no_probe, healthy_peer, ep_9381, b2_good],
            }]
        }
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s_pool", repeats=2, reuse_incumbent=True), lp)
            seed_h = _fake_harness("seed", "seed")
            snap_pool = Snapshot(0, {"b1": None, "b2": None})
            with patch.object(evo, "_evaluation", return_value=object()):
                pool = evo._unbiased_incumbent_pool_entries(view, seed_h, snap_pool, "m1", generation=1)
                pooled_full = evo._pool_incumbent_entries(
                    view,
                    seed_h,
                    snap_pool,
                    "m1",
                    generation=1,
                    current_entries=[
                        {**healthy_peer, "episode": "ep:g1_b1", "score": 0.16},
                        {**b2_good, "episode": "ep:g1_b2", "score": 0.27},
                    ],
                )
            base_map = evo._incumbent_baseline(view, seed_h, snap_pool, generation=1, measurement="m1")
            prior_map = evo._incumbent_prior_scores(view, seed_h, snap_pool, generation=1, measurement="m1")
        # V30 Invariant 1 (Strict Ex-Ante Validity): cleanly finished crash_no_probe and valid workspace-ratchet
        # ep_9381 stay in the unbiased pool symmetrically (zero hidden-score pruning!).
        self.assertEqual([e["episode"] for e in pool.get("b1", ())], ["ep:crash", "ep:ok"])
        self.assertEqual([e["episode"] for e in pool.get("b2", ())], ["ep:9381", "ep:b2_ok"])
        self.assertEqual([e["episode"] for e in pooled_full.get("b1", ())], ["ep:g1_b1", "ep:crash", "ep:ok"])
        self.assertEqual([e["episode"] for e in pooled_full.get("b2", ())], ["ep:g1_b2", "ep:9381", "ep:b2_ok"])
        self.assertAlmostEqual(base_map["b1"], (-0.7049 + 0.1367) / 2.0, places=4)
        self.assertAlmostEqual(base_map["b2"], (0.0181 + 0.25) / 2.0, places=4)
        self.assertEqual(prior_map["b1"], [-0.7049, 0.1367])
        self.assertEqual(prior_map["b2"], [0.0181, 0.25])

    def test_sticky_auto_fast_track_defaults_force_template_only_and_honors_override(self) -> None:
        bench = synthetic_bench()
        tasks = [SimpleNamespace(id=f"t{i}", dataset="ds") for i in range(4)]
        suite = SimpleNamespace(
            id="s_ft",
            title="s_ft",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_ft",
            gates=SuiteGates(min_delta=0.005, task_cap=0.03),
            tasks=lambda _: tasks,
        )
        # View where Gen 1 had 90% keep-rate (high-retention saturation -> auto_fast_track active!)
        active_view = {
            "incumbent": "inc_strong",
            "rounds": [{
                "generation": 1,
                "finished": True,
                "episodes": [
                    {
                        "status": "finished",
                        "predictions": "p.npz",
                        "score": 0.25,
                        "score_status": "ok",
                        "scored_start": idx < 9,
                        "fast_track": False,
                    }
                    for idx in range(10)
                ],
            }],
        }
        inactive_view = {
            "incumbent": "seed",
            "rounds": [{
                "generation": 1,
                "finished": True,
                "episodes": [
                    {
                        "status": "finished",
                        "predictions": "p.npz",
                        "score": 0.25,
                        "score_status": "ok",
                        "scored_start": False,
                        "fast_track": False,
                    }
                    for _ in range(10)
                ],
            }],
        }

        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg = EvolveConfig(suite="s_ft", generations=4, candidates=2, repeats=2, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {t.id: bench for t in tasks}
            inc = _fake_harness("inc_strong", "inc_strong")
            snap = Snapshot(0, {t.id: None for t in tasks})

            # V31 Pillar 2: sticky force_template_only=True is deleted on Gen 1+ so dual-loop co-evolution is
            # never hard-blocked; _auto_fast_track_force_template_only always returns False for Gen 1+.
            self.assertFalse(evo._auto_fast_track_force_template_only(2, active_view))
            self.assertFalse(evo._auto_fast_track_force_template_only(4, active_view))
            self.assertFalse(evo._auto_fast_track_force_template_only(2, inactive_view))
            self.assertNotIn("force_template_only=True", evo._fast_track_note(2, active_view))

            # Verify _run_evolver_session defaults force_template_only=False on Gen 1+ and honors explicit override!
            seen_force: list[bool] = []

            def fake_run_evolver(**kwargs):
                seen_force.append(bool(kwargs.get("force_template_only")))
                return {
                    "session": {"status": "finished", "seconds": 2.0, "tokens": 100, "final_text": ""},
                    "candidates": [],
                }

            settings = SimpleNamespace(
                minutes=10.0, tokens=1000, model="deepseek-v4-pro", reasoning_effort="high",
                candidates=2, timeouts=cfg.timeouts,
            )
            with (
                patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver),
                patch("ecogym.episodes.expert.guidance", return_value=[]),
                patch.object(evo, "_incumbent_fold_evals", return_value=({}, {})),
                patch.object(evo, "_gate", return_value=None),
            ):
                # Default (None) + active auto_fast_track -> force_template_only=True!
                evo._run_evolver_session("evo:ft", 2, inc, active_view, snap, settings=settings)
                # Explicit override force_template_only=False -> honored!
                evo._run_evolver_session(
                    "evo:ft", 2, inc, active_view, snap, settings=settings, force_template_only=False
                )
                # Final generation (gen=4) -> False!
                evo._run_evolver_session("evo:ft", 4, inc, active_view, snap, settings=settings)
                # Inactive auto_fast_track -> False!
                evo._run_evolver_session("evo:ft", 2, inc, inactive_view, snap, settings=settings)

            # V31 Pillar 2: Gen 1+ defaults force_template_only=False (explicit override still honored)
            self.assertEqual(seen_force, [False, False, False, False])

            # Verify _propose forwards force_template_only=True to _run_evolver_session when auto_fast_track is active
            propose_kwargs: list[dict] = []

            def fake_session(*args, **kwargs):
                propose_kwargs.append(dict(kwargs))
                return {
                    "session": {"status": "finished", "seconds": 1.0, "tokens": 10, "final_text": ""},
                    "candidates": [],
                }

            st = State(generation=2, incumbent=inc.digest, tried=set(), frontier=())
            with (
                patch.object(evo, "_run_evolver_session", side_effect=fake_session),
                patch.object(evo, "_log_evolver_finished"),
                patch("ecogym.evolution.loop.behavior_digest", return_value="beh_inc"),
            ):
                evo._propose("evo:ft", 2, inc, active_view, st, snap)
                evo._propose("evo:ft", 4, inc, active_view, st, snap)
                evo._propose("evo:ft", 2, inc, inactive_view, st, snap)

            # V31 Pillar 2: _propose does NOT force_template_only=True on Gen 1+ under sticky auto_fast_track
            self.assertFalse(bool(propose_kwargs[0].get("force_template_only")))
            self.assertFalse(bool(propose_kwargs[1].get("force_template_only")))
            self.assertFalse(bool(propose_kwargs[2].get("force_template_only")))

            # Verify _run_beam_branches does NOT force_template_only=True by default under V31 Pillar 2,
            # while honoring explicit force_template_only=True / False overrides!
            beam_kwargs: list[dict] = []

            def fake_beam_session(*args, **kwargs):
                beam_kwargs.append(dict(kwargs))
                return {
                    "session": {"status": "finished", "seconds": 1.0, "tokens": 10, "final_text": ""},
                    "candidates": [],
                }

            inc2 = _fake_harness("inc2", "inc2")
            resolved_parents = [
                ({"digest": inc.digest, "behavior": "beh_inc", "label": "inc"}, inc),
                ({"digest": inc2.digest, "behavior": "beh_inc2", "label": "inc2"}, inc2),
            ]
            with (
                patch.object(evo, "_run_evolver_session", side_effect=fake_beam_session),
                patch.object(evo, "_incumbent_local_score", return_value=0.25),
                patch.object(evo, "_ensure_model_context", return_value=None),
                patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh_{h.digest}"),
            ):
                evo._run_beam_branches(
                    "evo:ft", 2, inc, active_view, snap, resolved_parents,
                    total_candidates=2, total_minutes=20.0, total_tokens=1000, chosen_model="deepseek-v4-pro",
                )
                evo._run_beam_branches(
                    "evo:ft", 2, inc, active_view, snap, resolved_parents,
                    total_candidates=2, total_minutes=20.0, total_tokens=1000, chosen_model="deepseek-v4-pro",
                    force_template_only=True,
                )
                evo._run_beam_branches(
                    "evo:ft", 2, inc, active_view, snap, resolved_parents,
                    total_candidates=2, total_minutes=20.0, total_tokens=1000, chosen_model="deepseek-v4-pro",
                    force_template_only=False,
                )
            self.assertEqual([bool(k.get("force_template_only")) for k in beam_kwargs[:2]], [False, False])
            self.assertEqual([k.get("force_template_only") for k in beam_kwargs[2:4]], [True, True])
            self.assertEqual([k.get("force_template_only") for k in beam_kwargs[4:6]], [False, False])

            # Verify _plan_relay_stage also does NOT force_template_only=True on Gen 1+ under V31 Pillar 2
            relay_kwargs: list[dict] = []

            def fake_relay_session(*args, **kwargs):
                relay_kwargs.append(dict(kwargs))
                return {
                    "session": {"status": "finished", "seconds": 1.0, "tokens": 10, "final_text": ""},
                    "candidates": [],
                }

            with (
                patch.object(evo, "view", return_value=active_view),
                patch.object(evo, "_run_evolver_session", side_effect=fake_relay_session),
                patch.object(evo, "_log_evolver_finished"),
                patch.object(evo, "_log"),
                patch("ecogym.evolution.loop.behavior_digest", return_value="beh_inc"),
            ):
                evo._plan_relay_stage(
                    "evo:ft", 2, 1, 2, inc, inc, "incumbent", st, snap, "m1",
                    completed_stages=[], extra_archived={}, stage_seen=set(),
                    stage_cands=2, stage_minutes=40.0, stage_tokens=1000,
                )
            self.assertEqual(len(relay_kwargs), 1)
            self.assertFalse(bool(relay_kwargs[0].get("force_template_only")))

    def test_auto_fast_track_force_template_only_respects_explicit_template_fast_track_precedence(self) -> None:
        """When explicit template_fast_track=True is set, sticky auto-fast-track does not force template-only
        inconsistently with _fast_track_note()."""

        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(
            suite="demo", generations=4, auto_fast_track=True, template_fast_track=True,
        )
        evo.suite = SimpleNamespace(gates=SuiteGates())
        with patch.object(evo, "_auto_fast_track_state", return_value=(True, "retained >= 85%")):
            self.assertFalse(evo._auto_fast_track_force_template_only(2, {}))
            self.assertNotIn("force_template_only=True", evo._fast_track_note(2, {}))
        evo.config = EvolveConfig(
            suite="demo", generations=4, auto_fast_track=True, template_fast_track=False,
        )
        with patch.object(evo, "_auto_fast_track_state", return_value=(True, "retained >= 85%")):
            self.assertFalse(evo._auto_fast_track_force_template_only(2, {}))
            self.assertNotIn("force_template_only=True", evo._fast_track_note(2, {}))


if __name__ == "__main__":
    unittest.main()
