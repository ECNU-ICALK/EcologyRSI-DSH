"""V38 WS-1 tests: count-aware probe gates, Pareto speedup, compliance margins, and relay S1 EB fix."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.evaluation.gates import (
    ADOPTION_REASON_RANKS,
    CandidateValidityVerdict,
    GatePolicy,
    adoption_reason_rank,
    compare,
    evaluate_candidate_gates,
    evaluate_pareto_speedup,
)
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.probes import (
    run_counterfactual_probe,
    summarize_probe_compliance_margins,
)
from ecogym.evolution.relay import RelayFinalistSelection, select_finalists
from ecogym.solvers.base import Genome
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec


def _make_synthetic_eval(
    block_errs: list[float],
    *,
    genome_name: str,
    stage: Any = None,
    rows_per_block: int = 8,
    base_err: float = 1.0,
) -> Evaluation:
    """Build a synthetic 1-cell Evaluation with exact per-block errors for compare() tests."""

    n_blocks = len(block_errs)
    n = n_blocks * rows_per_block
    predicted = np.repeat(np.asarray(block_errs, dtype=np.float64), rows_per_block)[None, :]
    if stage is None:
        blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), rows_per_block)
        times = np.arange(n, dtype=np.int64)
        observed = np.zeros((1, n), dtype=np.float64)
        baseline = np.full((1, n), float(base_err), dtype=np.float64)
        origins = SimpleNamespace(size=n, time=times, _frame=SimpleNamespace(step="1h"))
        stage = SimpleNamespace(
            name="model_selection",
            size=n,
            blocks=blocks,
            origins=origins,
            observed=observed,
            baseline=baseline,
            scales=np.array([1.0], dtype=np.float64),
            weights=np.array([1.0], dtype=np.float64),
            cells=(SimpleNamespace(key="y@1", target="y", horizon=1),),
        )
    return Evaluation(
        Genome(genome_name, {}),
        stage,  # type: ignore[arg-type]
        predicted,
        np.zeros(1, dtype=np.int64),
    )


def _make_probe_bench(seed: int = 13) -> Bench:
    """Build a minimal synthetic Bench with two directional probes for compliance-margin tests."""

    rng = np.random.default_rng(seed)
    n_steps = 24 * 30
    times = np.arange(1_000, 1_000 + n_steps, dtype=np.int64)
    phase = 2.0 * np.pi * (times % 24) / 24.0
    u1 = 2.0 + np.sin(phase) + rng.normal(0.0, 0.25, size=n_steps)
    u2 = 1.5 + np.cos(phase) + rng.normal(0.0, 0.25, size=n_steps)
    y = 10.0 + 1.5 * u1 - 0.8 * u2 + rng.normal(0.0, 0.1, size=n_steps)
    specs = {
        "y": ColumnSpec("y", "target", "u"),
        "u1": ColumnSpec("u1", "action", "u"),
        "u2": ColumnSpec("u2", "action", "u"),
    }
    frame = Frame.build("synth_v38_probe", "1h", [("S0", times, {"y": y, "u1": u1, "u2": u2})], specs)
    task = TaskSpec(
        id="synth.v38_probe@1",
        title="synthetic probe margin task",
        dataset="synth_v38_probe",
        episodes=("S0",),
        targets=(Target("y", 1.0, lo=None, hi=None),),
        horizons=(1, 6),
        history_steps=24,
        history_scope="partition",
        exogenous_roles=("action",),
        known_future_roles=("action",),
        fill_age={"action": 6},
        min_coverage=0.2,
        block_steps=24,
        season_steps=24,
        periods=(24,),
        baselines=("persistence", "seasonal"),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            embargo=6,
            min_fit_origins=8,
            min_fit_blocks=3,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(resamples=200),
        probes=(
            {
                "name": "u1_raises_y",
                "column": "u1",
                "target": "y",
                "delta": 1.0,
                "expected_sign": 1,
                "min_compliance": 0.85,
            },
            {
                "name": "u2_lowers_y",
                "column": "u2",
                "target": "y",
                "delta": 1.0,
                "expected_sign": -1,
                "min_compliance": 0.85,
            },
        ),
    )
    return Bench(task, frame, optimization=["S0"])


class TestV38CountAwareGroupActiveControlGates(unittest.TestCase):
    """WS-1 #1: count-aware per-group AC tolerance & deterministic template incumbent probe baseline."""

    def test_single_flip_on_22_and_20_probe_groups_passes_when_overall_ac_holds(self) -> None:
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
            group_probe_count_aware=True,
        )
        groups = {"t_a1": "grp_a", "t_a2": "grp_a", "t_b1": "grp_b", "t_b2": "grp_b"}
        inc = {
            "t_a1": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 1.0000, "active_control_pass_rate": 1.0000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 1.0000, "active_control_pass_rate": 1.0000, "active_control_total": 10},
        }
        # Candidate flips 1 of 22 AC probes in grp_a (10/11 + 9/11 -> 0.8637) and 1 of 20 in grp_b (0.95);
        # overall AC = 0.9068 >= 0.90 (ratchet cap) and both groups well above min_probe_pass_rate=0.70.
        cand = {
            "t_a1": {"probe_pass_rate": 0.8750, "active_control_pass_rate": 0.8182, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 1.0000, "active_control_pass_rate": 1.0000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 0.9286, "active_control_pass_rate": 0.9000, "active_control_total": 10},
        }
        v_ok = evaluate_candidate_gates(cand, None, policy, task_groups=groups, incumbent_probes=inc)
        self.assertTrue(v_ok.ok, v_ok.blockers)
        self.assertTrue(v_ok.probe_passed)
        self.assertEqual(v_ok.group_active_control_counts, {"grp_a": 22, "grp_b": 20})
        self.assertAlmostEqual(v_ok.required_group_active_control_pass_rates["grp_a"], 0.8636, places=4)

        # Opting out restores legacy 0.02 cliff (0.8637 < 0.8891 -> blocked).
        policy_legacy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
            group_probe_count_aware=False,
        )
        v_legacy = evaluate_candidate_gates(cand, None, policy_legacy, task_groups=groups, incumbent_probes=inc)
        self.assertFalse(v_legacy.ok)
        self.assertTrue(any("probe_active_control_group_failed:grp_a" in b for b in v_legacy.blockers))

    def test_global_ac_jump_with_single_flip_on_20_probe_group_passes(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        groups = {"t_a1": "grp_a", "t_a2": "grp_a", "t_b1": "grp_b", "t_b2": "grp_b"}
        inc = {
            "t_a1": {"probe_pass_rate": 0.8125, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.8125, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 0.9286, "active_control_pass_rate": 0.9000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 0.9286, "active_control_pass_rate": 0.9000, "active_control_total": 10},
        }
        # Global AC improves +8.9% (0.8136 -> 0.9023), grp_a jumps +22.7%, grp_b flips 1/20 (0.90 -> 0.85).
        cand = {
            "t_a1": {"probe_pass_rate": 1.0000, "active_control_pass_rate": 1.0000, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 0.9286, "active_control_pass_rate": 0.9000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 0.8571, "active_control_pass_rate": 0.8000, "active_control_total": 10},
        }
        v_ok = evaluate_candidate_gates(cand, None, policy, task_groups=groups, incumbent_probes=inc)
        self.assertTrue(v_ok.ok, v_ok.blockers)
        self.assertAlmostEqual(v_ok.required_group_active_control_pass_rates["grp_b"], 0.85, places=4)

    def test_two_flips_large_group_overall_regression_and_floor_still_block(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        groups = {"t_a1": "grp_a", "t_a2": "grp_a", "t_b1": "grp_b", "t_b2": "grp_b"}
        inc = {
            "t_a1": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.9375, "active_control_pass_rate": 0.9091, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 0.9286, "active_control_pass_rate": 0.9000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 0.9286, "active_control_pass_rate": 0.9000, "active_control_total": 10},
        }

        # 1) 2 flips in grp_a (20/22 -> 18/22 = 0.8182) STILL BLOCKS even if grp_b rises to 1.00!
        cand_2flips = {
            "t_a1": {"probe_pass_rate": 0.8750, "active_control_pass_rate": 0.8182, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.8750, "active_control_pass_rate": 0.8182, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 1.0000, "active_control_pass_rate": 1.0000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 1.0000, "active_control_pass_rate": 1.0000, "active_control_total": 10},
        }
        v_2f = evaluate_candidate_gates(cand_2flips, None, policy, task_groups=groups, incumbent_probes=inc)
        self.assertFalse(v_2f.ok)
        self.assertTrue(any("probe_active_control_group_failed:grp_a" in b for b in v_2f.blockers))

        # 2) Large probe group (N=60 >= 50) keeps exact 0.02 tightness (0.90 -> 0.87 blocked).
        cand_large = {
            "t_a1": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.87, "active_control_total": 30},
            "t_a2": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.87, "active_control_total": 30},
            "t_b1": {"probe_pass_rate": 1.00, "active_control_pass_rate": 1.00, "active_control_total": 30},
            "t_b2": {"probe_pass_rate": 1.00, "active_control_pass_rate": 1.00, "active_control_total": 30},
        }
        inc_large = {
            "t_a1": {"probe_pass_rate": 0.92, "active_control_pass_rate": 0.90, "active_control_total": 30},
            "t_a2": {"probe_pass_rate": 0.92, "active_control_pass_rate": 0.90, "active_control_total": 30},
            "t_b1": {"probe_pass_rate": 0.92, "active_control_pass_rate": 0.90, "active_control_total": 30},
            "t_b2": {"probe_pass_rate": 0.92, "active_control_pass_rate": 0.90, "active_control_total": 30},
        }
        v_large = evaluate_candidate_gates(cand_large, None, policy, task_groups=groups, incumbent_probes=inc_large)
        self.assertFalse(v_large.ok)
        self.assertAlmostEqual(v_large.required_group_active_control_pass_rates["grp_a"], 0.88, places=4)

        # 3) Safety floor breach (0.7273 -> 0.6818 < min_probe_pass_rate=0.70) STILL BLOCKS!
        inc_near_floor = {
            "t_a1": {"probe_pass_rate": 0.80, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.80, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 0.95, "active_control_pass_rate": 0.9500, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 0.95, "active_control_pass_rate": 0.9500, "active_control_total": 10},
        }
        cand_below_floor = {
            "t_a1": {"probe_pass_rate": 0.75, "active_control_pass_rate": 0.6364, "active_control_total": 11},
            "t_a2": {"probe_pass_rate": 0.80, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t_b1": {"probe_pass_rate": 1.00, "active_control_pass_rate": 1.0000, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 1.00, "active_control_pass_rate": 1.0000, "active_control_total": 10},
        }
        v_floor = evaluate_candidate_gates(
            cand_below_floor, None, policy, task_groups=groups, incumbent_probes=inc_near_floor
        )
        self.assertFalse(v_floor.ok)
        self.assertTrue(any("probe_active_control_group_failed:grp_a" in b for b in v_floor.blockers))

        # 4) Overall AC regression (>0.02) disables count-aware relaxation on small group.
        cand_overall_reg = {
            "t_a1": {"probe_pass_rate": 0.85, "active_control_pass_rate": 0.85, "active_control_total": 10},
            "t_a2": {"probe_pass_rate": 0.85, "active_control_pass_rate": 0.85, "active_control_total": 10},
            "t_b1": {"probe_pass_rate": 0.85, "active_control_pass_rate": 0.85, "active_control_total": 10},
            "t_b2": {"probe_pass_rate": 0.85, "active_control_pass_rate": 0.85, "active_control_total": 10},
        }
        v_reg = evaluate_candidate_gates(cand_overall_reg, None, policy, task_groups=groups, incumbent_probes=inc)
        self.assertFalse(v_reg.ok)
        self.assertAlmostEqual(v_reg.required_group_active_control_pass_rates["grp_b"], 0.88, places=4)

    def test_four_decimal_rounding_never_reintroduces_one_flip_cliff_on_non_terminating_n(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        groups = {"t1": "grp_a", "t2": "grp_b"}
        # N=12 (11/12=0.9167 -> 10/12=0.8333) and N=19 (18/19=0.9474 -> 17/19=0.8947)
        for n_probes, k_inc in ((12, 11), (17, 15), (19, 18)):
            inc = {
                "t1": {"probe_pass_rate": 0.95, "active_control_pass_rate": round(k_inc / n_probes, 4)},
                "t2": {"probe_pass_rate": 0.95, "active_control_pass_rate": 0.90},
            }
            cand_1 = {
                "t1": {"probe_pass_rate": 0.90, "active_control_pass_rate": round((k_inc - 1) / n_probes, 4)},
                "t2": {"probe_pass_rate": 1.00, "active_control_pass_rate": 1.00},
            }
            cand_2 = {
                "t1": {"probe_pass_rate": 0.85, "active_control_pass_rate": round((k_inc - 2) / n_probes, 4)},
                "t2": {"probe_pass_rate": 1.00, "active_control_pass_rate": 1.00},
            }
            v1 = evaluate_candidate_gates(
                cand_1, None, policy, task_groups=groups, incumbent_probes=inc,
                group_probe_counts={"grp_a": n_probes, "grp_b": 20},
            )
            self.assertTrue(v1.ok, f"1-flip failed for N={n_probes}, k={k_inc}: {v1}")
            v2 = evaluate_candidate_gates(
                cand_2, None, policy, task_groups=groups, incumbent_probes=inc,
                group_probe_counts={"grp_a": n_probes, "grp_b": 20},
            )
            self.assertFalse(v2.ok, f"2-flip leaked for N={n_probes}, k={k_inc}: {v2}")

    def test_incumbent_template_probes_override_prevents_stochastic_ratchet(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        groups = {"t1": "grp_a", "t2": "grp_b"}
        stochastic_inc = {
            "t1": {"probe_pass_rate": 0.88, "active_control_pass_rate": 0.82, "active_control_total": 11},
            "t2": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.90, "active_control_total": 10},
        }
        det_template_inc = {
            "t1": {"probe_pass_rate": 0.82, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t2": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.90, "active_control_total": 10},
        }
        cand = {
            "t1": {"probe_pass_rate": 0.84, "active_control_pass_rate": 0.7273, "active_control_total": 11},
            "t2": {"probe_pass_rate": 0.95, "active_control_pass_rate": 0.95, "active_control_total": 10},
        }
        # Without deterministic template override, stochastic incumbent agent spike vetoes candidate.
        v_stoch = evaluate_candidate_gates(
            cand, None, policy, task_groups=groups, incumbent_probes=stochastic_inc,
            incumbent_active_control_pass_rate=0.86,
            incumbent_group_active_control_rates={"grp_a": 0.82, "grp_b": 0.90},
        )
        self.assertFalse(v_stoch.ok)
        self.assertEqual(v_stoch.incumbent_probe_baseline, "incumbent")

        # With deterministic template override for template_only candidate, stochastic ratchet is eliminated!
        v_det = evaluate_candidate_gates(
            cand, None, policy, task_groups=groups,
            incumbent_probes=stochastic_inc,
            incumbent_template_probes=det_template_inc,
            candidate_is_template_only=True,
            incumbent_active_control_pass_rate=0.86,
            incumbent_group_active_control_rates={"grp_a": 0.82, "grp_b": 0.90},
        )
        self.assertTrue(v_det.ok, v_det.blockers)
        self.assertEqual(v_det.incumbent_probe_baseline, "template")
        self.assertAlmostEqual(v_det.incumbent_active_control_pass_rate or 0.0, 0.8136, places=3)

        # When candidate_is_template_only=False, stochastic incumbent baseline remains active.
        v_agent = evaluate_candidate_gates(
            cand, None, policy, task_groups=groups,
            incumbent_probes=stochastic_inc,
            incumbent_template_probes=det_template_inc,
            candidate_is_template_only=False,
        )
        self.assertFalse(v_agent.ok)
        self.assertEqual(v_agent.incumbent_probe_baseline, "incumbent")


class TestV38ParetoSpeedupAdoptionGate(unittest.TestCase):
    """WS-1 #2: non-inferiority Pareto runtime_speedup adoption path in gates.py."""

    def test_pareto_speedup_adopts_verified_7x_speedup_and_ranks_below_improved(self) -> None:
        policy = GatePolicy(
            min_delta=0.005,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        probes = {
            "t1": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.8636, "active_control_total": 11},
            "t2": {"probe_pass_rate": 0.90, "active_control_pass_rate": 0.8500, "active_control_total": 10},
        }
        diags = {
            "t1": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            "t2": {"violation_rate": 0.0, "diagnostic_status": "ok"},
        }
        v_speed = evaluate_candidate_gates(
            probes, diags, policy,
            incumbent_probes=probes,
            speedup_ratio=7.34,
            incumbent_runtime_seconds=85.9,
            mean_delta=-1e-5,
            ci_lo=-5e-5,
            score_reason="below_practical_delta",
        )
        self.assertIsInstance(v_speed, CandidateValidityVerdict)
        self.assertTrue(v_speed.ok)
        self.assertTrue(v_speed.pareto_speedup_adopted)
        self.assertEqual(v_speed.adoption_reason, "pareto_speedup")
        self.assertEqual(v_speed.adoption_rank, adoption_reason_rank("pareto_speedup"))

        # Genuine score winner strictly outranks pareto_speedup!
        v_improved = evaluate_candidate_gates(
            probes, diags, policy,
            incumbent_probes=probes,
            mean_delta=0.015,
            ci_lo=0.004,
            score_reason="improved",
        )
        self.assertFalse(v_improved.pareto_speedup_adopted)
        self.assertEqual(v_improved.adoption_reason, "improved")
        self.assertGreater(v_improved.adoption_rank, v_speed.adoption_rank)
        self.assertGreater(adoption_reason_rank("improved"), adoption_reason_rank("pareto_improvement"))
        self.assertGreater(adoption_reason_rank("pareto_improvement"), adoption_reason_rank("pareto_speedup"))
        self.assertGreater(adoption_reason_rank("pareto_speedup"), adoption_reason_rank("below_practical_delta"))
        self.assertEqual(ADOPTION_REASON_RANKS["pareto_speedup"], 1)

    def test_pareto_speedup_safety_guards_reject_unsafe_or_trivial_candidates(self) -> None:
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )
        base_kw: dict[str, Any] = {
            "mean_delta": -0.0002,
            "ci_lo": -0.001,
            "speedup_ratio": 4.0,
            "incumbent_runtime_seconds": 60.0,
            "hard_gates_passed": True,
            "score_reason": "below_practical_delta",
        }
        self.assertTrue(evaluate_pareto_speedup(policy, **base_kw))
        self.assertTrue(evaluate_pareto_speedup(policy, **{**base_kw, "score_reason": "interval_crosses_zero"}))

        # Every guard violation must reject cleanly
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "speedup_ratio": 1.8}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "incumbent_runtime_seconds": 25.0}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "ci_lo": -0.0025}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "mean_delta": -0.0015}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "hard_gates_passed": False}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "score_reason": "task_regression:t1"}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "score_reason": "horizon_regression:24"}))
        self.assertFalse(evaluate_pareto_speedup(policy, **{**base_kw, "speedup_ratio": float("nan")}))
        self.assertFalse(
            evaluate_pareto_speedup(GatePolicy(pareto_speedup_enabled=False), **base_kw)
        )

        # Probe failure blocks pareto_speedup inside evaluate_candidate_gates
        bad_probes = {"t1": {"probe_pass_rate": 0.40, "active_control_pass_rate": 0.40, "active_control_total": 10}}
        v_probe_fail = evaluate_candidate_gates(
            bad_probes, None, policy,
            speedup_ratio=8.0, incumbent_runtime_seconds=90.0,
            mean_delta=0.0, ci_lo=0.0, score_reason="below_practical_delta",
        )
        self.assertFalse(v_probe_fail.ok)
        self.assertFalse(v_probe_fail.pareto_speedup_adopted)
        self.assertIsNone(v_probe_fail.adoption_reason)

    def test_compare_supports_pareto_speedup_without_bypassing_cell_regression(self) -> None:
        gates = GateSpec(min_delta=0.005, min_blocks=10, min_starts=5, moving_block=3, resamples=200)
        errs = [0.5 + 0.02 * (i % 3) for i in range(16)]
        ev_inc = _make_synthetic_eval(errs, genome_name="inc@1")
        ev_cand = _make_synthetic_eval(errs, genome_name="cand@1", stage=ev_inc.stage)
        subset = np.ones(ev_inc.stage.size, dtype=bool)

        # Without speedup info: unchanged below_practical_delta
        d_plain = compare(ev_cand, ev_inc, subset, gates, seed="plain")
        self.assertFalse(d_plain.promoted)
        self.assertEqual(d_plain.reason, "below_practical_delta")

        # With verified >=2x speedup on slow incumbent (>=30s) and zero cell regression: pareto_speedup!
        d_speed = compare(
            ev_cand, ev_inc, subset, gates, seed="plain",
            speedup_ratio=5.0, incumbent_runtime_seconds=60.0,
        )
        self.assertTrue(d_speed.promoted)
        self.assertEqual(d_speed.reason, "pareto_speedup")

        # With a regressed cell: MUST reject even with huge speedup!
        ev_bad = _make_synthetic_eval([e + 0.25 for e in errs], genome_name="bad@1", stage=ev_inc.stage)
        d_bad = compare(
            ev_bad, ev_inc, subset, gates, seed="plain",
            speedup_ratio=10.0, incumbent_runtime_seconds=120.0,
        )
        self.assertFalse(d_bad.promoted)

    def test_gate_policy_from_suite_gates_preserves_v38_fields(self) -> None:
        stub = SimpleNamespace(
            min_delta=0.006,
            confidence=0.95,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.75,
            probe_regression_tol=0.02,
            group_probe_count_aware=False,
            pareto_speedup_enabled=True,
            pareto_speedup_min_ratio=3.0,
            pareto_speedup_min_incumbent_seconds=45.0,
            pareto_speedup_noninf_eps=0.0015,
            pareto_speedup_max_mean_drop=0.0005,
        )
        pol = GatePolicy.from_suite_gates(stub)
        self.assertFalse(pol.group_probe_count_aware)
        self.assertTrue(pol.pareto_speedup_enabled)
        self.assertAlmostEqual(pol.pareto_speedup_min_ratio, 3.0)
        self.assertAlmostEqual(pol.pareto_speedup_min_incumbent_seconds, 45.0)
        self.assertAlmostEqual(pol.pareto_speedup_noninf_eps, 0.0015)
        self.assertAlmostEqual(pol.pareto_speedup_max_mean_drop, 0.0005)
        pol2 = GatePolicy.from_suite_gates(pol, min_group_probe_rate=0.65)
        self.assertFalse(pol2.group_probe_count_aware)
        self.assertAlmostEqual(pol2.pareto_speedup_min_ratio, 3.0)


class TestV38ProbeComplianceMargins(unittest.TestCase):
    """WS-1 #3: continuous per-probe compliance margins, borderline flagging, and group AC counts."""

    def test_summarize_probe_compliance_margins_flags_borderline_and_group_counts(self) -> None:
        task_reports = {
            "t_a1": {
                "probes": [
                    {
                        "name": "p_solid", "expected_sign": 1, "passed": True, "status": "passed",
                        "compliance_rate": 0.99, "min_compliance": 0.85,
                    },
                    {
                        "name": "p_precarious", "expected_sign": -1, "passed": True, "status": "passed",
                        "compliance_rate": 0.87, "min_compliance": 0.85,
                    },
                    {
                        "name": "p_failed", "expected_sign": -1, "passed": False, "status": "failed",
                        "compliance_rate": 0.72, "min_compliance": 0.85,
                    },
                    {
                        "name": "p_skipped", "expected_sign": 1, "passed": None, "status": "skipped_inactive",
                    },
                    {
                        "name": "p_inv", "expected_sign": 0, "passed": True, "status": "passed",
                        "compliance_rate": 1.0, "min_compliance": 0.90,
                    },
                ],
                "summary": {"active_control_total": 3},
            },
            "t_a2": {
                "active_control_total": 11,
                "active_control_passed": 10,
                "active_control_pass_rate": 0.9091,
            },
            "t_b1": {
                "probes": [
                    {
                        "name": "p_narrow_high", "expected_sign": 1, "passed": True, "status": "passed",
                        "compliance_rate": 0.97, "min_compliance": 0.95,
                    },
                ],
            },
        }
        groups = {"t_a1": "grp_a", "t_a2": "grp_a", "t_b1": "grp_b"}
        diag = summarize_probe_compliance_margins(task_reports, task_groups=groups)
        self.assertEqual(diag["evaluated"], 5)
        self.assertEqual(diag["active_control_count"], 15)  # 3 + 11 + 1
        self.assertEqual(diag["group_active_control_counts"], {"grp_a": 14, "grp_b": 1})
        self.assertEqual(diag["task_active_control_counts"], {"t_a1": 3, "t_a2": 11, "t_b1": 1})
        self.assertAlmostEqual(float(diag["min_margin"]), -0.13, places=4)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(diag["min_compliance_margin"]), -0.13, places=4)  # type: ignore[arg-type]
        empty_diag = summarize_probe_compliance_margins({})
        self.assertIsNone(empty_diag["min_margin"])
        self.assertIsNone(empty_diag["min_compliance_margin"])
        borderline = diag["borderline_probes"]
        assert isinstance(borderline, list)
        # Both p_precarious (in [0.80, 0.95), margin=+0.02) and p_narrow_high (margin=+0.02 < 0.05) flagged;
        # p_solid (0.99, margin=+0.14) and p_failed (already failed) are NOT in borderline_probes!
        b_names = [row["name"] for row in borderline]
        self.assertEqual(b_names, ["p_precarious", "p_narrow_high"])

    def test_run_counterfactual_probe_surfaces_margins_and_preserves_423be42_zero_response_guard(self) -> None:
        bench = _make_probe_bench()
        stage = bench.stage("calibration_uq")

        # Predictor with solid u1 (+1.0 everywhere) and borderline u2 (negative on ~88% of origins, wrong on 12%)
        def _mixed_predictor(origins: Any, _ctx: Any) -> dict[str, np.ndarray]:
            n = origins.size
            y0 = origins.past("y", 0)
            u1_0 = origins.past("u1", 0)
            u2_0 = origins.past("u2", 0)
            flip_sign = np.where((np.arange(n) % 9) == 0, 1.0, -1.0)
            out: dict[str, np.ndarray] = {}
            for h in bench.task.horizons:
                du1 = origins.future_known("u1", h) - u1_0
                du2 = origins.future_known("u2", h) - u2_0
                out[f"y@{h}"] = y0 + 1.5 * du1 + 0.8 * flip_sign * du2
            return out

        rep = run_counterfactual_probe(_mixed_predictor, stage.origins, bench.context, sample_size=36)
        self.assertTrue(rep["summary"]["all_passed"], rep["summary"])
        self.assertIsNotNone(rep["summary"]["mean_compliance_rate"])
        self.assertIsNotNone(rep["summary"]["active_control_mean_compliance_rate"])
        b_names = [p["name"] for p in rep["summary"]["borderline_probes"]]
        self.assertIn("u2_lowers_y", b_names)
        self.assertNotIn("u1_raises_y", b_names)

        # Verify 423be42 zero-directional-response guard remains intact even when min_abs_delta == 0.0!
        def _blind_predictor(origins: Any, _ctx: Any) -> dict[str, np.ndarray]:
            y0 = origins.past("y", 0)
            return {f"y@{h}": y0.copy() for h in bench.task.horizons}

        zero_tol_probes = ({**bench.task.probes[0], "min_abs_delta": 0.0},)
        rep_blind = run_counterfactual_probe(
            _blind_predictor, stage.origins, bench.context, probes=zero_tol_probes, sample_size=24
        )
        self.assertFalse(rep_blind["summary"]["all_passed"])
        self.assertEqual(rep_blind["probes"][0]["reason"], "zero_directional_response")


class TestV38RelayS1UnverifiedPromotionFix(unittest.TestCase):
    """WS-1 #4: retain negative EB shift and mark unverified S1 survivors for final-stage cross-check."""

    def test_marginal_unverified_s1_survivor_eliminated_when_s2_regresses_mildly(self) -> None:
        # Mirrors the production Stage-2 mild-regression paradox:
        # S1 leader r1b (+0.0155 norm) regresses on S2 (-0.0077 norm, beats=False, NOT crashed);
        # S2 rival r2a also regresses (-0.0044); unverified S1 runner-up r1a had marginal S1 (+0.0044).
        # Retaining negative EB shift 0.25 * (-0.0232) = -0.0058 turns r1a's calibrated_delta <= 0 -> dropped!
        s1_tasks = ["t0", "t1", "t2", "t3"]
        s2_tasks = ["t4", "t5", "t6", "t7"]
        stages = [
            {
                "stage": 1,
                "tasks": s1_tasks,
                "candidates": [
                    {"name": "r1b", "label": "g3r1b", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1a", "label": "g3r1a", "digest": "d_marginal", "behavior": "b_marginal"},
                ],
                "ranking": [
                    {
                        "name": "r1b", "label": "g3r1b", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0155,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0155} for t in s1_tasks],
                    },
                    {
                        "name": "r1a", "label": "g3r1a", "digest": "d_marginal", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0044,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.0, "delta": 0.0050},
                            {"task": "t1", "incumbent": 0.0, "delta": 0.0050},
                            {"task": "t2", "incumbent": 0.0, "delta": 0.0044},
                            {"task": "t3", "incumbent": 0.0, "delta": 0.0032},
                        ],
                    },
                ],
            },
            {
                "stage": 2,
                "tasks": s2_tasks,
                "candidates": [
                    {
                        "name": "r2_lead", "label": "g3r1b", "digest": "d_lead",
                        "behavior": "b_lead", "carried_leader": True,
                    },
                    {"name": "r2a", "label": "g3r2a", "digest": "d_r2a", "behavior": "b_r2a"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g3r1b", "digest": "d_lead", "beats_incumbent": False,
                        "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.0077,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.0077} for t in s2_tasks],
                    },
                    {
                        "name": "r2a", "label": "g3r2a", "digest": "d_r2a", "beats_incumbent": False,
                        "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.0044,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.0044} for t in s2_tasks],
                    },
                ],
            },
        ]
        sel = select_finalists(stages, limit=1)
        self.assertIsInstance(sel, RelayFinalistSelection)
        self.assertIsInstance(sel, list)
        self.assertEqual(sel, [])
        self.assertEqual(sel.crosscheck_candidates, ())
        self.assertLess(sel.stage_offsets[1], 0.0)
        self.assertAlmostEqual(sel.stage_offsets[1], -0.0058, places=4)

    def test_stronger_unverified_s1_survivor_keeps_negative_eb_shift_and_crosscheck_marker(self) -> None:
        s1_tasks = ["t0", "t1", "t2", "t3"]
        s2_tasks = ["t4", "t5", "t6", "t7"]
        stages = [
            {
                "stage": 1,
                "tasks": s1_tasks,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1c", "label": "g1r1c", "digest": "d_s1_only", "behavior": "b_s1_only"},
                ],
                "ranking": [
                    {
                        "name": "r1a", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0170,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0170} for t in s1_tasks],
                    },
                    {
                        "name": "r1c", "label": "g1r1c", "digest": "d_s1_only", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.0160,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.0160} for t in s1_tasks],
                    },
                ],
            },
            {
                "stage": 2,
                "tasks": s2_tasks,
                "candidates": [
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_lead",
                        "behavior": "b_lead", "carried_leader": True,
                    },
                    {"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": False,
                        "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.0090,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.0090} for t in s2_tasks],
                    },
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "d_r2a", "beats_incumbent": False,
                        "paired": 4, "better": 1, "total_tasks": 4, "mean_delta": -0.0060,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": -0.0060} for t in s2_tasks],
                    },
                ],
            },
        ]
        sel = select_finalists(stages, limit=1)
        self.assertEqual([c["digest"] for c in sel], ["d_s1_only"])
        self.assertEqual(sel.final_stage, 2)
        # Negative EB shift (-0.0065) retained, NOT clamped to 0.0!
        self.assertAlmostEqual(sel.stage_offsets[1], -0.0065, places=4)
        self.assertAlmostEqual(sel[0]["relay_origin"]["calibrated_delta"], 0.0095, places=4)
        # Explicitly marked for deterministic final_stage cross-check before Outer promotion!
        self.assertTrue(sel[0]["needs_final_stage_crosscheck"])
        self.assertTrue(sel[0]["relay_origin"]["needs_final_stage_crosscheck"])
        self.assertEqual([c["digest"] for c in sel.crosscheck_candidates], ["d_s1_only"])
        # Backward-compatible JSON serialization & list equality
        parsed = json.loads(json.dumps(sel))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["digest"], "d_s1_only")

    def test_verified_s2_winner_needs_no_crosscheck_while_unverified_s1_runner_up_does(self) -> None:
        s1_tasks = ["t0", "t1", "t2", "t3"]
        s2_tasks = ["t4", "t5", "t6", "t7"]
        stages = [
            {
                "stage": 1,
                "tasks": s1_tasks,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_lead", "behavior": "b_lead"},
                    {"name": "r1b", "label": "g1r1b", "digest": "d_s1_ru", "behavior": "b_s1_ru"},
                ],
                "ranking": [
                    {
                        "name": "r1a", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.030,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.030} for t in s1_tasks],
                    },
                    {
                        "name": "r1b", "label": "g1r1b", "digest": "d_s1_ru", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.025,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.025} for t in s1_tasks],
                    },
                ],
            },
            {
                "stage": 2,
                "tasks": s2_tasks,
                "candidates": [
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_lead",
                        "behavior": "b_lead", "carried_leader": True,
                    },
                    {"name": "r2a", "label": "g1r2a", "digest": "d_s2_win", "behavior": "b_s2_win"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_lead", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.020,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.020} for t in s2_tasks],
                    },
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "d_s2_win", "beats_incumbent": True,
                        "paired": 4, "better": 4, "total_tasks": 4, "mean_delta": 0.028,
                        "task_deltas": [{"task": t, "incumbent": 0.0, "delta": 0.028} for t in s2_tasks],
                    },
                ],
            },
        ]
        sel = select_finalists(stages, limit=3)
        self.assertEqual([c["digest"] for c in sel], ["d_s2_win", "d_lead", "d_s1_ru"])
        self.assertFalse(sel[0]["needs_final_stage_crosscheck"])
        self.assertFalse(sel[1]["needs_final_stage_crosscheck"])
        self.assertTrue(sel[2]["needs_final_stage_crosscheck"])
        self.assertEqual([c["digest"] for c in sel.crosscheck_candidates], ["d_s1_ru"])

        # Single-stage relay (final_stage=1) never flags cross-check
        sel_single = select_finalists([stages[0]], limit=2)
        self.assertEqual(sel_single.crosscheck_candidates, ())
        self.assertTrue(all(not c["needs_final_stage_crosscheck"] for c in sel_single))


class TestV38HardeningRegressions(unittest.TestCase):
    """Regression tests for V38 verifier P1-2 (split-lane probe isolation) and P1-4 (partial template probes)."""

    def test_p1_2_split_lane_select_finalists_isolates_ft_vs_agent_incumbent_probes(self) -> None:
        """FT-lane finalists must be judged against deterministic FT incumbent probes (0.75), NEVER averaged
        with or poisoned by stochastic agent-lane incumbent probes (0.95), and vice versa."""

        stage = {
            "stage": 1,
            "tasks": ["t1"],
            "fast_track": False,
            "candidates": [
                {
                    "name": "c_ft", "label": "g1c_ft", "digest": "d_ft",
                    "behavior": "b_ft", "template_only": True,
                },
                {
                    "name": "c_ag_ok", "label": "g1c_ag_ok", "digest": "d_ag_ok",
                    "behavior": "b_ag_ok", "template_only": False,
                },
                {
                    "name": "c_ag_bad", "label": "g1c_ag_bad", "digest": "d_ag_bad",
                    "behavior": "b_ag_bad", "template_only": False,
                },
            ],
            "episodes": [
                {
                    "role": "incumbent", "task": "t1", "status": "finished", "score": 0.20,
                    "fast_track": True, "scored_start": True,
                    "probes": {"probe_passed": False, "probe_pass_rate": 0.75},
                },
                {
                    "role": "incumbent", "task": "t1", "status": "finished", "score": 0.25,
                    "fast_track": False, "scored_start": False,
                    "probes": {"probe_passed": False, "probe_pass_rate": 0.95},
                },
                {
                    "role": "candidate", "candidate": "c_ft", "harness": "d_ft", "task": "t1",
                    "status": "finished", "score": 0.24, "fast_track": True, "scored_start": True,
                    "probes": {"probe_passed": False, "probe_pass_rate": 0.76},
                },
                {
                    "role": "candidate", "candidate": "c_ag_ok", "harness": "d_ag_ok", "task": "t1",
                    "status": "finished", "score": 0.28, "fast_track": False, "scored_start": False,
                    "probes": {"probe_passed": False, "probe_pass_rate": 0.96},
                },
                {
                    "role": "candidate", "candidate": "c_ag_bad", "harness": "d_ag_bad", "task": "t1",
                    "status": "finished", "score": 0.30, "fast_track": False, "scored_start": False,
                    "probes": {"probe_passed": False, "probe_pass_rate": 0.76},
                },
            ],
            "ranking": [
                {
                    "name": "c_ft", "label": "g1c_ft", "digest": "d_ft", "eval_lane": "fast_track",
                    "beats_incumbent": True, "paired": 1, "better": 1, "total_tasks": 1,
                    "mean_delta": 0.04, "feasible": True, "probe_feasible": True, "probe_deficit": 0.0,
                    "incumbent_task_probes": {"t1": {"probe_pass_rate": 0.75, "probe_passed": False}},
                    "task_deltas": [{"task": "t1", "incumbent": 0.20, "candidate": 0.24, "delta": 0.04}],
                },
                {
                    "name": "c_ag_ok", "label": "g1c_ag_ok", "digest": "d_ag_ok", "eval_lane": "agent",
                    "beats_incumbent": True, "paired": 1, "better": 1, "total_tasks": 1,
                    "mean_delta": 0.03, "feasible": True, "probe_feasible": True, "probe_deficit": 0.0,
                    "incumbent_task_probes": {"t1": {"probe_pass_rate": 0.95, "probe_passed": False}},
                    "task_deltas": [{"task": "t1", "incumbent": 0.25, "candidate": 0.28, "delta": 0.03}],
                },
                {
                    "name": "c_ag_bad", "label": "g1c_ag_bad", "digest": "d_ag_bad", "eval_lane": "agent",
                    "beats_incumbent": True, "paired": 1, "better": 1, "total_tasks": 1,
                    "mean_delta": 0.05, "feasible": False, "probe_feasible": False, "probe_deficit": 0.17,
                    "incumbent_task_probes": {"t1": {"probe_pass_rate": 0.95, "probe_passed": False}},
                    "task_deltas": [{"task": "t1", "incumbent": 0.25, "candidate": 0.30, "delta": 0.05}],
                },
            ],
        }

        # 1) Direct call with NO incumbent_probes / incumbent_template_probes (exact verifier live repro):
        #    c_ft (0.76 vs FT 0.75) and c_ag_ok (0.96 vs agent 0.95) are BOTH feasible;
        #    c_ag_bad (0.76 vs agent 0.95) is rejected as infeasible!
        sel_raw = select_finalists([stage], limit=3, required_probe_pass_rate=0.60)
        self.assertEqual([c["digest"] for c in sel_raw], ["d_ft", "d_ag_ok"])
        by_dig = {c["digest"]: c for c in sel_raw}
        self.assertTrue(by_dig["d_ft"]["feasible"])
        self.assertTrue(by_dig["d_ft"]["probe_feasible"])
        self.assertEqual(by_dig["d_ft"]["probe_deficit"], 0.0)
        self.assertTrue(by_dig["d_ag_ok"]["feasible"])
        self.assertEqual(by_dig["d_ag_ok"]["probe_deficit"], 0.0)

        # 2) Passing stochastic incumbent_probes={"t1": 0.95} WITHOUT incumbent_template_probes still must NOT
        #    poison c_ft (FT lane keeps deterministic FT incumbent probe 0.75).
        sel_stoch = select_finalists(
            [stage],
            limit=3,
            required_probe_pass_rate=0.60,
            incumbent_probes={"t1": {"probe_pass_rate": 0.95, "probe_passed": False}},
        )
        self.assertEqual([c["digest"] for c in sel_stoch], ["d_ft", "d_ag_ok"])
        self.assertTrue(sel_stoch[0]["feasible"])
        self.assertEqual(sel_stoch[0]["probe_deficit"], 0.0)

        # 3) Passing BOTH stochastic incumbent_probes (0.95) and deterministic incumbent_template_probes (0.75)
        #    keeps c_ft judged against 0.75 and c_ag_* judged against 0.95!
        sel_both = select_finalists(
            [stage],
            limit=3,
            required_probe_pass_rate=0.60,
            incumbent_probes={"t1": {"probe_pass_rate": 0.95, "probe_passed": False}},
            incumbent_template_probes={"t1": {"probe_pass_rate": 0.75, "probe_passed": False}},
        )
        self.assertEqual([c["digest"] for c in sel_both], ["d_ft", "d_ag_ok"])
        self.assertTrue(sel_both[0]["feasible"])
        self.assertTrue(sel_both[1]["feasible"])

    def test_p1_4_partial_incumbent_template_probes_merges_per_task_over_incumbent_probes(self) -> None:
        """When incumbent_template_probes covers only a subset of tasks (e.g. group B1), uncovered tasks (B2)
        must retain their incumbent_probes baseline instead of collapsing to unknown_auto_floor (0.50)."""

        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            group_probe_count_aware=True,
        )
        task_groups = {"t_b1": "B1", "t_b2": "B2"}
        incumbent_probes = {
            "t_b1": {"probe_pass_rate": 0.95, "active_control_pass_rate": 21 / 22, "active_control_total": 22},
            "t_b2": {"probe_pass_rate": 1.0, "active_control_pass_rate": 1.0, "active_control_total": 20},
        }
        # Partial template probes covering ONLY B1 (uncovered B2 must fall back to incumbent_probes["t_b2"] = 1.0!)
        partial_tpl_probes = {
            "t_b1": {"probe_pass_rate": 0.92, "active_control_pass_rate": 20 / 22, "active_control_total": 22},
        }
        cand_regresses_b2 = {
            "t_b1": {
                "probe_passed": True, "probe_pass_rate": 1.0,
                "active_control_pass_rate": 1.0, "active_control_total": 22,
            },
            "t_b2": {
                "probe_passed": False, "probe_pass_rate": 0.78,
                "active_control_pass_rate": 0.78, "active_control_total": 20,
            },
        }
        verdict = evaluate_candidate_gates(
            cand_regresses_b2,
            None,
            policy,
            task_groups=task_groups,
            incumbent_probes=incumbent_probes,
            incumbent_template_probes=partial_tpl_probes,
            candidate_is_template_only=True,
            group_probe_counts={"B1": 22, "B2": 20},
            mode="outer",
        )
        self.assertFalse(verdict.ok, verdict)
        self.assertEqual(verdict.incumbent_probe_baseline, "template")
        # B1 uses template baseline (20/22 = 0.9091, strict tol 0.02 -> 0.8891 since overall AC regressed)
        self.assertAlmostEqual(verdict.required_group_active_control_pass_rates["B1"], 20 / 22 - 0.02, places=3)
        # B2 preserves incumbent_probes baseline (1.0 - 0.02 = 0.98), NOT collapsed to 0.50!
        self.assertGreaterEqual(verdict.required_group_active_control_pass_rates["B2"], 0.90)

        # Explicit None entry for t_b2 inside incumbent_template_probes must also fall back to incumbent_probes!
        verdict_none = evaluate_candidate_gates(
            cand_regresses_b2,
            None,
            policy,
            task_groups=task_groups,
            incumbent_probes=incumbent_probes,
            incumbent_template_probes={**partial_tpl_probes, "t_b2": None},
            candidate_is_template_only=True,
            group_probe_counts={"B1": 22, "B2": 20},
            mode="outer",
        )
        self.assertFalse(verdict_none.ok, verdict_none)
        self.assertGreaterEqual(verdict_none.required_group_active_control_pass_rates["B2"], 0.90)

        # Candidate that preserves B2 (1.0) and has 1-flip on B1 (19/22 vs template 20/22) PASSES!
        # Overall AC holds/improves so B1 gets the count-aware 1-flip bar (19/22 = 0.8636).
        cand_clean = {
            "t_b1": {
                "probe_passed": False, "probe_pass_rate": 0.92,
                "active_control_pass_rate": 19 / 22, "active_control_total": 22,
            },
            "t_b2": {
                "probe_passed": True, "probe_pass_rate": 1.0,
                "active_control_pass_rate": 1.0, "active_control_total": 20,
            },
        }
        verdict_ok = evaluate_candidate_gates(
            cand_clean,
            None,
            policy,
            task_groups=task_groups,
            incumbent_probes=incumbent_probes,
            incumbent_template_probes=partial_tpl_probes,
            candidate_is_template_only=True,
            group_probe_counts={"B1": 22, "B2": 20},
            mode="outer",
        )
        self.assertTrue(verdict_ok.ok, verdict_ok)
        self.assertAlmostEqual(verdict_ok.required_group_active_control_pass_rates["B1"], 19 / 22, places=3)
        self.assertGreaterEqual(verdict_ok.required_group_active_control_pass_rates["B2"], 0.90)


if __name__ == "__main__":
    unittest.main()
