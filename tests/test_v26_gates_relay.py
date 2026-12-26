"""V26 WS-1 regression & contract tests for gates, probes, suite FWER/segment bootstrap, relay, and verify."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes.models.acquire import ACQUIRED_MODELS_DIR_ENV, AcquiredResourceRegistry
from ecogym.evaluation.gates import (
    CALIBRATED_PROBE_RATCHET_CAP,
    GatePolicy,
    evaluate_candidate_gates,
)
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.suite import (
    CALIBRATED_PROBE_RATCHET_CAP as SUITE_RATCHET_CAP,
)
from ecogym.evaluation.suite import (
    TaskPair,
    _stage_bootstrap_blocks,
    compare_suite,
    evaluate_probe_gate,
    summarize_probes,
)
from ecogym.evolution import relay, verify
from ecogym.evolution.loop import EvolveConfig
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec
from ecogym.task.suite import SuiteGates


def _synthetic_frame(
    n: int = 240,
    *,
    segment_ids: np.ndarray | None = None,
    seed: int = 7,
    dataset_id: str = "demo_ds",
) -> Frame:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.int64)
    u = np.sin(np.linspace(0.0, 12.0, n)) + 0.1 * rng.normal(size=n)
    y = 10.0 + 2.0 * u + np.cumsum(0.05 * rng.normal(size=n))
    z = 5.0 + 0.5 * np.cos(np.linspace(0.0, 8.0, n)) + 0.05 * rng.normal(size=n)
    specs = {
        "y": ColumnSpec("y", "state", "u"),
        "u": ColumnSpec("u", "action", "u"),
        "z": ColumnSpec("z", "state", "u"),
    }
    seg_map = {"ep0": np.asarray(segment_ids, dtype=np.int64)} if segment_ids is not None else None
    return Frame.build(
        dataset_id,
        "1h",
        [("ep0", t, {"y": y, "u": u, "z": z})],
        specs,
        segment_ids=seg_map,
    )


def _synthetic_task(
    task_id: str = "demo.ctrl@1",
    *,
    dataset: str = "demo_ds",
    with_probes: bool = False,
    with_diagnostics: bool = False,
) -> TaskSpec:
    probes: tuple[dict[str, object], ...] = ()
    if with_probes:
        probes = (
            {
                "name": "act_up_y",
                "column": "u",
                "target": "y",
                "delta": 1.0,
                "expected_sign": 1,
                "horizon": 1,
            },
            {
                "name": "act_invariance_z",
                "column": "u",
                "target": "z",
                "delta": 1.0,
                "expected_sign": 0,
                "horizon": 1,
            },
        )
    diagnostics: dict[str, object] = {}
    if with_diagnostics:
        diagnostics = {
            "bounds_y": {
                "id": "bounds",
                "params": {"targets": {"y": [0.0, 25.0]}},
            }
        }
    targets = (Target("y", 1.0, lo=0.0, hi=25.0),)
    if with_probes:
        targets = (
            Target("y", 0.5, lo=0.0, hi=25.0),
            Target("z", 0.5, lo=0.0, hi=25.0),
        )
    return TaskSpec(
        id=task_id,
        title=task_id,
        dataset=dataset,
        episodes=("ep0",),
        targets=targets,
        horizons=(1,),
        history_steps=8,
        history_scope="partition",
        exogenous_roles=("action",),
        fill_age={"state": 1, "action": 1},
        min_coverage=0.5,
        block_steps=24,
        season_steps=24,
        periods=(24,),
        baselines=("persistence",),
        tie_tolerance=0.0,
        protocol=ProtocolSpec(
            train_fraction=0.45,
            feedback_fraction=0.5,
            development_fraction=0.35,
            feedback_gap=1,
            embargo=2,
            min_fit_origins=8,
            min_fit_blocks=1,
            min_uq_rows=4,
            min_uq_blocks=1,
        ),
        gates=GateSpec(min_blocks=2, min_starts=2, moving_block=1, resamples=200),
        known_future_roles=("action",),
        diagnostics=diagnostics,
        probes=probes,
    )


def _make_bench(frame: Frame, task: TaskSpec) -> Bench:
    return Bench(task, frame, optimization=["ep0"])


def _make_eval(
    bench: Bench,
    stage_name: str,
    err_scale: float,
    *,
    name: str = "cand",
    block_noise: np.ndarray | None = None,
    raw_offset: float = 0.0,
) -> Evaluation:
    stage = bench.stage(stage_name)
    obs = stage.observed.copy()
    base = stage.baseline.copy()
    pred = obs + err_scale * (base - obs)
    if block_noise is not None:
        pred = pred + block_noise[None, :]
    raw_pred = pred + raw_offset
    clipped = np.zeros(len(stage.cells), dtype=np.int64)
    if raw_offset != 0.0:
        clipped[:] = int(np.sum(np.isfinite(raw_pred)))
    return Evaluation(
        Genome("synthetic", {"name": name}),
        stage,
        pred,
        clipped,
        raw_predicted=raw_pred,
    )


class GatePolicyTargetTests(unittest.TestCase):
    def test_ratchet_cap_constant_preserved(self) -> None:
        self.assertEqual(CALIBRATED_PROBE_RATCHET_CAP, 0.90)
        self.assertEqual(SUITE_RATCHET_CAP, 0.90)

    def test_from_suite_gates_and_outer_mode_parity(self) -> None:
        sg = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        policy = GatePolicy.from_suite_gates(sg, min_group_probe_rate=0.55)
        self.assertTrue(policy.require_probes)
        self.assertEqual(policy.min_probe_pass_rate, 0.70)
        self.assertEqual(policy.min_group_probe_rate, 0.55)
        self.assertEqual(policy.probe_ratchet_cap, 0.90)
        self.assertEqual(policy.max_diagnostic_violation_rate, 0.05)

        # Normal calibrated incumbent -> inc - tol
        self.assertAlmostEqual(policy.effective_probe_target(incumbent_pass_rate=0.859, mode="outer"), 0.839)
        # Ratchet cap at 0.90 for >0.92 incumbents
        self.assertAlmostEqual(policy.effective_probe_target(incumbent_pass_rate=0.98, mode="outer"), 0.90)
        # Below-threshold incumbent drops to CALIBRATED_PROBE_FLOOR (0.50)
        self.assertAlmostEqual(policy.effective_probe_target(incumbent_pass_rate=0.40, mode="outer"), 0.50)

        # Strict mode (min_probe_pass_rate=None) -> 1.0
        strict = GatePolicy(require_probes=True, min_probe_pass_rate=None)
        self.assertEqual(strict.effective_probe_target(incumbent_pass_rate=0.80, mode="outer"), 1.0)

        # Disabled -> None
        off = GatePolicy(require_probes=False, min_probe_pass_rate=0.70)
        self.assertIsNone(off.effective_probe_target(incumbent_pass_rate=0.85, mode="outer"))

    def test_run1_g3_g4_screen_and_relay_target_alignment(self) -> None:
        """V31 Pillar 1: naive seed escape enforces protocol floor only (monotonic in candidate_local_score,
        zero episode-probe ratchet), while non-naive incumbents retain matched-scale calibrated non-regression."""
        policy = GatePolicy(
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            probe_ratchet_cap=0.90,
        )
        # Naive seed escape: outer & relay enforce protocol floor 0.70 regardless of score or episode probe rate
        for mode in ("screen", "relay", "outer"):
            target = policy.effective_probe_target(
                incumbent_pass_rate=0.0,
                incumbent_episode_pass_rate=0.859,
                incumbent_is_naive_template=True,
                candidate_local_score=0.22,
                anchor_score_floor=0.15,
                mode=mode,
            )
            self.assertAlmostEqual(target, 0.70)

        # Screen jitter tolerance applies cleanly down to CALIBRATED_PROBE_FLOOR (0.50)
        jittered = policy.effective_probe_target(
            incumbent_pass_rate=0.0,
            incumbent_episode_pass_rate=0.859,
            incumbent_is_naive_template=True,
            candidate_local_score=0.22,
            mode="screen",
            screen_jitter_tol=0.10,
        )
        self.assertAlmostEqual(jittered, 0.60)

        # Weak cold-start candidate (< anchor_score_floor) gets identical monotonic floor (no score cliff)
        weak_default = policy.effective_probe_target(
            incumbent_pass_rate=0.0,
            incumbent_episode_pass_rate=0.859,
            incumbent_is_naive_template=True,
            candidate_local_score=0.08,
            anchor_score_floor=0.15,
            mode="screen",
        )
        self.assertAlmostEqual(weak_default, 0.70)

        weak_boot = policy.effective_probe_target(
            incumbent_pass_rate=0.0,
            incumbent_episode_pass_rate=0.859,
            incumbent_is_naive_template=True,
            candidate_local_score=0.08,
            anchor_score_floor=0.15,
            mode="screen",
            bootstrap_floor=0.50,
        )
        self.assertAlmostEqual(weak_boot, 0.50)

        # Non-naive incumbent retains matched-scale calibrated non-regression capped at 0.90
        non_naive_target = policy.effective_probe_target(
            incumbent_pass_rate=0.859,
            incumbent_is_naive_template=False,
            mode="relay",
        )
        self.assertAlmostEqual(non_naive_target, 0.839)
        capped = policy.effective_probe_target(
            incumbent_pass_rate=0.98,
            incumbent_is_naive_template=False,
            mode="outer",
        )
        self.assertAlmostEqual(capped, 0.90)


class CrossDomainAndActiveControlGateTests(unittest.TestCase):
    def test_cross_domain_group_floor_rejects_domain_collapse(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70)
        # Group A = 1.0, Group B = 0.40 -> overall = 0.70 >= 0.70, but Group B < floor max(0.50, 0.70-0.20)=0.50
        verdict = evaluate_candidate_gates(
            {
                "t_a1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_b1": {"probe_pass_rate": 0.40, "probe_status": "failed", "failed_probes": ["p_b"]},
            },
            None,
            policy,
            task_groups={"t_a1": "group_a", "t_b1": "group_b"},
        )
        self.assertFalse(verdict.ok)
        self.assertFalse(verdict.probe_passed)
        self.assertAlmostEqual(verdict.probe_pass_rate, 0.70)
        self.assertAlmostEqual(verdict.min_group_probe_pass_rate, 0.40)
        self.assertAlmostEqual(verdict.required_group_probe_pass_rate, 0.50)
        self.assertAlmostEqual(verdict.probe_deficit, 0.10)
        self.assertTrue(any("probe_group_floor_failed:group_b" in b for b in verdict.blockers))

        # Both groups >= 0.50 and overall >= 0.70 -> PASSES
        ok_verdict = evaluate_candidate_gates(
            {
                "t_a1": {"probe_pass_rate": 0.90, "probe_status": "failed"},
                "t_b1": {"probe_pass_rate": 0.55, "probe_status": "failed"},
            },
            None,
            policy,
            task_groups={"t_a1": "group_a", "t_b1": "group_b"},
        )
        self.assertTrue(ok_verdict.ok)
        self.assertTrue(ok_verdict.probe_passed)
        self.assertAlmostEqual(ok_verdict.min_group_probe_pass_rate, 0.55)

    def test_incumbent_capped_group_floor_allows_tying_low_incumbent_group(self) -> None:
        """Run 1 refinement: group floor caps at inc_group_rate - tol so tying a 0.60 incumbent group passes."""
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        groups = {"t_a1": "grp_high", "t_a2": "grp_high", "t_b1": "grp_low"}
        # Incumbent has 0.95 on grp_high and 0.60 on grp_low -> overall inc = (0.95+0.95+0.60)/3 = 0.8333
        # Required overall = 0.8133, base_auto_floor = max(0.50, 0.8133 - 0.20) = 0.6133.
        # Capped floor for grp_low = min(0.60 - 0.02, 0.6133) = 0.58!
        inc_probes = {"t_a1": 0.95, "t_a2": 0.95, "t_b1": 0.60}

        # Candidate ties incumbent on grp_low (0.60) and improves grp_high (0.98) -> MUST PASS!
        v_tie = evaluate_candidate_gates(
            {
                "t_a1": {"probe_pass_rate": 0.98, "probe_status": "failed"},
                "t_a2": {"probe_pass_rate": 0.98, "probe_status": "failed"},
                "t_b1": {"probe_pass_rate": 0.60, "probe_status": "failed"},
            },
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
        )
        self.assertTrue(v_tie.ok, v_tie)
        self.assertAlmostEqual(v_tie.required_group_probe_pass_rates["grp_low"], 0.58)
        self.assertAlmostEqual(v_tie.required_group_probe_pass_rates["grp_high"], 0.6133)

        # Candidate collapsing grp_low to 0.45 (< 0.58) STILL REJECTS!
        v_drop = evaluate_candidate_gates(
            {
                "t_a1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_a2": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_b1": {"probe_pass_rate": 0.45, "probe_status": "failed"},
            },
            None,
            policy,
            task_groups=groups,
            incumbent_probes=inc_probes,
        )
        self.assertFalse(v_drop.ok)
        self.assertTrue(any("probe_group_floor_failed:grp_low=0.45<0.58" in b for b in v_drop.blockers))

        # Unknown incumbent group falls back to 0.50 even when required_probe_override=0.85
        v_unknown_inc = evaluate_candidate_gates(
            {
                "t_a1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_a2": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_b1": {"probe_pass_rate": 0.56, "probe_status": "failed"},
            },
            None,
            policy,
            task_groups=groups,
            required_probe_override=0.85,
        )
        self.assertTrue(v_unknown_inc.ok, v_unknown_inc)
        self.assertAlmostEqual(v_unknown_inc.required_group_probe_pass_rates["grp_low"], 0.50)

    def test_zero_percent_single_task_collapse_rejected(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70)
        # Group A has tasks at 1.0 and 0.0 (group mean = 0.50); Group B at 1.0, 1.0 (overall = 0.75)
        verdict = evaluate_candidate_gates(
            {
                "t_a1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_a2": {"probe_pass_rate": 0.0, "probe_status": "failed", "failed_probes": ["dir_1"]},
                "t_b1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t_b2": {"probe_pass_rate": 1.0, "probe_status": "passed"},
            },
            None,
            policy,
            task_groups={"t_a1": "gA", "t_a2": "gA", "t_b1": "gB", "t_b2": "gB"},
        )
        self.assertFalse(verdict.ok)
        self.assertFalse(verdict.probe_passed)
        self.assertTrue(any("probe_zero_task_collapse:t_a2" in b for b in verdict.blockers))

    def test_zero_active_directional_collapse_masked_by_invariance_rejected(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.70)
        # t1 passed invariance probes (probe_pass_rate=0.40) but failed ALL directional probes (0/3 -> 0.0)
        verdict = evaluate_candidate_gates(
            {
                "t1": {
                    "probe_pass_rate": 0.40,
                    "probe_status": "failed",
                    "active_control_total": 3,
                    "active_control_passed": 0,
                    "active_control_pass_rate": 0.0,
                },
                "t2": {
                    "probe_pass_rate": 1.0,
                    "probe_status": "passed",
                    "active_control_total": 3,
                    "active_control_passed": 3,
                    "active_control_pass_rate": 1.0,
                },
            },
            None,
            policy,
            task_groups=None,  # Even without multi-group, 0% active directional collapse is caught!
        )
        self.assertFalse(verdict.ok)
        self.assertFalse(verdict.probe_passed)
        self.assertAlmostEqual(verdict.active_control_pass_rate, 0.50)
        self.assertTrue(any("probe_zero_task_collapse:t1" in b for b in verdict.blockers))

    def test_legacy_single_group_no_task_groups_backward_compatible(self) -> None:
        policy = GatePolicy(require_probes=True, min_probe_pass_rate=0.50)
        verdict = evaluate_candidate_gates(
            {
                "t1": {"probe_pass_rate": 1.0, "probe_status": "passed"},
                "t2": {"probe_pass_rate": 0.0, "probe_status": "failed"},
            },
            None,
            policy,
            task_groups=None,
        )
        self.assertTrue(verdict.ok)
        self.assertTrue(verdict.probe_passed)
        self.assertIsNone(verdict.required_group_probe_pass_rate)

    def test_diagnostic_cap_no_silent_preexisting_bypass(self) -> None:
        policy_strict = GatePolicy(
            require_probes=False,
            max_diagnostic_violation_rate=0.05,
            allow_preexisting_diag_exemption=False,
        )
        v_blocked = evaluate_candidate_gates(
            None,
            {"t1": {"violation_rate": 0.12, "diagnostic_status": "ok"}},
            policy_strict,
            incumbent_diagnostics={"t1": {"violation_rate": 0.15, "diagnostic_status": "ok"}},
        )
        self.assertFalse(v_blocked.ok)
        self.assertFalse(v_blocked.diag_passed)
        self.assertIn("t1", v_blocked.diagnostic_violations)

        # Explicit opt-in exemption downgrades non-regressing preexisting violation to warning
        policy_exempt = GatePolicy(
            require_probes=False,
            max_diagnostic_violation_rate=0.05,
            allow_preexisting_diag_exemption=True,
        )
        v_exempt = evaluate_candidate_gates(
            None,
            {"t1": {"violation_rate": 0.12, "diagnostic_status": "ok"}},
            policy_exempt,
            incumbent_diagnostics={"t1": {"violation_rate": 0.15, "diagnostic_status": "ok"}},
        )
        self.assertTrue(v_exempt.ok)
        self.assertTrue(v_exempt.diag_passed)
        self.assertTrue(any("preexisting_diagnostic_violation:t1" in w for w in v_exempt.warnings))


class ProbesActiveControlSummaryTests(unittest.TestCase):
    def test_run_counterfactual_probe_separates_active_control_and_invariance(self) -> None:
        frame = _synthetic_frame(140)
        task = _synthetic_task("demo.active_ctrl@1", with_probes=True)
        bench = _make_bench(frame, task)

        # Predictor ignores action "u" completely: invariance probe (sign==0) PASSES, directional (sign==+1) FAILS
        class _ControlBlindPredictor:
            def predict(self, origins, ctx) -> dict[str, np.ndarray]:
                return {
                    cell.key: np.full(origins.size, 10.0 if cell.target == "y" else 5.0, dtype=np.float64)
                    for cell in ctx.task.cells
                }

        report = bench.run_counterfactual_probe(
            _ControlBlindPredictor(),
            "model_selection",
            sample_size=16,
        )
        summary = report["summary"]
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["active_control_total"], 1)
        self.assertEqual(summary["active_control_passed"], 0)
        self.assertEqual(summary["active_control_failed"], 1)
        self.assertEqual(summary["active_control_pass_rate"], 0.0)
        self.assertEqual(summary["invariance_total"], 1)
        self.assertEqual(summary["invariance_passed"], 1)
        self.assertEqual(summary["invariance_failed"], 0)
        self.assertEqual(summary["invariance_pass_rate"], 1.0)
        # Overall summary passes 1/2 (invariance only), while active_control_pass_rate is 0.0!
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["failed"], 1)

        compact = summarize_probes(report)
        assert compact is not None
        self.assertAlmostEqual(compact["probe_pass_rate"], 0.50)
        self.assertEqual(compact["active_control_total"], 1)
        self.assertEqual(compact["active_control_passed"], 0)
        self.assertEqual(compact["active_control_pass_rate"], 0.0)
        self.assertEqual(compact["invariance_total"], 1)
        self.assertEqual(compact["invariance_passed"], 1)
        self.assertEqual(compact["invariance_pass_rate"], 1.0)

        # Empty probes summary also carries additive fields
        empty_report = bench.run_counterfactual_probe(_ControlBlindPredictor(), "model_selection", probes=())
        self.assertEqual(empty_report["summary"]["active_control_total"], 0)
        self.assertIsNone(empty_report["summary"]["active_control_pass_rate"])
        self.assertEqual(empty_report["summary"]["invariance_total"], 0)
        self.assertIsNone(empty_report["summary"]["invariance_pass_rate"])

    def test_evaluate_probe_gate_wired_through_gates_exposes_group_and_active_fields(self) -> None:
        frame = _synthetic_frame(120)
        t1 = _synthetic_task("g1.t1@1", dataset="g1")
        t2 = _synthetic_task("g2.t2@1", dataset="g2")
        stage_name = "model_selection"
        ev1 = _make_eval(_make_bench(frame, t1), stage_name, 0.5, name="c1")
        ev2 = _make_eval(_make_bench(frame, t2), stage_name, 0.5, name="c2")
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70)
        pairs = [
            TaskPair(
                t1.id, (ev1,), (ev1,), group="g1",
                probe_passed=True, probe_pass_rate=1.0, probe_status="passed",
                active_control_pass_rate=1.0, active_control_total=2,
            ),
            TaskPair(
                t2.id, (ev2,), (ev2,), group="g2",
                probe_passed=False, probe_pass_rate=0.40, probe_status="failed",
                failed_probes=("p_fail",), active_control_pass_rate=0.25, active_control_total=4,
            ),
        ]
        verdict = evaluate_probe_gate(pairs, gates)
        self.assertFalse(verdict.passed)
        self.assertAlmostEqual(verdict.candidate_pass_rate, 0.70)
        self.assertAlmostEqual(verdict.active_control_pass_rate, 0.625)
        self.assertAlmostEqual(verdict.min_group_probe_pass_rate, 0.40)
        self.assertAlmostEqual(verdict.required_group_probe_pass_rate, 0.50)
        self.assertEqual(verdict.group_probe_pass_rates, {"g1": 1.0, "g2": 0.40})


class SuiteFWERAndSegmentBootstrapTests(unittest.TestCase):
    def test_holm_bonferroni_blocks_noisy_deterministic_micro_step_and_allows_real_fix(self) -> None:
        # 8-task suite: 1 task has marginal noisy block gain (clears unadjusted 0.025, fails Holm over 8*4=32 tests)
        n_tasks = 8
        n_rows = 2400  # ~22 day blocks in model_selection -> clean tail resolution
        frame = _synthetic_frame(n_rows, seed=11)
        tasks = [_synthetic_task(f"suite.t{i}@1", dataset=f"ds{i}") for i in range(n_tasks)]
        benches = [_make_bench(frame, t) for t in tasks]
        stage0 = benches[0].stage("model_selection")
        uniq_blocks = np.unique(stage0.blocks)
        # 2 negative blocks out of ~22 -> unadjusted 2.5% lower bound stays > 0,
        # while Holm-adjusted tail 0.025 / (8 * 4) = 0.00078 crosses zero and rejects!
        block_err_inc = np.zeros(stage0.size, dtype=np.float64)
        block_err_cand = np.zeros(stage0.size, dtype=np.float64)
        for idx, blk in enumerate(uniq_blocks):
            mask = stage0.blocks == blk
            if idx < 2:
                block_err_cand[mask] = 0.44
                block_err_inc[mask] = 0.20
            else:
                block_err_cand[mask] = 0.16
                block_err_inc[mask] = 0.24

        pairs_noisy: list[TaskPair] = []
        pairs_clean: list[TaskPair] = []
        for idx, (task, bench) in enumerate(zip(tasks, benches, strict=True)):
            stage = bench.stage("model_selection")
            if idx == 0:
                inc_noisy = Evaluation(
                    Genome("s", {"k": "inc"}), stage,
                    stage.observed + block_err_inc[None, :], np.zeros(len(stage.cells), dtype=np.int64),
                )
                cand_noisy = Evaluation(
                    Genome("s", {"k": "cand"}), stage,
                    stage.observed + block_err_cand[None, :], np.zeros(len(stage.cells), dtype=np.int64),
                )
                pairs_noisy.append(TaskPair(task.id, (cand_noisy,), (inc_noisy,), group=task.dataset))

                # Strong genuine fix on task 0 (every single block clearly improves)
                inc_clean = _make_eval(bench, "model_selection", 0.90, name="inc")
                cand_clean = _make_eval(bench, "model_selection", 0.50, name="cand")
                pairs_clean.append(TaskPair(task.id, (cand_clean,), (inc_clean,), group=task.dataset))
            else:
                ev = _make_eval(bench, "model_selection", 0.60, name=f"tie_{idx}")
                pairs_noisy.append(TaskPair(task.id, (ev,), (ev,), group=task.dataset))
                pairs_clean.append(TaskPair(task.id, (ev,), (ev,), group=task.dataset))

        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, resamples=400, test="signed_rank")

        # Verify task 0's unadjusted 95% CI IS positive, while Holm across 4*8=32 tests REJECTS adoption!
        dec_noisy = compare_suite(pairs_noisy, gates, "fwer-seed", deterministic=True, n_candidates=4)
        self.assertGreater(dec_noisy.tasks[0].interval[0], 0.0, "fixture should clear unadjusted 0.025 tail")
        self.assertFalse(dec_noisy.adopted, f"noisy micro-step should be blocked by Holm FWER: {dec_noisy}")

        # Genuine strong deterministic fix STILL adopts as pareto_improvement under n_candidates=4
        dec_clean = compare_suite(pairs_clean, gates, "fwer-seed", deterministic=True, n_candidates=4)
        self.assertTrue(dec_clean.adopted, dec_clean)
        self.assertEqual(dec_clean.reason, "pareto_improvement")

    def test_stochastic_min_delta_strictness_intact(self) -> None:
        frame = _synthetic_frame(240, seed=19)
        tasks = [_synthetic_task(f"stoch.t{i}@1", dataset=f"s{i}") for i in range(4)]
        pairs_subfloor = []
        pairs_single_rep = []
        pairs_pareto = []
        for task in tasks:
            bench = _make_bench(frame, task)
            # Sub-floor gain ~0.0004 (< pareto_floor=0.001) must still reject as below_practical_delta
            inc = _make_eval(bench, "model_selection", 0.7000, name="inc")
            cand_tiny = _make_eval(bench, "model_selection", 0.6996, name="cand_tiny")
            pairs_subfloor.append(TaskPair(task.id, (cand_tiny, cand_tiny), (inc, inc), group=task.dataset))
            # Gain ~0.002 (< min_delta=0.005, > pareto_floor=0.001):
            # - un-replicated (r=1) stochastic still rejects as below_practical_delta;
            # - replicated (r=2) strictly-positive 4/4+ zero-regression gain adopts via unified FWER pareto_improvement.
            cand = _make_eval(bench, "model_selection", 0.6980, name="cand")
            pairs_single_rep.append(TaskPair(task.id, (cand,), (inc,), group=task.dataset))
            pairs_pareto.append(TaskPair(task.id, (cand, cand), (inc, inc), group=task.dataset))
        gates = SuiteGates(min_delta=0.005, confidence=0.95, resamples=300)
        dec_subfloor = compare_suite(pairs_subfloor, gates, "stoch-seed", deterministic=False)
        self.assertFalse(dec_subfloor.adopted)
        self.assertEqual(dec_subfloor.reason, "below_practical_delta")
        dec_r1 = compare_suite(pairs_single_rep, gates, "stoch-seed", deterministic=False)
        self.assertFalse(dec_r1.adopted)
        self.assertEqual(dec_r1.reason, "below_practical_delta")
        dec_pareto = compare_suite(pairs_pareto, gates, "stoch-seed", deterministic=False)
        self.assertTrue(dec_pareto.adopted)
        self.assertEqual(dec_pareto.reason, "pareto_improvement")

    def test_segment_aware_bootstrap_clusters_by_physical_segment_id(self) -> None:
        # 720 hourly rows = 30 calendar days, grouped into 15 physical segments (48 rows = 2 days each)
        # so model_selection spans multiple distinct physical segments (each spanning multiple calendar days)
        n = 720
        seg_ids = np.repeat(np.arange(15, dtype=np.int64), n // 15)
        frame_seg = _synthetic_frame(n, segment_ids=seg_ids, seed=23)
        frame_plain = _synthetic_frame(n, segment_ids=None, seed=23)
        task = _synthetic_task("seg.t1@1", dataset="seg_ds")

        bench_seg = _make_bench(frame_seg, task)
        bench_plain = _make_bench(frame_plain, task)

        stage_seg = bench_seg.stage("model_selection")
        stage_plain = bench_plain.stage("model_selection")

        c_seg, used_seg = _stage_bootstrap_blocks(stage_seg)
        c_plain, used_plain = _stage_bootstrap_blocks(stage_plain)
        # Eval stage has 30% of 240 = 72 rows spanning >= 2 physical segments
        self.assertTrue(used_seg)
        self.assertGreaterEqual(np.unique(c_seg).size, 2)
        self.assertFalse(used_plain)
        self.assertTrue(np.array_equal(c_plain, stage_plain.blocks))

        # Construct segment-correlated gain: segment A improves strongly, segment B regresses slightly
        eval_seg_ids = c_seg
        uniq_segs = np.unique(eval_seg_ids)
        cand_err = np.full(stage_seg.size, 0.40, dtype=np.float64)
        inc_err = np.full(stage_seg.size, 0.50, dtype=np.float64)
        cand_err[eval_seg_ids == uniq_segs[0]] = 0.65  # entire first physical segment regresses

        ev_c_seg = Evaluation(
            Genome("s", {"k": "c"}), stage_seg,
            stage_seg.observed + cand_err[None, :], np.zeros(len(stage_seg.cells), dtype=np.int64),
        )
        ev_i_seg = Evaluation(
            Genome("s", {"k": "i"}), stage_seg,
            stage_seg.observed + inc_err[None, :], np.zeros(len(stage_seg.cells), dtype=np.int64),
        )
        ev_c_plain = Evaluation(
            Genome("s", {"k": "c"}), stage_plain,
            stage_plain.observed + cand_err[None, :], np.zeros(len(stage_plain.cells), dtype=np.int64),
        )
        ev_i_plain = Evaluation(
            Genome("s", {"k": "i"}), stage_plain,
            stage_plain.observed + inc_err[None, :], np.zeros(len(stage_plain.cells), dtype=np.int64),
        )
        gates = SuiteGates(min_delta=0.005, confidence=0.95, resamples=400)
        dec_seg = compare_suite([TaskPair(task.id, (ev_c_seg,), (ev_i_seg,), group="seg_ds")], gates, "seg-seed")
        dec_plain = compare_suite([TaskPair(task.id, (ev_c_plain,), (ev_i_plain,), group="seg_ds")], gates, "seg-seed")
        # Identical point delta, while segment clustering produces wider interval than naive day blocks
        self.assertAlmostEqual(dec_seg.delta, dec_plain.delta, places=6)
        width_seg = dec_seg.interval[1] - dec_seg.interval[0]
        width_plain = dec_plain.interval[1] - dec_plain.interval[0]
        self.assertGreater(width_seg, width_plain)


class RelayProbeAwareTests(unittest.TestCase):
    def _tasks(self) -> list[TaskSpec]:
        return [
            _synthetic_task("domA.t1@1", dataset="domA"),
            _synthetic_task("domA.t2@1", dataset="domA"),
            _synthetic_task("domB.t1@1", dataset="domB"),
            _synthetic_task("domB.t2@1", dataset="domB"),
        ]

    def test_run1_g4_probe_aware_ranking_elites_and_finalists(self) -> None:
        """Run 1 G4 replay: infeasible dacf6171 (+0.0664, 0.718) never evicts feasible ccbe3efa (+0.0150, 0.853)."""
        tasks = self._tasks()
        tids = [t.id for t in tasks]
        candidates = [
            {
                "name": "cand_dacf6171",
                "digest": "dacf6171",
                "smoke": {"probes": {"probe_pass_rate": 0.718, "probe_status": "failed"}},
            },
            {
                "name": "cand_ccbe3efa",
                "digest": "ccbe3efa",
                "smoke": {"probes": {"probe_pass_rate": 0.853, "probe_status": "failed"}},
            },
        ]
        entries = []
        for tid in tids:
            entries.append({"role": "incumbent", "task": tid, "status": "finished", "score": 0.20})
            # dacf6171 kept_start (no episode probes -> fallback from smoke 0.718), higher raw delta +0.0664
            entries.append({
                "role": "candidate", "candidate": "cand_dacf6171", "task": tid,
                "status": "finished", "score": 0.2664, "kept_start": True,
            })
            # ccbe3efa has episode probes 0.853 >= 0.839 and clean positive delta +0.0150
            entries.append({
                "role": "candidate", "candidate": "cand_ccbe3efa", "task": tid,
                "status": "finished", "score": 0.2150,
                "probes": {"probe_pass_rate": 0.853, "probe_status": "failed"},
            })

        ranked = relay.rank_stage_candidates(
            candidates, entries, tasks, required_probe_pass_rate=0.839
        )
        self.assertEqual([r["name"] for r in ranked], ["cand_ccbe3efa", "cand_dacf6171"])
        top, second = ranked[0], ranked[1]
        self.assertTrue(top["probe_feasible"])
        self.assertTrue(top["diag_feasible"])
        self.assertTrue(top["feasible"])
        self.assertAlmostEqual(top["probe_pass_rate"], 0.853)
        self.assertAlmostEqual(top["probe_deficit"], 0.0)

        self.assertFalse(second["probe_feasible"])
        self.assertFalse(second["feasible"])
        self.assertAlmostEqual(second["probe_pass_rate"], 0.718)
        self.assertAlmostEqual(second["probe_deficit"], 0.121)

        # Elites with beam_width=2 puts feasible ccbe3efa strictly #1
        elites = relay.pick_stage_elites(
            ranked, beam_width=2, required_probe_pass_rate=0.839
        )
        self.assertTrue(elites)
        self.assertEqual(elites[0]["name"], "cand_ccbe3efa")
        self.assertTrue(elites[0]["feasible"])

        # Finalist selection with limit=2 picks feasible ccbe3efa and refuses to waste slot on infeasible dacf6171
        stage_records = [{"stage": 1, "candidates": candidates, "ranking": ranked}]
        finalists = relay.select_finalists(
            stage_records, limit=2, required_probe_pass_rate=0.839
        )
        self.assertEqual([f["digest"] for f in finalists], ["ccbe3efa"])
        self.assertTrue(finalists[0]["feasible"])
        self.assertTrue(finalists[0]["relay_origin"]["probe_feasible"])

        # Backward compatibility when required_probe_pass_rate is None -> legacy delta-first order
        legacy_ranked = relay.rank_stage_candidates(candidates, entries, tasks)
        self.assertEqual([r["name"] for r in legacy_ranked], ["cand_dacf6171", "cand_ccbe3efa"])

    def test_beam_width_guarantees_feasible_positive_elite_and_respects_diag_and_group_floor(self) -> None:
        tasks = self._tasks()
        tids = [t.id for t in tasks]
        candidates = [
            {"name": "high_infeas_1", "digest": "inf1"},
            {"name": "high_infeas_2", "digest": "inf2"},
            {"name": "diag_bad", "digest": "dbad"},
            {"name": "group_collapse", "digest": "gcol"},
            {"name": "clean_feas", "digest": "good1"},
        ]
        entries = []
        for tid in tids:
            entries.append({"role": "incumbent", "task": tid, "status": "finished", "score": 0.20})
            entries.append({
                "role": "candidate", "candidate": "high_infeas_1", "task": tid, "status": "finished",
                "score": 0.30, "probes": {"probe_pass_rate": 0.60, "probe_status": "failed"},
                "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            })
            entries.append({
                "role": "candidate", "candidate": "high_infeas_2", "task": tid, "status": "finished",
                "score": 0.28, "probes": {"probe_pass_rate": 0.65, "probe_status": "failed"},
                "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            })
            entries.append({
                "role": "candidate", "candidate": "diag_bad", "task": tid, "status": "finished",
                "score": 0.29, "probes": {"probe_pass_rate": 0.95, "probe_status": "failed"},
                "diagnostics": {"violation_rate": 0.14, "diagnostic_status": "ok"},
            })
            g_rate = 1.0 if tid.startswith("domA") else 0.40
            entries.append({
                "role": "candidate", "candidate": "group_collapse", "task": tid, "status": "finished",
                "score": 0.27, "probes": {"probe_pass_rate": g_rate, "probe_status": "failed"},
                "diagnostics": {"violation_rate": 0.0, "diagnostic_status": "ok"},
            })
            entries.append({
                "role": "candidate", "candidate": "clean_feas", "task": tid, "status": "finished",
                "score": 0.22, "probes": {"probe_pass_rate": 0.85, "probe_status": "failed"},
                "diagnostics": {"violation_rate": 0.01, "diagnostic_status": "ok"},
            })

        ranked = relay.rank_stage_candidates(
            candidates,
            entries,
            tasks,
            required_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )
        by_name = {r["name"]: r for r in ranked}
        self.assertTrue(by_name["clean_feas"]["feasible"])
        self.assertFalse(by_name["diag_bad"]["diag_feasible"])
        self.assertFalse(by_name["diag_bad"]["feasible"])
        self.assertFalse(by_name["group_collapse"]["probe_feasible"])
        self.assertFalse(by_name["high_infeas_1"]["probe_feasible"])
        self.assertEqual(ranked[0]["name"], "clean_feas")

        elites = relay.pick_stage_elites(
            ranked,
            beam_width=2,
            required_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )
        self.assertEqual(elites[0]["name"], "clean_feas")
        self.assertTrue(any(e["feasible"] and (e["mean_delta"] or 0.0) > 0.0 for e in elites))

    def test_run1_g4_s1_slightly_negative_feasible_candidate_preserved_in_beam_and_finalists(self) -> None:
        """Run 1 G4 S1 replay: compliant r1a:ccbe3efa (mean_delta=-0.0032, pr=85.3%) preserved for beam_width > 1."""
        tasks = self._tasks()
        tids = [t.id for t in tasks]
        candidates = [
            {
                "name": "cand_dacf6171",
                "digest": "dacf6171",
                "smoke": {"probes": {"probe_pass_rate": 0.718, "probe_status": "failed"}},
            },
            {
                "name": "cand_ccbe3efa",
                "digest": "ccbe3efa",
                "smoke": {"probes": {"probe_pass_rate": 0.853, "probe_status": "failed"}},
            },
            {
                "name": "cand_crashed_feas",
                "digest": "crash999",
                "smoke": {"probes": {"probe_pass_rate": 0.95, "probe_status": "failed"}},
            },
        ]
        entries = []
        # ccbe3efa has tiny non-collapsed dip mean_delta = -0.0032 (not tail-vetoed!)
        cc_deltas = [0.0020, -0.0040, 0.0012, -0.0120]  # mean = -0.0032
        for tid, cc_d in zip(tids, cc_deltas, strict=True):
            entries.append({"role": "incumbent", "task": tid, "status": "finished", "score": 0.20})
            entries.append({
                "role": "candidate", "candidate": "cand_dacf6171", "task": tid,
                "status": "finished", "score": 0.2664, "kept_start": True,
            })
            entries.append({
                "role": "candidate", "candidate": "cand_ccbe3efa", "task": tid,
                "status": "finished", "score": 0.20 + cc_d,
                "probes": {"probe_pass_rate": 0.853, "probe_status": "failed"},
            })
            entries.append({
                "role": "candidate", "candidate": "cand_crashed_feas", "task": tid,
                "status": "finished", "score": -0.05,
                "probes": {"probe_pass_rate": 0.95, "probe_status": "failed"},
            })

        ranked = relay.rank_stage_candidates(
            candidates, entries, tasks, required_probe_pass_rate=0.839
        )
        # Healthy non-collapsed feasible ccbe3efa ranks strictly #1 above collapsed crash999 & infeasible dacf6171
        self.assertEqual(ranked[0]["name"], "cand_ccbe3efa")
        self.assertTrue(ranked[0]["feasible"])
        self.assertAlmostEqual(ranked[0]["mean_delta"], -0.0032, places=4)

        elites = relay.pick_stage_elites(
            ranked, beam_width=2, required_probe_pass_rate=0.839
        )
        self.assertEqual(elites[0]["name"], "cand_ccbe3efa")
        self.assertTrue(elites[0]["feasible"])
        self.assertTrue(elites[0].get("feasible_preserved"))
        # Collapsed feasible candidate is NOT preserved
        self.assertNotIn("cand_crashed_feas", [e["name"] for e in elites])

        # select_finalists with limit=2 also preserves compliant ccbe3efa
        stage_records = [{"stage": 1, "candidates": candidates, "ranking": ranked}]
        finalists = relay.select_finalists(
            stage_records, limit=2, required_probe_pass_rate=0.839
        )
        self.assertEqual([f["digest"] for f in finalists], ["ccbe3efa"])

    def test_tla_auto_workspace_ratchet_parity_in_entry_kept_start(self) -> None:
        # Unrecovered tool_loop_aborted remains excluded
        self.assertFalse(
            relay._entry_kept_start({
                "status": "finished", "exit_code": 0, "tool_loop_aborted": True,
                "auto_workspace_ratchet": False, "score": 0.25, "kept_start": True,
            })
        )
        # Recovered tool_loop_aborted + auto_workspace_ratchet with valid positive score is NOT excluded
        self.assertTrue(
            relay._entry_kept_start({
                "status": "timeout", "exit_code": 1, "tool_loop_aborted": True,
                "auto_workspace_ratchet": True, "score": 0.25, "score_status": "ok",
                "kept_start": True, "probes": {"probe_pass_rate": 0.85, "probe_status": "passed"},
            })
        )
        # V30 strict ex-ante validity: workspace-ratcheted TLA recovery does NOT condition on hidden score Y or
        # hidden probe outcomes, while ex-ante score_status="error" or status="infra_failed" remains excluded!
        self.assertTrue(
            relay._entry_kept_start({
                "status": "timeout", "exit_code": 1, "tool_loop_aborted": True,
                "auto_workspace_ratchet": True, "score": -0.10, "kept_start": True,
            })
        )
        self.assertFalse(
            relay._entry_kept_start({
                "status": "timeout", "exit_code": 1, "tool_loop_aborted": True,
                "auto_workspace_ratchet": True, "score": 0.25, "kept_start": True,
                "score_status": "timeout", "score_rejudged": False,
            })
        )

    def test_relay_threads_incumbent_probes_for_incumbent_capped_group_floor(self) -> None:
        """Critic regression: incumbent episode probes (and explicit incumbent_probes) cap per-group floor in relay."""
        tasks = [
            _synthetic_task("gh.t1@1", dataset="gh"),
            _synthetic_task("mc.t1@1", dataset="mc"),
        ]
        t_groups = {"gh.t1@1": "gh", "mc.t1@1": "mc"}
        candidates = [{"name": "cand_better", "digest": "better1"}]
        # Incumbent scores 0.40 on gh and 1.00 on mc; candidate beats incumbent on BOTH skill & probes (0.45 / 1.00)!
        entries = [
            {
                "role": "incumbent", "task": "gh.t1@1", "status": "finished", "score": 0.20,
                "probes": {"probe_pass_rate": 0.40, "probe_status": "failed"},
            },
            {
                "role": "incumbent", "task": "mc.t1@1", "status": "finished", "score": 0.20,
                "probes": {"probe_pass_rate": 1.00, "probe_status": "passed"},
            },
            {
                "role": "candidate", "candidate": "cand_better", "task": "gh.t1@1", "status": "finished", "score": 0.25,
                "probes": {"probe_pass_rate": 0.45, "probe_status": "failed"},
            },
            {
                "role": "candidate", "candidate": "cand_better", "task": "mc.t1@1", "status": "finished", "score": 0.25,
                "probes": {"probe_pass_rate": 1.00, "probe_status": "passed"},
            },
        ]
        ranked = relay.rank_stage_candidates(
            candidates, entries, tasks, required_probe_pass_rate=0.70
        )
        self.assertTrue(ranked[0]["probe_feasible"], ranked[0])
        self.assertTrue(ranked[0]["feasible"], ranked[0])
        self.assertAlmostEqual(ranked[0]["probe_deficit"], 0.0)

        # pick_stage_elites and select_finalists preserve incumbent-capped group feasibility
        elites = relay.pick_stage_elites(
            ranked, k=2, required_probe_pass_rate=0.70, task_groups=t_groups
        )
        self.assertEqual([e["name"] for e in elites], ["cand_better"])
        self.assertTrue(elites[0]["probe_feasible"])

        stage_records = [{"stage": 1, "candidates": candidates, "episodes": entries, "ranking": ranked}]
        finalists = relay.select_finalists(
            stage_records, limit=2, required_probe_pass_rate=0.70, task_groups=t_groups
        )
        self.assertEqual([f["digest"] for f in finalists], ["better1"])
        self.assertTrue(finalists[0]["probe_feasible"])
        self.assertAlmostEqual(finalists[0]["probe_deficit"], 0.0)

        # Explicit incumbent_probes kwarg also caps explicit min_group_probe_rate=0.65 (Run 1 0.60 group)
        entries_no_inc_probes = [
            {"role": "incumbent", "task": "gh.t1@1", "status": "finished", "score": 0.20},
            {"role": "incumbent", "task": "mc.t1@1", "status": "finished", "score": 0.20},
            {
                "role": "candidate", "candidate": "cand_better", "task": "gh.t1@1", "status": "finished", "score": 0.25,
                "probes": {"probe_pass_rate": 0.60, "probe_status": "failed"},
            },
            {
                "role": "candidate", "candidate": "cand_better", "task": "mc.t1@1", "status": "finished", "score": 0.25,
                "probes": {"probe_pass_rate": 1.00, "probe_status": "passed"},
            },
        ]
        ranked_explicit = relay.rank_stage_candidates(
            candidates,
            entries_no_inc_probes,
            tasks,
            required_probe_pass_rate=0.75,
            min_group_probe_rate=0.65,
            incumbent_probes={"gh.t1@1": 0.60, "mc.t1@1": 0.95},
        )
        self.assertTrue(ranked_explicit[0]["probe_feasible"], ranked_explicit[0])
        self.assertAlmostEqual(ranked_explicit[0]["probe_deficit"], 0.0)


class VerifyGuardsTests(unittest.TestCase):
    def test_compare_enforces_probes_and_diagnostics_and_flags_explicit_waiver(self) -> None:
        frame = _synthetic_frame(200, seed=31)
        task = _synthetic_task("ver.t1@1", dataset="ver_ds", with_probes=True, with_diagnostics=True)
        bench = _make_bench(frame, task)
        ev_inc = _make_eval(bench, "model_selection", 0.80, name="seed")
        ev_cand = _make_eval(bench, "model_selection", 0.40, name="final")
        evals = {"final": {task.id: (ev_cand,)}, "seed": {task.id: (ev_inc,)}}
        gates = SuiteGates(
            min_delta=0.005,
            resamples=200,
            require_probes=True,
            min_probe_pass_rate=0.70,
            max_diagnostic_violation_rate=0.05,
        )

        with patch.object(verify, "task_spec", return_value=task):
            # 1) Missing probes & diagnostics FAILS CLOSED (no silent disabling!)
            dec_missing = verify._compare(evals, gates, "v-seed")
            assert dec_missing is not None
            self.assertFalse(dec_missing["adopted"], dec_missing)
            self.assertIn("probe_gate_failed", dec_missing["reason"])

            # 2) Failing probes rejects even with clean diagnostics
            dec_bad_probe = verify._compare(
                evals,
                gates,
                "v-seed",
                probes_by_version={
                    "final": {task.id: {"probe_pass_rate": 0.40, "probe_status": "failed", "probe_passed": False}},
                    "seed": {task.id: {"probe_pass_rate": 0.80, "probe_status": "failed", "probe_passed": False}},
                },
                diagnostics_by_version={
                    "final": {task.id: {"diagnostic_violation_rate": 0.0, "diagnostic_status": "ok"}},
                },
            )
            assert dec_bad_probe is not None
            self.assertFalse(dec_bad_probe["adopted"])
            self.assertIn("probe_gate_failed", dec_bad_probe["reason"])

            # 3) Violating diagnostics rejects even with passing probes
            dec_bad_diag = verify._compare(
                evals,
                gates,
                "v-seed",
                probes_by_version={
                    "final": {task.id: {"probe_pass_rate": 0.90, "probe_status": "failed", "probe_passed": False}},
                    "seed": {task.id: {"probe_pass_rate": 0.80, "probe_status": "failed", "probe_passed": False}},
                },
                diagnostics_by_version={
                    "final": {task.id: {"diagnostic_violation_rate": 0.25, "diagnostic_status": "ok"}},
                },
            )
            assert dec_bad_diag is not None
            self.assertFalse(dec_bad_diag["adopted"])
            self.assertIn("diagnostic_violation_above_cap", dec_bad_diag["reason"])

            # 4) Passing probes + passing diagnostics ADOPTS
            dec_ok = verify._compare(
                evals,
                gates,
                "v-seed",
                probes_by_version={
                    "final": {task.id: {"probe_pass_rate": 0.90, "probe_status": "failed", "probe_passed": False}},
                    "seed": {task.id: {"probe_pass_rate": 0.80, "probe_status": "failed", "probe_passed": False}},
                },
                diagnostics_by_version={
                    "final": {task.id: {"diagnostic_violation_rate": 0.01, "diagnostic_status": "ok"}},
                },
            )
            assert dec_ok is not None
            self.assertTrue(dec_ok["adopted"], dec_ok)
            self.assertNotIn("gates_waived", dec_ok)

            # 5) Explicit allow_unverified_gates=True adopts and explicitly records gates_waived
            dec_waived = verify._compare(evals, gates, "v-seed", allow_unverified_gates=True)
            assert dec_waived is not None
            self.assertTrue(dec_waived["adopted"], dec_waived)
            self.assertEqual(
                dec_waived["gates_waived"],
                ["require_probes", "max_diagnostic_violation_rate"],
            )

            # 6) Mixed scope refused by default, explicitly flagged when allow_mixed_scope=True
            with self.assertRaisesRegex(ValueError, "mixed verification scope"):
                verify._compare(evals, gates, "v-seed", allow_unverified_gates=True, scope="mixed")

            dec_mixed = verify._compare(
                evals, gates, "v-seed", allow_unverified_gates=True, scope="mixed", allow_mixed_scope=True
            )
            assert dec_mixed is not None
            self.assertEqual(dec_mixed["scope"], "mixed")
            self.assertTrue(dec_mixed["mixed_scope"])

    def test_verify_sealed_refuses_mixed_scope_before_burning_exposures_and_allows_explicit_opt_in(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:mixed-test"
            config = EvolveConfig(suite="demo-mixed", model="deepseek-v4-flash", minutes=8, tokens=3000)
            train_task = _synthetic_task("demo.train_a@1", dataset="demo_ds")
            suite = SimpleNamespace(
                id="demo-mixed",
                digest="suite-mixed",
                gates=SuiteGates(min_delta=0.005, resamples=200),
                tasks=lambda side: [train_task] if side == "train" else [],
            )

            with Ledger(ledger_path) as db:
                db.append(
                    run_id,
                    "evolve_started",
                    {"seed": {"digest": "seed-h"}, "suite": {"digest": "suite-mixed"}, "config": config.to_dict()},
                )
                db.append(run_id, "evolve_finished", {"final": "final-h"})

            mixed_looks = [
                verify.Look(
                    label="seed",
                    harness="seed-h",
                    task=train_task.id,
                    episodes=("ep:seed1",),
                    conditions={"model": "deepseek-v4-flash", "minutes": 8.0, "tokens": 3000},
                    program_digests={"ep:seed1": "dig-seed"},
                    mode="episodes",
                ),
                verify.Look(
                    label="final",
                    harness="final-h",
                    task=train_task.id,
                    episodes=("template:final-h",),
                    conditions={"mode": verify.TEMPLATE_DIRECT},
                    program_digests={"template:final-h": "dig-final"},
                    mode=verify.TEMPLATE_DIRECT,
                ),
            ]

            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "sealed_plan", return_value=(mixed_looks, [])),
                patch.object(verify, "_audit_version_artifacts", return_value=[]),
                patch.object(verify, "_seal_locked") as mock_seal,
            ):
                # Default MUST refuse BEFORE calling _seal_locked (never burns sealed exposures!)
                with self.assertRaisesRegex(ValueError, "mixed sealed verification scope"):
                    verify.verify_sealed(ledger_path, run_id, "validation")
                mock_seal.assert_not_called()

            # Explicit allow_mixed_scope=True proceeds and explicitly flags mixed_scope + warning
            fake_results = {
                "seed": {train_task.id: {"score": 0.15, "status": "ok"}},
                "final": {train_task.id: {"score": 0.25, "status": "ok", "mode": verify.TEMPLATE_DIRECT}},
            }
            fake_evals = {
                "seed": {train_task.id: (object(),)},
                "final": {train_task.id: (object(),)},
            }
            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "sealed_plan", return_value=(mixed_looks, [])),
                patch.object(verify, "_audit_version_artifacts", return_value=[]),
                patch.object(verify, "_seal_locked", return_value=(fake_results, fake_evals, [])),
                patch.object(
                    verify,
                    "_compare",
                    return_value={"adopted": True, "delta": 0.10, "scope": "mixed", "mixed_scope": True},
                ),
            ):
                body = verify.verify_sealed(ledger_path, run_id, "validation", allow_mixed_scope=True)
            self.assertEqual(body["scope"], "mixed")
            self.assertTrue(body["mixed_scope"])
            self.assertIn("mixed_scope_warning", body)
            self.assertTrue(body["complete"])

    def test_recorded_scored_probes_reads_ledger_without_touching_sealed_stages(self) -> None:
        view = {
            "rounds": [
                {
                    "generation": 1,
                    "finished": True,
                    "episodes": [
                        {
                            "episode": "ep:cand1",
                            "harness": "h-final",
                            "task": "t.train@1",
                            "probes": {
                                "probe_status": "passed",
                                "probe_pass_rate": 0.92,
                                "probe_passed": True,
                                "active_control_pass_rate": 0.90,
                                "active_control_total": 5,
                            },
                        }
                    ],
                }
            ],
            "verification": {
                "holdout": {
                    "diagnostic_probes": {
                        "by_version": {
                            "final": {
                                "t.holdout@1": {
                                    "probe_status": "ok",
                                    "probe_pass_rate": 0.88,
                                    "probe_passed": False,
                                }
                            }
                        }
                    }
                }
            },
        }
        looks = [
            verify.Look("final", "h-final", "t.train@1", ("ep:cand1",)),
            verify.Look("final", "h-final", "t.holdout@1", ("ep:hold1",)),
        ]
        found = verify._recorded_scored_probes(view, looks)
        self.assertAlmostEqual(found["final"]["t.train@1"]["probe_pass_rate"], 0.92)
        self.assertAlmostEqual(found["final"]["t.train@1"]["active_control_pass_rate"], 0.90)
        self.assertEqual(found["final"]["t.train@1"]["active_control_total"], 5)
        self.assertAlmostEqual(found["final"]["t.holdout@1"]["probe_pass_rate"], 0.88)

    def test_recorded_scored_probes_preserves_skipped_inactive_and_error_holdout_statuses(self) -> None:
        """Critic regression: skipped_inactive passes cleanly without probe_missing; error fails closed."""
        view = {
            "rounds": [],
            "verification": {
                "holdout": {
                    "diagnostic_probes": {
                        "by_version": {
                            "final": {
                                "t.inactive@1": {
                                    "probe_status": "skipped_inactive",
                                    "probe_pass_rate": None,
                                    "probe_passed": None,
                                },
                                "t.errored@1": {
                                    "probe_status": "error",
                                    "probe_pass_rate": None,
                                    "probe_passed": None,
                                    "error": "RuntimeError: probe boom",
                                },
                            }
                        }
                    }
                }
            },
        }
        looks = [
            verify.Look("final", "h-final", "t.inactive@1", ("ep:h1",)),
            verify.Look("final", "h-final", "t.errored@1", ("ep:h2",)),
        ]
        found = verify._recorded_scored_probes(view, looks)
        self.assertEqual(found["final"]["t.inactive@1"]["probe_status"], "skipped_inactive")
        self.assertEqual(found["final"]["t.errored@1"]["probe_status"], "error")

        # Verify through real _compare: skipped_inactive is accepted (not probe_missing); error fails closed!
        frame = _synthetic_frame(240, seed=53)
        task_inact = _synthetic_task("t.inactive@1", dataset="ds_inact", with_probes=True)
        task_err = _synthetic_task("t.errored@1", dataset="ds_err", with_probes=True)
        b_inact = _make_bench(frame, task_inact)
        b_err = _make_bench(frame, task_err)
        gates = SuiteGates(min_delta=0.005, resamples=200, require_probes=True, min_probe_pass_rate=0.70)

        ev_i_seed = _make_eval(b_inact, "model_selection", 0.80, name="seed")
        ev_i_final = _make_eval(b_inact, "model_selection", 0.40, name="final")
        with patch.object(verify, "task_spec", return_value=task_inact):
            dec_inact = verify._compare(
                {"final": {task_inact.id: (ev_i_final,)}, "seed": {task_inact.id: (ev_i_seed,)}},
                gates,
                "inact-seed",
                probes_by_version={"final": {task_inact.id: found["final"]["t.inactive@1"]}},
            )
        assert dec_inact is not None
        self.assertTrue(dec_inact["adopted"], dec_inact)

        ev_e_seed = _make_eval(b_err, "model_selection", 0.80, name="seed")
        ev_e_final = _make_eval(b_err, "model_selection", 0.40, name="final")
        with patch.object(verify, "task_spec", return_value=task_err):
            dec_err = verify._compare(
                {"final": {task_err.id: (ev_e_final,)}, "seed": {task_err.id: (ev_e_seed,)}},
                gates,
                "err-seed",
                probes_by_version={"final": {task_err.id: found["final"]["t.errored@1"]}},
            )
        assert dec_err is not None
        self.assertFalse(dec_err["adopted"], dec_err)
        self.assertIn("probe_gate_failed", dec_err["reason"])

    def test_verify_holdout_enforces_suite_probe_gate_via_real_compare(self) -> None:
        """verify_holdout passes collected holdout probes & diagnostics into real _compare without disabling gates."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            run_id = "evo:holdout-gate"
            frame = _synthetic_frame(240, seed=41)
            hold_task = _synthetic_task("hold.t1@1", dataset="hold_ds", with_probes=True, with_diagnostics=True)
            bench = _make_bench(frame, hold_task)
            ev_seed = _make_eval(bench, "model_selection", 0.80, name="seed")
            ev_final = _make_eval(bench, "model_selection", 0.40, name="final")

            config = EvolveConfig(suite="hold-demo", model="deepseek-v4-flash", minutes=8, tokens=3000)
            gates = SuiteGates(
                min_delta=0.005,
                resamples=200,
                require_probes=True,
                min_probe_pass_rate=0.70,
                max_diagnostic_violation_rate=0.05,
            )
            suite = SimpleNamespace(
                id="hold-demo",
                digest="suite-hold",
                gates=gates,
                tasks=lambda side: [hold_task] if side == "holdout" else [],
            )

            with Ledger(ledger_path) as db:
                db.append(
                    run_id,
                    "evolve_started",
                    {"seed": {"digest": "seed-h"}, "suite": {"digest": "suite-hold"}, "config": config.to_dict()},
                )
                db.append(run_id, "evolve_finished", {"final": "final-h"})

            def _fake_run_ep(ep_cfg, *_a, **_kw):
                label = ep_cfg.context["version"]
                pred_file = root / f"{label}.npz"
                pred_file.write_bytes(b"fake-npz")
                return {
                    "episode": f"ep:{label}",
                    "status": "finished",
                    "score": 0.40 if label == "final" else 0.15,
                    "predictions": str(pred_file),
                    "scored": {
                        "interval": None,
                        "predictions_digest": None,
                        "judge_protocol": verify.JUDGE_PROTOCOL,
                        "status": "ok",
                        "rejudged": False,
                    },
                }

            def _fake_load(path, *_a, **_kw):
                return ev_final if path.name == "final.npz" else ev_seed

            def _open_stub(tid, benches_dict):
                benches_dict[tid] = bench
                return bench

            bad_probes = {
                "stage": "model_selection",
                "non_blocking": True,
                "tasks": [hold_task.id],
                "by_version": {
                    "seed": {hold_task.id: {"probe_pass_rate": 0.85, "probe_status": "failed", "probe_passed": False}},
                    "final": {hold_task.id: {"probe_pass_rate": 0.30, "probe_status": "failed", "probe_passed": False}},
                },
                "mean_pass_rate": {"seed": 0.85, "final": 0.30},
            }
            with (
                patch.object(verify, "ecogym_home", return_value=root),
                patch.object(verify, "scratch_root", return_value=root),
                patch.object(verify, "suite_spec", return_value=suite),
                patch.object(verify, "task_spec", return_value=hold_task),
                patch.object(verify, "_open", side_effect=_open_stub),
                patch.object(verify, "run_episode", side_effect=_fake_run_ep),
                patch.object(verify, "load_predictions", side_effect=_fake_load),
                patch.object(verify, "_collect_holdout_diagnostic_probes", return_value=bad_probes),
            ):
                body = verify.verify_holdout(ledger_path, run_id, concurrency=1)
            self.assertTrue(body["complete"])
            self.assertTrue(body["diagnostic_probes"]["non_blocking"])
            assert body["decision"] is not None
            self.assertFalse(body["decision"]["adopted"], body["decision"])
            self.assertIn("probe_gate_failed", body["decision"]["reason"])

    def test_verify_model_context_allows_verified_acquired_models_when_pretrained_disabled(self) -> None:
        with TemporaryDirectory() as tmp:
            acq_root = Path(tmp) / "acquired_models"
            model_dir = acq_root / "amazon__chronos-2"
            model_dir.mkdir(parents=True)
            (model_dir / "model.safetensors").write_bytes(b"weights-ok")

            reg = AcquiredResourceRegistry(acq_root)
            reg.record_model("amazon/chronos-2", local_path=model_dir, size_bytes=10, files_count=1)

            cfg = EvolveConfig(
                suite="demo",
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=True,
            )
            with patch.dict(os.environ, {ACQUIRED_MODELS_DIR_ENV: str(acq_root)}):
                ctx = verify._build_verify_model_context(
                    cfg,
                    run_id="evo:verify-acq",
                    allowed_train_tasks=("t1",),
                    forbidden_tasks=("h1",),
                )
                assert ctx is not None
                # Acquired chronos2 catalog models are allowed during holdout/sealed replay
                self.assertTrue(ctx.is_model_allowed("chronos2_cov"))
                self.assertTrue(ctx.is_model_allowed("chronos2_univar"))
                # Unacquired pretrained models remain strictly blocked!
                self.assertFalse(ctx.is_model_allowed("timesfm25"))

            # When model_acquire_enabled=False, pretrained models stay strictly blocked
            cfg_no_acq = EvolveConfig(
                suite="demo",
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=True,
                model_acquire_enabled=False,
            )
            with patch.dict(os.environ, {ACQUIRED_MODELS_DIR_ENV: str(acq_root)}):
                ctx_no_acq = verify._build_verify_model_context(
                    cfg_no_acq,
                    run_id="evo:verify-no-acq",
                    allowed_train_tasks=("t1",),
                    forbidden_tasks=("h1",),
                )
                assert ctx_no_acq is not None
                self.assertFalse(ctx_no_acq.is_model_allowed("chronos2_cov"))


if __name__ == "__main__":
    unittest.main()
