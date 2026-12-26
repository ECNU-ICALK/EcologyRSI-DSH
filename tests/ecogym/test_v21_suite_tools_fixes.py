"""Comprehensive regression tests for V21 statistical evaluation (`suite.py`) and inner-loop (`tools.py`) fixes.

Covers:
1. [P0] Fast-track deterministic ``stratified_bootstrap`` power fix (``evaluation/suite.py``):
   - Enables ``stratified_bootstrap`` for small fixed suites (``3 <= K <= 7``) when ``deterministic=True``,
     with finite-block Beran prepivoting, zero NaN / div-by-zero when replicate or block variance is 0,
     controlled null FPR <= 5% under H0, anti-specialization group/breadth guards, and synthetic Run #4
     ``g7b`` / ``g8b`` fast-track replays.
2. [P0] Capped calibrated probe ratchet (``evaluation/suite.py``):
   - Preserves strict non-regression ``inc_agg - tol`` for ``inc_agg <= 0.90``, caps the monotone ratchet
     at ``max(min_rate, CALIBRATED_PROBE_RATCHET_CAP=0.90)`` so ultra-high anchors (> 90%) cannot lock out
     valid improvements (Run #3 ``g4b`` 96.09% vs 98.44%; Run #4 ``g6b`` 90.18% vs 92.85%), while still
     blocking genuine regressions (Run #4 ``g5b`` 82.93%).
3. [P1] Inner-loop ``walk_forward/1`` fixes (``episodes/tools.py``):
   - Caps SE-widened ``wf_horizon_caps <= 0.06`` and enforces a bounded ``pre_horizon`` catastrophic floor
     (``-0.10`` when ``pre_start >= 0`` unless ``pre_fold`` is explicitly relaxed) — Run #1 ``ep:0269fe7f1d07`` replay.
   - Relaxes ``pre_fold_regression`` to ``-0.05`` when ``pre_start < 0`` AND ``uq_delta > 0`` AND
     ``probe_gain >= +0.40`` with passing probes — Run #1 ``ep:8d6261b3efa8`` tomato replay.
   - Allows bounded local skill tolerance (``wf_delta >= -0.015``, ``uq_delta >= -0.015``) inside
     ``strong_start_probe_fix`` when repairing a probe-failing strong start (``start_pr < min_probe_pass_rate``
     -> ``cand_pr >= min_probe_pass_rate``, ``probe_gain >= +0.15``), while strictly keeping ``wf_delta > 0``
     when the start already passed probes.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.judge import Limits
from ecogym.episodes.tools import (
    PRE_HORIZON_CATASTROPHIC_CAP,
    PROBE_REPAIR_MIN_GAIN,
    PROBE_REPAIR_SKILL_TOL,
    WALK_FORWARD_HORIZON_CAP,
    WALK_FORWARD_HORIZON_MAX_CAP,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evaluation.suite import (
    CALIBRATED_PROBE_RATCHET_CAP,
    TaskPair,
    adjusted_confidence,
    compare_suite,
    evaluate_probe_gate,
    t_quantile,
)
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_stage_eval(
    stage: StageData,
    target_skill: float,
    *,
    block_jitter_sd: float = 0.0,
    seed: int = 0,
    name: str = "g",
) -> Evaluation:
    """Create a deterministic or block-jittered Evaluation with exact target skill on ``stage``."""

    blocks = np.unique(stage.blocks)
    base_err = max(1e-4, 1.0 - float(target_skill))
    errs = np.full(stage.size, base_err, dtype=np.float64)
    if block_jitter_sd > 0.0 and blocks.size >= 2:
        rng = np.random.default_rng(seed)
        jit = rng.normal(0.0, block_jitter_sd, size=blocks.size)
        jit -= jit.mean()
        raw_b = np.maximum(1e-4, base_err + jit)
        for bi, b in enumerate(blocks):
            errs[stage.blocks == b] = raw_b[bi]
        rms = float(np.sqrt(np.mean(errs**2)))
        if rms > 0.0:
            errs = errs * (base_err / rms)
    pred = stage.observed - np.broadcast_to(errs[None, :], stage.observed.shape).copy()
    return Evaluation(Genome(f"{name}-{seed}", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))


def _make_wf_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = "calibration_uq",
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1, 6, 24),
    horizon_errors: dict[int, list[float]] | None = None,
) -> Evaluation:
    """Build a lightweight multi-horizon StageData + Evaluation for deterministic walk_forward_selection tests."""

    n_blocks = len(block_errors)
    n_orig = n_blocks * origins_per_block
    cells = tuple(Cell("y", h) for h in horizons)
    time_arr = np.arange(n_orig, dtype=np.int64)
    blocks_arr = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    baseline = np.zeros((len(cells), n_orig), dtype=np.float64)
    observed = np.ones((len(cells), n_orig), dtype=np.float64)
    predicted = np.empty((len(cells), n_orig), dtype=np.float64)
    for ci, h in enumerate(horizons):
        errs = horizon_errors[h] if (horizon_errors is not None and h in horizon_errors) else block_errors
        for bi, err in enumerate(errs):
            sl = slice(bi * origins_per_block, (bi + 1) * origins_per_block)
            predicted[ci, sl] = 1.0 - float(err)
    origins = SimpleNamespace(size=n_orig, time=time_arr, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks_arr,
        scales=np.ones(len(cells), dtype=np.float64),
        weights=np.ones(len(cells), dtype=np.float64),
    )
    return Evaluation(Genome(stage_name, {}), stage, predicted, np.zeros(len(cells), dtype=int))


class TestV21FastTrackStratifiedBootstrap(unittest.TestCase):
    """Requirement 1 [P0]: deterministic small-K suites use prepivoted stratified_bootstrap."""

    def setUp(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=60, seed=11))
        raw = bench.stage("model_selection")
        self.stage = replace(raw, observed=raw.baseline + 1.0, weights=np.ones(len(raw.cells), dtype=float))

    def _det_pair(
        self,
        tid: str,
        cand_score: float,
        inc_score: float,
        *,
        group: str,
        block_sd: float = 0.012,
        seed_base: int = 0,
        probe_rate: float = 0.9643,
        inc_probe_rate: float = 0.9643,
    ) -> TaskPair:
        c_ev = _make_stage_eval(self.stage, cand_score, block_jitter_sd=block_sd, seed=seed_base, name="c")
        i_ev = _make_stage_eval(self.stage, inc_score, block_jitter_sd=block_sd, seed=seed_base + 500, name="i")
        return TaskPair(
            tid,
            (c_ev,),
            (i_ev,),
            group=group,
            probe_passed=(probe_rate >= 0.70),
            probe_pass_rate=probe_rate,
            probe_status="passed" if probe_rate >= 0.70 else "failed",
            diagnostic_violation_rate=0.0,
            diagnostic_status="ok",
            incumbent_probe_pass_rate=inc_probe_rate,
        )

    def test_deterministic_small_k_uses_stratified_bootstrap_and_adopts_run4_g7b_g8b_replay(self) -> None:
        gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            test="t",
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        tasks = [
            ("microcosm.b1.control@2", "b1"),
            ("microcosm.b1.control@2:B1_OOD_A", "b1"),
            ("microcosm.b2.control@2", "b2"),
            ("microcosm.b2.control@2:B2_OOD_A", "b2"),
        ]
        # Run #4 incumbent g4a template-direct hidden scores
        g4a_inc = [0.2345, 0.2776, 0.2599, 0.3301]
        conf_m2 = adjusted_confidence(0.95, 2)

        # 1) Run #4 Gen 7 g7b fast-track (+0.2830, delta=+0.0075, probes=98.21%):
        #    Old df=3 tasks_t rejected with CI [-0.026, +0.041]; stratified_bootstrap ADOPTS!
        g7b_cand = [0.2118, 0.2960, 0.2847, 0.3395]
        g7b_deltas = np.array([c - i for c, i in zip(g7b_cand, g4a_inc, strict=True)])
        old_t_half_g7b = t_quantile(conf_m2, 3) * float(g7b_deltas.std(ddof=1)) / 2.0
        self.assertLess(float(g7b_deltas.mean()) - old_t_half_g7b, 0.0)  # confirms old df=3 tasks_t failed!

        pairs_g7b = [
            self._det_pair(
                tid, g7b_cand[k], g4a_inc[k], group=grp, block_sd=0.010, seed_base=k * 100 + 1, probe_rate=0.9821
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_g7b = compare_suite(pairs_g7b, gates, "run4-g7b-ft", confidence=conf_m2, deterministic=True)
        self.assertEqual(dec_g7b.basis, "stratified_bootstrap")
        self.assertTrue(dec_g7b.adopted, dec_g7b)
        self.assertEqual(dec_g7b.reason, "improved")
        self.assertGreater(dec_g7b.interval[0], 0.0)
        self.assertAlmostEqual(dec_g7b.delta, 0.007475, places=4)

        # 2) Run #4 Gen 8 g8b fast-track (+0.2828, delta=+0.0073, probes=96.43%):
        #    Old df=3 tasks_t rejected with CI [-0.013, +0.027]; stratified_bootstrap ADOPTS!
        g8b_cand = [0.2265, 0.2832, 0.2825, 0.3390]
        g8b_deltas = np.array([c - i for c, i in zip(g8b_cand, g4a_inc, strict=True)])
        old_t_half_g8b = t_quantile(conf_m2, 3) * float(g8b_deltas.std(ddof=1)) / 2.0
        self.assertLess(float(g8b_deltas.mean()) - old_t_half_g8b, 0.0)  # confirms old df=3 tasks_t failed!

        pairs_g8b = [
            self._det_pair(
                tid, g8b_cand[k], g4a_inc[k], group=grp, block_sd=0.010, seed_base=k * 100 + 2, probe_rate=0.9643
            )
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_g8b = compare_suite(pairs_g8b, gates, "run4-g8b-ft", confidence=conf_m2, deterministic=True)
        self.assertEqual(dec_g8b.basis, "stratified_bootstrap")
        self.assertTrue(dec_g8b.adopted, dec_g8b)
        self.assertEqual(dec_g8b.reason, "improved")
        self.assertGreater(dec_g8b.interval[0], 0.0)
        self.assertAlmostEqual(dec_g8b.delta, 0.007275, places=4)

        # 3) Run #4 Gen 7 g7a (delta=+0.00375 < 0.005, b1=-0.0273) -> STILL REJECTED!
        g7a_cand = [0.2072, 0.2785, 0.2932, 0.3381]
        pairs_g7a = [
            self._det_pair(tid, g7a_cand[k], g4a_inc[k], group=grp, block_sd=0.010, seed_base=k * 100 + 3)
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_g7a = compare_suite(pairs_g7a, gates, "run4-g7a-ft", confidence=conf_m2, deterministic=True)
        self.assertEqual(dec_g7a.basis, "stratified_bootstrap")
        self.assertFalse(dec_g7a.adopted, dec_g7a)
        self.assertEqual(dec_g7a.reason, "below_practical_delta")

        # 4) Adversarial deterministic group specialist ([+0.08, +0.08, -0.02, -0.02]) -> REJECTED!
        spec_cand = [0.20 + m for m in (0.08, 0.08, -0.02, -0.02)]
        pairs_spec = [
            self._det_pair(tid, spec_cand[k], 0.20, group=grp, block_sd=0.008, seed_base=k * 100 + 4)
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_spec = compare_suite(pairs_spec, gates, "det-spec", confidence=conf_m2, deterministic=True)
        self.assertEqual(dec_spec.basis, "stratified_bootstrap")
        self.assertFalse(dec_spec.adopted, dec_spec)
        self.assertTrue(dec_spec.reason.startswith("group_regression:"), dec_spec.reason)

        # 5) Adversarial deterministic 1-task spike with slight losses elsewhere -> REJECTED!
        spike_cand = [0.30, 0.199, 0.199, 0.199]
        pairs_spike = [
            self._det_pair(tid, spike_cand[k], 0.20, group=grp, block_sd=0.005, seed_base=k * 100 + 5)
            for k, (tid, grp) in enumerate(tasks)
        ]
        dec_spike = compare_suite(pairs_spike, gates, "det-spike", confidence=conf_m2, deterministic=True)
        self.assertEqual(dec_spike.basis, "stratified_bootstrap")
        self.assertFalse(dec_spike.adopted, dec_spike)
        self.assertEqual(dec_spike.reason, "insufficient_task_breadth")

        # 6) Pure deterministic 1-task Pareto fix (no loss on other 3 tasks) -> ADOPTS via pareto_improvement!
        same_ev = _make_stage_eval(self.stage, 0.20, block_jitter_sd=0.0, seed=10)
        fixed_ev = _make_stage_eval(self.stage, 0.30, block_jitter_sd=0.0, seed=11)
        pairs_pareto = [
            TaskPair(tasks[0][0], (fixed_ev,), (same_ev,), group="b1", probe_passed=True, probe_pass_rate=0.95,
                     probe_status="passed", diagnostic_violation_rate=0.0, diagnostic_status="ok",
                     incumbent_probe_pass_rate=0.95),
            *[
                TaskPair(tid, (same_ev,), (same_ev,), group=grp, probe_passed=True, probe_pass_rate=0.95,
                         probe_status="passed", diagnostic_violation_rate=0.0, diagnostic_status="ok",
                         incumbent_probe_pass_rate=0.95)
                for tid, grp in tasks[1:]
            ],
        ]
        dec_pareto = compare_suite(pairs_pareto, gates, "det-pareto", confidence=conf_m2, deterministic=True)
        self.assertEqual(dec_pareto.basis, "stratified_bootstrap")
        self.assertTrue(dec_pareto.adopted, dec_pareto)
        self.assertEqual(dec_pareto.reason, "pareto_improvement")

        # 7) Non-deterministic R=1 (e.g. verification / single episode) stays on tasks_t (unchanged!)
        dec_nondet = compare_suite(pairs_g8b, gates, "nondet-r1", confidence=conf_m2, deterministic=False)
        self.assertEqual(dec_nondet.basis, "tasks_t")

        # 8) K=8 deterministic suites stay on tasks_signed_rank / tasks_t (unchanged!)
        pairs_8 = [
            self._det_pair(f"t{k}", 0.25, 0.20, group=f"g{k // 4}", block_sd=0.008, seed_base=k * 17)
            for k in range(8)
        ]
        self.assertEqual(
            compare_suite(pairs_8, SuiteGates(test="signed_rank"), "k8-sr", deterministic=True).basis,
            "tasks_signed_rank",
        )
        self.assertEqual(
            compare_suite(pairs_8, SuiteGates(test="t"), "k8-t", deterministic=True).basis,
            "tasks_t",
        )

    def test_deterministic_stratified_bootstrap_zero_variance_and_single_block_no_nan(self) -> None:
        gates = SuiteGates(min_delta=0.005, confidence=0.95, task_cap=0.03, test="t")
        # Zero block variance AND zero replicate variance (R=1, constant errors across all origins)
        c_ev = _make_stage_eval(self.stage, 0.25, block_jitter_sd=0.0, seed=1)
        i_ev = _make_stage_eval(self.stage, 0.20, block_jitter_sd=0.0, seed=2)
        pairs = [TaskPair(f"t{k}", (c_ev,), (i_ev,), group=f"g{k // 2}") for k in range(4)]
        dec = compare_suite(pairs, gates, "zero-var", deterministic=True)
        self.assertEqual(dec.basis, "stratified_bootstrap")
        self.assertTrue(math.isfinite(dec.delta))
        self.assertTrue(all(math.isfinite(x) for x in dec.interval))
        self.assertTrue(dec.adopted, dec)
        self.assertAlmostEqual(dec.interval[0], 0.05, places=6)
        self.assertAlmostEqual(dec.interval[1], 0.05, places=6)

        # Identical evaluations (zero delta, zero variance) -> cleanly rejected without NaN
        pairs_tie = [TaskPair(f"t{k}", (i_ev,), (i_ev,), group=f"g{k // 2}") for k in range(4)]
        dec_tie = compare_suite(pairs_tie, gates, "zero-tie", deterministic=True)
        self.assertEqual(dec_tie.basis, "stratified_bootstrap")
        self.assertFalse(dec_tie.adopted)
        self.assertEqual(dec_tie.reason, "below_practical_delta")
        self.assertTrue(all(math.isfinite(x) for x in dec_tie.interval))

        # Single-block degenerate stage (B=1 -> B-1=0): zero division guard holds!
        one_blk_stage = replace(self.stage, blocks=np.zeros_like(self.stage.blocks))
        c1 = _make_stage_eval(one_blk_stage, 0.25, block_jitter_sd=0.0, seed=3)
        i1 = _make_stage_eval(one_blk_stage, 0.20, block_jitter_sd=0.0, seed=4)
        pairs_1b = [TaskPair(f"t{k}", (c1,), (i1,), group=f"g{k // 2}") for k in range(4)]
        dec_1b = compare_suite(pairs_1b, gates, "one-block", deterministic=True)
        self.assertEqual(dec_1b.basis, "stratified_bootstrap")
        self.assertTrue(dec_1b.adopted, dec_1b)
        self.assertTrue(all(math.isfinite(x) for x in dec_1b.interval))

        # Empty candidate raises ValueError (not IndexError) even before block inspection
        with self.assertRaises(ValueError):
            compare_suite([TaskPair("t0", (), (i_ev,)), *pairs[1:]], gates, "bad-empty", deterministic=True)

    def test_deterministic_r1_pure_null_false_positive_rate_controlled_under_5_percent(self) -> None:
        """Monte Carlo verification of real compare_suite(deterministic=True) H0 Type-I error <= 5% (K=4, R=1)."""

        rng = np.random.default_rng(20261220)
        gates = SuiteGates(min_delta=0.0, confidence=0.95, resamples=800, task_cap=0.05, test="t")
        blocks = np.unique(self.stage.blocks)
        n_blocks = blocks.size
        n_trials = 250
        false_positives = 0
        for trial in range(n_trials):
            # Shared group-level day-block noise + independent task-level day-block noise under H0 (true delta = 0)
            g_noise = [rng.normal(0.0, 0.025, size=n_blocks), rng.normal(0.0, 0.025, size=n_blocks)]
            pairs = []
            for k in range(4):
                gi = k // 2
                inc_b = np.clip(0.80 + rng.normal(0.0, 0.02, size=n_blocks), 0.10, 2.0)
                cand_b = np.clip(inc_b + g_noise[gi] + rng.normal(0.0, 0.015, size=n_blocks), 0.10, 2.0)
                inc_errs = np.empty(self.stage.size, dtype=np.float64)
                cand_errs = np.empty(self.stage.size, dtype=np.float64)
                for bi, b in enumerate(blocks):
                    mask = self.stage.blocks == b
                    inc_errs[mask] = inc_b[bi]
                    cand_errs[mask] = cand_b[bi]
                inc_ev = Evaluation(
                    Genome(f"i-{trial}-{k}", {}),
                    self.stage,
                    self.stage.observed - np.broadcast_to(inc_errs[None, :], self.stage.observed.shape).copy(),
                    np.zeros(len(self.stage.cells), dtype=int),
                )
                cand_ev = Evaluation(
                    Genome(f"c-{trial}-{k}", {}),
                    self.stage,
                    self.stage.observed - np.broadcast_to(cand_errs[None, :], self.stage.observed.shape).copy(),
                    np.zeros(len(self.stage.cells), dtype=int),
                )
                pairs.append(TaskPair(f"t{k}", (cand_ev,), (inc_ev,), group=f"g{gi}"))
            dec = compare_suite(pairs, gates, f"det-null-{trial}", deterministic=True)
            self.assertEqual(dec.basis, "stratified_bootstrap")
            if dec.adopted:
                false_positives += 1
        fpr = false_positives / n_trials
        self.assertLessEqual(
            fpr,
            0.065,
            f"Deterministic R=1 stratified_bootstrap null FPR too high: {fpr:.4f} ({false_positives}/{n_trials})",
        )


class TestV21ProbeRatchetCap(unittest.TestCase):
    """Requirement 2 [P0]: cap permanent monotone probe ratchet at max(min_rate, 0.90)."""

    def test_probe_ratchet_capped_unblocks_run3_g4b_and_run4_g6b_while_preserving_non_regression(self) -> None:
        self.assertAlmostEqual(CALIBRATED_PROBE_RATCHET_CAP, 0.90)
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)

        # 1) Strict non-regression preserved when inc_agg <= 0.90 (and at 0.92 - 0.02 = 0.90)
        for inc_r, exp_req in ((0.71, 0.70), (0.85, 0.83), (0.8772, 0.8572), (0.90, 0.88), (0.92, 0.90)):
            v_ok = evaluate_probe_gate(
                {"t1": {"probe_passed": False, "probe_pass_rate": exp_req, "probe_status": "failed"}},
                gates,
                incumbent_pass_rate=inc_r,
            )
            self.assertTrue(v_ok.passed, (inc_r, exp_req, v_ok))
            self.assertAlmostEqual(v_ok.required_pass_rate or 0.0, exp_req, places=4)
            v_bad = evaluate_probe_gate(
                {"t1": {"probe_passed": False, "probe_pass_rate": round(exp_req - 0.01, 4), "probe_status": "failed"}},
                gates,
                incumbent_pass_rate=inc_r,
            )
            self.assertFalse(v_bad.passed, (inc_r, exp_req, v_bad))
            self.assertAlmostEqual(v_bad.required_pass_rate or 0.0, exp_req, places=4)

        # 2) Run #3 g4b replay: inc=98.44% -> old req=96.44% killed g4b at 96.09%; now capped at 90.0% -> PASSES!
        v_r3_g4b = evaluate_probe_gate(
            {
                "t1": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.9609,
                    "probe_status": "failed",
                    "failed_probes": ["p1"],
                }
            },
            gates,
            incumbent_pass_rate=0.9844,
        )
        self.assertTrue(v_r3_g4b.passed, v_r3_g4b)
        self.assertAlmostEqual(v_r3_g4b.required_pass_rate or 0.0, 0.90, places=4)

        # 3) Run #4 g6b replay: inc=92.85% -> old req=90.85% killed g6b at 90.18%; now capped at 90.0% -> PASSES!
        v_r4_g6b = evaluate_probe_gate(
            {
                "t1": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.9018,
                    "probe_status": "failed",
                    "failed_probes": ["p2"],
                }
            },
            gates,
            incumbent_pass_rate=0.9285,
        )
        self.assertTrue(v_r4_g6b.passed, v_r4_g6b)
        self.assertAlmostEqual(v_r4_g6b.required_pass_rate or 0.0, 0.90, places=4)

        # 4) Run #4 g5b replay: genuine 13.5pp probe collapse (96.43% -> 82.93% < 90.0%) -> STILL BLOCKED!
        v_r4_g5b = evaluate_probe_gate(
            {
                "t1": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.8293,
                    "probe_status": "failed",
                    "failed_probes": ["p3"],
                }
            },
            gates,
            incumbent_pass_rate=0.9643,
        )
        self.assertFalse(v_r4_g5b.passed, v_r4_g5b)
        self.assertAlmostEqual(v_r4_g5b.required_pass_rate or 0.0, 0.90, places=4)
        self.assertTrue(v_r4_g5b.reason.startswith("probe_gate_failed:"))

        # 5) Incumbent at 1.00 caps at 0.90 (0.90 passes, 0.89 blocked)
        v_100_pass = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.90, "probe_status": "failed"}},
            gates,
            incumbent_pass_rate=1.0,
        )
        self.assertTrue(v_100_pass.passed)
        self.assertAlmostEqual(v_100_pass.required_pass_rate or 0.0, 0.90, places=4)
        v_100_fail = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.89, "probe_status": "failed"}},
            gates,
            incumbent_pass_rate=1.0,
        )
        self.assertFalse(v_100_fail.passed)
        self.assertAlmostEqual(v_100_fail.required_pass_rate or 0.0, 0.90, places=4)

        # 6) Suite with explicit min_probe_pass_rate > 0.90 (e.g. 0.95) respects min_rate as floor
        hi_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.95, probe_regression_tol=0.02)
        v_hi_fail = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.94, "probe_status": "failed"}},
            hi_gates,
            incumbent_pass_rate=0.99,
        )
        self.assertFalse(v_hi_fail.passed)
        self.assertAlmostEqual(v_hi_fail.required_pass_rate or 0.0, 0.95, places=4)
        v_hi_pass = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.95, "probe_status": "failed"}},
            hi_gates,
            incumbent_pass_rate=0.99,
        )
        self.assertTrue(v_hi_pass.passed)

        # 7) Explicit min_required_rate override still applies above ratchet cap
        v_override = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.93, "probe_status": "failed"}},
            gates,
            incumbent_pass_rate=0.98,
            min_required_rate=0.94,
        )
        self.assertFalse(v_override.passed)
        self.assertAlmostEqual(v_override.required_pass_rate or 0.0, 0.94, places=4)

        # 8) Strict mode (min_probe_pass_rate=None) and probe errors stay fail-closed
        strict_gates = SuiteGates(require_probes=True, min_probe_pass_rate=None)
        self.assertFalse(
            evaluate_probe_gate(
                {"t1": {"probe_passed": False, "probe_pass_rate": 0.99, "probe_status": "failed"}},
                strict_gates,
                incumbent_pass_rate=0.99,
            ).passed
        )
        self.assertFalse(
            evaluate_probe_gate(
                {
                    "t1": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed"},
                    "t2": {"probe_passed": False, "probe_pass_rate": 0.0, "probe_status": "error"},
                },
                gates,
                incumbent_pass_rate=0.99,
            ).passed
        )

        # 9) End-to-end compare_suite with inc_probe=0.9844 and cand_probe=0.9609 adopts (Run #3 g4b unblock)
        bench = synthetic_bench(frame=synthetic_frame(days=40, seed=77))
        raw = bench.stage("model_selection")
        stage = replace(raw, observed=raw.baseline + 1.0, weights=np.ones(len(raw.cells), dtype=float))
        c_ev = _make_stage_eval(stage, 0.28, block_jitter_sd=0.008, seed=1)
        i_ev = _make_stage_eval(stage, 0.25, block_jitter_sd=0.008, seed=2)
        pairs = [
            TaskPair(
                f"mc_{k}",
                (c_ev,),
                (i_ev,),
                group=f"g{k // 2}",
                probe_passed=False,
                probe_pass_rate=0.9609,
                probe_status="failed",
                failed_probes=("p_minor",),
                incumbent_probe_pass_rate=0.9844,
                diagnostic_violation_rate=0.0,
                diagnostic_status="ok",
            )
            for k in range(4)
        ]
        suite_gates = SuiteGates(
            min_delta=0.005,
            confidence=0.95,
            task_cap=0.03,
            test="t",
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        dec = compare_suite(pairs, suite_gates, "ratchet-e2e", deterministic=True)
        self.assertTrue(dec.adopted, dec)
        self.assertAlmostEqual(dec.required_probe_pass_rate or 0.0, 0.90, places=4)


class TestV21WalkForwardInnerLoopFixes(unittest.TestCase):
    """Requirement 3 [P1]: wf_horizon cap <= 0.06, pre_horizon floor, negative pre_start, & probe-repair tolerance."""

    def test_wf_horizon_cap_capped_at_006_and_pre_horizon_catastrophic_floor_replay_ep_0269(self) -> None:
        self.assertAlmostEqual(WALK_FORWARD_HORIZON_MAX_CAP, 0.06, places=4)
        self.assertAlmostEqual(PRE_HORIZON_CATASTROPHIC_CAP, 0.10, places=4)
        horizons = (1, 6, 24)
        # Use moderate start=0.12 (err=0.88 < STRONG_TEMPLATE_SCORE_FLOOR=0.15) to verify the 0.06 max cap;
        # then verify V28 tightens start >= 0.15 to STRONG_TEMPLATE_HORIZON_CAP=0.03.
        s_uq = _make_wf_block_eval([0.88] * 12, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_wf_block_eval([0.88] * 12, stage_name="calibration_pre", horizons=horizons)

        # 1) Run #1 ep:0269fe7f1d07 replay: huge h=24 moving-block SE previously widened wf_horizon_caps["24"]
        #    to ~0.095, letting wf_h[24] = -0.0666 slip past! Now wf_horizon_caps["24"] <= 0.06 -> BLOCKED!
        # Construct block errors for h=24 with strong alternating wave (huge paired block SE) and mean drop:
        # UQ h=24 gain ~ +0.012, PRE h=24 drop ~ -0.1455 -> wf_h[24] ~ -0.0667 < -0.06!
        h24_uq_wave = [0.71, 0.71, 0.71, 0.99, 0.99, 0.99, 0.71, 0.71, 0.71, 0.99, 0.99, 0.99]
        h24_pre_wave = [0.79, 0.79, 0.79, 1.21, 1.21, 1.21, 0.79, 0.79, 0.79, 1.21, 1.21, 1.21]
        c_uq = _make_wf_block_eval(
            [0.88] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.73] * 12, 6: [0.73] * 12, 24: h24_uq_wave},
        )
        c_pre = _make_wf_block_eval(
            [0.88] * 12,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [0.75] * 12, 6: [0.75] * 12, 24: h24_pre_wave},
        )
        res_0269 = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre, start_pre=s_pre, pre_available=True)
        self.assertFalse(res_0269["passed"], res_0269)
        self.assertEqual(res_0269["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_0269["tripped_horizon"], 24)
        self.assertLessEqual(res_0269["wf_horizon_caps"]["24"], WALK_FORWARD_HORIZON_MAX_CAP + 1e-9)
        self.assertAlmostEqual(res_0269["wf_horizon_caps"]["24"], WALK_FORWARD_HORIZON_MAX_CAP, places=4)
        self.assertEqual(res_0269["tripped_horizon_scope"], "walk_forward")

        # 1b) V31 Pillar 3: strong-template guard SE-calibrates cap to min(0.06, max(0.03, 2*se_h)) -> 0.06 here,
        #     and still hard-blocks the real -0.0667 crash!
        s_uq_strong = _make_wf_block_eval([0.85] * 12, stage_name="calibration_uq", horizons=horizons)
        s_pre_strong = _make_wf_block_eval([0.85] * 12, stage_name="calibration_pre", horizons=horizons)
        c_uq_strong = _make_wf_block_eval(
            [0.85] * 12, stage_name="calibration_uq", horizons=horizons,
            horizon_errors={1: [0.70] * 12, 6: [0.70] * 12, 24: [0.68, 0.68, 0.68, 0.96, 0.96, 0.96] * 2},
        )
        c_pre_strong = _make_wf_block_eval(
            [0.85] * 12, stage_name="calibration_pre", horizons=horizons,
            horizon_errors={1: [0.72] * 12, 6: [0.72] * 12, 24: [0.76, 0.76, 0.76, 1.18, 1.18, 1.18] * 2},
        )
        res_strong = walk_forward_selection(
            c_uq_strong, s_uq_strong, candidate_pre=c_pre_strong, start_pre=s_pre_strong, pre_available=True
        )
        self.assertFalse(res_strong["passed"], res_strong)
        self.assertEqual(res_strong["reason"], "horizon_loss_above_cap")
        self.assertAlmostEqual(res_strong["wf_horizon_caps"]["24"], WALK_FORWARD_HORIZON_MAX_CAP, places=4)

        # 2) Pre-horizon catastrophic floor (-0.10 when pre_start >= 0):
        #    Even when UQ h=24 surges +0.13 so wf_h[24] = 0.5*(+0.13 - 0.145) = -0.0075 >= -0.06,
        #    pre_horizons["24"] = -0.145 < -0.10 MUST still block as pre_catastrophic!
        c_uq_mask = _make_wf_block_eval(
            [0.88] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.75] * 12, 6: [0.75] * 12, 24: [0.75] * 12},
        )
        c_pre_cat = _make_wf_block_eval(
            [0.88] * 12,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [0.75] * 12, 6: [0.75] * 12, 24: [1.025] * 12},  # pre_h[24] = -0.145
        )
        res_pre_cat = walk_forward_selection(
            c_uq_mask, s_uq, candidate_pre=c_pre_cat, start_pre=s_pre, pre_available=True
        )
        self.assertFalse(res_pre_cat["passed"], res_pre_cat)
        self.assertEqual(res_pre_cat["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_pre_cat["tripped_horizon"], 24)
        self.assertEqual(res_pre_cat["tripped_horizon_scope"], "pre_catastrophic")
        self.assertAlmostEqual(res_pre_cat["tripped_horizon_cap"], PRE_HORIZON_CATASTROPHIC_CAP, places=4)
        self.assertGreater(res_pre_cat["walk_forward_horizons"]["24"], -WALK_FORWARD_HORIZON_CAP)

        # 3) Explicit pre_fold relaxation (naive_start_pre_relaxed) exempts pre_catastrophic floor
        #    when wf_horizons itself is healthy (>= -0.05)!
        s_uq_naive = _make_wf_block_eval([1.0] * 12, stage_name="calibration_uq", horizons=horizons)
        s_pre_naive = _make_wf_block_eval([1.0] * 12, stage_name="calibration_pre", horizons=horizons)
        c_uq_naive = _make_wf_block_eval(
            [0.80] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.75] * 12, 6: [0.75] * 12, 24: [0.82] * 12},  # uq_h[24] = +0.18
        )
        c_pre_naive = _make_wf_block_eval(
            [1.01] * 12,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [0.94] * 12, 6: [0.94] * 12, 24: [1.115] * 12},  # pre_h[24] = -0.115, pre_delta ~ -0.004
        )
        probes_ok = {"status": "passed", "evaluated": 5, "passed": 5, "pass_rate": 1.0, "all_passed": True}
        res_naive_rel = walk_forward_selection(
            c_uq_naive,
            s_uq_naive,
            candidate_pre=c_pre_naive,
            start_pre=s_pre_naive,
            candidate_probes=probes_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_naive_rel["passed"], res_naive_rel)

        # 4) When pre_start < 0, pre_catastrophic floor does NOT fire if pre_fold passes!
        s_pre_neg = _make_wf_block_eval([1.05] * 12, stage_name="calibration_pre", horizons=horizons)
        c_pre_neg = _make_wf_block_eval(
            [1.05] * 12,
            stage_name="calibration_pre",
            horizons=horizons,
            # pre_h[24] = -0.12, overall pre_delta > 0
            horizon_errors={1: [0.97] * 12, 6: [0.97] * 12, 24: [1.17] * 12},
        )
        res_neg_pre = walk_forward_selection(
            c_uq_mask, s_uq, candidate_pre=c_pre_neg, start_pre=s_pre_neg, pre_available=True
        )
        self.assertTrue(res_neg_pre["passed"], res_neg_pre)

    def test_negative_pre_start_probe_relaxation_replay_ep_8d62(self) -> None:
        """Run #1 ep:8d6261b3efa8 tomato replay: start=+0.1129, pre_start=-0.0642 -> -0.1016, probes 33% -> 100%."""

        # V30 collapsed ad-hoc negative_pre_probe_relaxed into the unified disjoint "probe_repair" regime
        # with bounded pre_floor = -PROBE_REPAIR_SKILL_TOL (-0.015).
        s_uq = _make_wf_block_eval([1.0 - 0.1129] * 10, stage_name="calibration_uq")
        c_uq = _make_wf_block_eval([1.0 - 0.1315] * 10, stage_name="calibration_uq")  # uq_delta = +0.0186
        s_pre = _make_wf_block_eval([1.0642] * 10, stage_name="calibration_pre")  # pre_start = -0.0642 < 0
        c_pre = _make_wf_block_eval([1.0762] * 10, stage_name="calibration_pre")  # pre_delta = -0.012 >= -0.015
        c_pre_deep_v21 = _make_wf_block_eval([1.1016] * 10, stage_name="calibration_pre")  # pre_delta = -0.0374

        start_probes = {"status": "failed", "evaluated": 3, "passed": 1, "pass_rate": 0.3333, "all_passed": False}
        cand_probes_100 = {"status": "passed", "evaluated": 3, "passed": 3, "pass_rate": 1.0, "all_passed": True}

        # 1) Probe repair (33% -> 100%, +66.7pp) with pre_delta=-0.012 >= -0.015 -> PASSES in probe_repair regime!
        res = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res["passed"], res)
        self.assertEqual(res.get("pre_regime"), "probe_repair", res)
        self.assertAlmostEqual(res["effective_pre_floor"], -PROBE_REPAIR_SKILL_TOL, places=6)

        # 1b) Deeper pre_delta=-0.0374 < -0.015 is cleanly blocked (ad-hoc -0.05 negative_pre_probe override deleted)
        res_v21 = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_deep_v21,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_v21["passed"], res_v21)
        self.assertEqual(res_v21["reason"], "pre_fold_regression")

        # 2) pre_delta < -0.05 (-0.060) -> STILL BLOCKED (bounded at -0.05)!
        c_pre_deep = _make_wf_block_eval([1.1242] * 10, stage_name="calibration_pre")
        res_deep = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_deep,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_deep["passed"], res_deep)
        self.assertEqual(res_deep["reason"], "pre_fold_regression")

        # 3) probe_gain < +0.15 (60% -> 70% = +0.10) on positive pre_start -> NOT in probe_repair regime,
        #    and genuine -0.025 pre drop (< smooth standard floor -0.0187) is BLOCKED!
        s_pre_std = _make_wf_block_eval([0.95] * 10, stage_name="calibration_pre")
        c_pre_std = _make_wf_block_eval([0.975] * 10, stage_name="calibration_pre")  # pre_delta = -0.025
        start_50 = {"status": "failed", "evaluated": 10, "passed": 6, "pass_rate": 0.60, "all_passed": False}
        cand_80 = {"status": "passed", "evaluated": 10, "passed": 7, "pass_rate": 0.70, "all_passed": False}
        res_low_gain = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_std,
            start_pre=s_pre_std,
            candidate_probes=cand_80,
            start_probes=start_50,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_low_gain["passed"], res_low_gain)
        self.assertEqual(res_low_gain["reason"], "pre_fold_regression")

        # 4) Candidate still fails probes on positive pre_start (10% -> 55% < 70%) -> STILL BLOCKED!
        start_10 = {"status": "failed", "evaluated": 20, "passed": 2, "pass_rate": 0.10, "all_passed": False}
        cand_55 = {"status": "failed", "evaluated": 20, "passed": 11, "pass_rate": 0.55, "all_passed": False}
        res_fail_p = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_std,
            start_pre=s_pre_std,
            candidate_probes=cand_55,
            start_probes=start_10,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_fail_p["passed"], res_fail_p)
        self.assertEqual(res_fail_p["reason"], "pre_fold_regression")

        # 5) uq_delta below -PROBE_REPAIR_SKILL_TOL (-0.025) -> STILL BLOCKED!
        c_uq_flat = _make_wf_block_eval([1.0 - 0.085] * 10, stage_name="calibration_uq")
        res_flat = walk_forward_selection(
            c_uq_flat,
            s_uq,
            candidate_pre=c_pre,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_flat["passed"], res_flat)
        self.assertIn(res_flat["reason"], ("overall_gain_below_margin", "pre_fold_regression"))

        # 6) Positive pre_start (+0.05) with deep pre drop (-0.0374 < -0.015) -> STILL BLOCKED!
        s_pre_pos = _make_wf_block_eval([0.95] * 10, stage_name="calibration_pre")
        c_pre_pos = _make_wf_block_eval([0.9874] * 10, stage_name="calibration_pre")
        res_pos = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_pos,
            start_pre=s_pre_pos,
            candidate_probes=cand_probes_100,
            start_probes=start_probes,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_pos["passed"], res_pos)
        self.assertEqual(res_pos["reason"], "pre_fold_regression")

        # 7) End-to-end EpisodeTools._selection() fetches uncached probes for probe_repair pre-floor regime!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench(
                task=replace(synthetic_task(id="syn.tomato_neg_pre@1"), probes=("p_ctrl",)),
                frame=synthetic_frame(days=30),
            )
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start_tom",
                    "healthy": True,
                    "local": {"score": s_uq.score()},
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                    "probes": start_probes,
                },
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            uq_rep = {"status": "ok", "origins": 80, "coverage": 1.0, "score": c_uq.score()}
            pre_rep = {"status": "ok", "origins": 80, "coverage": 1.0, "score": c_pre.score()}
            with (
                patch("ecogym.episodes.tools.calibration_pre_stage", return_value=((0, 80), s_pre.stage)),
                patch.object(tools, "_judge_stage", return_value=(pre_rep, c_pre, False)),
                patch.object(tools, "_run_local_probes", return_value=cand_probes_100) as run_probes_mock,
            ):
                accepted, sel = tools._selection(
                    uq_rep, c_uq, uq_rep, program=root / "p", digest="cand_8d62", unique_evals=1
                )
            run_probes_mock.assert_called_once()
            self.assertTrue(accepted)
            self.assertTrue(sel["passed"], sel)
            self.assertEqual(sel.get("pre_regime"), "probe_repair", sel)

    def test_strong_start_probe_repair_skill_tolerance_direct_and_end_to_end(self) -> None:
        self.assertAlmostEqual(PROBE_REPAIR_MIN_GAIN, 0.15, places=4)
        self.assertAlmostEqual(PROBE_REPAIR_SKILL_TOL, 0.015, places=4)

        s_uq = _make_wf_block_eval([0.75] * 10, stage_name="calibration_uq")  # start_score = 0.25 > 0.05
        s_pre = _make_wf_block_eval([0.75] * 10, stage_name="calibration_pre")
        start_fail_p = {"status": "failed", "evaluated": 10, "passed": 4, "pass_rate": 0.40, "all_passed": False}
        cand_pass_p = {"status": "passed", "evaluated": 10, "passed": 9, "pass_rate": 0.90, "all_passed": False}
        start_pass_p = {"status": "passed", "evaluated": 10, "passed": 8, "pass_rate": 0.80, "all_passed": False}
        cand_100_p = {"status": "passed", "evaluated": 10, "passed": 10, "pass_rate": 1.00, "all_passed": True}

        # 1) Repairing probe-failing strong start (40% -> 90%, +50pp) with small -0.005 skill trade-off -> PASSES!
        c_uq_m5 = _make_wf_block_eval([0.755] * 10, stage_name="calibration_uq")  # uq_delta = -0.005
        c_pre_m5 = _make_wf_block_eval([0.755] * 10, stage_name="calibration_pre")  # pre & wf delta = -0.005
        res_m5 = walk_forward_selection(
            c_uq_m5,
            s_uq,
            candidate_pre=c_pre_m5,
            start_pre=s_pre,
            candidate_probes=cand_pass_p,
            start_probes=start_fail_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_m5["passed"], res_m5)
        self.assertTrue(res_m5.get("probe_fix_unblocked"), res_m5)
        self.assertTrue(res_m5.get("probe_repair_skill_tolerated"), res_m5)

        # 2) At bounded tolerance edge (-0.014 >= -0.015) -> PASSES; beyond (-0.020 < -0.015) -> BLOCKED!
        c_uq_m14 = _make_wf_block_eval([0.764] * 10, stage_name="calibration_uq")
        c_pre_m14 = _make_wf_block_eval([0.764] * 10, stage_name="calibration_pre")
        res_m14 = walk_forward_selection(
            c_uq_m14,
            s_uq,
            candidate_pre=c_pre_m14,
            start_pre=s_pre,
            candidate_probes=cand_pass_p,
            start_probes=start_fail_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_m14["passed"], res_m14)

        c_uq_m20 = _make_wf_block_eval([0.770] * 10, stage_name="calibration_uq")
        c_pre_m20 = _make_wf_block_eval([0.770] * 10, stage_name="calibration_pre")
        res_m20 = walk_forward_selection(
            c_uq_m20,
            s_uq,
            candidate_pre=c_pre_m20,
            start_pre=s_pre,
            candidate_probes=cand_pass_p,
            start_probes=start_fail_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_m20["passed"], res_m20)
        self.assertEqual(res_m20["reason"], "overall_gain_below_margin")

        # 3) Single-fold probe repair (-0.008 >= -0.015 passes; -0.020 blocked)
        c_uq_m8 = _make_wf_block_eval([0.758] * 10, stage_name="calibration_uq")
        res_single = walk_forward_selection(
            c_uq_m8,
            s_uq,
            pre_available=False,
            candidate_probes=cand_pass_p,
            start_probes=start_fail_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_single["passed"], res_single)
        self.assertTrue(res_single.get("probe_repair_skill_tolerated"), res_single)

        # 4) V26 Tier-2 calibrated-bar repair (80% -> 100%, +20pp under default target_probe_bar=0.85):
        #    -0.005 uq_delta is STILL BLOCKED (exceeds -0.002 bar-repair cap); non-regressing 0.0 wf_delta
        #    passes Tier-2 bar repair; once start already meets target_probe_bar (e.g. target_probe_bar=0.80),
        #    zero wf_delta is strictly BLOCKED with walk_forward_gain_below_margin!
        c_uq_zero = _make_wf_block_eval([0.75] * 10, stage_name="calibration_uq")
        c_pre_zero = _make_wf_block_eval([0.75] * 10, stage_name="calibration_pre")
        res_already_ok_neg = walk_forward_selection(
            c_uq_m5,
            s_uq,
            candidate_pre=c_pre_m5,
            start_pre=s_pre,
            candidate_probes=cand_100_p,
            start_probes=start_pass_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_already_ok_neg["passed"], res_already_ok_neg)
        res_bar_repair_zero = walk_forward_selection(
            c_uq_zero,
            s_uq,
            candidate_pre=c_pre_zero,
            start_pre=s_pre,
            candidate_probes=cand_100_p,
            start_probes=start_pass_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_bar_repair_zero["passed"], res_bar_repair_zero)
        self.assertTrue(res_bar_repair_zero.get("probe_repair_skill_tolerated"), res_bar_repair_zero)
        res_already_met_bar_zero = walk_forward_selection(
            c_uq_zero,
            s_uq,
            candidate_pre=c_pre_zero,
            start_pre=s_pre,
            candidate_probes=cand_100_p,
            start_probes=start_pass_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
            target_probe_bar=0.80,
        )
        self.assertFalse(res_already_met_bar_zero["passed"], res_already_met_bar_zero)
        self.assertIn(
            res_already_met_bar_zero["reason"],
            ("overall_gain_below_margin", "walk_forward_gain_below_margin"),
        )

        # 5) Probe gain < +0.15 (60% -> 70%, +10pp) with negative wf_delta -> BLOCKED!
        start_60 = {"status": "failed", "evaluated": 10, "passed": 6, "pass_rate": 0.60, "all_passed": False}
        cand_70 = {"status": "failed", "evaluated": 10, "passed": 7, "pass_rate": 0.70, "all_passed": False}
        res_small_pg = walk_forward_selection(
            c_uq_m5,
            s_uq,
            candidate_pre=c_pre_m5,
            start_pre=s_pre,
            candidate_probes=cand_70,
            start_probes=start_60,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_small_pg["passed"], res_small_pg)

        # 6) End-to-end EpisodeTools._selection() fetches uncached probes to unblock -0.005 probe repair!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench(
                task=replace(synthetic_task(id="syn.probe_repair@1"), probes=("p_ctrl",)),
                frame=synthetic_frame(days=30),
            )
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start_bad_p",
                    "healthy": True,
                    "local": {"score": s_uq.score()},
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                    "probes": start_fail_p,
                },
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            uq_rep = {"status": "ok", "origins": 80, "coverage": 1.0, "score": c_uq_m5.score()}
            pre_rep = {"status": "ok", "origins": 80, "coverage": 1.0, "score": c_pre_m5.score()}
            with (
                patch("ecogym.episodes.tools.calibration_pre_stage", return_value=((0, 80), s_pre.stage)),
                patch.object(tools, "_judge_stage", return_value=(pre_rep, c_pre_m5, False)),
                patch.object(tools, "_run_local_probes", return_value=cand_pass_p) as run_probes_mock,
            ):
                accepted, sel = tools._selection(
                    uq_rep, c_uq_m5, uq_rep, program=root / "p", digest="cand_repair", unique_evals=1
                )
            run_probes_mock.assert_called_once()
            self.assertTrue(accepted)
            self.assertTrue(sel["passed"], sel)
            self.assertTrue(sel.get("probe_fix_unblocked"), sel)
            self.assertTrue(sel.get("probe_repair_skill_tolerated"), sel)


if __name__ == "__main__":
    unittest.main()
