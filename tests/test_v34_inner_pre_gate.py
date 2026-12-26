"""V34 Cluster 2 regression tests: inner-loop pre_fold & strong_template_guard calibration.

Covers all three structural fixes in ``src/ecogym/episodes/tools.py``:
1. Eliminating the 50x discontinuous ``strong_template_guard`` ``pre_floor`` cliff:
   - Genuine template strength requirement (``start_score >= 0.15`` AND no severely negative
     horizon on the start template; no ``start_score > 0.05`` + ``probe >= 0.90`` cliff).
   - Smooth monotonic transition across ``(0.05, 0.15)`` and statistically calibrated one-sided
     tolerance ``-min(0.05, max(0.015, 1.65 * se_pre))`` when ``wf_delta >= 0``.
   - Exact replay of ``ep:1dc62d10`` (GH1 DeepGreens: ``start=0.1312, uq=+0.1733 (+0.0421),
     wf=+0.0159, pre_delta=-0.0103, 5/5 probes``) plus negative overfitting tests.
2. Effective-unit guard against structurally degenerate chronological ``pre_fold``:
   - Microcosm B1 replay (``~1-2`` active inoculated wells per species in ``calibration_pre`` and
     ``~2`` in its fit prefix) plus real-data verification and negative collapse tests.
3. Unblocking ``strong_start_probe_fix`` on active-control compliance repairs:
   - Exact replay of ``ep:475aa7519d36`` (``12/14 -> 14/14`` active-control probes,
     ``uq_delta=+0.0027 > 0``, marginal/degenerate ``pre_fold`` noise) direct AND end-to-end
     through ``EpisodeTools.submit()`` returning ``replaces_start=True``, plus negative tests.
"""

from __future__ import annotations

import itertools
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import ecogym.episodes.tools as tools_mod
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits, calibration_pre_stage
from ecogym.episodes.tools import (
    PRE_DEGENERATE_MIN_TARGET_UNITS,
    PRE_DEGENERATE_WEIGHT_CAP,
    PRE_NEFF_FLOOR_CAP,
    STRONG_PRE_MAX_CAP,
    STRONG_PRE_MIN_TOL,
    STRONG_PRE_SE_Z,
    STRONG_TEMPLATE_HORIZON_MIN_FLOOR,
    STRONG_TEMPLATE_SCORE_FLOOR,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    _assess_pre_fold_degeneracy,
    paired_block_se_stats,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from tests.ecogym.helpers import synthetic_bench, synthetic_frame


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = LOCAL_STAGE,
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
    targets: tuple[str, ...] = ("signal_a",),
    horizon_errors: dict[int, list[float]] | None = None,
) -> Evaluation:
    """Build a synthetic continuous-series Evaluation whose per-cell RMSE skill equals ``1.0 - rmse``."""

    n_blocks = len(block_errors)
    n_orig = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_orig, dtype=np.int64)
    cells = tuple(Cell(t, h) for t in targets for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_orig), dtype=np.float64)
    observed = np.ones((n_cells, n_orig), dtype=np.float64)
    rows: list[np.ndarray] = []
    for _t in targets:
        for h in horizons:
            errs = horizon_errors[h] if (horizon_errors is not None and h in horizon_errors) else block_errors
            err_arr = np.repeat(np.asarray(errs, dtype=np.float64), origins_per_block)
            rows.append(observed[0] - err_arr)
    predicted = np.vstack(rows)
    origins = SimpleNamespace(size=n_orig, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.ones(n_cells, dtype=np.float64),
    )
    return Evaluation(Genome("v34-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_microcosm_segmented_eval(
    *,
    stage_name: str,
    well_errors_by_target: dict[str, list[float | None]],
    fit_prefix_active_wells_by_target: dict[str, int] | None = None,
    origins_per_well: int = 8,
    horizons: tuple[int, ...] = (1, 2, 3),
) -> Evaluation:
    """Build a segmented-panel Evaluation modeling Microcosm wells (``None`` = uninoculated zero well)."""

    targets = tuple(well_errors_by_target.keys())
    n_wells = len(next(iter(well_errors_by_target.values())))
    n_orig = n_wells * origins_per_well
    cells = tuple(Cell(t, h) for t in targets for h in horizons)
    n_cells = len(cells)

    # 2 day-blocks per well (4 origins/block), matching Microcosm block_steps=4 over 8 active origins/well
    blocks = np.repeat(np.arange(n_wells * 2, dtype=np.int64), origins_per_well // 2)
    pre_seg_ids = np.repeat(np.arange(100, 100 + n_wells, dtype=np.int64), origins_per_well)

    # Build a synthetic Frame with fit_prefix wells followed by pre_stage wells so fit_prefix_units works too
    pf_wells = max(fit_prefix_active_wells_by_target.values(), default=0) if fit_prefix_active_wells_by_target else 0
    pf_rows = pf_wells * origins_per_well
    total_rows = pf_rows + n_orig
    frame_episode = np.zeros(total_rows, dtype=np.int64)
    frame_time = np.arange(total_rows, dtype=np.int64)
    pf_seg_ids = (
        np.repeat(np.arange(pf_wells, dtype=np.int64), origins_per_well)
        if pf_wells > 0
        else np.empty(0, dtype=np.int64)
    )
    frame_seg = np.concatenate([pf_seg_ids, pre_seg_ids])
    frame_cols: dict[str, np.ndarray] = {}
    for t in targets:
        col = np.zeros(total_rows, dtype=np.float64)
        active_pf = int((fit_prefix_active_wells_by_target or {}).get(t, 0))
        for w in range(min(active_pf, pf_wells)):
            col[w * origins_per_well : (w + 1) * origins_per_well] = 3.5
        for w, err in enumerate(well_errors_by_target[t]):
            if err is not None:
                start_i = pf_rows + w * origins_per_well
                col[start_i : start_i + origins_per_well] = 3.5
        frame_cols[t] = col

    observed = np.zeros((n_cells, n_orig), dtype=np.float64)
    baseline = np.zeros((n_cells, n_orig), dtype=np.float64)
    predicted = np.zeros((n_cells, n_orig), dtype=np.float64)
    ci = 0
    for t in targets:
        w_errs = well_errors_by_target[t]
        for _h in horizons:
            for w, err in enumerate(w_errs):
                sl = slice(w * origins_per_well, (w + 1) * origins_per_well)
                if err is None:
                    # Structurally uninoculated well: observed == baseline == predicted == 0
                    observed[ci, sl] = 0.0
                    baseline[ci, sl] = 0.0
                    predicted[ci, sl] = 0.0
                else:
                    observed[ci, sl] = 1.0
                    baseline[ci, sl] = 0.0
                    predicted[ci, sl] = 1.0 - float(err)
            ci += 1

    frame = SimpleNamespace(
        step="1d",
        episode=frame_episode,
        time=frame_time,
        segment_id=frame_seg,
        columns=frame_cols,
    )
    rows = np.arange(pf_rows, total_rows, dtype=np.int64)
    origins = SimpleNamespace(size=n_orig, time=frame_time[rows], _frame=frame, _rows=rows)
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.ones(n_cells, dtype=np.float64),
    )
    return Evaluation(Genome("v34-mc"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_probe_report(
    *,
    passed: int,
    total: int,
    active_passed: int | None = None,
    active_total: int | None = None,
    inv_passed: int | None = None,
    inv_total: int | None = None,
    passed_inv_names: list[str] | None = None,
    failed_inv_names: list[str] | None = None,
) -> dict[str, object]:
    failed = max(0, total - passed)
    out: dict[str, object] = {
        "status": "passed" if failed == 0 else "failed",
        "evaluated": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(float(passed) / float(total), 4) if total > 0 else None,
        "all_passed": failed == 0,
        "sample_size": 24,
        "failed_probes": [],
    }
    if active_total is not None and active_passed is not None:
        out["active_control_passed"] = active_passed
        out["active_control_total"] = active_total
        out["active_control_pass_rate"] = round(float(active_passed) / float(active_total), 4)
    if inv_total is not None and inv_passed is not None:
        out["invariance_passed"] = inv_passed
        out["invariance_total"] = inv_total
        out["invariance_pass_rate"] = round(float(inv_passed) / float(inv_total), 4)
        out["passed_invariance_probes"] = list(passed_inv_names or [])
        out["failed_invariance_probes"] = list(failed_inv_names or [])
    return out


# ---------------------------------------------------------------------------
# 1. Eliminate the 50x Discontinuous strong_template_guard pre_floor Cliff
# ---------------------------------------------------------------------------


class TestV34StrongTemplatePreFloorCalibration(unittest.TestCase):
    def test_ep_1dc62d10_gh1_deepgreens_replay_passes_without_cliff(self) -> None:
        """Replay ep:1dc62d10 (DeepGreens r1a): start=0.1312, uq=+0.1733 (+0.0421), wf=+0.0159, 5/5 probes."""

        horizons = (1, 6, 24)
        start_uq = _make_block_eval([1.0 - 0.1312] * 7, stage_name="calibration_uq", horizons=horizons)
        cand_uq = _make_block_eval([1.0 - 0.1733] * 7, stage_name="calibration_uq", horizons=horizons)
        start_pre = _make_block_eval([1.0 - 0.1200] * 6, stage_name="calibration_pre", horizons=horizons)

        # Replay all 4 pre_delta dips (-0.0087..-0.0119) that old -0.75 * se_pre (~ -0.006) rejected!
        probes_5_5 = _make_probe_report(passed=5, total=5, active_passed=4, active_total=4, inv_passed=1, inv_total=1)
        for pre_dip in (-0.0087, -0.0103, -0.0119):
            with self.subTest(pre_dip=pre_dip):
                # Mild block variability giving realistic se_pre ~ 0.008
                base_e = 1.0 - (0.1200 + pre_dip)
                errs = [base_e - 0.014, base_e - 0.014, base_e + 0.014, base_e + 0.014, base_e - 0.005, base_e + 0.005]
                cand_pre = _make_block_eval(errs, stage_name="calibration_pre", horizons=horizons)
                res = walk_forward_selection(
                    cand_uq,
                    start_uq,
                    candidate_pre=cand_pre,
                    start_pre=start_pre,
                    candidate_probes=probes_5_5,
                    start_probes=probes_5_5,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                )
                self.assertFalse(res["strong_template_guard"], res)
                self.assertTrue(res["passed"], res)
                self.assertTrue(res.get("pre_noise_tolerated"), res)
                self.assertGreater(res["walk_forward_delta"], 0.01)
                self.assertLessEqual(res["effective_pre_floor"], -STRONG_PRE_MIN_TOL + 1e-9)

        # Even on a genuinely strong start (start=0.18 >= 0.15), the same -0.0103 dip with wf > 0 PASSES!
        strong_s_uq = _make_block_eval([0.82] * 7, stage_name="calibration_uq", horizons=horizons)
        strong_c_uq = _make_block_eval([0.7779] * 7, stage_name="calibration_uq", horizons=horizons)
        strong_s_pre = _make_block_eval([0.82] * 6, stage_name="calibration_pre", horizons=horizons)
        strong_c_pre = _make_block_eval(
            [0.816, 0.816, 0.844, 0.844, 0.825, 0.835], stage_name="calibration_pre", horizons=horizons
        )
        res_strong = walk_forward_selection(
            strong_c_uq,
            strong_s_uq,
            candidate_pre=strong_c_pre,
            start_pre=strong_s_pre,
            candidate_probes=probes_5_5,
            start_probes=probes_5_5,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_strong["strong_template_guard"], res_strong)
        self.assertTrue(res_strong["passed"], res_strong)
        self.assertLessEqual(res_strong["effective_pre_floor"], -STRONG_PRE_MIN_TOL + 1e-9)

    def test_genuine_template_strength_requires_score_ge_015_and_no_severe_neg_horizon(self) -> None:
        """No 0.05 + probe>=0.90 cliff, and broken negative-horizon start templates never trigger strong guard."""

        horizons = (1, 6, 24)
        probes_100 = _make_probe_report(passed=5, total=5, active_passed=5, active_total=5)

        # 1) start=0.0908 (< 0.15) with 100% probes -> strong_template_guard MUST be False!
        s_uq_mod = _make_block_eval([1.0 - 0.0908] * 10, stage_name="calibration_uq", horizons=horizons)
        c_uq_mod = _make_block_eval([1.0 - 0.1500] * 10, stage_name="calibration_uq", horizons=horizons)
        res_mod = walk_forward_selection(
            c_uq_mod, s_uq_mod, pre_available=False, candidate_probes=probes_100, start_probes=probes_100
        )
        self.assertFalse(res_mod["strong_template_guard"], res_mod)

        # 2) start=0.18 (>= 0.15) BUT h=6 = -0.045 (< -0.02, like r1b on IUACAAS) -> NOT genuinely strong!
        #    Note: symmetric skill for err > 1 is (1/err - 1), so err = 1/(1 - 0.045) = 1.0471 gives h=6 = -0.045.
        s_uq_broken_h = _make_block_eval(
            [0.82] * 10,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.65] * 10, 6: [1.0 / (1.0 - 0.045)] * 10, 24: [0.76] * 10},
        )
        self.assertGreaterEqual(s_uq_broken_h.score(), STRONG_TEMPLATE_SCORE_FLOOR)
        self.assertLess(s_uq_broken_h.horizon_scores()[6], STRONG_TEMPLATE_HORIZON_MIN_FLOOR)
        c_uq_fix_h = _make_block_eval(
            [0.75] * 10,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.69] * 10, 6: [0.85] * 10, 24: [0.72] * 10},  # h=1 dips -0.04 (< -0.03, > -0.05!)
        )
        res_broken_h = walk_forward_selection(
            c_uq_fix_h, s_uq_broken_h, pre_available=False, candidate_probes=probes_100, start_probes=probes_100
        )
        self.assertFalse(res_broken_h["strong_template_guard"], res_broken_h)
        self.assertTrue(res_broken_h.get("start_has_severe_neg_horizon"), res_broken_h)
        self.assertTrue(res_broken_h["passed"], res_broken_h)

        # 3) Genuine strong start (start=0.22, all horizons healthy >= 0.15) -> strong_template_guard IS True!
        s_uq_strong = _make_block_eval([0.78] * 10, stage_name="calibration_uq", horizons=horizons)
        c_uq_strong = _make_block_eval([0.72] * 10, stage_name="calibration_uq", horizons=horizons)
        res_strong = walk_forward_selection(
            c_uq_strong, s_uq_strong, pre_available=False, candidate_probes=probes_100, start_probes=probes_100
        )
        self.assertTrue(res_strong["strong_template_guard"], res_strong)
        self.assertNotIn("start_has_severe_neg_horizon", res_strong)

    def test_smooth_monotonic_pre_floor_transition_and_calibrated_se_scaling(self) -> None:
        """pre_floor transitions continuously from -0.025 at start=0.05 to -0.015 at start>=0.15 with zero cliff."""

        scores = [0.051, 0.075, 0.10, 0.1312, 0.15, 0.22, 0.35]
        floors: list[float] = []
        for s in scores:
            e = 1.0 - s
            s_uq = _make_block_eval([e] * 10, stage_name="calibration_uq")
            c_uq = _make_block_eval([e - 0.08] * 10, stage_name="calibration_uq")
            s_pre = _make_block_eval([e] * 10, stage_name="calibration_pre")
            c_pre = _make_block_eval([e + 0.005] * 10, stage_name="calibration_pre")
            res = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre, start_pre=s_pre)
            self.assertTrue(res["passed"], (s, res))
            floors.append(float(res["effective_pre_floor"]))

        # Strictly monotonic non-decreasing (weaker starts NEVER stricter than stronger starts) and smooth!
        for a, b in itertools.pairwise(floors):
            self.assertLessEqual(a, b + 1e-9, floors)
        self.assertAlmostEqual(floors[0], -0.0249, places=3)
        self.assertAlmostEqual(floors[2], -0.020, places=4)
        self.assertAlmostEqual(floors[4], -STRONG_PRE_MIN_TOL, places=6)
        self.assertAlmostEqual(floors[-1], -STRONG_PRE_MIN_TOL, places=6)

        # Calibrated one-sided 1.65 * se_pre scaling & -0.05 cap on strong template (start=0.22)
        s_uq = _make_block_eval([0.78] * 12, stage_name="calibration_uq")
        c_uq = _make_block_eval([0.66] * 12, stage_name="calibration_uq")
        s_pre = _make_block_eval([0.78] * 12, stage_name="calibration_pre")

        # Moderate se_pre (~0.015) -> floor == -1.65 * se_pre (~ -0.025)
        c_pre_mid = _make_block_eval([0.72, 0.72, 0.72, 0.855, 0.855, 0.855] * 2, stage_name="calibration_pre")
        se_mid = paired_block_se_stats(c_pre_mid, s_pre)["se"]
        assert se_mid is not None and 0.010 < se_mid < 0.028
        res_mid = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_mid, start_pre=s_pre)
        expected_mid = round(-min(STRONG_PRE_MAX_CAP, max(STRONG_PRE_MIN_TOL, STRONG_PRE_SE_Z * se_mid)), 6)
        self.assertAlmostEqual(res_mid["effective_pre_floor"], expected_mid, places=6)
        self.assertTrue(res_mid["passed"], res_mid)

        # Huge se_pre (>0.035) -> floor capped cleanly at -0.05; -0.06 collapse is BLOCKED!
        c_uq_strong = _make_block_eval([0.62] * 12, stage_name="calibration_uq")  # +0.16 uq -> wf_delta > eff_wf_margin
        c_pre_huge_ok = _make_block_eval([0.60, 0.60, 0.60, 0.99, 0.99, 0.99] * 2, stage_name="calibration_pre")
        res_huge_ok = walk_forward_selection(c_uq_strong, s_uq, candidate_pre=c_pre_huge_ok, start_pre=s_pre)
        self.assertAlmostEqual(res_huge_ok["effective_pre_floor"], -STRONG_PRE_MAX_CAP, places=6)
        self.assertTrue(res_huge_ok["passed"], res_huge_ok)

        c_pre_collapse = _make_block_eval([0.62, 0.62, 0.62, 1.04, 1.04, 1.04] * 2, stage_name="calibration_pre")
        self.assertLess(c_pre_collapse.score() - s_pre.score(), -STRONG_PRE_MAX_CAP - 0.01)
        res_collapse = walk_forward_selection(c_uq_strong, s_uq, candidate_pre=c_pre_collapse, start_pre=s_pre)
        self.assertAlmostEqual(res_collapse["effective_pre_floor"], -STRONG_PRE_MAX_CAP, places=6)
        self.assertFalse(res_collapse["passed"], res_collapse)
        self.assertEqual(res_collapse["reason"], "pre_fold_regression")

    def test_negative_overfitting_and_negative_wf_delta_strictly_blocked(self) -> None:
        """True pre_fold overfitting (low-SE or negative wf_delta) is strictly blocked."""

        s_uq = _make_block_eval([0.78] * 12, stage_name="calibration_uq")
        c_uq = _make_block_eval([0.72] * 12, stage_name="calibration_uq")  # +0.06 uq
        s_pre = _make_block_eval([0.78] * 12, stage_name="calibration_pre")

        # 1) Clean low-SE pre overfitting (-0.022 < -0.015 floor) -> BLOCKED!
        c_pre_overfit = _make_block_eval([0.802] * 12, stage_name="calibration_pre")
        res_overfit = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_overfit, start_pre=s_pre)
        self.assertFalse(res_overfit["passed"], res_overfit)
        self.assertEqual(res_overfit["reason"], "pre_fold_regression")
        self.assertAlmostEqual(res_overfit["effective_pre_floor"], -STRONG_PRE_MIN_TOL, places=6)

        # 2) Sharp negative wf_delta (uq=+0.008, pre=-0.014 -> wf=-0.003 < 0) -> BLOCKED!
        c_uq_small = _make_block_eval([0.772] * 12, stage_name="calibration_uq")
        c_pre_neg_wf = _make_block_eval([0.794] * 12, stage_name="calibration_pre")
        res_neg_wf = walk_forward_selection(c_uq_small, s_uq, candidate_pre=c_pre_neg_wf, start_pre=s_pre)
        self.assertFalse(res_neg_wf["passed"], res_neg_wf)
        self.assertIn("pre_fold_regression", res_neg_wf["failed_gates"])
        self.assertIn("walk_forward_gain_below_margin", res_neg_wf["failed_gates"])


# ---------------------------------------------------------------------------
# 2. Effective-Unit Guard Against Degenerate Chronological pre_fold
# ---------------------------------------------------------------------------


class TestV34DegeneratePreFoldGuard(unittest.TestCase):
    def _build_b1_pre_pair(
        self,
        *,
        start_err: float = 0.85,
        cand_err: float = 0.90,
        fit_prefix_wells: int = 2,
    ) -> tuple[Evaluation, Evaluation]:
        """5 species across 5 pre wells: 1-2 inoculated wells/species, matching real Microcosm B1."""

        def _pattern(e: float) -> dict[str, list[float | None]]:
            return {
                "log_synwsp": [e, None, None, e, None],  # 2 active wells
                "log_chlre": [None, e, None, None, None],  # 1 active well!
                "log_gollo": [None, None, e, None, e],  # 2 active wells
                "log_scesp": [None, None, e, None, e],  # 2 active wells
                "log_chlvu": [None, e, None, None, None],  # 1 active well!
            }

        pf = {
            "log_synwsp": fit_prefix_wells,
            "log_chlre": fit_prefix_wells + 1,
            "log_gollo": fit_prefix_wells,
            "log_scesp": fit_prefix_wells,
            "log_chlvu": fit_prefix_wells + 1,
        }
        s_pre = _make_microcosm_segmented_eval(
            stage_name="calibration_pre",
            well_errors_by_target=_pattern(start_err),
            fit_prefix_active_wells_by_target=pf,
        )
        c_pre = _make_microcosm_segmented_eval(
            stage_name="calibration_pre",
            well_errors_by_target=_pattern(cand_err),
            fit_prefix_active_wells_by_target=pf,
        )
        return c_pre, s_pre

    def test_microcosm_b1_degenerate_pre_fold_replays_and_diagnostics(self) -> None:
        """Microcosm B1 (~1-2 active wells/species) is flagged degenerate, downweighted, and unblocks clean models."""

        horizons = (1, 2, 3)
        probes_15_16 = _make_probe_report(
            passed=15, total=16, active_passed=11, active_total=12, inv_passed=4, inv_total=4
        )

        # Replay sparse B1 cases with continuous N_eff downweighting (within bounded -PRE_NEFF_FLOOR_CAP = -0.10;
        # V35 retired the arbitrary -0.25 escape hatch and cross-stage fit_prefix scan).
        cases = [
            ("ep_98cf1d508654", 0.0752, 0.0180, -0.0164),
            ("ep_806e6a240479", 0.0818, 0.0802, -0.0576),
            ("ep_db2e164724b4_bounded", 0.0752, 0.0776, -0.0750),
            ("ep_4b82d27ed3bf", 0.2442, 0.0186, -0.0419),
        ]
        for label, s_score, uq_gain, pre_drop in cases:
            with self.subTest(case=label):
                s_uq = _make_block_eval([1.0 - s_score] * 12, stage_name="calibration_uq", horizons=horizons)
                # Realistic small paired block variance on UQ (~0.005) so SE-calibrated margin applies
                base_c = 1.0 - (s_score + uq_gain)
                c_uq_errs = [base_c + (0.004 if (i % 2 == 0) else -0.004) for i in range(12)]
                c_uq = _make_block_eval(c_uq_errs, stage_name="calibration_uq", horizons=horizons)
                c_pre, s_pre = self._build_b1_pre_pair(start_err=0.80, cand_err=0.80 - pre_drop)

                res = walk_forward_selection(
                    c_uq,
                    s_uq,
                    candidate_pre=c_pre,
                    start_pre=s_pre,
                    candidate_probes=probes_15_16,
                    start_probes=probes_15_16,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                )
                self.assertTrue(res["pre_fold_degenerate"], res)
                self.assertEqual(res["pre_unit_kind"], "segments")
                self.assertEqual(res["min_target_pre_units"], 1)
                self.assertNotIn("min_target_fit_prefix_units", res)
                self.assertLessEqual(res["pre_fold_weight"], PRE_DEGENERATE_WEIGHT_CAP)
                self.assertGreaterEqual(res["effective_pre_floor"], -PRE_NEFF_FLOOR_CAP - 1e-9)
                self.assertTrue(res.get("pre_fold_degenerate_relaxed"), res)
                self.assertIn("pre_fold_degenerate_reason", res)
                self.assertTrue(any("pre_fold_degenerate" in w for w in res.get("warnings", ())), res)
                self.assertTrue(res["passed"], res)
                self.assertGreater(res["walk_forward_delta"], 0.0)

    def test_degenerate_pre_fold_still_blocks_catastrophic_negative_uq_and_bad_probes(self) -> None:
        """Degenerate pre_fold must NEVER allow catastrophic pre crashes, negative UQ, bad probes, or UQ regressions."""

        horizons = (1, 2, 3)
        s_uq = _make_block_eval([0.80] * 12, stage_name="calibration_uq", horizons=horizons)
        c_uq_good = _make_block_eval([0.74] * 12, stage_name="calibration_uq", horizons=horizons)
        probes_ok = _make_probe_report(
            passed=15, total=16, active_passed=11, active_total=12, inv_passed=4, inv_total=4
        )
        probes_bad = _make_probe_report(passed=6, total=16, active_passed=2, active_total=12, inv_passed=4, inv_total=4)

        # 1) Catastrophic pre collapse (-0.35 < -0.25) -> STILL BLOCKED!
        #    start_err = 0.80 (skill +0.20), cand_err = 1.18 (skill 1/1.18 - 1 = -0.1525 -> pre_delta = -0.3525)
        c_pre_cat, s_pre = self._build_b1_pre_pair(start_err=0.80, cand_err=1.18)
        res_cat = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_cat,
            start_pre=s_pre,
            candidate_probes=probes_ok,
            start_probes=probes_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_cat["pre_fold_degenerate"])
        self.assertFalse(res_cat["passed"], res_cat)
        self.assertEqual(res_cat["reason"], "pre_fold_regression")
        self.assertGreaterEqual(res_cat["effective_pre_floor"], -PRE_NEFF_FLOOR_CAP - 1e-9)

        # 2) Negative uq_delta (-0.02) -> STILL BLOCKED!
        c_uq_neg = _make_block_eval([0.82] * 12, stage_name="calibration_uq", horizons=horizons)
        c_pre_mild, _ = self._build_b1_pre_pair(start_err=0.80, cand_err=0.83)
        res_neg = walk_forward_selection(
            c_uq_neg,
            s_uq,
            candidate_pre=c_pre_mild,
            start_pre=s_pre,
            candidate_probes=probes_ok,
            start_probes=probes_ok,
            require_probes=True,
        )
        self.assertFalse(res_neg["passed"], res_neg)
        self.assertIn("overall_gain_below_margin", res_neg["failed_gates"])

        # 3) Failing probes -> STILL BLOCKED (both probe gate and unrelaxed pre_fold)!
        res_bad_p = walk_forward_selection(
            c_uq_good,
            s_uq,
            candidate_pre=c_pre_mild,
            start_pre=s_pre,
            candidate_probes=probes_bad,
            start_probes=probes_ok,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_bad_p["passed"], res_bad_p)
        self.assertIn("probe_regression_above_cap", res_bad_p["failed_gates"])
        self.assertIn("pre_fold_regression", res_bad_p["failed_gates"])

        # 4) UQ horizon collapse on h=3 -> STILL BLOCKED by horizon_loss_above_cap!
        c_uq_h_crash = _make_block_eval(
            [0.74] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [0.60] * 12, 2: [0.62] * 12, 3: [0.95] * 12},
        )
        res_h = walk_forward_selection(
            c_uq_h_crash,
            s_uq,
            candidate_pre=c_pre_mild,
            start_pre=s_pre,
            candidate_probes=probes_ok,
            start_probes=probes_ok,
            require_probes=True,
        )
        self.assertFalse(res_h["passed"], res_h)
        self.assertIn("horizon_loss_above_cap", res_h["failed_gates"])

    def test_healthy_segmented_and_continuous_folds_not_marked_degenerate(self) -> None:
        """Well-populated panels (>=6 active wells/target) and continuous series (>=4 blocks) stay non-degenerate."""

        # Healthy segmented panel: 8 active wells per target in both pre and fit_prefix
        healthy_wells = {"sp_a": [0.80] * 8, "sp_b": [0.80] * 8}
        healthy_cand = {"sp_a": [0.83] * 8, "sp_b": [0.83] * 8}  # -0.03 pre drop
        s_pre_ok = _make_microcosm_segmented_eval(
            stage_name="calibration_pre",
            well_errors_by_target=healthy_wells,
            fit_prefix_active_wells_by_target={"sp_a": 8, "sp_b": 8},
        )
        c_pre_bad = _make_microcosm_segmented_eval(
            stage_name="calibration_pre",
            well_errors_by_target=healthy_cand,
            fit_prefix_active_wells_by_target={"sp_a": 8, "sp_b": 8},
        )
        s_uq = _make_block_eval([0.80] * 12, stage_name="calibration_uq", horizons=(1, 2, 3))
        c_uq = _make_block_eval([0.74] * 12, stage_name="calibration_uq", horizons=(1, 2, 3))

        res_healthy = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_bad, start_pre=s_pre_ok)
        self.assertFalse(res_healthy["pre_fold_degenerate"], res_healthy)
        self.assertGreaterEqual(res_healthy["min_target_pre_units"], PRE_DEGENERATE_MIN_TARGET_UNITS)
        # Strict calibrated floor (-0.015 on zero-SE) STILL blocks -0.03 pre regression!
        self.assertFalse(res_healthy["passed"], res_healthy)
        self.assertEqual(res_healthy["reason"], "pre_fold_regression")

        # Continuous series with 6 active blocks (like GH cucumber) -> NOT degenerate
        c_pre_cont = _make_block_eval([0.80] * 6, stage_name="calibration_pre", origins_per_block=20)
        degen_cont = _assess_pre_fold_degeneracy(c_pre_cont)
        self.assertFalse(degen_cont["degenerate"], degen_cont)
        self.assertEqual(degen_cont["unit_kind"], "blocks")
        self.assertEqual(degen_cont["min_target_units"], 6)

        # Continuous series with only 2 active blocks (< 4) -> flagged degenerate
        c_pre_sparse = _make_block_eval([0.80] * 2, stage_name="calibration_pre", origins_per_block=4)
        degen_sparse = _assess_pre_fold_degeneracy(c_pre_sparse)
        self.assertTrue(degen_sparse["degenerate"], degen_sparse)
        self.assertEqual(degen_sparse["min_target_units"], 2)

    def test_real_microcosm_and_greenhouse_pre_stage_degeneracy_classification(self) -> None:
        """Verify real Benchmark datasets under V34 splits: sparse Microcosm panels flagged degenerate;
        redesigned B2_POOLED/B2_OOD_A (>=7 segments/species) and GH cucumber/tomato NOT degenerate."""

        data_root = Path("/Users/jiezhou/.ecologyrsi-dsh/data")
        if not data_root.is_dir():
            self.skipTest("local benchmark data root not present")
        from ecogym.domains import load_domains

        load_domains()
        for tid in (
            "microcosm.b1.control@2",
            "microcosm.b1.control@2:B1_OOD_A",
            "microcosm.b1.control@2:B1_OOD_B",
            "microcosm.b2.control@2:B2_OOD_B",
        ):
            bench = Bench.open(tid, root=data_root)
            pre_built = calibration_pre_stage(bench)
            assert pre_built is not None
            _, pre_stage = pre_built
            ev = Evaluation(
                Genome("real"), pre_stage, pre_stage.baseline.copy(), np.zeros(len(pre_stage.cells), dtype=np.int64)
            )
            info = _assess_pre_fold_degeneracy(ev)
            self.assertTrue(info["degenerate"], (tid, info))
            self.assertEqual(info["unit_kind"], "segments")
            self.assertLess(info["min_target_units"], PRE_DEGENERATE_MIN_TARGET_UNITS)

        # V35 zero-leakage B2_POOLED (24 fit wells) gets 4 active pre segments on sparsest species
        # (smooth continuous pre_weight=0.3333), while B2_OOD_A retains full >= 6 healthy segments (pre_weight=0.5).
        b2_pooled = Bench.open("microcosm.b2.control@2", root=data_root)
        pre_b2p = calibration_pre_stage(b2_pooled)
        assert pre_b2p is not None
        _, ps_b2p = pre_b2p
        ev_b2p = Evaluation(
            Genome("real"), ps_b2p, ps_b2p.baseline.copy(), np.zeros(len(ps_b2p.cells), dtype=np.int64)
        )
        info_b2p = _assess_pre_fold_degeneracy(ev_b2p)
        self.assertEqual(info_b2p["unit_kind"], "segments")
        self.assertGreaterEqual(info_b2p["min_target_units"], 4, info_b2p)
        self.assertGreater(info_b2p["pre_weight"], 0.30, info_b2p)

        for tid in ("microcosm.b2.control@2:B2_OOD_A",):
            bench = Bench.open(tid, root=data_root)
            pre_built = calibration_pre_stage(bench)
            assert pre_built is not None
            _, pre_stage = pre_built
            ev = Evaluation(
                Genome("real"), pre_stage, pre_stage.baseline.copy(), np.zeros(len(pre_stage.cells), dtype=np.int64)
            )
            info = _assess_pre_fold_degeneracy(ev)
            self.assertFalse(info["degenerate"], (tid, info))
            self.assertEqual(info["unit_kind"], "segments")
            self.assertGreaterEqual(info["min_target_units"], PRE_DEGENERATE_MIN_TARGET_UNITS)

        for tid in (
            "greenhouse.agc2018.cucumber.control_climate@1:DeepGreens",
            "greenhouse.agc2019.tomato.control_climate@1:Digilog",
        ):
            bench = Bench.open(tid, root=data_root)
            pre_built = calibration_pre_stage(bench)
            assert pre_built is not None
            _, pre_stage = pre_built
            ev = Evaluation(
                Genome("real"), pre_stage, pre_stage.baseline.copy(), np.zeros(len(pre_stage.cells), dtype=np.int64)
            )
            info = _assess_pre_fold_degeneracy(ev)
            self.assertFalse(info["degenerate"], (tid, info))
            self.assertEqual(info["unit_kind"], "blocks")
            self.assertGreaterEqual(info["min_target_units"], 6)


# ---------------------------------------------------------------------------
# 3. Unblock strong_start_probe_fix (ep:475aa7519d36 Direct & End-to-End)
# ---------------------------------------------------------------------------


class TestV34StrongStartActiveControlProbeFix(unittest.TestCase):
    def test_ep_475aa7519d36_12_of_14_to_14_of_14_unblocks_direct(self) -> None:
        """V35: active_control_probe_fix requires start_below_target_bar & bounded wf_delta >= -0.005."""

        horizons = (1, 2, 3)
        s_uq = _make_block_eval([1.0 - 0.1979] * 12, stage_name="calibration_uq", horizons=horizons)
        c_uq = _make_block_eval([1.0 - 0.2006] * 12, stage_name="calibration_uq", horizons=horizons)  # +0.0027 < 0.003!
        # Start below target bar (11/14 = 0.7857 < 0.85) repaired to 14/14 = 1.0000
        start_p = _make_probe_report(passed=11, total=14, active_passed=11, active_total=14)
        cand_p = _make_probe_report(passed=14, total=14, active_passed=14, active_total=14)

        # Case A: Non-degenerate pre_fold with bounded pre/wf dip (pre_dip=-0.004 -> wf=-0.00065 >= -0.005) -> PASSES!
        s_pre_std = _make_block_eval([0.80] * 12, stage_name="calibration_pre", horizons=horizons)
        c_pre_ok = _make_block_eval([0.804] * 12, stage_name="calibration_pre", horizons=horizons)
        res = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_ok,
            start_pre=s_pre_std,
            candidate_probes=cand_p,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res["passed"], res)
        self.assertTrue(res.get("probe_fix_unblocked"), res)
        self.assertTrue(res.get("active_control_probe_fix"), res)
        self.assertAlmostEqual(res.get("active_control_probe_gain", 0.0), 1.0 - round(11 / 14, 4), places=3)

        # Unchecked degradation (-0.023 -> wf=-0.01015 < -0.005) on non-degenerate pre_fold is BLOCKED!
        c_pre_unbounded = _make_block_eval([0.823] * 12, stage_name="calibration_pre", horizons=horizons)
        res_unbounded = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_unbounded,
            start_pre=s_pre_std,
            candidate_probes=cand_p,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_unbounded["passed"], res_unbounded)

        # Case B: Sparse B2@2 pre_fold (3 active wells/species -> pre_weight=0.25) with pre_delta = -0.023
        # gives bounded wf_delta = 0.75*(+0.0027) + 0.25*(-0.023) = -0.003725 >= -0.005 -> PASSES!
        def _b2_wells(e: float) -> dict[str, list[float | None]]:
            return {
                "log_synwsp": [e, None, e, None, e, None],  # 3 active wells (<6 -> low N_eff)
                "log_chlre": [None, e, None, e, None, e],
                "log_scesp": [e, None, e, None, e, None],
                "log_chlvu": [None, e, None, e, None, e],
            }

        s_pre_b2 = _make_microcosm_segmented_eval(
            stage_name="calibration_pre",
            well_errors_by_target=_b2_wells(0.80),
            fit_prefix_active_wells_by_target={"log_synwsp": 4, "log_chlre": 4, "log_scesp": 4, "log_chlvu": 4},
        )
        c_pre_b2 = _make_microcosm_segmented_eval(
            stage_name="calibration_pre",
            well_errors_by_target=_b2_wells(0.823),
            fit_prefix_active_wells_by_target={"log_synwsp": 4, "log_chlre": 4, "log_scesp": 4, "log_chlvu": 4},
        )
        res_b2 = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_b2,
            start_pre=s_pre_b2,
            candidate_probes=cand_p,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_b2["passed"], res_b2)
        self.assertTrue(res_b2["pre_fold_degenerate"], res_b2)
        self.assertTrue(res_b2.get("probe_fix_unblocked"), res_b2)
        self.assertTrue(res_b2.get("active_control_probe_fix"), res_b2)

        # Case C: Start ALREADY >= target_probe_bar (13/14 = 0.9286 >= 0.85) -> MUST NOT bypass Ladder!
        start_13_14 = _make_probe_report(passed=13, total=14, active_passed=13, active_total=14)
        c_pre_mild = _make_block_eval([0.808] * 12, stage_name="calibration_pre", horizons=horizons)
        res_13 = walk_forward_selection(
            c_uq,
            s_uq,
            candidate_pre=c_pre_mild,
            start_pre=s_pre_std,
            candidate_probes=cand_p,
            start_probes=start_13_14,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_13["passed"], res_13)
        self.assertNotIn("active_control_probe_fix", res_13)

    def test_ep_475aa7519d36_end_to_end_episode_tools_submit_replaces_start(self) -> None:
        """End-to-end EpisodeTools.submit() fetches probes for 11/14 -> 14/14 below bar and sets replaces_start=True."""

        horizons = (1, 2, 3)
        s_uq = _make_block_eval([1.0 - 0.1979] * 12, stage_name="calibration_uq", horizons=horizons)
        c_uq = _make_block_eval([1.0 - 0.2006] * 12, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([0.80] * 12, stage_name="calibration_pre", horizons=horizons)
        c_pre = _make_block_eval([0.804] * 12, stage_name="calibration_pre", horizons=horizons)  # pre_delta = -0.004
        start_p = _make_probe_report(passed=11, total=14, active_passed=11, active_total=14)
        cand_p = _make_probe_report(passed=14, total=14, active_passed=14, active_total=14)

        bench = synthetic_bench(
            task=replace(synthetic_task_with_probes(), probes=("p_ctrl",)),
            frame=synthetic_frame(days=60),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            start_dir = root / "start_prog"
            start_dir.mkdir(parents=True)
            (start_dir / "predictor.py").write_text("# start\n", encoding="utf-8")

            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start_b2",
                    "program": str(start_dir),
                    "healthy": True,
                    "local": {"score": s_uq.score(), "cells": {}},
                    "evaluation": s_uq,
                    "pre_evaluation": s_pre,
                    "probes": start_p,
                },
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            uq_rep = {
                "status": "ok",
                "origins": s_uq.stage.size,
                "coverage": 1.0,
                "score": c_uq.score(),
                "interval": [c_uq.score() - 0.01, c_uq.score() + 0.01],
                "cells": [],
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
                "stderr": "",
            }
            pre_rep = {**uq_rep, "score": c_pre.score()}

            def _fake_judge(_prog: Path, _dig: str, stage: str, **_kw: object) -> tuple[dict, Evaluation, bool]:
                if stage == PRE_LOCAL_STAGE:
                    return pre_rep, c_pre, False
                return uq_rep, c_uq, False

            with (
                patch.object(tools_mod, "calibration_pre_stage", return_value=((0, 96), s_pre.stage)),
                patch.object(tools, "_judge_stage", side_effect=_fake_judge),
                patch.object(tools, "_run_local_probes", return_value=cand_p) as probe_mock,
            ):
                sub = tools.submit(note="fix inoc>0 and active-control probes 12/14->14/14")

            self.assertGreaterEqual(probe_mock.call_count, 1)
            self.assertTrue(sub["accepted"], sub)
            self.assertTrue(sub["replaces_start"], sub)
            self.assertEqual(sub["submission_status"], "accepted_replaces_start")
            self.assertTrue(sub["local_selection"].get("probe_fix_unblocked"), sub["local_selection"])
            self.assertTrue(sub["local_selection"].get("active_control_probe_fix"), sub["local_selection"])
            self.assertIsNotNone(tools.final())
            self.assertEqual(tools.final()["n"], sub["n"])

    def test_active_control_probe_fix_negative_guardrails(self) -> None:
        """Negative UQ, invariance regression, diagnostic regression, severe pre collapse, or 100% start MUST block."""

        horizons = (1, 2, 3)
        s_uq = _make_block_eval([0.80] * 12, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([0.80] * 12, stage_name="calibration_pre", horizons=horizons)
        start_p = _make_probe_report(
            passed=14,
            total=16,
            active_passed=12,
            active_total=14,
            inv_passed=2,
            inv_total=2,
            passed_inv_names=["inv_a", "inv_b"],
        )
        cand_p_good = _make_probe_report(
            passed=16,
            total=16,
            active_passed=14,
            active_total=14,
            inv_passed=2,
            inv_total=2,
            passed_inv_names=["inv_a", "inv_b"],
        )

        # 1) uq_delta == 0.0 or negative (-0.004) -> BLOCKED!
        c_uq_zero = _make_block_eval([0.80] * 12, stage_name="calibration_uq", horizons=horizons)
        c_uq_neg = _make_block_eval([0.804] * 12, stage_name="calibration_uq", horizons=horizons)
        for bad_uq in (c_uq_zero, c_uq_neg):
            res = walk_forward_selection(
                bad_uq,
                s_uq,
                candidate_pre=s_pre,
                start_pre=s_pre,
                candidate_probes=cand_p_good,
                start_probes=start_p,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            self.assertFalse(res["passed"], res)
            self.assertIn("overall_gain_below_margin", res["failed_gates"])

        # 2) Positive uq_delta (+0.0027) BUT breaks an invariance probe -> BLOCKED!
        c_uq_pos = _make_block_eval([0.7973] * 12, stage_name="calibration_uq", horizons=horizons)
        cand_p_inv_broken = _make_probe_report(
            passed=15,
            total=16,
            active_passed=14,
            active_total=14,
            inv_passed=1,
            inv_total=2,
            passed_inv_names=["inv_a"],
            failed_inv_names=["inv_b"],
        )
        res_inv = walk_forward_selection(
            c_uq_pos,
            s_uq,
            candidate_pre=s_pre,
            start_pre=s_pre,
            candidate_probes=cand_p_inv_broken,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_inv["passed"], res_inv)
        self.assertIn("probe_invariance_regression", res_inv["failed_gates"])

        # 3) Positive uq_delta (+0.0027) BUT severe sub-window regression on UQ -> BLOCKED!
        win_bad_errs = [0.85, 0.85, 0.85, 0.85, 0.77, 0.77, 0.77, 0.77, 0.77, 0.77, 0.77, 0.77]
        c_uq_win_bad = _make_block_eval(win_bad_errs, stage_name="calibration_uq", horizons=horizons)
        self.assertGreater(c_uq_win_bad.score() - s_uq.score(), 0.0)
        res_win = walk_forward_selection(
            c_uq_win_bad,
            s_uq,
            candidate_pre=s_pre,
            start_pre=s_pre,
            candidate_probes=cand_p_good,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_win["passed"], res_win)
        self.assertIn("window_loss_above_cap", res_win["failed_gates"])

        # 4) Positive uq_delta (+0.0027) BUT severe pre_fold collapse (-0.07) on non-degenerate pre -> BLOCKED!
        c_pre_crash = _make_block_eval([0.87] * 12, stage_name="calibration_pre", horizons=horizons)
        res_pre_crash = walk_forward_selection(
            c_uq_pos,
            s_uq,
            candidate_pre=c_pre_crash,
            start_pre=s_pre,
            candidate_probes=cand_p_good,
            start_probes=start_p,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_pre_crash["passed"], res_pre_crash)
        self.assertIn("pre_fold_regression", res_pre_crash["failed_gates"])

        # 5) Start ALREADY passes 100% active-control (14/14 -> 14/14) -> tiny +0.0027 gain MUST block!
        res_already_100 = walk_forward_selection(
            c_uq_pos,
            s_uq,
            candidate_pre=s_pre,
            start_pre=s_pre,
            candidate_probes=cand_p_good,
            start_probes=cand_p_good,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_already_100["passed"], res_already_100)
        self.assertEqual(res_already_100["reason"], "overall_gain_below_margin")
        self.assertNotIn("probe_fix_unblocked", res_already_100)


def synthetic_task_with_probes():
    from tests.ecogym.helpers import synthetic_task

    return synthetic_task(id="syn.v34_probe_fix@1")


if __name__ == "__main__":
    unittest.main()
