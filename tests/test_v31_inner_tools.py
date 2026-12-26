"""V31 unit and regression tests for Pillar 3 (SE-calibrated inner-loop gates & two-tier inline probes).

Covers every V31 WS-3 requirement in ``src/ecogym/episodes/tools.py``:
1. Updated constants: ``SE_LADDER_C0 == 0.70``, ``MIN_PRACTICAL_GAIN == 0.003``,
   ``LOCAL_EVAL_PROBE_SAMPLE_SIZE == 10``, ``LOCAL_SUBMIT_PROBE_SAMPLE_SIZE == 24``,
   and preserved alias ``LOCAL_PROBE_SAMPLE_SIZE == 24``.
2. SE-calibrated strong-template horizon caps in BOTH Phase-1 (``pre_available=False`` and
   ``_two_fold_prelim=True``) AND Phase-2 (two-fold walk-forward):
   ``min(WALK_FORWARD_HORIZON_MAX_CAP, round(max(STRONG_TEMPLATE_HORIZON_CAP, 2.0 * se_h), 4))``
   with ``STRONG_TEMPLATE_HORIZON_CAP`` fallback when ``se_h`` is unavailable/zero.
3. Demotion of ``strong_uq_h_tripped``: when two-fold ``wf_h >= -cap_h`` passes, single-fold UQ
   horizon dip is recorded as an advisory warning in ``selection["warnings"]`` instead of failing
   ``passed``.
4. SE-calibrated strong-template ``pre_floor``: replaces the zero-dip ``0.0`` wall with
   ``max(-0.015, -0.75 * se_pre)`` when ``se_pre`` is finite and ``> 1e-9`` (fallback ``-0.008``).
5. True two-tier inline + standalone probe plumbing and superset-keyed ``(digest, sample_size)``
   caches (``_local_probe_cache``, ``_inline_probe_results``, ``_lookup_probe_cache``):
   - ``evaluate_local()`` uses ``sample_size=10`` and reports ``probe_sample_size=10``,
     ``probe_tier="fast_eval"``;
   - ``submit()`` and ``evaluate_ratchet_snapshot()`` use ``sample_size=24``, NEVER accept a cached
     ``10``-sample result, fail closed when ``24``-sample fails, and report ``probe_sample_size=24``,
     ``probe_tier="submit_full"``;
   - subsequent ``evaluate_local()`` on the upgraded digest gets a superset cache hit from
     ``(digest, 24)`` with zero extra probe execution.
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import tools as tools_mod
from ecogym.episodes.judge import Limits, ProbeScenario, Run
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    LADDER_FREE_EVALS,
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    LOCAL_PROBE_SAMPLE_SIZE,
    LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    MIN_PRACTICAL_GAIN,
    SE_LADDER_C0,
    STRONG_TEMPLATE_HORIZON_CAP,
    WALK_FORWARD_HORIZON_MAX_CAP,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    _lookup_probe_cache,
    effective_replace_margin,
    paired_block_se_stats,
    selection_rule_text,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation, StageData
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
    """Build a synthetic Evaluation whose per-cell RMSE skill equals ``1.0 - rmse``."""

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
    return Evaluation(Genome("v31-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_probe_summary(
    *,
    sample_size: int,
    passed: int = 4,
    total: int = 4,
    status: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    failed = max(0, total - passed)
    eff_status = status or ("passed" if failed == 0 else "failed")
    pass_rate = None if eff_status in ("error", "skipped_low_budget") else round(float(passed) / float(total), 4)
    out: dict[str, Any] = {
        "passed": passed,
        "failed": failed,
        "skipped": 0,
        "evaluated": total if eff_status != "skipped_low_budget" else 0,
        "total": total,
        "pass_rate": pass_rate,
        "all_passed": (failed == 0) if eff_status not in ("error", "skipped_low_budget") else False,
        "status": eff_status,
        "sample_size": int(sample_size),
        "failed_probes": [],
        "active_control_passed": passed,
        "active_control_total": total,
        "active_control_pass_rate": pass_rate,
    }
    if error:
        out["error"] = error
    return out


def _make_report(score: float, *, origins: int = 64) -> dict[str, Any]:
    return {
        "stage": LOCAL_STAGE,
        "status": "ok",
        "origins": origins,
        "score": float(score),
        "interval": [float(score) - 0.01, float(score) + 0.01],
        "coverage": 1.0,
        "cells": [{"cell": "signal_a@1", "skill": float(score), "rmse": 1.0 - float(score),
                   "baseline_rmse": 1.0, "n": origins}],
        "fit_seconds": 0.2,
        "seconds": 0.4,
        "errors": [],
        "stderr": "",
    }


def _make_bench_with_probes() -> Any:
    base_bench = synthetic_bench(frame=synthetic_frame(days=40))
    dummy_probe = SimpleNamespace(
        name="ctrl_to_target",
        column="control_u",
        target="y",
        delta=1.0,
        expected_sign=1,
    )
    fake_task = SimpleNamespace(
        id=base_bench.task.id,
        targets=base_bench.task.targets,
        target_names=base_bench.task.target_names,
        horizons=base_bench.task.horizons,
        max_horizon=base_bench.task.max_horizon,
        cells=base_bench.task.cells,
        probes=(dummy_probe,),
    )
    return SimpleNamespace(
        task=fake_task,
        frame=base_bench.frame,
        digest=base_bench.digest,
    )


# ---------------------------------------------------------------------------
# 1. V31 Constants & SE-Ladder Margin
# ---------------------------------------------------------------------------


class TestV31ConstantsAndLadder(unittest.TestCase):
    def test_v31_constants_and_backwards_compatible_alias(self) -> None:
        self.assertAlmostEqual(SE_LADDER_C0, 0.70, places=9)
        self.assertAlmostEqual(MIN_PRACTICAL_GAIN, 0.003, places=9)
        self.assertEqual(LOCAL_EVAL_PROBE_SAMPLE_SIZE, 10)
        self.assertEqual(LOCAL_SUBMIT_PROBE_SAMPLE_SIZE, 24)
        self.assertEqual(LOCAL_PROBE_SAMPLE_SIZE, LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
        self.assertEqual(LOCAL_PROBE_SAMPLE_SIZE, 24)

    def test_effective_replace_margin_and_rule_text_reflect_v31_calibration(self) -> None:
        # Tiny SE hits MIN_PRACTICAL_GAIN = 0.003
        self.assertAlmostEqual(effective_replace_margin(0.20, 1, paired_se=0.001), 0.003, places=6)
        # Moderate SE scales by SE_LADDER_C0 = 0.70 within LADDER_FREE_EVALS = 3
        self.assertAlmostEqual(effective_replace_margin(0.20, LADDER_FREE_EVALS, paired_se=0.010), 0.007, places=6)
        rule = selection_rule_text(WALK_FORWARD_SELECTION)
        self.assertIn("0.003", rule)
        self.assertIn("0.7", rule)


# ---------------------------------------------------------------------------
# 2. SE-Calibrated Phase-1 & Phase-2 Horizon Caps and Advisory strong_uq_h_tripped
# ---------------------------------------------------------------------------


class TestV31SECalibratedHorizonCaps(unittest.TestCase):
    def test_phase1_strong_template_horizon_cap_scales_with_se_and_caps_at_max(self) -> None:
        """Phase-1 (both single-fold and _two_fold_prelim=True) uses min(0.06, max(0.03, 2*se_h))."""

        horizons = (1, 6, 24)
        # Strong start (0.22 >= 0.15)
        start_err = 0.78
        s_uq = _make_block_eval([start_err] * 12, stage_name="calibration_uq", horizons=horizons)

        # Build noisy h=1 errors with mean dip around -0.04 and se_h ~ 0.03 (so 2*se_h >= 0.055 -> cap ~ 0.06)
        noisy_h1_pass = [0.68, 0.68, 0.94, 0.94] * 3
        c_uq_pass = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: noisy_h1_pass, 6: [0.62] * 12, 24: [0.62] * 12},
        )
        se_stats_pass = paired_block_se_stats(c_uq_pass, s_uq)
        se_h1 = se_stats_pass["horizons"][1]
        h1_delta_pass = c_uq_pass.horizon_scores()[1] - s_uq.horizon_scores()[1]
        expected_cap = min(WALK_FORWARD_HORIZON_MAX_CAP, round(max(STRONG_TEMPLATE_HORIZON_CAP, 2.0 * se_h1), 4))
        self.assertGreater(se_h1, 0.022)
        self.assertLess(h1_delta_pass, -STRONG_TEMPLATE_HORIZON_CAP)  # would fail flat 0.03!
        self.assertGreater(h1_delta_pass, -expected_cap)  # passes SE-calibrated cap!

        # Single-fold Phase-1 (pre_available=False): noisy dip PASSES!
        res_p1_pass = walk_forward_selection(c_uq_pass, s_uq, pre_available=False)
        self.assertTrue(res_p1_pass["strong_template_guard"])
        self.assertAlmostEqual(res_p1_pass["uq_horizon_caps"]["1"], expected_cap, places=4)
        self.assertGreater(res_p1_pass["uq_horizon_caps"]["1"], STRONG_TEMPLATE_HORIZON_CAP)
        self.assertLessEqual(res_p1_pass["uq_horizon_caps"]["1"], WALK_FORWARD_HORIZON_MAX_CAP)
        self.assertTrue(res_p1_pass["passed"], res_p1_pass)

        # _two_fold_prelim=True Phase-1: reports identical SE-calibrated uq_horizon_caps and PASSES!
        res_prelim_pass = walk_forward_selection(c_uq_pass, s_uq, pre_available=False, _two_fold_prelim=True)
        self.assertAlmostEqual(res_prelim_pass["uq_horizon_caps"]["1"], expected_cap, places=4)
        self.assertTrue(res_prelim_pass["passed"], res_prelim_pass)

        # Genuine crash (~ -0.085 < -expected_cap) with similar se_h -> FAILS in single-fold Phase-1!
        noisy_h1_crash = [0.72, 0.72, 0.99, 0.99] * 3
        c_uq_crash = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: noisy_h1_crash, 6: [0.58] * 12, 24: [0.58] * 12},
        )
        h1_delta_crash = c_uq_crash.horizon_scores()[1] - s_uq.horizon_scores()[1]
        self.assertLess(h1_delta_crash, -WALK_FORWARD_HORIZON_MAX_CAP - 0.01)
        res_p1_crash = walk_forward_selection(c_uq_crash, s_uq, pre_available=False)
        self.assertFalse(res_p1_crash["passed"], res_p1_crash)
        self.assertEqual(res_p1_crash["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_p1_crash["tripped_horizon"], 1)
        self.assertLessEqual(res_p1_crash["tripped_horizon_cap"], WALK_FORWARD_HORIZON_MAX_CAP)

        # Uniform zero-SE dip (-0.04) falls back to STRONG_TEMPLATE_HORIZON_CAP (0.03) and FAILS!
        c_uq_zero_se = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [start_err + 0.04] * 12, 6: [0.62] * 12, 24: [0.62] * 12},
        )
        res_zero_se = walk_forward_selection(c_uq_zero_se, s_uq, pre_available=False)
        self.assertFalse(res_zero_se["passed"], res_zero_se)
        self.assertEqual(res_zero_se["reason"], "horizon_loss_above_cap")
        self.assertAlmostEqual(res_zero_se["uq_horizon_caps"]["1"], STRONG_TEMPLATE_HORIZON_CAP, places=4)

        # Huge SE (> 0.05) clamps cleanly at WALK_FORWARD_HORIZON_MAX_CAP (0.06)
        huge_se_h1 = [0.50, 0.50, 1.05, 1.05] * 3
        c_uq_huge_se = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: huge_se_h1, 6: [0.60] * 12, 24: [0.60] * 12},
        )
        res_huge_se = walk_forward_selection(c_uq_huge_se, s_uq, pre_available=False)
        self.assertAlmostEqual(res_huge_se["uq_horizon_caps"]["1"], WALK_FORWARD_HORIZON_MAX_CAP, places=4)

    def test_phase2_strong_template_wf_horizon_cap_scales_with_se_and_catches_real_crash(self) -> None:
        """Phase-2 two-fold wf_h uses the identical SE-calibrated cap formula on wf_h_se[h]."""

        horizons = (1, 6, 24)
        start_err = 0.78  # strong start = 0.22
        s_uq = _make_block_eval([start_err] * 12, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([start_err] * 12, stage_name="calibration_pre", horizons=horizons)

        # Noisy h=1 across both UQ and PRE (length-3 block regimes matching moving-block SE):
        # mean wf_h ~ -0.04, se_wf_h ~ 0.03+ -> cap ~ 0.06 -> PASSES!
        noisy_h1 = [0.60, 0.60, 0.60, 0.99, 0.99, 0.99] * 2
        c_uq = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: noisy_h1, 6: [0.62] * 12, 24: [0.62] * 12},
        )
        c_pre = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: noisy_h1, 6: [0.68] * 12, 24: [0.68] * 12},
        )
        s_u = paired_block_se_stats(c_uq, s_uq)["horizons"][1]
        s_p = paired_block_se_stats(c_pre, s_pre)["horizons"][1]
        s_wf = 0.5 * math.sqrt(s_u**2 + s_p**2)
        expected_wf_cap = min(WALK_FORWARD_HORIZON_MAX_CAP, round(max(STRONG_TEMPLATE_HORIZON_CAP, 2.0 * s_wf), 4))
        wf_h1 = 0.5 * (
            (c_uq.horizon_scores()[1] - s_uq.horizon_scores()[1])
            + (c_pre.horizon_scores()[1] - s_pre.horizon_scores()[1])
        )
        self.assertGreater(s_wf, 0.025)
        self.assertLess(wf_h1, -STRONG_TEMPLATE_HORIZON_CAP)  # would fail flat 0.03!
        self.assertGreater(wf_h1, -expected_wf_cap)  # passes SE-calibrated cap!

        res_pass = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre, start_pre=s_pre, pre_available=True)
        self.assertTrue(res_pass["passed"], res_pass)
        self.assertAlmostEqual(res_pass["wf_horizon_caps"]["1"], expected_wf_cap, places=4)
        self.assertGreater(res_pass["wf_horizon_caps"]["1"], STRONG_TEMPLATE_HORIZON_CAP)

        # Genuine two-fold crash (~ -0.085 < -0.06) -> FAILS Phase-2!
        crash_h1 = [0.65, 0.65, 0.65, 1.03, 1.03, 1.03] * 2
        c_uq_bad = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: crash_h1, 6: [0.58] * 12, 24: [0.58] * 12},
        )
        c_pre_bad = _make_block_eval(
            [start_err] * 12,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: crash_h1, 6: [0.64] * 12, 24: [0.64] * 12},
        )
        res_fail = walk_forward_selection(
            c_uq_bad, s_uq, candidate_pre=c_pre_bad, start_pre=s_pre, pre_available=True
        )
        self.assertFalse(res_fail["passed"], res_fail)
        self.assertEqual(res_fail["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_fail["tripped_horizon"], 1)
        self.assertEqual(res_fail["tripped_horizon_scope"], "walk_forward")

    def test_strong_uq_h_tripped_demoted_to_advisory_warning_when_wf_h_passes(self) -> None:
        """Single-fold UQ dip > cap becomes an advisory warning when two-fold wf_h >= -cap_h passes."""

        horizons = (1, 6, 24)
        start_err = 0.78  # strong start = 0.22, zero-SE uniform blocks -> cap = 0.03
        s_uq = _make_block_eval([start_err] * 10, stage_name="calibration_uq", horizons=horizons)
        s_pre = _make_block_eval([start_err] * 10, stage_name="calibration_pre", horizons=horizons)

        # UQ h=1 dips -0.045 (< -0.03), PRE h=1 dips -0.010 -> wf_h = -0.0275 >= -0.03 (PASSES!)
        c_uq = _make_block_eval(
            [start_err] * 10,
            stage_name="calibration_uq",
            horizons=horizons,
            horizon_errors={1: [start_err + 0.045] * 10, 6: [start_err - 0.09] * 10, 24: [start_err - 0.09] * 10},
        )
        c_pre_pass = _make_block_eval(
            [start_err] * 10,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [start_err + 0.010] * 10, 6: [start_err - 0.04] * 10, 24: [start_err - 0.04] * 10},
        )
        res_adv = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_pass, start_pre=s_pre, pre_available=True)
        self.assertTrue(res_adv["passed"], res_adv)
        self.assertEqual(res_adv["failed_gates"], [])
        self.assertIn("warnings", res_adv)
        self.assertTrue(
            any("strong_uq_horizon_dip" in w and "h=1" in w for w in res_adv["warnings"]),
            res_adv["warnings"],
        )

        # Contrast: when PRE h=1 ALSO dips -0.035 -> wf_h = -0.040 < -0.03 -> FAILS hard!
        c_pre_fail = _make_block_eval(
            [start_err] * 10,
            stage_name="calibration_pre",
            horizons=horizons,
            horizon_errors={1: [start_err + 0.035] * 10, 6: [start_err - 0.06] * 10, 24: [start_err - 0.06] * 10},
        )
        res_hard = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_fail, start_pre=s_pre, pre_available=True)
        self.assertFalse(res_hard["passed"], res_hard)
        self.assertEqual(res_hard["reason"], "horizon_loss_above_cap")
        self.assertEqual(res_hard["tripped_horizon_scope"], "walk_forward")


# ---------------------------------------------------------------------------
# 3. SE-Calibrated Strong-Template pre_floor
# ---------------------------------------------------------------------------


class TestV31SECalibratedStrongPreFloor(unittest.TestCase):
    def test_strong_pre_floor_se_calibrated_pass_fail_and_fallback(self) -> None:
        """V34: at start >= 0.15, pre_floor = -min(0.05, max(0.015, 1.65 * se_pre)) when wf_delta >= 0."""

        # 1) Large se_pre (> 0.0303) -> pre_floor capped at -0.05: -0.008 PASSES, -0.060 collapse FAILS!
        s_uq = _make_block_eval([0.78] * 12, stage_name="calibration_uq")  # start = 0.22
        c_uq = _make_block_eval([0.62] * 12, stage_name="calibration_uq")  # uq_delta = +0.16
        s_pre = _make_block_eval([0.78] * 12, stage_name="calibration_pre")

        # Length-3 block regimes give se_pre >= 0.0303 (clamped at -0.05) and pre_delta ~ -0.008
        c_pre_ok = _make_block_eval([0.67, 0.67, 0.67, 0.89, 0.89, 0.89] * 2, stage_name="calibration_pre")
        se_ok = paired_block_se_stats(c_pre_ok, s_pre)["se"]
        pre_d_ok = c_pre_ok.score() - s_pre.score()
        assert se_ok is not None
        self.assertGreaterEqual(se_ok, 0.0303)
        self.assertLess(pre_d_ok, -0.005)
        self.assertGreater(pre_d_ok, -0.013)

        res_ok = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_ok, start_pre=s_pre)
        self.assertTrue(res_ok["passed"], res_ok)
        self.assertTrue(res_ok.get("pre_noise_tolerated"))
        expected_floor_ok = round(-min(0.05, max(0.015, 1.65 * se_ok)), 6)
        self.assertAlmostEqual(res_ok["effective_pre_floor"], expected_floor_ok, places=6)
        self.assertAlmostEqual(res_ok["effective_pre_floor"], -0.05, places=4)

        # Genuine pre overfitting collapse (-0.06 < -0.05) with similar se_pre -> FAILS!
        c_pre_bad = _make_block_eval([0.71, 0.71, 0.71, 0.96, 0.96, 0.96] * 2, stage_name="calibration_pre")
        pre_d_bad = c_pre_bad.score() - s_pre.score()
        self.assertLess(pre_d_bad, -0.055)
        res_bad = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_bad, start_pre=s_pre)
        self.assertFalse(res_bad["passed"], res_bad)
        self.assertEqual(res_bad["reason"], "pre_fold_regression")
        self.assertAlmostEqual(res_bad["effective_pre_floor"], -0.05, places=4)

        # 2) Moderate se_pre (~ 0.015): floor scales linearly as -1.65 * se_pre (between -0.05 and -0.015)
        c_pre_mid = _make_block_eval([0.74, 0.74, 0.74, 0.825, 0.825, 0.825] * 2, stage_name="calibration_pre")
        se_mid = paired_block_se_stats(c_pre_mid, s_pre)["se"]
        assert se_mid is not None and 0.010 < se_mid < 0.025
        res_mid = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_mid, start_pre=s_pre)
        self.assertAlmostEqual(
            res_mid["effective_pre_floor"],
            round(-min(0.05, max(0.015, 1.65 * se_mid)), 6),
            places=6,
        )
        self.assertTrue(res_mid["passed"], res_mid)

        # 3) Fallback when se_pre is unavailable / zero (uniform pre errors): floor == -0.015!
        c_pre_fb_ok = _make_block_eval([0.790] * 12, stage_name="calibration_pre")  # pre_delta = -0.010 >= -0.015
        res_fb_ok = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_fb_ok, start_pre=s_pre)
        self.assertAlmostEqual(res_fb_ok["effective_pre_floor"], -0.015, places=6)
        self.assertTrue(res_fb_ok["passed"], res_fb_ok)

        c_pre_fb_fail = _make_block_eval([0.802] * 12, stage_name="calibration_pre")  # pre_delta = -0.022 < -0.015
        res_fb_fail = walk_forward_selection(c_uq, s_uq, candidate_pre=c_pre_fb_fail, start_pre=s_pre)
        self.assertAlmostEqual(res_fb_fail["effective_pre_floor"], -0.015, places=6)
        self.assertFalse(res_fb_fail["passed"], res_fb_fail)
        self.assertEqual(res_fb_fail["reason"], "pre_fold_regression")

        # 4) Monotonicity across strong range: start=0.16 uses same calibrated formula (no cliff inversion)
        s_uq_16 = _make_block_eval([0.84] * 12, stage_name="calibration_uq")
        c_uq_16 = _make_block_eval([0.68] * 12, stage_name="calibration_uq")
        s_pre_16 = _make_block_eval([0.84] * 12, stage_name="calibration_pre")
        c_pre_16 = _make_block_eval([0.73, 0.73, 0.73, 0.95, 0.95, 0.95] * 2, stage_name="calibration_pre")
        res_16 = walk_forward_selection(c_uq_16, s_uq_16, candidate_pre=c_pre_16, start_pre=s_pre_16)
        self.assertAlmostEqual(res_16["effective_pre_floor"], -0.05, places=4)
        self.assertTrue(res_16["passed"], res_16)


# ---------------------------------------------------------------------------
# 4. Superset-Keyed Probe Cache Helper & Two-Tier Inline + Standalone Plumbing
# ---------------------------------------------------------------------------


class TestV31TwoTierInlineProbes(unittest.TestCase):
    def test_lookup_probe_cache_superset_semantics(self) -> None:
        p10 = _make_probe_summary(sample_size=10, passed=4, total=4)
        p16 = _make_probe_summary(sample_size=16, passed=3, total=4)
        p24 = _make_probe_summary(sample_size=24, passed=2, total=4)

        # Superset-only hit: 24 satisfies 10, while 10 NEVER satisfies 24
        only_10: dict[Any, dict[str, Any]] = {("dig_a", 10): p10}
        self.assertIs(_lookup_probe_cache(only_10, "dig_a", 10), p10)
        self.assertIsNone(_lookup_probe_cache(only_10, "dig_a", 24))
        self.assertIsNone(_lookup_probe_cache(only_10, "other", 10))
        self.assertIsNone(_lookup_probe_cache(only_10, None, 10))

        only_24: dict[Any, dict[str, Any]] = {("dig_a", 24): p24}
        self.assertIs(_lookup_probe_cache(only_24, "dig_a", 10), p24)
        self.assertIs(_lookup_probe_cache(only_24, "dig_a", 24), p24)
        self.assertIsNone(_lookup_probe_cache(only_24, "dig_a", 25))

        # Smallest cached_n >= required_n selected; pop=True removes only matched entry
        multi: dict[Any, dict[str, Any]] = {("dig_a", 24): p24, ("dig_a", 10): p10, ("dig_a", 16): p16}
        self.assertIs(_lookup_probe_cache(multi, "dig_a", 10), p10)
        self.assertIs(_lookup_probe_cache(multi, "dig_a", 12), p16)
        self.assertIs(_lookup_probe_cache(multi, "dig_a", 20), p24)
        popped = _lookup_probe_cache(multi, "dig_a", 12, pop=True)
        self.assertIs(popped, p16)
        self.assertNotIn(("dig_a", 16), multi)
        self.assertIn(("dig_a", 10), multi)
        self.assertIn(("dig_a", 24), multi)

    def _make_tools(
        self,
        tmp: Path,
        *,
        start_eval: Evaluation,
        start_probes: dict[str, Any],
        require_probes: bool = True,
        min_probe_pass_rate: float = 0.70,
        reuse_local: bool = True,
    ) -> tuple[EpisodeTools, list[tuple[str, dict[str, Any]]], Path]:
        bench = _make_bench_with_probes()
        root = tmp / "ep"
        sub_dir = root / "work" / "submission"
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "predictor.py").write_text(
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
            encoding="utf-8",
        )
        start_prog = tmp / "start_prog"
        start_prog.mkdir(parents=True, exist_ok=True)
        (start_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
        start_rep = _make_report(start_eval.score())
        start_rec = {
            "n": None,
            "digest": "start_digest_v31",
            "program": str(start_prog),
            "start": True,
            "local": tools_mod._summary(start_rep),
            "report": start_rep,
            "evaluation": start_eval,
            "probes": start_probes,
            "healthy": True,
        }
        rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
        events: list[tuple[str, dict[str, Any]]] = []
        tools = EpisodeTools(
            bench=bench,
            root=root,
            runtime=rt,
            limits=Limits(fit_seconds=10.0, forecast_seconds=5.0, total_seconds=30.0),
            deadline=clock.now() + 600.0,
            usage=lambda: {"tokens": 0},
            event=lambda kind, body: events.append((kind, body)),
            start=start_rec,
            programs=tmp / "programs",
            selection_policy=WALK_FORWARD_SELECTION,
            reuse_local=reuse_local,
            require_probes=require_probes,
            min_probe_pass_rate=min_probe_pass_rate,
        )
        return tools, events, sub_dir

    def test_evaluate_local_10_to_submit_24_upgrade_fail_closed_to_superset_hit(self) -> None:
        """Full lifecycle: evaluate_local(10) inline -> submit(24) upgrade & fail-closed -> evaluate_local(10) hit."""

        with tempfile.TemporaryDirectory() as tmp:
            s_uq = _make_block_eval([0.90] * 10, stage_name=LOCAL_STAGE)
            c_uq = _make_block_eval([0.75] * 10, stage_name=LOCAL_STAGE)  # strong +0.15 gain
            start_probes = _make_probe_summary(sample_size=24, passed=4, total=4)
            tools, events, sub_dir = self._make_tools(Path(tmp), start_eval=s_uq, start_probes=start_probes)
            expected_digest = tools_mod.submission_digest_of(sub_dir)
            assert expected_digest is not None

            plan_calls: list[int] = []
            probe_calls: list[tuple[int, bool]] = []  # (sample_size, had_precomputed_runs)

            def fake_plan(_bench: Any, _stage: str = LOCAL_STAGE, *, sample_size: int = 24) -> list[ProbeScenario]:
                plan_calls.append(int(sample_size))
                return [ProbeScenario(ask=np.arange(int(sample_size), dtype=np.int64), stage_future=None)]

            def fake_judge(
                _bench: Any,
                _program: Path,
                _stage: str,
                _runtime: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
                probe_scenarios: list[ProbeScenario] | None = None,
                **_kw: Any,
            ) -> Any:
                rep = _make_report(c_uq.score())
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return rep, c_uq, runs
                return rep, c_uq

            def fake_run_probes(
                _bench: Any,
                _program: Path,
                _runtime: Any,
                *,
                sample_size: int = 24,
                precomputed_runs: Any = None,
                **_kw: Any,
            ) -> dict[str, Any]:
                n = int(sample_size)
                probe_calls.append((n, precomputed_runs is not None))
                # 10-sample optimistic pass (4/4 = 1.0); 24-sample exposes failure (2/4 = 0.50 < 0.70)!
                if n <= LOCAL_EVAL_PROBE_SAMPLE_SIZE:
                    return _make_probe_summary(sample_size=n, passed=4, total=4)
                return _make_probe_summary(sample_size=n, passed=2, total=4)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", side_effect=fake_plan),
                mock.patch.object(tools_mod, "judge_program", side_effect=fake_judge),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes),
            ):
                # 1) evaluate_local() runs 10 inline probes, caches (digest, 10), reports fast_eval
                ev1 = tools.evaluate_local()
                self.assertEqual(plan_calls, [10])
                self.assertEqual(probe_calls, [(10, True)])
                self.assertEqual(ev1["probe_sample_size"], 10)
                self.assertEqual(ev1["probe_tier"], "fast_eval")
                self.assertEqual(ev1["local_selection"]["probe_sample_size"], 10)
                self.assertEqual(ev1["local_selection"]["probe_tier"], "fast_eval")
                self.assertEqual(ev1["probes"]["sample_size"], 10)
                self.assertTrue(ev1["local_selection"]["passed"], ev1)
                self.assertIn((expected_digest, 10), tools._local_probe_cache)
                self.assertNotIn((expected_digest, 24), tools._local_probe_cache)
                self.assertEqual(tools._inline_probe_results, {})
                self.assertEqual(events[-1][1]["probe_sample_size"], 10)
                self.assertEqual(events[-1][1]["probe_tier"], "fast_eval")

                # 2) submit() on SAME digest MUST NOT accept (digest, 10); upgrades to 24 and FAILS CLOSED!
                sub = tools.submit("attempt submit after 10-sample pass")
                self.assertEqual(probe_calls, [(10, True), (24, False)])
                self.assertEqual(sub["probe_sample_size"], 24)
                self.assertEqual(sub["probe_tier"], "submit_full")
                self.assertEqual(sub["local_selection"]["probe_sample_size"], 24)
                self.assertEqual(sub["local_selection"]["probe_tier"], "submit_full")
                self.assertEqual(sub["probes"]["sample_size"], 24)
                self.assertAlmostEqual(sub["probes"]["pass_rate"], 0.50, places=4)
                self.assertFalse(sub["replaces_start"], sub)
                self.assertFalse(sub["local_selection"]["passed"], sub)
                self.assertTrue(sub["selection_rejected"])
                self.assertIn((expected_digest, 24), tools._local_probe_cache)
                self.assertNotIn((expected_digest, 10), tools._local_probe_cache)
                self.assertEqual(events[-1][1]["probe_sample_size"], 24)
                self.assertEqual(events[-1][1]["probe_tier"], "submit_full")

                # 3) Subsequent evaluate_local() on SAME digest hits (digest, 24) superset cache (0 new calls!)
                ev2 = tools.evaluate_local()
                self.assertEqual(probe_calls, [(10, True), (24, False)])
                self.assertEqual(ev2["probe_sample_size"], 10)
                self.assertEqual(ev2["probe_tier"], "fast_eval")
                self.assertEqual(ev2["probes"]["sample_size"], 24)
                self.assertAlmostEqual(ev2["probes"]["pass_rate"], 0.50, places=4)
                self.assertFalse(ev2["local_selection"]["passed"], ev2)

    def test_direct_submit_24_inline_and_ratchet_snapshot_enforce_submit_full(self) -> None:
        """Direct submit() runs 24 inline probes once; evaluate_ratchet_snapshot() ignores (digest, 10)."""

        with tempfile.TemporaryDirectory() as tmp:
            s_uq = _make_block_eval([0.90] * 10, stage_name=LOCAL_STAGE)
            c_uq = _make_block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
            start_probes = _make_probe_summary(sample_size=24, passed=4, total=4)
            tools, events, _sub_dir = self._make_tools(Path(tmp), start_eval=s_uq, start_probes=start_probes)

            plan_calls: list[int] = []
            probe_calls: list[tuple[int, bool]] = []

            def fake_plan(_bench: Any, _stage: str = LOCAL_STAGE, *, sample_size: int = 24) -> list[ProbeScenario]:
                plan_calls.append(int(sample_size))
                return [ProbeScenario(ask=np.arange(int(sample_size), dtype=np.int64), stage_future=None)]

            def fake_judge(
                _bench: Any,
                _program: Path,
                _stage: str,
                _runtime: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
                probe_scenarios: list[ProbeScenario] | None = None,
                **_kw: Any,
            ) -> Any:
                rep = _make_report(c_uq.score())
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return rep, c_uq, runs
                return rep, c_uq

            def fake_run_probes(
                _bench: Any,
                _program: Path,
                _runtime: Any,
                *,
                sample_size: int = 24,
                precomputed_runs: Any = None,
                **_kw: Any,
            ) -> dict[str, Any]:
                n = int(sample_size)
                probe_calls.append((n, precomputed_runs is not None))
                return _make_probe_summary(sample_size=n, passed=4, total=4)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", side_effect=fake_plan),
                mock.patch.object(tools_mod, "judge_program", side_effect=fake_judge),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes),
            ):
                # Direct submit() runs 24 inline probes once with zero standalone fallback
                sub = tools.submit("direct submit")
                self.assertEqual(plan_calls, [24])
                self.assertEqual(probe_calls, [(24, True)])
                self.assertTrue(sub["replaces_start"], sub)
                self.assertEqual(sub["probe_sample_size"], 24)
                self.assertEqual(sub["probe_tier"], "submit_full")
                self.assertEqual(sub["probes"]["sample_size"], 24)

                # Subsequent evaluate_local() on same digest reuses (digest, 24) superset cache
                ev = tools.evaluate_local()
                self.assertEqual(probe_calls, [(24, True)])
                self.assertEqual(ev["probe_sample_size"], 10)
                self.assertEqual(ev["probe_tier"], "fast_eval")
                self.assertEqual(ev["probes"]["sample_size"], 24)

                # Ratchet snapshot MUST ignore a pre-cached (digest, 10) and run 24-sample submit_full!
                ratch_prog = Path(tmp) / "ratchet_prog"
                ratch_prog.mkdir(parents=True, exist_ok=True)
                (ratch_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
                ratch_dig = "ratchet_digest_001"
                tools._local_probe_cache[(ratch_dig, 10)] = _make_probe_summary(sample_size=10, passed=4, total=4)

                ratch_res = tools.evaluate_ratchet_snapshot(ratch_prog, ratch_dig)
                self.assertIsNotNone(ratch_res)
                assert ratch_res is not None
                self.assertEqual(plan_calls, [24, 24])
                self.assertEqual(probe_calls, [(24, True), (24, True)])
                self.assertEqual(ratch_res["probe_sample_size"], 24)
                self.assertEqual(ratch_res["probe_tier"], "submit_full")
                self.assertEqual(ratch_res["local_selection"]["probe_sample_size"], 24)
                self.assertEqual(ratch_res["local_selection"]["probe_tier"], "submit_full")
                self.assertEqual(ratch_res["probes"]["sample_size"], 24)
                self.assertEqual(events[-1][1]["probe_sample_size"], 24)
                self.assertEqual(events[-1][1]["probe_tier"], "submit_full")

                # Ratchet snapshot also FAILS CLOSED when 24-sample probes fail despite cached (digest, 10) pass
                ratch_dig_fail = "ratchet_digest_fail_002"
                tools._local_probe_cache[(ratch_dig_fail, 10)] = _make_probe_summary(
                    sample_size=10, passed=4, total=4
                )
                with mock.patch.object(
                    tools_mod,
                    "run_local_counterfactual_probes",
                    return_value=_make_probe_summary(sample_size=24, passed=1, total=4),
                ):
                    ratch_fail = tools.evaluate_ratchet_snapshot(ratch_prog, ratch_dig_fail)
                self.assertIsNone(ratch_fail)
                self.assertEqual(events[-1][1]["probe_sample_size"], 24)
                self.assertEqual(events[-1][1]["probe_tier"], "submit_full")
                self.assertFalse(events[-1][1]["local_selection"]["passed"])

    def test_inline_10_error_does_not_leak_to_submit_24(self) -> None:
        """A transient 10-sample inline error is consumed by evaluate_local(10) and never blocks submit(24) retry."""

        with tempfile.TemporaryDirectory() as tmp:
            s_uq = _make_block_eval([0.90] * 10, stage_name=LOCAL_STAGE)
            c_uq = _make_block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
            start_probes = _make_probe_summary(sample_size=24, passed=4, total=4)
            tools, _events, sub_dir = self._make_tools(Path(tmp), start_eval=s_uq, start_probes=start_probes)
            expected_digest = tools_mod.submission_digest_of(sub_dir)
            assert expected_digest is not None

            probe_calls: list[int] = []

            def fake_plan(_bench: Any, _stage: str = LOCAL_STAGE, *, sample_size: int = 24) -> list[ProbeScenario]:
                return [ProbeScenario(ask=np.arange(int(sample_size), dtype=np.int64), stage_future=None)]

            def fake_judge(
                _bench: Any,
                _program: Path,
                _stage: str,
                _runtime: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
                probe_scenarios: list[ProbeScenario] | None = None,
                **_kw: Any,
            ) -> Any:
                rep = _make_report(c_uq.score())
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return rep, c_uq, runs
                return rep, c_uq

            def fake_run_probes(
                _bench: Any,
                _program: Path,
                _runtime: Any,
                *,
                sample_size: int = 24,
                **_kw: Any,
            ) -> dict[str, Any]:
                n = int(sample_size)
                probe_calls.append(n)
                if n <= LOCAL_EVAL_PROBE_SAMPLE_SIZE:
                    return _make_probe_summary(sample_size=n, passed=0, total=4, status="error", error="transient")
                return _make_probe_summary(sample_size=n, passed=4, total=4)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", side_effect=fake_plan),
                mock.patch.object(tools_mod, "judge_program", side_effect=fake_judge),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes),
            ):
                ev = tools.evaluate_local()
                self.assertEqual(probe_calls, [10])
                self.assertEqual(ev["probes"]["status"], "error")
                self.assertFalse(ev["local_selection"]["passed"])
                # Transient error MUST NOT poison _local_probe_cache
                self.assertNotIn((expected_digest, 10), tools._local_probe_cache)

                # submit() runs fresh 24-sample check and passes!
                sub = tools.submit("retry at full 24-sample")
                self.assertEqual(probe_calls, [10, 24])
                self.assertTrue(sub["replaces_start"], sub)
                self.assertEqual(sub["probes"]["sample_size"], 24)
                self.assertIn((expected_digest, 24), tools._local_probe_cache)


if __name__ == "__main__":
    unittest.main()
