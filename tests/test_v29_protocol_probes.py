"""V29 Protocol, Partition Floor, Partial-Target Scoring, and Probe Sample-Size Tests.

Covers:
1. [P0-1] Per-target sparse-sensor eligibility (``origins.py``) and partial-target scoring
   (``scoring.py``, ``harness.py``, ``suite.py``, ``gates.py``, ``judge.py``):
   - Legacy ``min_history_finite=None`` stays 100% bit-for-bit identical (contiguous cross-target AND).
   - ``NEON_CRAM``/``NEON_LIRO``-like sparse panels (one sensor offline across ``calibration_uq``,
     other targets healthy) recover healthy ``calibration_uq`` & ``calibration_pre`` origins, clean
     finite scores without NaN leakage, exact per-cell ``n``/``eligible``, accurate ``coverage``,
     and clean ``gates.compare`` / ``suite.compare_suite`` verdicts.
   - Partially online targets (finite on a subset of origins, including rows with finite label but
     NaN lag-0 baseline) score strictly over their own eligible origins without NaN contamination or
     false missing-forecast penalties, while missing forecasts on valid cells remain penalized.
2. [P0-1/P0-2] Eligibility-aware partition minimum ``calibration_uq`` floor (``partitions.py``):
   - Rescues tiny ``uq_n=2`` (``NEON_BLWA``-like) and ``uq_n=3`` (``NEON_TOMB``-like) splits up to
     ``>= MIN_SPARSE_UQ_ELIGIBLE`` (10) while retaining healthy ``calibration_fit`` data, strictly
     preserving embargo, and leaving ``model_selection``/``validation``/``final_test`` untouched.
   - Leaves exact legacy boundaries untouched when ``min_history_finite is None`` or ``uq_n >= 10``.
   - Bounds leftward shift cleanly on tiny visible windows so ``calibration_fit`` retains at least
     half of visible eligible origins, and handles mirror ``fit_n=0, uq_n<10`` staggered deployments.
3. [P1-4] Local probe sample-size variance reduction & sparse-target sampling (``probes.py``):
   - Exports ``DEFAULT_LOCAL_PROBE_SAMPLE_SIZE == 24``.
   - Catches intermittent probe violations missed by ``sample_size=8`` while clamping cleanly to
     available origins and respecting explicit caller overrides.
   - Samples sparse partially-observed targets on origins with finite target lag-0 rather than
     wasting probe budget on offline timestamps.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.aquatics.loader import (
    calendar_doy_features,
    compute_aquatic_event_flag,
    do_saturation_mg_l,
    generate_synoptic_nwp_vintages,
    utc_to_step,
)
from ecogym.episodes.judge import Run, calibration_pre_stage, report_of
from ecogym.episodes.judge import score as judge_score
from ecogym.evaluation.gates import compare
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.probes import (
    DEFAULT_LOCAL_PROBE_SAMPLE_SIZE,
    _deterministic_sample_indices,
    run_counterfactual_probe,
)
from ecogym.evaluation.scoring import MISSING_PENALTY, block_sums, objective
from ecogym.evaluation.suite import TaskPair, compare_suite, report_horizon_scores
from ecogym.protocol.baselines import BaselineProfile
from ecogym.protocol.origins import eligible, eligible_cells, eligible_per_target
from ecogym.protocol.partitions import (
    MIN_SPARSE_FIT_ELIGIBLE,
    MIN_SPARSE_UQ_ELIGIBLE,
    STAGES,
    four_stage,
)
from ecogym.protocol.views import Origins, open_stage
from ecogym.solvers.base import SolverContext
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec, task_spec
from ecogym.task.suite import SuiteGates

load_domains()


def _build_neon_frame(
    days: int = 1400,
    *,
    site: str = "NEON_BARC",
    do_outages: tuple[tuple[int, int], ...] = (),
    chla_outages: tuple[tuple[int, int], ...] = (),
    all_outages: tuple[tuple[int, int], ...] = (),
    seed: int = 101,
) -> Frame:
    dspec = dataset_spec("neon_aquatics_daily")
    specs_1d = {c.name: c for c in dspec.columns if c.max_horizon is None}
    vspecs = {c.name: c for c in dspec.vintage_columns}
    start_step = utc_to_step(datetime(2017, 8, 20, tzinfo=UTC), 1)
    rng = np.random.default_rng(seed)

    steps = np.arange(start_step, start_step + days, dtype=np.int64)
    doy_sin, doy_cos = calendar_doy_features(steps, 1)
    air = 18.0 + 10.0 * doy_sin + rng.normal(0.0, 1.5, days)
    solar = np.clip(210.0 + 100.0 * doy_sin + rng.normal(0.0, 20.0, days), 20.0, 480.0)
    precip = np.where(rng.random(days) < 0.25, rng.exponential(3.0, days), 0.0)
    wind = np.clip(3.0 + rng.normal(0.0, 0.8, days), 0.3, 25.0)
    wt = np.clip(16.0 + 8.0 * doy_sin + 0.25 * (air - 18.0) + rng.normal(0.0, 0.5, days), 1.0, 38.0)
    do = np.clip(0.92 * do_saturation_mg_l(wt) + rng.normal(0.0, 0.3, days), 1.5, 18.0)
    chla = np.clip(12.0 + 4.0 * doy_sin + 0.03 * solar + rng.normal(0.0, 1.2, days), 0.5, 180.0)

    for lo, hi in do_outages:
        do[lo:hi] = np.nan
    for lo, hi in chla_outages:
        chla[lo:hi] = np.nan
    for lo, hi in all_outages:
        wt[lo:hi] = np.nan
        do[lo:hi] = np.nan
        chla[lo:hi] = np.nan

    cols = {
        "water_temperature": wt,
        "dissolved_oxygen": do,
        "chlorophyll_a": chla,
        "do_saturation": do_saturation_mg_l(wt),
        "air_temperature": air,
        "precipitation": precip,
        "solar_radiation": solar,
        "wind_speed": wind,
        "doy_sin": doy_sin,
        "doy_cos": doy_cos,
        "aquatic_event_flag": compute_aquatic_event_flag(wt, do, chla, steps=steps),
    }
    vintages = {
        site: generate_synoptic_nwp_vintages(
            dspec.id, site, steps, cols, max_horizon=7, steps_per_day=1
        )
    }
    return Frame.build(dspec.id, dspec.step, [(site, steps, cols)], specs_1d, vintages=vintages, vintage_specs=vspecs)


def _run_from_predictions(
    task: TaskSpec,
    pred_matrix: np.ndarray,
) -> Run:
    """Pack a ``(len(cells), n_origins)`` array into a ``judge.Run`` of shape ``(T, H, N)``."""

    n_origins = pred_matrix.shape[1]
    tensor = np.full((len(task.target_names), len(task.horizons), n_origins), np.nan, dtype=np.float64)
    for ci, cell in enumerate(task.cells):
        ti = task.target_names.index(cell.target)
        hi = task.horizons.index(cell.horizon)
        tensor[ti, hi, :] = pred_matrix[ci]
    return Run(tensor, "ok", [], fit_seconds=0.1, seconds=0.5, stderr="")


# ---- [P0-1] Per-Target Sparse-Sensor Eligibility & Partial-Target Scoring ----


class TestV29PerTargetSparseEligibilityAndScoring(unittest.TestCase):
    def test_cram_liro_offline_do_recovers_uq_origins_clean_scores_and_preserves_legacy(self) -> None:
        # Visible window = first 30% of 1400d = [0, 420).
        # Mimic NEON_CRAM / NEON_LIRO: DO has only 10 obs in early calibration_fit [20, 30),
        # completely offline [0, 20) and [30, 420) across calibration_uq, then back online in model_selection!
        frame = _build_neon_frame(
            days=1400,
            site="NEON_BARC",
            do_outages=((0, 20), (30, 420)),
            seed=29,
        )
        t_v29 = task_spec("aquatics.neon.lakes@1")
        t_legacy = replace(t_v29, protocol=replace(t_v29.protocol, min_history_finite=None))

        # 1) Legacy min_history_finite=None stays 100% bit-for-bit cross-target conjunction -> uq n=0!
        b_leg = Bench(t_legacy, frame, optimization=["NEON_BARC"])
        leg_uq = b_leg.stage("calibration_uq")
        self.assertEqual(leg_uq.size, 0)
        self.assertIsNone(leg_uq.cell_eligible)
        leg_run = _run_from_predictions(t_legacy, np.zeros((len(t_legacy.cells), 0), dtype=np.float64))
        leg_ev = judge_score(b_leg, leg_uq, leg_run, "legacy_empty")
        leg_rep = report_of(b_leg, leg_ev, leg_run)
        self.assertEqual(leg_rep["score"], MISSING_PENALTY)
        self.assertEqual(leg_rep["coverage"], 0.0)

        # 2) V29 min_history_finite=4 recovers healthy calibration_uq & calibration_pre origins!
        b_v29 = Bench(t_v29, frame, optimization=["NEON_BARC"])
        uq = b_v29.stage("calibration_uq")
        self.assertGreater(uq.size, 80)
        self.assertIsNotNone(uq.cell_eligible)
        assert uq.cell_eligible is not None

        # Verify WT & chla are eligible while DO is cleanly ineligible (0 origins) on calibration_uq
        opened_uq = open_stage(frame, b_v29.partitions, t_v29, "calibration_uq")
        per_tgt = eligible_per_target(opened_uq, t_v29)
        self.assertGreater(int(np.count_nonzero(per_tgt["water_temperature"])), 80)
        self.assertGreater(int(np.count_nonzero(per_tgt["chlorophyll_a"])), 80)
        self.assertEqual(int(np.count_nonzero(per_tgt["dissolved_oxygen"])), 0)
        np.testing.assert_array_equal(
            eligible(opened_uq, t_v29),
            per_tgt["water_temperature"] | per_tgt["dissolved_oxygen"] | per_tgt["chlorophyll_a"],
        )

        # calibration_pre_stage also recovers cleanly with cell_eligible attached
        pre_built = calibration_pre_stage(b_v29)
        self.assertIsNotNone(pre_built)
        assert pre_built is not None
        _, pre_stage = pre_built
        self.assertGreater(pre_stage.size, 40)
        self.assertIsNotNone(pre_stage.cell_eligible)

        # 3) Persistence / naive predictor (finite WT & chla, NaN for offline DO) -> score == 0.0, coverage == 1.0!
        naive_run = _run_from_predictions(t_v29, uq.baseline.copy())
        naive_ev = judge_score(b_v29, uq, naive_run, "naive")
        naive_rep = report_of(b_v29, naive_ev, naive_run)
        self.assertAlmostEqual(naive_rep["score"], 0.0, places=10)
        self.assertAlmostEqual(naive_rep["coverage"], 1.0, places=10)
        self.assertTrue(all(math.isfinite(x) for x in naive_rep["interval"]))
        h_naive = naive_ev.horizon_scores()
        self.assertEqual(sorted(h_naive.keys()), [1, 3, 7])
        for h_val in h_naive.values():
            self.assertAlmostEqual(h_val, 0.0, places=10)
        rep_h = report_horizon_scores(naive_rep)
        for h_val in rep_h.values():
            self.assertAlmostEqual(h_val, 0.0, places=10)

        cell_by_key = {row["cell"]: row for row in naive_rep["cells"]}
        for h in (1, 3, 7):
            wt_row = cell_by_key[f"water_temperature@{h}"]
            chla_row = cell_by_key[f"chlorophyll_a@{h}"]
            do_row = cell_by_key[f"dissolved_oxygen@{h}"]
            # V30 per-cell sparse eligibility retains valid short-horizon tail origins (h=1: 116, h=3: 114, h=7: 110)
            self.assertEqual(wt_row["eligible"], uq.size - (h - 1))
            self.assertEqual(wt_row["n"], wt_row["eligible"])
            self.assertAlmostEqual(wt_row["objective"], 0.0, places=10)
            self.assertEqual(chla_row["eligible"], uq.size - (h - 1))
            self.assertEqual(chla_row["n"], chla_row["eligible"])
            self.assertAlmostEqual(chla_row["objective"], 0.0, places=10)
            self.assertEqual(do_row["eligible"], 0)
            self.assertEqual(do_row["n"], 0)
            self.assertTrue(math.isnan(do_row["objective"]))
            self.assertTrue(math.isnan(do_row["skill"]))

        # 4) Improved predictor on WT & chla (with NaN DO) scores cleanly > 0, passes gates.compare & compare_suite!
        better_pred = np.where(
            np.isfinite(uq.observed),
            uq.observed + 0.5 * (uq.baseline - uq.observed),
            np.nan,
        )
        better_run = _run_from_predictions(t_v29, better_pred)
        better_ev = judge_score(b_v29, uq, better_run, "better")
        better_rep = report_of(b_v29, better_ev, better_run)
        self.assertAlmostEqual(better_rep["score"], 0.5, places=6)
        self.assertAlmostEqual(better_rep["coverage"], 1.0, places=10)

        dec = compare(better_ev, naive_ev, np.arange(uq.size), t_v29.gates, "v29-sparse-gate")
        self.assertTrue(dec.promoted, dec)
        do_verdicts = [v for v in dec.cells if v.cell.startswith("dissolved_oxygen@")]
        self.assertEqual(len(do_verdicts), 3)
        self.assertTrue(all(v.passed and v.reason == "no_eligible_origins" for v in do_verdicts))

        suite_dec = compare_suite(
            [TaskPair("NEON_CRAM", (better_ev,), (naive_ev,))],
            SuiteGates(min_delta=0.005, confidence=0.95),
            "v29-sparse-suite",
            deterministic=True,
        )
        self.assertTrue(suite_dec.adopted, suite_dec)
        self.assertAlmostEqual(suite_dec.delta, 0.5, places=6)
        self.assertTrue(all(math.isfinite(v) for v in suite_dec.horizons.values()))
        self.assertEqual(sorted(suite_dec.horizons.keys()), [1, 3, 7])
        self.assertNotIn("dissolved_oxygen@1", suite_dec.cells)

        # 5) End-to-end Bench.evaluate + diagnostics on expert preset produces clean finite score & ok diagnostics!
        ev_exp = b_v29.evaluate(b_v29.preset("expert"), "calibration_uq")
        self.assertTrue(math.isfinite(ev_exp.score()))
        diag_exp = b_v29.evaluate_diagnostics(ev_exp)
        wp_exp = diag_exp["diagnostics"]["aquatics.water_physics@1"]
        self.assertEqual(wp_exp["diagnostic_status"], "ok")
        self.assertGreater(wp_exp["n_checked"], 0)
        self.assertTrue(wp_exp["passed"])

        # 6) Missing forecasts on a VALID cell (half of WT@1 set to NaN) STILL penalizes score & coverage!
        missing_wt = better_pred.copy()
        wt1_idx = [c.key for c in uq.cells].index("water_temperature@1")
        missing_wt[wt1_idx, : uq.size // 2] = np.nan
        miss_run = _run_from_predictions(t_v29, missing_wt)
        miss_ev = judge_score(b_v29, uq, miss_run, "miss_wt")
        miss_rep = report_of(b_v29, miss_ev, miss_run)
        self.assertLess(miss_rep["coverage"], 1.0)
        self.assertLess(miss_rep["score"], better_rep["score"] - 0.05)

    def test_partial_target_online_and_nan_baseline_masking_no_nan_contamination(self) -> None:
        # Construct a stage where:
        # - y1 is finite everywhere (all origins eligible)
        # - y2 is finite only on [15..35), AND at idx 40 y2[40]=NaN (lag-0 NaN -> baseline NaN)
        #   while y2[41]=10.0 (horizon-1 label finite!).
        n = 55
        steps = np.arange(5000, 5000 + n, dtype=np.int64)
        y1 = 10.0 + np.sin(np.arange(n) * 0.2)
        y2 = np.full(n, np.nan, dtype=np.float64)
        y2[15:36] = 20.0 + np.cos(np.arange(21) * 0.3)
        y2[41] = 21.0  # finite label at t+1 for origin 40, while lag-0 y2[40] is NaN!
        specs = {
            "y1": ColumnSpec("y1", "state", "u", required=True),
            "y2": ColumnSpec("y2", "state", "u", required=True),
        }
        frame = Frame.build("syn_partial", "1d", [("A", steps, {"y1": y1, "y2": y2})], specs)
        mask = np.ones(n, dtype=bool)
        origins = Origins(
            frame,
            np.arange(n, dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            target_names=("y1", "y2"),
        )
        task = TaskSpec(
            id="syn.partial@1",
            title="Partial",
            dataset="syn_partial",
            episodes=("A",),
            targets=(Target("y1", 0.5), Target("y2", 0.5)),
            horizons=(1,),
            history_steps=8,
            history_scope="partition",
            exogenous_roles=(),
            fill_age={},
            min_coverage=0.2,
            block_steps=5,
            season_steps=1,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(min_history_finite=4),
            gates=GateSpec(),
        )
        raw_cell_elig = eligible_cells(origins, task)
        admitted = eligible(origins, task)
        chosen = origins.take(admitted)
        cell_elig = raw_cell_elig[:, admitted]
        # Verify y2 is ineligible at origin 40 (even though label y2[41] is finite)
        idx_40_in_chosen = int(np.flatnonzero(chosen.time == steps[40])[0])
        self.assertFalse(bool(cell_elig[1, idx_40_in_chosen]))
        self.assertTrue(bool(cell_elig[0, idx_40_in_chosen]))

        obs = np.stack([chosen.label("y1", 1), chosen.label("y2", 1)])
        base = np.stack([chosen.past("y1", 0), chosen.past("y2", 0)])
        # Predictor outputs finite predictions everywhere (including origin 40 for y2 where base is NaN!)
        pred = np.where(np.isfinite(obs), obs + 0.5 * np.where(np.isfinite(base - obs), base - obs, 0.0), 20.0)
        bs = block_sums(
            pred - obs,
            base - obs,
            np.floor_divide(chosen.time, 5),
            np.array([1.0, 1.0]),
            cell_eligible=cell_elig,
        )
        tot = bs.total()
        self.assertTrue(np.all(np.isfinite(tot.sse_method)))
        self.assertTrue(np.all(np.isfinite(tot.sse_base)))
        # y2 eligible count equals exact number of y2-eligible origins (17), NOT all admitted origins!
        expected_y2_elig = int(np.count_nonzero(cell_elig[1]))
        self.assertGreater(expected_y2_elig, 10)
        self.assertLess(expected_y2_elig, chosen.size)
        self.assertEqual(int(tot.eligible[1, 0]), expected_y2_elig)
        self.assertEqual(int(tot.n[1, 0]), expected_y2_elig)
        score_val = float(objective(tot, np.array([0.5, 0.5]))[0])
        self.assertAlmostEqual(score_val, 0.5, places=6)


# ---- [P0-1/P0-2] Eligibility-Aware Partition Minimum uq Origin Floor ----


class TestV29PartitionMinimumUqFloor(unittest.TestCase):
    def test_rescues_blwa_and_tomb_tiny_uq_to_floor_preserving_embargo_and_protected_stages(self) -> None:
        t_v29 = task_spec("aquatics.neon.lakes@1")
        t_legacy = replace(t_v29, protocol=replace(t_v29.protocol, min_history_finite=None))

        # Visible window = first 30% of 1400d = [0, 420); default 70% cut = 294 -> embargo 7 -> uq = [301, 420).
        # Case A (BLWA-like, default uq_n = 2): wipe ALL targets on [301, 405), leaving only 15 days [405, 420)
        # at the end of calibration_uq (rows 408..412 have >=4 finite history & h=7 labels -> only 2..5 eligible!).
        # Specifically: keep [405, 420) finite for 15 days -> lag0+3 history = idx 408..412 -> 5 origins;
        # keep [407, 420) finite (13 days) -> idx 410..412 -> exactly 3 origins (TOMB-like)!
        # keep [408, 420) finite (12 days) -> idx 411..412 -> exactly 2 origins (BLWA-like)!
        # Under V30 per-cell eligibility, 12d/13d tails recover short-horizon h=1/h=3 origins (8 and 9 origins,
        # still < MIN_SPARSE_UQ_ELIGIBLE=10) and are still rescued to >= 10 by the partition guard!
        for label, outage_end, expected_unfixed in (
            ("BLWA_n2", 408, 8),
            ("TOMB_n3", 407, 9),
        ):
            with self.subTest(case=label):
                frame = _build_neon_frame(
                    days=1400,
                    site="NEON_BARC",
                    all_outages=((301, outage_end),),
                    seed=77,
                )
                # Confirm legacy cut really had uq_n == expected_unfixed under V29 per-target eligibility!
                p_leg = four_stage(frame, t_legacy, ["NEON_BARC"])
                raw_uq = open_stage(frame, p_leg, t_v29, "calibration_uq")
                self.assertEqual(int(np.count_nonzero(eligible(raw_uq, t_v29))), expected_unfixed)

                # V29 partition guard rescues uq_n from 2/3 up to >= MIN_SPARSE_UQ_ELIGIBLE (10)!
                p_v29 = four_stage(frame, t_v29, ["NEON_BARC"])
                b_v29 = Bench(t_v29, frame, optimization=["NEON_BARC"])
                fit_n = b_v29.stage("calibration_fit").size
                uq_n = b_v29.stage("calibration_uq").size
                self.assertGreaterEqual(uq_n, MIN_SPARSE_UQ_ELIGIBLE, f"{label}: uq_n={uq_n}")
                self.assertGreaterEqual(fit_n, MIN_SPARSE_FIT_ELIGIBLE, f"{label}: fit_n={fit_n}")

                # Embargo strictly preserved; a & uq_end & hidden/sealed stages bit-for-bit untouched!
                fit_start, fit_end = p_v29.intervals["calibration_fit"]["NEON_BARC"]
                uq_start, uq_end = p_v29.intervals["calibration_uq"]["NEON_BARC"]
                self.assertEqual(fit_start, p_leg.intervals["calibration_fit"]["NEON_BARC"][0])
                self.assertEqual(uq_end, p_leg.intervals["calibration_uq"]["NEON_BARC"][1])
                self.assertGreaterEqual(uq_start - (fit_end - 1), t_v29.protocol.embargo)
                for protected in ("model_selection", "validation", "final_test"):
                    self.assertEqual(
                        p_v29.intervals[protected]["NEON_BARC"],
                        p_leg.intervals[protected]["NEON_BARC"],
                    )

                # Legacy min_history_finite=None NEVER shifts boundaries
                self.assertEqual(
                    p_leg.intervals["calibration_uq"]["NEON_BARC"],
                    four_stage(_build_neon_frame(days=1400, seed=77), t_legacy, ["NEON_BARC"]).intervals[
                        "calibration_uq"
                    ]["NEON_BARC"],
                )

    def test_preserves_exact_boundaries_when_uq_already_meets_floor(self) -> None:
        frame = _build_neon_frame(days=1400, site="NEON_BARC", seed=88)
        t_v29 = task_spec("aquatics.neon.lakes@1")
        t_legacy = replace(t_v29, protocol=replace(t_v29.protocol, min_history_finite=None))
        p_leg = four_stage(frame, t_legacy, ["NEON_BARC"])
        p_v29 = four_stage(frame, t_v29, ["NEON_BARC"])
        for stage in STAGES:
            self.assertEqual(p_v29.intervals[stage]["NEON_BARC"], p_leg.intervals[stage]["NEON_BARC"])
            self.assertEqual(p_v29.rows[stage]["NEON_BARC"], p_leg.rows[stage]["NEON_BARC"])

    def test_bounds_shift_to_retain_half_visible_origins_on_very_sparse_window(self) -> None:
        # Small sparse visible window where reaching uq_n=10 would starve fit below half of visible origins.
        # Construct a 1-horizon daily series with visible [0, 60) (default 70% cut=42, embargo=2, uq=[43, 60)),
        # keeping valid rows only on [26, 45) (19 rows) and [56, 60) (4 rows -> 2 eligible in default uq).
        # Total visible eligible = 19 -> min_healthy_fit = min(20, 19 // 2) = 9.
        # Shifting to uq_n=10 would drop fit_n below 9, so the guard must cap its shift at c_bounded:
        # strictly improving uq_n > 2 while keeping fit_n >= total_visible_elig // 2 (9)!
        days = 200
        steps = np.arange(8000, 8000 + days, dtype=np.int64)
        y = 10.0 + np.sin(np.arange(days) * 0.15)
        y[:26] = np.nan
        y[45:56] = np.nan
        specs = {"y": ColumnSpec("y", "state", "u", required=True)}
        frame = Frame.build("syn_tiny_vis", "1d", [("A", steps, {"y": y})], specs)
        proto = ProtocolSpec(
            train_fraction=0.6,
            feedback_fraction=0.5,
            development_fraction=0.2,
            feedback_gap=1,
            embargo=2,
            calibration_percent=70,
            min_fit_origins=5,
            min_fit_blocks=1,
            min_uq_rows=10,
            min_uq_blocks=1,
            min_history_finite=2,
        )
        task = TaskSpec(
            id="syn.tiny_vis@1",
            title="TinyVisible",
            dataset="syn_tiny_vis",
            episodes=("A",),
            targets=(Target("y", 1.0),),
            horizons=(1,),
            history_steps=4,
            history_scope="partition",
            exogenous_roles=(),
            fill_age={},
            min_coverage=0.2,
            block_steps=5,
            season_steps=1,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=proto,
            gates=GateSpec(),
        )
        t_leg = replace(task, protocol=replace(proto, min_history_finite=None))
        p_leg = four_stage(frame, t_leg, ["A"])
        raw_uq = open_stage(frame, p_leg, task, "calibration_uq")
        self.assertEqual(int(np.count_nonzero(eligible(raw_uq, task))), 2)

        b_v29 = Bench(task, frame, optimization=["A"])
        fit_n = b_v29.stage("calibration_fit").size
        uq_n = b_v29.stage("calibration_uq").size
        self.assertGreater(uq_n, 2)
        self.assertLess(uq_n, MIN_SPARSE_UQ_ELIGIBLE)
        self.assertGreaterEqual(fit_n, 9)

    def test_mirror_staggered_deployment_fit_zero_and_tiny_uq_rescues_fit(self) -> None:
        # All targets absent across calibration_fit [0, 301) and part of uq [301, 400), leaving fit_n=0, uq_n=10.
        frame = _build_neon_frame(
            days=1400,
            site="NEON_BARC",
            all_outages=((0, 390),),
            seed=93,
        )
        t_v29 = task_spec("aquatics.neon.lakes@1")
        b_v29 = Bench(t_v29, frame, optimization=["NEON_BARC"])
        self.assertGreater(b_v29.stage("calibration_fit").size, 0)
        self.assertGreater(b_v29.stage("calibration_uq").size, 0)


# ---- [P1-4] Local Probe Sample Size Variance Reduction & Sparse-Target Probes ----


class TestV29LocalProbeSampleSizeAndSparseProbes(unittest.TestCase):
    def test_default_local_probe_sample_size_24_catches_intermittent_violation_missed_by_8(self) -> None:
        self.assertEqual(DEFAULT_LOCAL_PROBE_SAMPLE_SIZE, 24)

        n = 96
        times = np.arange(10_000, 10_000 + n, dtype=np.int64)
        y = np.linspace(15.0, 25.0, n)
        x = np.linspace(1.0, 10.0, n)
        specs = {
            "y": ColumnSpec("y", "state", "u", required=True),
            "x": ColumnSpec("x", "action", "u", required=True),
        }
        frame = Frame.build("syn_probe_ss", "1h", [("A", times, {"y": y, "x": x})], specs)
        task = TaskSpec(
            id="syn.probe_ss@1",
            title="ProbeSampleSize",
            dataset="syn_probe_ss",
            episodes=("A",),
            targets=(Target("y", 1.0),),
            horizons=(1,),
            history_steps=2,
            history_scope="partition",
            exogenous_roles=("action",),
            fill_age={"action": 0},
            min_coverage=0.2,
            block_steps=24,
            season_steps=24,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(),
            gates=GateSpec(),
            known_future_roles=("action",),
            probes=(
                {
                    "name": "x_raises_y",
                    "column": "x",
                    "delta": 2.0,
                    "target": "y",
                    "expected_sign": 1,
                    "min_compliance": 0.85,
                },
            ),
        )
        mask = np.ones(n, dtype=bool)
        origins = Origins(
            frame,
            np.arange(n - 1, dtype=np.int64),
            stage="calibration_uq",
            history=mask,
            labels=mask,
            future_region=mask,
            known_future_roles=("action",),
            target_names=("y",),
        )
        ctx = SolverContext(
            task=task,
            baselines=BaselineProfile(kinds={"y@1": "persistence"}, evidence={}, digest="b"),
        )

        # Predictor obeys sign on all 8 indices chosen by sample_size=8, yet violates sign
        # on 35% of the other timestamps (mimicking gh1_mode_a ep:2c71ab47193c local-pass/hidden-fail!).
        lucky_8_times = set(origins.time[_deterministic_sample_indices(origins.size, 8)].tolist())

        def _intermittent_bad(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            fx = orig.future_known("x", 1)
            y0 = orig.past("y", 0)
            sign = np.where(
                np.isin(orig.time, list(lucky_8_times)) | ((orig.time - 10_000) % 3 != 1),
                1.0,
                -1.0,
            )
            return {"y@1": y0 + 0.5 * sign * fx}

        rep_8 = run_counterfactual_probe(_intermittent_bad, origins, ctx, sample_size=8)
        self.assertTrue(rep_8["summary"]["all_passed"], rep_8)
        self.assertEqual(rep_8["probes"][0]["n"], 8)

        rep_24 = run_counterfactual_probe(
            _intermittent_bad, origins, ctx, sample_size=DEFAULT_LOCAL_PROBE_SAMPLE_SIZE
        )
        self.assertFalse(rep_24["summary"]["all_passed"], rep_24)
        self.assertEqual(rep_24["probes"][0]["n"], 24)
        self.assertLess(rep_24["probes"][0]["compliance_rate"], 0.85)

        # Clamping on short stage (10 origins < 24) and explicit caller override (sample_size=6)
        short_origins = origins.take(np.arange(10, dtype=np.int64))
        rep_clamped = run_counterfactual_probe(
            _intermittent_bad, short_origins, ctx, sample_size=DEFAULT_LOCAL_PROBE_SAMPLE_SIZE
        )
        self.assertEqual(rep_clamped["probes"][0]["n"], 10)

        rep_override = run_counterfactual_probe(_intermittent_bad, origins, ctx, sample_size=6)
        self.assertEqual(rep_override["probes"][0]["n"], 6)

    def test_sparse_stage_probe_focuses_on_finite_lag0_origins_for_partially_observed_target(self) -> None:
        # 100-origin sparse stage: WT finite everywhere, DO finite ONLY on localized window [30, 45).
        # A lag-0-anchored predictor returns NaN for DO when DO(t) is NaN and valid DO when DO(t) is finite.
        frame = _build_neon_frame(
            days=1400,
            site="NEON_BARC",
            do_outages=((0, 330), (345, 420)),
            seed=109,
        )
        t_v29 = task_spec("aquatics.neon.lakes@1")
        b_v29 = Bench(t_v29, frame, optimization=["NEON_BARC"])
        uq = b_v29.stage("calibration_uq")
        self.assertGreater(uq.size, 80)

        def _lag0_physics_pred(orig: Origins, _ctx: SolverContext) -> dict[str, np.ndarray]:
            wt0 = orig.past("water_temperature", 0)
            do0 = orig.past("dissolved_oxygen", 0)
            ch0 = orig.past("chlorophyll_a", 0)
            out: dict[str, Any] = {}
            for h in (1, 3, 7):
                air_h = orig.future_known("nwp_air_temperature", h)
                sol_h = orig.future_known("nwp_solar_radiation", h)
                out[f"water_temperature@{h}"] = wt0 + 0.2 * air_h
                out[f"dissolved_oxygen@{h}"] = do0 - 0.1 * air_h  # NaN whenever do0 is NaN
                out[f"chlorophyll_a@{h}"] = ch0 + 0.05 * sol_h
            return out

        rep = run_counterfactual_probe(
            _lag0_physics_pred,
            uq.origins.without_labels(),
            b_v29.context,
            fit_origins=b_v29.fit_data,
            sample_size=DEFAULT_LOCAL_PROBE_SAMPLE_SIZE,
        )
        by_name = {p["name"]: p for p in rep["probes"]}
        self.assertTrue(by_name["air_temp_to_water_temp"]["passed"], by_name["air_temp_to_water_temp"])
        self.assertEqual(by_name["air_temp_to_water_temp"]["horizons"][1]["n"], DEFAULT_LOCAL_PROBE_SAMPLE_SIZE)
        # DO probe focused onto the 15 finite-DO origins instead of wasting samples on DO=NaN timestamps!
        self.assertTrue(by_name["air_temp_to_do"]["passed"], by_name["air_temp_to_do"])
        self.assertGreaterEqual(by_name["air_temp_to_do"]["horizons"][1]["n"], 12)
        self.assertTrue(by_name["solar_to_chla"]["passed"], by_name["solar_to_chla"])


if __name__ == "__main__":
    unittest.main()
