"""V30 Pillar 5 tests: per-cell sparse eligibility, per-target split/pre guard, and aquatics calibration.

Covers:
1. Per-`(target, horizon)` sparse eligibility in ``protocol/origins.py``:
   - Short-horizon (`h=1`, `h=3`) observations are NOT discarded when a longer horizon (`h=7`) is offline.
   - ``eligible_per_target()`` returns ``any_horizon_ok`` per target; ``eligible()`` returns
     ``np.any(eligible_cells(...), axis=0)``.
   - Dense (`min_history_finite is None`) strict conjunction stays 100% unchanged.
   - ``StageData.cell_eligible`` shape ``(cells, origins)`` stays unchanged and scores cleanly.
2. Per-target sparse calibration split protection & disjoint-window fallback in ``protocol/partitions.py``:
   - Healthy target no longer masks an offline active target in ``calibration_uq``.
   - Disjoint sensor windows maximize ``(count(uq_t >= floor), sum(min(uq_t, floor)))`` subject to
     ``fit_elig >= min_healthy_fit`` and embargo without gratuitous shifts.
   - Protected stages (``model_selection``, ``validation``, ``final_test``) and dense splits stay untouched.
3. Sparse ``calibration_pre_stage`` leftward carving in ``episodes/judge.py``:
   - Searches leftward inside ``calibration_fit`` when default ``PRE_FIT_SHARE`` lacks blocks/origins,
     respecting ``min_fit_origins``, healthy fit retention, and ``embargo`` with zero prefix leakage.
   - Refuses to violate ``min_fit_origins`` when visible history cannot support a valid pre fold.
4. ``aquatics.hydro_thermal@1`` calendar/bloom calibration & ``neon_lakes.toml`` preset:
   - Calendar gate requires ``>= 300.0`` days fit span (skipped at 220d, active at 340d).
   - ``log1p_targets`` stabilizes skewed bloom targets, inverts via ``expm1`` before clipping,
     and preserves counterfactual physical probes + ``h=1`` ``future_step``.
5. Core purity: zero domain/site identifiers in ``protocol/origins.py``, ``protocol/partitions.py``,
   and ``episodes/judge.py``.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.aquatics.expert import validate_log1p_targets
from ecogym.domains.aquatics.loader import (
    calendar_doy_features,
    compute_aquatic_event_flag,
    do_saturation_mg_l,
    generate_synoptic_nwp_vintages,
    utc_to_step,
)
from ecogym.episodes.judge import (
    PRE_MIN_BLOCKS,
    Run,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    report_of,
)
from ecogym.episodes.judge import score as judge_score
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import summarize_probes
from ecogym.protocol.origins import eligible, eligible_cells, eligible_per_target
from ecogym.protocol.partitions import (
    MIN_SPARSE_FIT_ELIGIBLE,
    MIN_SPARSE_UQ_ELIGIBLE,
    episode_eligibility,
    four_stage,
)
from ecogym.protocol.views import Origins, open_stage
from ecogym.solvers.base import Genome, SolverError
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec, task_spec

load_domains()


def _make_multi_target_sparse_task(
    *,
    dataset: str = "syn_v30_sparse",
    target_names: tuple[str, ...] = ("y1", "y2"),
    horizons: tuple[int, ...] = (1, 3, 7),
    history_steps: int = 14,
    min_history_finite: int | None = 4,
    embargo: int = 7,
    min_fit_origins: int = 60,
    min_fit_blocks: int = 4,
    min_uq_rows: int = 30,
    min_uq_blocks: int = 2,
    block_steps: int = 7,
) -> TaskSpec:
    w = 1.0 / max(1, len(target_names))
    return TaskSpec(
        id=f"syn.v30.{dataset}@1",
        title="Synthetic V30 Sparse",
        dataset=dataset,
        episodes=("EP0",),
        targets=tuple(Target(name, w) for name in target_names),
        horizons=horizons,
        history_steps=history_steps,
        history_scope="partition",
        exogenous_roles=(),
        fill_age={},
        min_coverage=0.2,
        block_steps=block_steps,
        season_steps=1,
        periods=(),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            train_fraction=0.6,
            feedback_fraction=0.5,
            development_fraction=0.2,
            feedback_gap=1,
            embargo=embargo,
            calibration_percent=70,
            min_fit_origins=min_fit_origins,
            min_fit_blocks=min_fit_blocks,
            min_uq_rows=min_uq_rows,
            min_uq_blocks=min_uq_blocks,
            min_history_finite=min_history_finite,
        ),
        gates=GateSpec(),
    )


def _build_multi_target_frame(
    days: int,
    series: dict[str, np.ndarray],
    *,
    dataset: str = "syn_v30_sparse",
) -> Frame:
    steps = np.arange(10_000, 10_000 + days, dtype=np.int64)
    specs = {name: ColumnSpec(name, "state", "u", required=True) for name in series}
    return Frame.build(dataset, "1d", [("EP0", steps, series)], specs)


def _build_aquatics_bloom_frame(
    *,
    days: int = 1400,
    bloom_spike_in_fit: bool = False,
    seed: int = 303,
) -> Frame:
    """Build a synthetic NEON-schema daily lake frame with optional skewed bloom spike in calibration_fit."""

    dspec = dataset_spec("neon_aquatics_daily")
    specs_1d = {c.name: c for c in dspec.columns if c.max_horizon is None}
    vspecs = {c.name: c for c in dspec.vintage_columns}
    start_step = utc_to_step(datetime(2019, 1, 1, tzinfo=UTC), 1)
    rng = np.random.default_rng(seed)

    steps = np.arange(start_step, start_step + days, dtype=np.int64)
    doy_sin, doy_cos = calendar_doy_features(steps, 1)
    air = 18.0 + 9.0 * doy_sin + rng.normal(0.0, 1.5, days)
    solar = np.clip(210.0 + 95.0 * doy_sin + rng.normal(0.0, 22.0, days), 25.0, 450.0)
    precip = np.where(rng.random(days) < 0.25, rng.exponential(3.0, days), 0.0)
    wind = np.clip(3.2 + rng.normal(0.0, 0.8, days), 0.3, 20.0)

    wt = np.zeros(days, dtype=np.float64)
    do = np.zeros(days, dtype=np.float64)
    chla = np.zeros(days, dtype=np.float64)
    wt[0] = 16.0
    do[0] = float(do_saturation_mg_l(wt[0])) * 0.95
    chla[0] = 8.0
    for i in range(1, days):
        wt[i] = np.clip(
            0.70 * wt[i - 1] + 0.30 * air[i] + 0.008 * (solar[i] - 200.0) + rng.normal(0.0, 0.3),
            1.0,
            38.0,
        )
        sat = float(do_saturation_mg_l(wt[i]))
        do[i] = np.clip(
            0.55 * do[i - 1]
            + 0.45 * (sat - 0.08 * (air[i] - wt[i]) + 0.004 * (solar[i] - 200.0))
            + rng.normal(0.0, 0.2),
            1.0,
            min(22.0, 1.5 * sat),
        )
        log_next = (
            0.72 * math.log1p(chla[i - 1])
            + 0.28 * (2.0 + 0.35 * doy_sin[i] + 0.002 * (solar[i] - 200.0))
            + float(rng.normal(0.0, 0.14))
        )
        chla[i] = float(np.clip(math.expm1(max(0.0, log_next)), 0.3, 450.0))

    if bloom_spike_in_fit and days > 130:
        # Skewed episodic bloom pulse inside calibration_fit (high raw-OLS leverage)
        chla[115:120] = [180.0, 260.0, 210.0, 95.0, 35.0]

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
        "NEON_BARC": generate_synoptic_nwp_vintages(
            dspec.id, "NEON_BARC", steps, cols, max_horizon=7, steps_per_day=1
        )
    }
    return Frame.build(
        dspec.id,
        dspec.step,
        [("NEON_BARC", steps, cols)],
        specs_1d,
        vintages=vintages,
        vintage_specs=vspecs,
    )


def _pack_run(task: TaskSpec, pred_matrix: np.ndarray) -> Run:
    n_origins = pred_matrix.shape[1]
    tensor = np.full((len(task.target_names), len(task.horizons), n_origins), np.nan, dtype=np.float64)
    for ci, cell in enumerate(task.cells):
        ti = task.target_names.index(cell.target)
        hi = task.horizons.index(cell.horizon)
        tensor[ti, hi, :] = pred_matrix[ci]
    return Run(tensor, "ok", [], fit_seconds=0.1, seconds=0.5, stderr="")


class TestV30PerCellSparseEligibility(unittest.TestCase):
    def test_per_cell_sparse_eligibility_preserves_short_horizons_and_keeps_dense_unchanged(self) -> None:
        n = 30
        y1 = np.arange(n, dtype=np.float64) + 10.0
        y2 = np.arange(n, dtype=np.float64) + 20.0
        # Drop y1 at index 17: at origin t=10, y1(t+1)=y1[11] and y1(t+3)=y1[13] are finite,
        # while y1(t+7)=y1[17] is NaN!
        y1[17] = np.nan
        # Drop y1 at indices 21, 23, 27: at origin t=20, ALL horizons (1, 3, 7) of y1 are NaN!
        y1[[21, 23, 27]] = np.nan
        # Drop y1 lag-0 at index 12 -> persistence baseline undefined, all y1 horizons must be False!
        y1[12] = np.nan

        frame = _build_multi_target_frame(n, {"y1": y1, "y2": y2}, dataset="per_cell")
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
        sparse_task = _make_multi_target_sparse_task(
            dataset="per_cell",
            target_names=("y1", "y2"),
            horizons=(1, 3, 7),
            history_steps=8,
            min_history_finite=3,
        )
        dense_task = replace(sparse_task, protocol=replace(sparse_task.protocol, min_history_finite=None))

        # 1) Sparse per-cell mask checks
        cmask = eligible_cells(origins, sparse_task)
        self.assertEqual(cmask.shape, (len(sparse_task.cells), n))
        cell_idx = {c.key: i for i, c in enumerate(sparse_task.cells)}

        # Origin 10: y1@1 and y1@3 ELIGIBLE even though y1@7 is NaN!
        self.assertTrue(bool(cmask[cell_idx["y1@1"], 10]))
        self.assertTrue(bool(cmask[cell_idx["y1@3"], 10]))
        self.assertFalse(bool(cmask[cell_idx["y1@7"], 10]))

        # Origin 12: y1 lag-0 is NaN -> ALL y1 cells False, while y2 cells remain True!
        for h in (1, 3, 7):
            self.assertFalse(bool(cmask[cell_idx[f"y1@{h}"], 12]))
            self.assertTrue(bool(cmask[cell_idx[f"y2@{h}"], 12]))

        # Origin 20: all horizons (1, 3, 7) of y1 are NaN -> all y1 cells False, per_target["y1"][20] False!
        per_t = eligible_per_target(origins, sparse_task)
        self.assertTrue(bool(per_t["y1"][10]))
        self.assertFalse(bool(per_t["y1"][12]))
        self.assertFalse(bool(per_t["y1"][20]))
        self.assertTrue(bool(per_t["y2"][20]))

        # Near stage end (idx 28): h=1 label (29) finite, h=3/h=7 out of stage -> y2@1 True, y2@3/7 False!
        self.assertTrue(bool(cmask[cell_idx["y2@1"], 28]))
        self.assertFalse(bool(cmask[cell_idx["y2@3"], 28]))
        self.assertFalse(bool(cmask[cell_idx["y2@7"], 28]))

        # Exact identities:
        # eligible_per_target == any_horizon_ok per target; eligible == np.any(eligible_cells, axis=0)
        for tgt in sparse_task.target_names:
            t_rows = [i for i, c in enumerate(sparse_task.cells) if c.target == tgt]
            np.testing.assert_array_equal(per_t[tgt], np.any(cmask[t_rows], axis=0))
        np.testing.assert_array_equal(eligible(origins, sparse_task), np.any(cmask, axis=0))

        # 2) Dense (min_history_finite=None) strict conjunction is 100% unchanged!
        dense_elig = eligible(origins, dense_task)
        dense_cells = eligible_cells(origins, dense_task)
        dense_per_t = eligible_per_target(origins, dense_task)
        # Origin 10 has y1[17]=NaN -> dense MUST reject origin 10 across ALL targets & cells!
        self.assertFalse(bool(dense_elig[10]))
        self.assertFalse(bool(dense_per_t["y1"][10]))
        self.assertFalse(bool(dense_elig[28]))
        for i in range(len(dense_task.cells)):
            np.testing.assert_array_equal(dense_cells[i], dense_elig)
        np.testing.assert_array_equal(dense_elig, dense_per_t["y1"] & dense_per_t["y2"])

    def test_short_sensor_bursts_recover_h1_h3_and_score_cleanly_when_h7_has_zero_origins(self) -> None:
        # Sensor only fires in 6-day bursts separated by 10-day gaps -> t+7 is ALWAYS NaN!
        # Under V29 all-horizons-required, 0 origins survived; under V30 per-cell, h=1 and h=3 recover cleanly!
        days = 700
        y1 = np.full(days, np.nan, dtype=np.float64)
        for start in range(0, days, 16):
            end = min(days, start + 6)
            y1[start:end] = 10.0 + np.sin(np.arange(start, end) * 0.25)
        frame = _build_multi_target_frame(days, {"y1": y1}, dataset="bursts")
        task = _make_multi_target_sparse_task(
            dataset="bursts",
            target_names=("y1",),
            horizons=(1, 3, 7),
            history_steps=8,
            min_history_finite=2,
            min_fit_origins=20,
            min_fit_blocks=2,
            min_uq_rows=10,
            min_uq_blocks=1,
        )
        bench = Bench(task, frame, optimization=["EP0"])
        uq = bench.stage("calibration_uq")
        self.assertGreater(uq.size, 10)
        assert uq.cell_eligible is not None
        self.assertEqual(uq.cell_eligible.shape, (len(task.cells), uq.size))

        # Verify h=1 & h=3 have eligible origins while h=7 has 0 eligible origins, yet scoring is finite & exact!
        better = np.where(
            np.isfinite(uq.observed),
            uq.observed + 0.5 * (uq.baseline - uq.observed),
            np.nan,
        )
        run = _pack_run(task, better)
        ev = judge_score(bench, uq, run, "burst_half_err")
        rep = report_of(bench, ev, run)
        by_cell = {row["cell"]: row for row in rep["cells"]}
        self.assertGreater(by_cell["y1@1"]["eligible"], 10)
        self.assertGreater(by_cell["y1@3"]["eligible"], 5)
        self.assertEqual(by_cell["y1@7"]["eligible"], 0)
        self.assertAlmostEqual(rep["coverage"], 1.0, places=10)
        self.assertAlmostEqual(rep["score"], 0.5, places=6)
        h_scores = ev.horizon_scores()
        self.assertEqual(sorted(h_scores.keys()), [1, 3])
        self.assertAlmostEqual(h_scores[1], 0.5, places=6)
        self.assertAlmostEqual(h_scores[3], 0.5, places=6)


class TestV30PerTargetSparseSplitAndDisjointFallback(unittest.TestCase):
    def test_healthy_target_does_not_mask_offline_active_target_in_calibration_uq(self) -> None:
        # Visible = [0, 420); default 70% cut = 294, embargo = 7 -> default uq = [301, 420).
        # y1 is finite everywhere; y2 is finite on [0, 275) and offline on [275, 420).
        # Under V29, healthy y1 hid y2's 0-origin uq; V30 shifts cut minimally leftward so BOTH >= 10!
        days = 1400
        t = np.arange(days, dtype=np.float64)
        y1 = 15.0 + 3.0 * np.sin(t * 0.05)
        y2 = 25.0 + 4.0 * np.cos(t * 0.04)
        y2[275:420] = np.nan

        frame = _build_multi_target_frame(days, {"y1": y1, "y2": y2}, dataset="mask_guard")
        t_sparse = _make_multi_target_sparse_task(dataset="mask_guard", target_names=("y1", "y2"))
        t_dense = replace(t_sparse, protocol=replace(t_sparse.protocol, min_history_finite=None))

        p_dense = four_stage(frame, t_dense, ["EP0"])
        p_sparse = four_stage(frame, t_sparse, ["EP0"])

        # Dense MUST NOT shift boundaries
        self.assertEqual(p_dense.rows["calibration_fit"]["EP0"], 294)
        # Sparse shifts minimally leftward to give BOTH y1 and y2 >= MIN_SPARSE_UQ_ELIGIBLE in calibration_uq!
        self.assertLess(p_sparse.rows["calibration_fit"]["EP0"], 294)
        uq_open = open_stage(frame, p_sparse, t_sparse, "calibration_uq")
        uq_pt = eligible_per_target(uq_open, t_sparse)
        self.assertGreaterEqual(int(np.count_nonzero(uq_pt["y1"])), MIN_SPARSE_UQ_ELIGIBLE)
        self.assertGreaterEqual(int(np.count_nonzero(uq_pt["y2"])), MIN_SPARSE_UQ_ELIGIBLE)
        # Rightmost valid cut: shifting cut right by 1 must drop y2 below MIN_SPARSE_UQ_ELIGIBLE!
        fit_start, fit_end = p_sparse.intervals["calibration_fit"]["EP0"]
        uq_start, uq_end = p_sparse.intervals["calibration_uq"]["EP0"]
        self.assertGreaterEqual(uq_start - (fit_end - 1), t_sparse.protocol.embargo)
        next_uq_stats = episode_eligibility(frame, "EP0", fit_end + t_sparse.protocol.embargo, uq_end, t_sparse)
        self.assertLess(next_uq_stats.per_target["y2"], MIN_SPARSE_UQ_ELIGIBLE)
        # Healthy fit retained & protected stages untouched!
        fit_stats = episode_eligibility(frame, "EP0", fit_start, fit_end, t_sparse)
        self.assertGreaterEqual(fit_stats.union, MIN_SPARSE_FIT_ELIGIBLE)
        for protected in ("model_selection", "validation", "final_test"):
            self.assertEqual(p_sparse.intervals[protected]["EP0"], p_dense.intervals[protected]["EP0"])

    def test_disjoint_sensor_windows_maximizes_count_then_capped_sum_respecting_fit_floor(self) -> None:
        # Case A: 3 active targets with non-overlapping windows inside visible [0, 420):
        #   y1 online ONLY [0, 26)   -> vis_t[y1] = 22 >= 10
        #   y2 online ONLY [160, 220) -> vis_t[y2] = 56 >= 10
        #   y3 online ONLY [230, 285) -> vis_t[y3] = 51 >= 10
        # Default cut = 294 -> uq = [301, 420) has (0, 0).
        # No cut with fit_elig >= 20 can satisfy all 3 (putting y1>=10 in uq drops fit_elig < 20).
        # Disjoint fallback MUST select the rightmost valid cut achieving (2, 20) (both y2 & y3 >= 10)!
        days = 1400
        t = np.arange(days, dtype=np.float64)
        base_sig = 10.0 + np.sin(t * 0.1)
        y1 = np.full(days, np.nan)
        y2 = np.full(days, np.nan)
        y3 = np.full(days, np.nan)
        y1[:26] = base_sig[:26]
        y2[160:220] = base_sig[160:220]
        y3[230:285] = base_sig[230:285]
        # Keep model_selection/validation/final_test populated
        y1[420:] = base_sig[420:]
        y2[420:] = base_sig[420:]
        y3[420:] = base_sig[420:]

        frame_a = _build_multi_target_frame(days, {"y1": y1, "y2": y2, "y3": y3}, dataset="disjoint_a")
        task_a = _make_multi_target_sparse_task(
            dataset="disjoint_a", target_names=("y1", "y2", "y3"), min_fit_origins=40
        )
        p_a = four_stage(frame_a, task_a, ["EP0"])
        fit_s, fit_e = p_a.intervals["calibration_fit"]["EP0"]
        uq_s, uq_e = p_a.intervals["calibration_uq"]["EP0"]
        fit_stats = episode_eligibility(frame_a, "EP0", fit_s, fit_e, task_a)
        uq_stats = episode_eligibility(frame_a, "EP0", uq_s, uq_e, task_a)
        self.assertGreaterEqual(fit_stats.union, MIN_SPARSE_FIT_ELIGIBLE)
        self.assertGreaterEqual(uq_s - (fit_e - 1), task_a.protocol.embargo)
        self.assertEqual(uq_stats.per_target["y1"], 0)
        self.assertGreaterEqual(uq_stats.per_target["y2"], MIN_SPARSE_UQ_ELIGIBLE)
        self.assertGreaterEqual(uq_stats.per_target["y3"], MIN_SPARSE_UQ_ELIGIBLE)
        # Rightmost cut achieving (2, 20): moving 1 step right drops y2 below 10!
        next_uq = episode_eligibility(frame_a, "EP0", fit_e + task_a.protocol.embargo, uq_e, task_a)
        self.assertLess(next_uq.per_target["y2"], MIN_SPARSE_UQ_ELIGIBLE)

        # Case B: Partial capped-sum tie-breaker on 2 disjoint active targets:
        #   y1 online [0, 38) -> vis_t[y1] = 34 >= 10
        #   y2 online [300, 420) -> vis_t[y2] = 116 >= 10
        # Default cut = 294 gives (1, 10). Requiring fit_elig >= 20 limits cut >= 24 (uq_start=31),
        # where y1 gets partial uq origins (> 0, < 10) -> score (1, 10 + k) > (1, 10)!
        y1_b = np.full(days, np.nan)
        y2_b = np.full(days, np.nan)
        y1_b[:38] = base_sig[:38]
        y2_b[300:] = base_sig[300:]
        y1_b[420:] = base_sig[420:]
        frame_b = _build_multi_target_frame(days, {"y1": y1_b, "y2": y2_b}, dataset="disjoint_b")
        task_b = _make_multi_target_sparse_task(dataset="disjoint_b", target_names=("y1", "y2"))
        p_b = four_stage(frame_b, task_b, ["EP0"])
        fit_sb, fit_eb = p_b.intervals["calibration_fit"]["EP0"]
        uq_sb, uq_eb = p_b.intervals["calibration_uq"]["EP0"]
        fit_stats_b = episode_eligibility(frame_b, "EP0", fit_sb, fit_eb, task_b)
        uq_stats_b = episode_eligibility(frame_b, "EP0", uq_sb, uq_eb, task_b)
        self.assertGreaterEqual(fit_stats_b.union, MIN_SPARSE_FIT_ELIGIBLE)
        self.assertGreaterEqual(uq_sb - (fit_eb - 1), task_b.protocol.embargo)
        self.assertGreater(uq_stats_b.per_target["y1"], 0)
        self.assertLess(uq_stats_b.per_target["y1"], MIN_SPARSE_UQ_ELIGIBLE)
        self.assertGreaterEqual(uq_stats_b.per_target["y2"], MIN_SPARSE_UQ_ELIGIBLE)

        # Case C: No valid cut can improve over default cut -> ZERO gratuitous shift!
        y1_c = np.full(days, np.nan)
        y2_c = np.full(days, np.nan)
        y1_c[:26] = base_sig[:26]  # fit_elig>=20 forces c>=24 -> uq_start>=31 -> y1 has 0 in uq!
        y2_c[300:] = base_sig[300:]
        y1_c[420:] = base_sig[420:]
        frame_c = _build_multi_target_frame(days, {"y1": y1_c, "y2": y2_c}, dataset="disjoint_c")
        task_c = _make_multi_target_sparse_task(dataset="disjoint_c", target_names=("y1", "y2"))
        p_c = four_stage(frame_c, task_c, ["EP0"])
        self.assertEqual(p_c.rows["calibration_fit"]["EP0"], 294)

        # Case D: Sub-floor target (vis_t < min_uq_eligible) is excluded from active_targets -> zero shift!
        y1_d = base_sig.copy()
        y2_d = np.full(days, np.nan)
        y2_d[20:29] = base_sig[20:29]  # only 5 eligible origins (< 10) in visible!
        y2_d[420:] = base_sig[420:]
        frame_d = _build_multi_target_frame(days, {"y1": y1_d, "y2": y2_d}, dataset="subfloor_d")
        task_d = _make_multi_target_sparse_task(dataset="subfloor_d", target_names=("y1", "y2"))
        p_d = four_stage(frame_d, task_d, ["EP0"])
        self.assertEqual(p_d.rows["calibration_fit"]["EP0"], 294)


class TestV30SparseCalibrationPreCarving(unittest.TestCase):
    def test_carves_valid_pre_fold_leftward_respecting_min_fit_origins_and_embargo(self) -> None:
        # Visible [0, 420), calibration_fit = [0, 294), default PRE_FIT_SHARE=0.55 -> cut=161 -> pre=[168, 294).
        # Wipe all targets on [174, 294) so default pre=[168, 294) only sees 6 valid days [168, 174)
        # -> only 2 eligible origins & 1 block (< PRE_MIN_BLOCKS=4 and < MIN_SPARSE_UQ_ELIGIBLE=10)!
        # Keep [0, 174) and [301, 1400) healthy so calibration_uq stays untouched while calibration_fit
        # has 174 healthy rows (plenty to carve a valid pre fold respecting min_fit_origins=60 & embargo=7!).
        days = 1400
        t = np.arange(days, dtype=np.float64)
        y1 = 14.0 + 3.0 * np.sin(t * 0.05)
        y2 = 9.0 + 1.5 * np.cos(t * 0.06)
        y1[174:294] = np.nan
        y2[174:294] = np.nan

        frame = _build_multi_target_frame(days, {"y1": y1, "y2": y2}, dataset="pre_carve")
        t_sparse = _make_multi_target_sparse_task(
            dataset="pre_carve",
            target_names=("y1", "y2"),
            horizons=(1, 3, 7),
            history_steps=14,
            min_history_finite=4,
            embargo=7,
            min_fit_origins=60,
        )
        t_dense = replace(t_sparse, protocol=replace(t_sparse.protocol, min_history_finite=None))

        # Dense keeps default PRE_FIT_SHARE -> 0 origins in pre -> returns None!
        b_dense = Bench(t_dense, frame, optimization=["EP0"])
        self.assertIsNone(calibration_pre_stage(b_dense))

        # Sparse searches leftward inside calibration_fit and carves a valid calibration_pre fold!
        b_sparse = Bench(t_sparse, frame, optimization=["EP0"])
        pre_res = calibration_pre_stage(b_sparse)
        self.assertIsNotNone(pre_res)
        assert pre_res is not None
        pre_interval, pre_stage = pre_res
        self.assertGreaterEqual(pre_stage.size, MIN_SPARSE_UQ_ELIGIBLE)
        self.assertGreaterEqual(np.unique(pre_stage.blocks).size, PRE_MIN_BLOCKS)
        assert pre_stage.cell_eligible is not None
        self.assertEqual(pre_stage.cell_eligible.shape, (len(t_sparse.cells), pre_stage.size))

        # Verify calibration_fit_prefix_data matches exact embargo, zero leakage, and min_fit_origins!
        prefix = calibration_fit_prefix_data(b_sparse)
        self.assertTrue(prefix["has_calibration_pre"])
        assert prefix["fit_last"] is not None
        self.assertLessEqual(prefix["fit_last"] + t_sparse.protocol.embargo, pre_interval[0])
        reach = t_sparse.history_steps + t_sparse.max_horizon
        self.assertGreaterEqual(prefix["rows"] - reach + 1, t_sparse.protocol.min_fit_origins)
        # Verify minimal leftward shift: prefix is strictly larger than the bare minimum cut!
        min_cut = t_sparse.protocol.min_fit_origins + reach - 1
        self.assertGreater(prefix["rows"], min_cut)
        self.assertLess(prefix["rows"], int(294 * 0.55))

    def test_refuses_to_violate_min_fit_origins_when_history_insufficient(self) -> None:
        # Wipe [92, 294): with min_fit_origins=60 & reach=21 -> min_cut=80 -> fit_last=79 -> pre_start=86.
        # Only 6 rows [86, 92) remain before the outage -> < PRE_MIN_BLOCKS (4 blocks = 22+ days).
        # Must NOT violate min_fit_origins; returns None cleanly!
        days = 1400
        t = np.arange(days, dtype=np.float64)
        y1 = 14.0 + 3.0 * np.sin(t * 0.05)
        y1[92:294] = np.nan
        frame = _build_multi_target_frame(days, {"y1": y1}, dataset="pre_no_violate")
        task = _make_multi_target_sparse_task(
            dataset="pre_no_violate",
            target_names=("y1",),
            min_fit_origins=60,
            embargo=7,
        )
        bench = Bench(task, frame, optimization=["EP0"])
        self.assertIsNone(calibration_pre_stage(bench))


class TestV30AquaticsExpertCalibrationAndCorePurity(unittest.TestCase):
    def test_calendar_gate_raised_to_300_days(self) -> None:
        # 1) Fit span ~220 days (between old 180d and new 300d): calendar MUST be skipped (<300)!
        #    Visible = 0.3 * days, fit = 0.7 * 0.3 * days = 0.21 * days.
        #    days = 1100 -> fit ~ 231 days (span ~ 223d < 300d).
        frame_short = _build_aquatics_bloom_frame(days=1100, bloom_spike_in_fit=False, seed=41)
        b_short = Bench(task_spec("aquatics.neon.lakes@1"), frame_short, optimization=["NEON_BARC"])
        ev_short = b_short.evaluate(b_short.preset("expert"), "model_selection")
        for cell_key in ("water_temperature@1", "dissolved_oxygen@1", "chlorophyll_a@1"):
            desc = ev_short.fit["cells"][cell_key]
            self.assertNotIn("doy_sin@0", desc["features"])
            self.assertNotIn("doy_cos@0", desc["features"])
            self.assertTrue(
                any(
                    item.get("op") == "calendar" and "<300" in str(item.get("reason", ""))
                    for item in desc["audit"]["skipped_terms"]
                ),
                desc["audit"]["skipped_terms"],
            )

        # 2) Fit span ~340 days (>= 300d): days = 1700 -> fit ~ 357 days (span ~ 349d >= 300d).
        frame_long = _build_aquatics_bloom_frame(days=1700, bloom_spike_in_fit=False, seed=42)
        b_long = Bench(task_spec("aquatics.neon.lakes@1"), frame_long, optimization=["NEON_BARC"])
        ev_long = b_long.evaluate(b_long.preset("expert"), "model_selection")
        for cell_key in ("water_temperature@1", "dissolved_oxygen@1", "chlorophyll_a@1"):
            desc = ev_long.fit["cells"][cell_key]
            self.assertIn("doy_sin@0", desc["features"])
            self.assertIn("doy_cos@0", desc["features"])

    def test_neon_lakes_preset_log1p_bloom_stability_and_probes(self) -> None:
        # 1) Verify neon_lakes.toml [presets.expert.params] exact V30 settings & future_step at h=1 intact
        t_neon = task_spec("aquatics.neon.lakes@1")
        params = t_neon.presets["expert"]["params"]
        self.assertAlmostEqual(float(params["alpha"]), 25.0)
        self.assertAlmostEqual(float(params["scale"]), 0.7)
        self.assertEqual(params["log1p_targets"], ["chlorophyll_a"])
        for tgt in ("water_temperature", "dissolved_oxygen"):
            self.assertTrue(
                any(
                    term.get("op") == "future_step" and term.get("col") == "nwp_air_temperature"
                    for term in params["terms"][tgt]
                ),
                f"{tgt} missing future_step term",
            )

        # Validator rejects malformed inputs
        with self.assertRaises(SolverError):
            validate_log1p_targets("chlorophyll_a", t_neon)
        with self.assertRaises(SolverError):
            validate_log1p_targets([123], t_neon)

        # 2) Skewed bloom-spike leverage test: compare legacy raw-chla (alpha=3, scale=1, log1p=[]) vs V30 preset
        frame_bloom = _build_aquatics_bloom_frame(days=1100, bloom_spike_in_fit=True, seed=77)
        bench = Bench(t_neon, frame_bloom, optimization=["NEON_BARC"])
        v30_prog = bench.preset("expert")
        legacy_prog = Genome.build(
            v30_prog.solver,
            {**v30_prog.params, "alpha": 3.0, "scale": 1.0, "log1p_targets": []},
            bench.task,
        )

        ev_v30 = bench.evaluate(v30_prog, "model_selection")
        ev_legacy = bench.evaluate(legacy_prog, "model_selection")

        # Audit tags log1p strictly on chlorophyll_a cells (not water_temperature / dissolved_oxygen)
        self.assertTrue(ev_v30.fit["cells"]["chlorophyll_a@1"]["audit"]["log1p"])
        self.assertTrue(ev_v30.fit["cells"]["chlorophyll_a@7"]["audit"]["log1p"])
        self.assertFalse(ev_v30.fit["cells"]["water_temperature@1"]["audit"]["log1p"])
        self.assertFalse(ev_v30.fit["cells"]["dissolved_oxygen@1"]["audit"]["log1p"])

        # V30 log1p calibration prevents raw-linear bloom blow-up (reproduces -0.57 -> ~0.0 recovery)!
        v30_chla = [r["objective"] for r in ev_v30.cells() if r["cell"].startswith("chlorophyll_a@")]
        leg_chla = [r["objective"] for r in ev_legacy.cells() if r["cell"].startswith("chlorophyll_a@")]
        self.assertTrue(all(math.isfinite(x) for x in v30_chla))
        self.assertLess(float(np.mean(leg_chla)), -0.30)
        self.assertGreater(float(np.mean(v30_chla)), -0.10)
        self.assertGreater(float(np.mean(v30_chla)), float(np.mean(leg_chla)) + 0.30)
        self.assertGreater(ev_v30.score(), ev_legacy.score())

        # Verify intercept-only log1p model inverts cleanly via expm1 before physical bounds clip
        intercept_only = Genome.build(
            v30_prog.solver,
            {
                **v30_prog.params,
                "terms": {"water_temperature": [], "dissolved_oxygen": [], "chlorophyll_a": []},
                "water_physics_clip": "off",
            },
            bench.task,
        )
        ev_io = bench.evaluate(intercept_only, "model_selection")
        chla_idx = [c.key for c in ev_io.stage.cells].index("chlorophyll_a@1")
        ic_val = ev_io.fit["cells"]["chlorophyll_a@1"]["intercept"]
        expected_io = np.expm1(
            np.log1p(np.maximum(ev_io.stage.baseline[chla_idx], 0.0)) + float(v30_prog.params["scale"]) * ic_val
        )
        assert ev_io.raw_predicted is not None
        np.testing.assert_allclose(ev_io.raw_predicted[chla_idx], expected_io, rtol=1e-6, atol=1e-6)

        # All 3 counterfactual physical probes & water-physics diagnostics pass cleanly!
        psum = summarize_probes(bench.run_counterfactual_probe(v30_prog, "model_selection", sample_size=24))
        assert psum is not None
        self.assertEqual(psum["evaluated"], 3)
        self.assertTrue(psum["probe_passed"], psum)
        diag = bench.evaluate_diagnostics(ev_v30)["diagnostics"]["aquatics.water_physics@1"]
        self.assertTrue(diag["passed"], diag)
        self.assertEqual(diag["violation_rate"], 0.0)

    def test_core_purity_no_domain_or_site_identifiers_in_protocol_and_judge(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        forbidden = (
            "neon_",
            "chlorophyll",
            "greenhouse",
            "microcosm",
            "water_temperature",
            "dissolved_oxygen",
            "barc",
            "tomb",
            "liro",
            "cram",
        )
        for rel in (
            "src/ecogym/protocol/origins.py",
            "src/ecogym/protocol/partitions.py",
            "src/ecogym/episodes/judge.py",
        ):
            text = (repo_root / rel).read_text(encoding="utf-8").lower()
            for token in forbidden:
                self.assertNotIn(token, text, f"core file {rel} must not contain domain token {token!r}")


if __name__ == "__main__":
    unittest.main()
