"""Comprehensive regression tests for P0 & P1 data-quality, physics, and infrastructure fixes.

Covers all five areas audited across EcologyRSI-DSH:
1. Core infrastructure (`data/loaders.py`, `domains/_control_utils.py`, `protocol/views.py`,
   `evaluation/probes.py`, `evolution/evolver.py`).
2. Greenhouse (`agc_cucumber_2018*`, `greenhouse/loader.py`, `expert.py`, `control_expert.py`,
   `tasks/*control_climate.toml`).
3. Aquatics (`aquatics/fetch.py`, `loader.py`, `expert.py`, `neon_aquatics_daily.toml`,
   `tasks/*.toml`).
4. Hydrology (`hydrology/fetch.py`, `loader.py`, `expert.py`).
5. Bioreactor & Microcosm (`bioreactor/fetch.py`, `jena_wwtp_hourly.toml`, `loader.py`,
   `expert.py`, `microcosm/control_expert.py`).
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
import unittest
import warnings
import zipfile
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.data.loaders import (
    _collect_loader_helper_files,
    _loader_code_digest,
    _read_table,
    _step_of,
)
from ecogym.data.spec import ColumnSpec, DatasetSpec, TableSpec
from ecogym.domains import load_domains
from ecogym.domains._control_utils import (
    cum_future_sum,
    mean_future,
    predict_residual_cell,
    weighted_future_recency,
)
from ecogym.domains.aquatics.expert import _water_physics_rates
from ecogym.domains.aquatics.fetch import (
    _usgs_feature_is_valid,
    fetch_usgs_station,
    validate_neon_weather_nwp_coverage,
)
from ecogym.domains.aquatics.loader import (
    IN_TO_MM,
    clear_sky_radiation_utc,
    generate_synoptic_nwp_vintages,
    load_usgs_hourly_tables,
    site_altitude_m,
)
from ecogym.domains.aquatics.loader import (
    do_saturation_mg_l as aquatics_do_sat,
)
from ecogym.domains.bioreactor.expert import (
    DEFAULT_MAX_SUPERSAT_RATIO as BIO_MAX_SUPERSAT,
)
from ecogym.domains.bioreactor.expert import (
    _check_do_bounds_with_henry,
)
from ecogym.domains.bioreactor.fetch import (
    VFD_KW_PER_AMP_HZ,
    _blower_proxy_str,
    _convert_csv,
    _match_columns,
    _pair_blower_columns,
    fetch_jena_wwtp,
)
from ecogym.domains.bioreactor.loader import (
    AUDIT_MIN_HISTORY as BIO_AUDIT_MIN_HISTORY,
)
from ecogym.domains.bioreactor.loader import (
    _compute_aeration_override_flag,
    _parse_utc_hour_step,
    load_jena_wwtp_tables,
)
from ecogym.domains.bioreactor.loader import (
    do_saturation_mg_l as bio_do_sat,
)
from ecogym.domains.greenhouse.control_expert import _make_future_action_step
from ecogym.domains.greenhouse.loader import (
    MM_TO_CM,
    _clean_weather_radiation,
    _compute_override_flag,
    load_greenhouse_tables,
    upgrade_v1_frame_to_v2,
)
from ecogym.domains.hydrology.expert import _water_balance_metrics
from ecogym.domains.hydrology.fetch import (
    RESERVOIR_META_FILE,
    ReservoirTarget,
    build_hydrology_open_meteo_url,
    fetch_resopsus,
)
from ecogym.domains.hydrology.loader import (
    AUDIT_MIN_HISTORY as HYDRO_AUDIT_MIN_HISTORY,
)
from ecogym.domains.hydrology.loader import (
    SEC_PER_DAY_TO_MCM,
    _compute_high_release_flag,
    backfill_vintage_nans,
    generate_daily_nwp_vintages,
    reservoir_inflow_provenance,
)
from ecogym.evaluation.harness import Bench, Evaluation
from ecogym.evaluation.probes import (
    evaluate_diagnostics,
    run_counterfactual_probe,
)
from ecogym.evolution.evolver import _raw_diagnostics_n_checked
from ecogym.protocol.partitions import ProtocolError, four_stage
from ecogym.protocol.views import open_stage
from ecogym.solvers.ridge import Standardizer
from ecogym.task.spec import task_spec

from .helpers import synthetic_bench, synthetic_frame, synthetic_task
from .test_evolution_v2_multidomain import (
    _adversarial_evaluation,
    _build_jena_wwtp_fixture,
)
from .test_greenhouse_v2_control import _synthetic_control_frame

load_domains()

_EPOCH = datetime(1899, 12, 30)


class _IsolatedCacheCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_cache = tempfile.TemporaryDirectory()
        self._env_patch = mock.patch.dict(os.environ, {"ECOGYM_CACHE_DIR": self._tmp_cache.name})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._tmp_cache.cleanup()


# ---- 1. Core Infrastructure Fixes ----


class TestCoreInfrastructureAuditFixes(_IsolatedCacheCase):
    def test_excel_serial_5decimal_precision_tolerance_and_no_over_shift(self) -> None:
        # 43815.08333 is 2/24 truncated to 5 decimals: 43815*24 + 2 = 1051562 (NOT 1051561!)
        self.assertEqual(_step_of("43815.08333", 24), 1051562)
        self.assertEqual(_step_of("43815.08333", 24, step_seconds=3600.0), 1051562)
        # Truly 5 minutes earlier (01:55 -> 1.91667/24 = 0.07986) stays strictly in hour 1051561
        self.assertEqual(_step_of("43815.07986", 24), 1051561)
        # Bioreactor UTC serial fallback uses the same tolerance
        self.assertEqual(_parse_utc_hour_step("43815.08333"), 1051562)
        self.assertEqual(_parse_utc_hour_step("43815.07986"), 1051561)

    def test_date_only_partial_first_day_right_aligned_and_partial_final_day_left_aligned(self) -> None:
        col = ColumnSpec("x", "outside_weather", "u", aliases=("x",))
        tbl = TableSpec(
            file="meteo.csv",
            time_columns=("time",),
            columns=("x",),
            interval_minutes=5,
            scope="dataset",
        )
        spec = DatasetSpec(
            id="syn_date_only",
            title="syn",
            source="",
            path="syn",
            loader="csv_tables",
            step="1h",
            episodes="*.csv",
            external_episodes=(),
            columns=(col,),
            tables=(tbl,),
            derived=(),
            digest="syn",
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "meteo.csv"
            lines = ["time,x"]
            # Day 1 (partial first day): 12 five-min rows -> right-aligned to hour 23
            for _ in range(12):
                lines.append("12/05/2018,1.0")
            # Day 2 (full day): 288 five-min rows -> hours 0..23
            for _ in range(288):
                lines.append("12/06/2018,2.0")
            # Day 3 (partial final day): 12 five-min rows -> left-aligned to hour 0 (NOT 23!)
            for _ in range(12):
                lines.append("12/07/2018,3.0")
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            hourly = _read_table(csv_path, tbl, spec)

        day1 = _step_of("12/05/2018", 24)
        day2 = _step_of("12/06/2018", 24)
        day3 = _step_of("12/07/2018", 24)
        assert day1 is not None and day2 is not None and day3 is not None
        self.assertIn(day1 + 23, hourly)
        self.assertNotIn(day1 + 0, hourly)
        self.assertIn(day2 + 0, hourly)
        self.assertIn(day2 + 23, hourly)
        self.assertIn(day3 + 0, hourly)
        self.assertNotIn(day3 + 23, hourly)
        self.assertAlmostEqual(hourly[day3 + 0]["x"], 3.0)

    def test_loader_code_digest_tracks_imported_helpers(self) -> None:
        files = _collect_loader_helper_files(load_greenhouse_tables)
        names = {p.name for p in files}
        self.assertIn("loader.py", names)
        self.assertIn("nwp.py", names)
        self.assertIn("loaders.py", names)
        self.assertIn("_nwp_utils.py", names)
        dig = _loader_code_digest(load_greenhouse_tables)
        self.assertTrue(dig.startswith("files:"), dig)

    def test_finite_normalized_future_aggregators_and_predict_residual_cell_z_clip(self) -> None:
        frame, task = _synthetic_control_frame(days=36, seed=5, sparse_vent_in_fit=False)
        parts = four_stage(frame, task, list(frame.episode_ids))
        sel = open_stage(frame, parts, task, "model_selection").without_labels()
        sub = sel.take(np.arange(min(20, sel.size)))

        # Inject 1 NaN at h=2 inside a 4-step window (3/4 = 75% finite >= 0.5 -> rescaled finite!)
        def _drop_h2(col: str, h: int, base: np.ndarray) -> np.ndarray:
            if col == "heating_setpoint" and h == 2:
                return np.full_like(base, np.nan)
            if col == "heating_setpoint":
                return np.full_like(base, 10.0)
            return base

        one_nan = sub.with_future_override(_drop_h2)
        s4 = cum_future_sum(one_nan, "heating_setpoint", 4)
        m4 = mean_future(one_nan, "heating_setpoint", 4)
        w4 = weighted_future_recency(one_nan, "heating_setpoint", 4)
        self.assertTrue(np.allclose(s4, 40.0))
        self.assertTrue(np.allclose(m4, 10.0))
        # total_w = (1+2+3+4)/4 = 2.5 -> constant 10.0 * 2.5 = 25.0 even with h=2 missing!
        self.assertTrue(np.allclose(w4, 25.0))

        # Inject 3 NaNs in a 4-step window (1/4 < 0.5 -> must return NaN!)
        def _drop_most(col: str, h: int, base: np.ndarray) -> np.ndarray:
            if col == "heating_setpoint" and h in (1, 2, 3):
                return np.full_like(base, np.nan)
            if col == "heating_setpoint":
                return np.full_like(base, 10.0)
            return base

        mostly_nan = sub.with_future_override(_drop_most)
        self.assertTrue(np.all(np.isnan(cum_future_sum(mostly_nan, "heating_setpoint", 4))))
        self.assertTrue(np.all(np.isnan(mean_future(mostly_nan, "heating_setpoint", 4))))
        self.assertTrue(np.all(np.isnan(weighted_future_recency(mostly_nan, "heating_setpoint", 4))))

        # predict_residual_cell z_clip bounds extreme OOD feature spike vs z_clip=0.0
        bench = Bench(task, frame, optimization=list(frame.episode_ids))
        cell = task.cells[0]
        std = Standardizer.fit(np.linspace(0.0, 1.0, 20).reshape(-1, 1))
        coef = np.array([2.0], dtype=np.float64)
        extreme = np.full((sub.size, 1), 1e4, dtype=np.float64)
        p_clip = predict_residual_cell(
            sub, bench.context, cell, status="fitted", scale=1.0,
            design_fn=lambda: extreme, standardizer=std, intercept=0.0, coefficients=coef, z_clip=6.0,
        )
        p_unclip = predict_residual_cell(
            sub, bench.context, cell, status="fitted", scale=1.0,
            design_fn=lambda: extreme, standardizer=std, intercept=0.0, coefficients=coef, z_clip=0.0,
        )
        self.assertTrue(np.all(np.abs(p_clip) < 100.0))
        self.assertTrue(np.all(p_unclip > 1e4))

    def test_with_stale_future_wraps_horizons_and_supports_3d_vintages(self) -> None:
        frame, task = _synthetic_control_frame(days=36, seed=9, sparse_vent_in_fit=False)
        parts = four_stage(frame, task, list(frame.episode_ids))
        ep = task.episodes[0]
        _st_start, st_end = parts.intervals["model_selection"][ep]
        sel = open_stage(frame, parts, task, "model_selection").without_labels()
        sel_ep = sel.take(sel.episode == frame.episode_code(ep))

        # 1) period=1 (daily tasks): returns past(col, 0) for every h >= 1 inside stage
        stale1 = sel_ep.with_stale_future(1, roles=("action", "weather_forecast"))
        for h in (1, 3, 7):
            got = stale1.future_known("heating_setpoint", h)
            ok = (sel_ep.time + h) < st_end
            np.testing.assert_array_equal(got[ok], sel_ep.past("heating_setpoint", 0)[ok])
            self.assertTrue(np.all(np.isnan(got[~ok])))

        # 2) period=24 with h=25 (> period): wraps modulo 24 -> lag=23
        stale24 = sel_ep.with_stale_future(24, roles=("action", "weather_forecast"))
        got25 = stale24.future_known("heating_setpoint", 25)
        ok25 = (sel_ep.time + 25) < st_end
        np.testing.assert_array_equal(got25[ok25], sel_ep.past("heating_setpoint", 23)[ok25])
        self.assertTrue(np.all(np.isnan(got25[~ok25])))

        # 3) 3D vintage stale forecast reads strictly causal row (orig._rows - 24, h - 1)
        got_v = stale24.future_known("nwp_outside_temperature", 6)
        raw_v = sel_ep.future_known("nwp_outside_temperature", 6)
        ok6 = (sel_ep.time + 6) < st_end
        # Stale vintage differs from fresh vintage and equals frame.vintages[row - 24, 5]
        self.assertFalse(np.allclose(got_v[ok6][30:], raw_v[ok6][30:], equal_nan=True))
        expected_v = frame.vintages["nwp_outside_temperature"][sel_ep._rows - 24, 5]
        # Verify on interior rows whose t - 24 is in history
        interior = ok6 & (np.arange(sel_ep.size) >= 30)
        np.testing.assert_array_equal(got_v[interior], expected_v[interior])

    def test_counterfactual_probe_rejects_zero_response_blind_predictor(self) -> None:
        frame = synthetic_frame(days=40, seed=7)
        task = synthetic_task(
            id="syn_blind_probe@1",
            known_future_roles=("action",),
            probes=(
                {
                    "name": "action_pos",
                    "column": "x",
                    "delta": 2.0,
                    "target": "y",
                    "expected_sign": 1,
                    "min_abs_delta": 0.0,
                    "min_compliance": 0.85,
                },
            ),
        )
        bench = synthetic_bench(task=task, frame=frame)
        stage = bench.stage("model_selection")

        # Blind predictor ignores future_known("x", h) completely -> dy == 0 everywhere
        def _blind(origins, _ctx):
            return {c.key: origins.past(c.target, 0) for c in task.cells}

        report = run_counterfactual_probe(
            _blind, stage.origins, bench.context, probes=task.probes, sample_size=24
        )
        p0 = report["probes"][0]
        self.assertFalse(p0["passed"])
        self.assertEqual(p0["reason"], "zero_directional_response")

    def test_bounds_diagnostic_status_and_evolver_n_checked_extraction(self) -> None:
        frame = synthetic_frame(days=40, seed=11)
        task = synthetic_task(
            id="syn_bounds_diag@1",
            diagnostics={
                "transforms": [{"id": "bounds@1", "targets": {"y": [-50.0, 50.0]}}],
            },
        )
        bench = synthetic_bench(task=task, frame=frame)
        genome = bench.genome({
            "solver": "recipe_ridge@1",
            "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
        })
        ev = bench.evaluate(genome, "model_selection")

        # 1) Normal ok
        d_ok = evaluate_diagnostics(ev, task.diagnostics)["diagnostics"]["bounds@1"]
        self.assertEqual(d_ok["diagnostic_status"], "ok")
        self.assertGreater(d_ok["n_checked"], 0)
        self.assertTrue(d_ok["passed"])

        # 2) Empty subset -> skipped_empty (passed=True)
        empty_mask = np.zeros(ev.stage.size, dtype=bool)
        d_emp = evaluate_diagnostics(ev, task.diagnostics, subset=empty_mask)["diagnostics"]["bounds@1"]
        self.assertEqual(d_emp["diagnostic_status"], "skipped_empty")
        self.assertEqual(d_emp["stage_origins"], 0)
        self.assertTrue(d_emp["passed"])

        # 3) All-NaN raw predictions with stage_origins > 0 -> missing (passed=False, fail closed!)
        all_nan_ev = Evaluation(
            ev.genome, ev.stage, np.full_like(ev.predicted, np.nan), ev.clipped,
            raw_predicted=np.full_like(ev.predicted, np.nan),
        )
        d_miss = evaluate_diagnostics(all_nan_ev, task.diagnostics)["diagnostics"]["bounds@1"]
        self.assertEqual(d_miss["diagnostic_status"], "missing")
        self.assertEqual(d_miss["n_checked"], 0)
        self.assertFalse(d_miss["passed"])

        # 4) Evolver _raw_diagnostics_n_checked recognizes pre_clip_* and by_check/checks
        self.assertEqual(
            _raw_diagnostics_n_checked({"diagnostics": {"d": {"pre_clip_thermodynamics": {"n": 42}}}}),
            42,
        )
        self.assertEqual(
            _raw_diagnostics_n_checked({"diagnostics": {"d": {"pre_clip_water_physics": {"n_checked": 19}}}}),
            19,
        )
        self.assertEqual(
            _raw_diagnostics_n_checked({"diagnostics": {"d": {"by_check": {"a": {"total": 7}, "b": {"total": 5}}}}}),
            12,
        )


# ---- 2. Greenhouse Audit Fixes ----


class TestGreenhouseAuditFixes(_IsolatedCacheCase):
    def test_2018_allow_suffix_false_prevents_aicu_cross_team_contamination_and_v1_expert_survives(self) -> None:
        spec_v1 = dataset_spec("agc_cucumber_2018")
        spec_v2 = dataset_spec("agc_cucumber_2018_v2")
        self.assertEqual(spec_v1.column("stem_elongation").unit, "mm_week")
        vip_tbl_v1 = next(t for t in spec_v1.tables if t.file == "vip.csv")
        vip_tbl_v2 = next(t for t in spec_v2.tables if t.file == "vip.csv")
        self.assertFalse(vip_tbl_v1.allow_suffix)
        self.assertFalse(vip_tbl_v2.allow_suffix)

        # Build synthetic AGC 2018 AiCU starting on Monday 2018-08-06 (serial 43318) so iso_week lands inside grid
        day = 43318
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "agc2018"
            ep = root / "AiCU"
            ep.mkdir(parents=True)
            clim = ["GHtime,Tair,RHair,CO2air,HumDef,AssimLight,PipeLow,VentLee,Ventwind"]
            vip = [
                "time,CO2_Vip,HeatTemp_Vip_1,HeatTemp_Vip_4,HumDef_Vip,"
                "VentLeew_Vip_1,VentLeew_Vip_4,VentWind_Vip_1,VentWind_Vip_4,WaterSupInt_Vip_1,WaterSupInt_Vip_4"
            ]
            meteo = ["time,Tout,Rhout,Iglob,Windsp"]
            for h in range(48):
                for m in range(12):
                    s = day + (h * 60 + m * 5) / 1440.0
                    clim.append(f"{s:.10f},21.0,70.0,650.0,5.0,0.0,25.0,10.0,5.0")
                    # Team 1 has Heat=18, Vent=20; Team 4 (AiCU) has Heat=NaN, Vent=26
                    vip.append(f"{s:.10f},600.0,18.0,NaN,5.0,20.0,26.0,20.0,26.0,15.0,45.0")
                    meteo.append(f"{s:.10f},17.0,65.0,150.0,2.5")
            (ep / "Greenhouse_climate.csv").write_text("\n".join(clim) + "\n", encoding="utf-8")
            (ep / "vip.csv").write_text("\n".join(vip) + "\n", encoding="utf-8")
            (root / "meteo.csv").write_text("\n".join(meteo) + "\n", encoding="utf-8")
            # CropManagement.csv has delay_steps = 168 (7 days), so week_num - 1 lands at day (Monday)
            week_num = (_EPOCH + timedelta(days=day)).isocalendar().week - 1
            (ep / "CropManagement.csv").write_text(
                f"weeks,FruitGrw,LeafFormRate,N_leaves,Pruning,Stem_elong\n{week_num},14.0,3.2,25.0,10.0,450.0\n",
                encoding="utf-8",
            )

            frame_v2 = load_greenhouse_tables(spec_v2, root)
            r = frame_v2.episode_rows("AiCU")
            # heating_setpoint must NOT pick up HeatTemp_Vip_1 (18.0)!
            self.assertNotIn("heating_setpoint", frame_v2.columns)
            # ventilation_setpoint must use ONLY _4 (26.0), NOT average with _1 (20.0)
            self.assertAlmostEqual(float(frame_v2.columns["ventilation_setpoint"][r][0]), 26.0, places=6)
            # stem_elongation converts 2018 mm/week (450) -> cm/week (45.0)
            stem_vals = frame_v2.columns["stem_elongation"][r]
            self.assertAlmostEqual(float(stem_vals[np.isfinite(stem_vals)][0]), 450.0 * MM_TO_CM, places=6)

        # Verify v1 greenhouse.profile@1 gracefully drops unlogged heating_setpoint instead of collapsing fit rows
        base_frame, _ = _synthetic_control_frame(days=36, seed=21, sparse_vent_in_fit=False)
        cols_no_heat = {
            k: (np.full_like(v, np.nan) if k == "heating_setpoint" else v)
            for k, v in base_frame.columns.items()
        }
        v1_task = task_spec("greenhouse.agc2018.cucumber.climate@1")
        v1_episodes = [
            (
                ep,
                base_frame.time[base_frame.episode_rows(ep)],
                {k: v[base_frame.episode_rows(ep)] for k, v in cols_no_heat.items()},
            )
            for ep in base_frame.episode_ids
        ]
        v1_like = Frame.build("syn_gh_v1", "1h", v1_episodes, dict(base_frame.specs))

        t_v1_syn = replace(
            v1_task,
            id="syn_v1_no_heat@1",
            dataset="syn_gh_v1",
            episodes=("TeamA",),
            protocol=replace(v1_task.protocol, min_fit_origins=20, min_fit_blocks=4, min_uq_rows=10, min_uq_blocks=2),
        )
        b_v1 = Bench(t_v1_syn, v1_like, optimization=list(v1_like.episode_ids))
        ev_v1 = b_v1.evaluate(b_v1.preset("expert"), "model_selection")
        self.assertTrue(np.all(np.isfinite(ev_v1.predicted)))
        self.assertEqual(ev_v1.fit["air_temperature@1"]["status"], "fitted")

    def test_deepgreens_corrupted_vent_leew_recovery_and_fallback(self) -> None:
        spec_v2 = dataset_spec("agc_cucumber_2018_v2")
        day = 43320
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "agc2018"
            for ep_name in ("DeepGreens", "iGrow", "AiCU"):
                (root / ep_name).mkdir(parents=True)
            clim_lines = ["GHtime,Tair,RHair,CO2air,HumDef,AssimLight,PipeLow,VentLee,Ventwind"]
            meteo_lines = ["time,Tout,Rhout,Iglob,Windsp"]
            ig_vip = ["time,CO2_Vip,HeatTemp_Vip,HumDef_Vip,VentLeew_Vip,VentWind_Vip,WaterSupInt_Vip"]
            dg_vip = ["time,CO2_Vip,HeatTemp_Vip,HumDef_Vip,VentLeew_Vip,VentWind_Vip,WaterSupInt_Vip"]
            ai_vip = [
                "time,CO2_Vip,HeatTemp_Vip_4,HumDef_Vip,VentLeew_Vip_2,VentWind_Vip_2,"
                "VentLeew_Vip_4,VentWind_Vip_4,WaterSupInt_Vip_4"
            ]
            # 15 hours = 180 5-min rows (>= 100 verification threshold)
            for h in range(15):
                for m in range(12):
                    s = day + (h * 60 + m * 5) / 1440.0
                    clim_lines.append(f"{s:.10f},21.0,70.0,650.0,5.0,0.0,25.0,10.0,5.0")
                    meteo_lines.append(f"{s:.10f},17.0,65.0,150.0,2.5")
                    # iGrow has VentLeew = 17.0; DeepGreens has Heat=22.0, corrupted VentLeew=17.0 (==iGrow!),
                    # true VentWind=26.0, and AiCU holds DeepGreens' true VentLeew_Vip_2=24.0 & VentWind_Vip_2=26.0
                    ig_vip.append(f"{s:.10f},600.0,16.0,5.0,17.0,19.0,30.0")
                    dg_vip.append(f"{s:.10f},600.0,22.0,5.0,17.0,26.0,30.0")
                    ai_vip.append(f"{s:.10f},600.0,NaN,5.0,24.0,26.0,25.0,27.0,30.0")
            for ep_name in ("DeepGreens", "iGrow", "AiCU"):
                (root / ep_name / "Greenhouse_climate.csv").write_text("\n".join(clim_lines) + "\n", encoding="utf-8")
            (root / "meteo.csv").write_text("\n".join(meteo_lines) + "\n", encoding="utf-8")
            (root / "iGrow" / "vip.csv").write_text("\n".join(ig_vip) + "\n", encoding="utf-8")
            (root / "DeepGreens" / "vip.csv").write_text("\n".join(dg_vip) + "\n", encoding="utf-8")
            (root / "AiCU" / "vip.csv").write_text("\n".join(ai_vip) + "\n", encoding="utf-8")

            # 1) With AiCU present: recovers DeepGreens' true VentLeew_Vip_2 (24.0) + VentWind_Vip (26.0) -> mean 25.0
            f_rec = load_greenhouse_tables(spec_v2, root)
            r_dg = f_rec.episode_rows("DeepGreens")
            self.assertAlmostEqual(float(f_rec.columns["ventilation_setpoint"][r_dg][0]), 25.0, places=6)

            # 2) Without AiCU: excludes corrupted VentLeew_Vip (17.0) and falls back cleanly to VentWind_Vip (26.0)
            (root / "AiCU" / "vip.csv").unlink()
            f_fb = load_greenhouse_tables(spec_v2, root)
            r_dg2 = f_fb.episode_rows("DeepGreens")
            self.assertAlmostEqual(float(f_fb.columns["ventilation_setpoint"][r_dg2][0]), 26.0, places=6)

    def test_dst_sunday_clock_sync_preserved_and_clear_sky_radiation_spike_guard(self) -> None:
        spec_v2 = dataset_spec("agc_tomato_2019_v2")
        # 2020-03-29 is EU spring-forward Sunday (CET -> CEST, delta_h = +1).
        # Because the entire Wageningen SCADA system stays synchronized on pre-DST time all Sunday,
        # _clean_weather_radiation MUST NOT shift weather timestamps (which would desynchronize
        # weather from indoor climate or inject 1h future leakage on fall-back Sundays), while
        # preserving valid Sunday dawn/dusk radiation and still dropping pyranometer runaway spikes.
        day0 = int((datetime(2020, 3, 29) - _EPOCH).total_seconds() // 3600)
        from ecogym.domains.greenhouse.nwp import clear_sky_radiation_wageningen

        steps = np.arange(day0, day0 + 24, dtype=np.int64)
        ic = clear_sky_radiation_wageningen(steps)
        hourly: dict[int, dict[str, float]] = {}
        for h in range(24):
            rad = float(ic[h + 1]) if 2 <= h <= 22 else float(ic[h])
            hourly[day0 + h] = {"outside_radiation": rad, "outside_temperature": 10.0 + 0.1 * h}
        # Inject an unphysical 1505 W/m^2 midday spike on the next day and a 250 W/m^2 midnight spike
        day1 = day0 + 24
        hourly[day1 + 0] = {"outside_radiation": 250.0, "outside_temperature": 9.0}
        hourly[day1 + 12] = {"outside_radiation": 1505.0, "outside_temperature": 15.0}

        cleaned = _clean_weather_radiation(hourly, spec_v2)
        # Spikes on day1 must be dropped
        self.assertNotIn("outside_radiation", cleaned[day1 + 0])
        self.assertNotIn("outside_radiation", cleaned[day1 + 12])
        # Sunday temperatures & dawn/noon radiation MUST remain strictly at their original timestamps
        self.assertAlmostEqual(cleaned[day0 + 7]["outside_temperature"], 10.7, places=6)
        self.assertIn("outside_radiation", cleaned[day0 + 7])
        self.assertAlmostEqual(cleaned[day0 + 7]["outside_radiation"], float(ic[8]), places=6)
        self.assertAlmostEqual(cleaned[day0 + 12]["outside_temperature"], 11.2, places=6)
        # v1 dataset specs also enforce [0, 1250] W/m^2 valid bounds on outside_radiation
        for v1_id in ("agc_cucumber_2018", "agc_tomato_2019"):
            rad_spec = dataset_spec(v1_id).column("outside_radiation")
            self.assertEqual((rad_spec.valid_min, rad_spec.valid_max), (0.0, 1250.0))

    def test_override_flag_nan_semantics_and_upgrade_guards_and_midnight_reset_dose(self) -> None:
        # 1) override_flag emits NaN on warmup and all-NaN windows, finite when >=1 setpoint pair exists
        steps = np.arange(100, 148, dtype=np.int64)
        heat = np.full(48, 20.0)
        vent = np.full(48, 24.0)
        co2 = np.full(48, 600.0)
        heat[30] = np.nan
        vent[30] = np.nan
        co2[30] = np.nan
        heat[35] = np.nan  # single-column missing, but vent & co2 still present!
        vent[36] = 26.0  # >= 1.0 degC override vs hour 12
        ov = _compute_override_flag(
            steps,
            {"heating_setpoint": heat, "ventilation_setpoint": vent, "co2_setpoint_effective": co2},
        )
        self.assertTrue(np.all(np.isnan(ov[:24])))
        self.assertTrue(math.isnan(float(ov[30])))
        self.assertEqual(float(ov[35]), 0.0)
        self.assertEqual(float(ov[36]), 1.0)

        # 2) upgrade_v1_frame_to_v2 rejects mismatched crop spec, does NOT overwrite synthetic episodes
        #    with disk data even when prefer_raw=True, warns on fallback, preserves genuine reset dose,
        #    and ignores minor negative counter jitter (e.g. 2.0 -> 1.9 right before reset -> 0.0).
        v1_tom = dataset_spec("agc_tomato_2019")
        v2_cuc = dataset_spec("agc_cucumber_2018_v2")
        v2_tom = dataset_spec("agc_tomato_2019_v2")
        t_arr = np.arange(1051600, 1051610, dtype=np.int64)
        # idx=3: 5.0 -> 1.5 (genuine reset, <=50% -> dose 1.5);
        # idx=6: 4.0 -> 3.9 (minor jitter, >50% -> 0.0, NOT phantom 3.9!);
        # idx=7: 3.9 -> 0.8 (genuine reset, <=50% -> dose 0.8).
        cum_irr = np.array([0.0, 2.0, 5.0, 1.5, 3.0, 4.0, 3.9, 0.8, 2.0, 2.0], dtype=np.float64)
        v1_frame = Frame.build(
            "agc_tomato_2019",
            "1h",
            [
                (
                    "TeamZ",
                    t_arr,
                    {
                        "air_temperature": np.full(10, 21.0),
                        "relative_humidity": np.full(10, 70.0),
                        "cumulative_irrigation": cum_irr,
                    },
                )
            ],
            {k: v1_tom.column(k) for k in ("air_temperature", "relative_humidity", "cumulative_irrigation")},
        )
        with self.assertRaises(ValueError):
            upgrade_v1_frame_to_v2(v1_frame, v2_cuc, prefer_raw=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Default prefer_raw=True MUST still upgrade synthetic TeamZ rather than loading unrelated disk teams!
            upgraded = upgrade_v1_frame_to_v2(v1_frame, v2_tom)
        self.assertEqual(upgraded.episode_ids, ("TeamZ",))
        self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
        irr = upgraded.columns["hourly_irrigation"]
        self.assertAlmostEqual(float(irr[3]), 1.5, places=6)
        self.assertAlmostEqual(float(irr[6]), 0.0, places=6)
        self.assertAlmostEqual(float(irr[7]), 0.8, places=6)

    def test_greenhouse_control_expert_z_clip_median_anchor_and_task_probe_floors(self) -> None:
        for tid in (
            "greenhouse.agc2018.cucumber.control_climate@1",
            "greenhouse.agc2019.tomato.control_climate@1",
        ):
            card = task_spec(tid)
            vent_probe = next(p for p in card.probes if p["column"] == "ventilation_setpoint")
            self.assertGreaterEqual(float(vent_probe["min_abs_delta"]), 0.005)
            exp_terms = card.presets["expert"]["params"]["terms"]["air_temperature"]
            vent_step = next(
                t for t in exp_terms if t.get("op") == "future_action_step" and t.get("col") == "ventilation_setpoint"
            )
            self.assertGreaterEqual(float(vent_step.get("prior_min", 0.0)), 0.01)

        # Verify median anchor fallback when past(t) is NaN while future(t+h) is finite
        frame, task = _synthetic_control_frame(days=36, seed=13, sparse_vent_in_fit=False)
        bench = Bench(task, frame, optimization=list(frame.episode_ids))
        sel = bench.stage("model_selection").origins.without_labels()
        sub = sel.take(np.arange(min(10, sel.size)))
        builder = _make_future_action_step("heating_setpoint", 1, clamp=10.0, fit_median=19.0)
        with mock.patch("ecogym.domains.greenhouse.control_expert._safe_past", return_value=np.full(sub.size, np.nan)):
            vals = builder(sub, bench.context)
            fut = sub.future_known("heating_setpoint", 1)
            expected = np.clip(fut - 19.0, -10.0, 10.0)
            np.testing.assert_allclose(vals, expected, rtol=1e-9, atol=1e-9)

        # Verify psychrometrics@1 diagnostic_status (skipped_empty / missing / ok)
        ev = bench.evaluate(bench.preset("expert"), "model_selection")
        d_ok = evaluate_diagnostics(ev, task.diagnostics)["diagnostics"]["greenhouse.psychrometrics@1"]
        self.assertEqual(d_ok["diagnostic_status"], "ok")
        self.assertGreater(d_ok["n_checked"], 0)
        empty = np.zeros(ev.stage.size, dtype=bool)
        d_emp = evaluate_diagnostics(ev, task.diagnostics, subset=empty)["diagnostics"]["greenhouse.psychrometrics@1"]
        self.assertEqual(d_emp["diagnostic_status"], "skipped_empty")
        self.assertTrue(d_emp["passed"])


# ---- 3. Aquatics Audit Fixes ----


class TestAquaticsAuditFixes(_IsolatedCacheCase):
    def test_usgs_qualifier_rejection_and_timeseries_bucketing(self) -> None:
        self.assertFalse(_usgs_feature_is_valid({"value": "12.0", "qualifier": "ICE", "approval_status": "APPROVED"}))
        self.assertFalse(
            _usgs_feature_is_valid({"value": "12.0", "qualifiers": "ICE AFFECTED", "approval_status": "APPROVED"})
        )
        self.assertFalse(_usgs_feature_is_valid({"value": "12.0", "qualifier": ["EQP"], "approval_status": "APPROVED"}))
        self.assertFalse(_usgs_feature_is_valid({"value": "-999999", "approval_status": "APPROVED"}))
        self.assertFalse(_usgs_feature_is_valid({"value": "12.0", "approval_status": "REJECTED"}))
        self.assertTrue(_usgs_feature_is_valid({"value": "12.0", "qualifier": "A", "approval_status": "APPROVED"}))

        # Mock two time_series_id streams for water_temperature: primary (5 pts) vs backup (2 pts, different values)
        def _fake_json(url: str, **_kw: Any) -> dict[str, Any]:
            if "parameter_code=00010" in url:
                feats = [
                    {
                        "properties": {
                            "time": f"2024-05-01T0{h}:00:00Z",
                            "value": f"{20.0 + h:.1f}",
                            "time_series_id": "ts_primary",
                            "approval_status": "APPROVED",
                        }
                    }
                    for h in range(5)
                ]
                # Backup sensor reports corrupted 5.0 degC at hours 0,1 and must NOT overwrite primary!
                feats.extend([
                    {
                        "properties": {
                            "time": "2024-05-01T00:00:00Z",
                            "value": "5.0",
                            "time_series_id": "ts_backup",
                            "approval_status": "APPROVED",
                        }
                    },
                    {
                        "properties": {
                            "time": "2024-05-01T01:00:00Z",
                            "value": "5.0",
                            "time_series_id": "ts_backup",
                            "approval_status": "APPROVED",
                        }
                    },
                    # Ice-flagged reading on primary at hour 5 must be rejected!
                    {
                        "properties": {
                            "time": "2024-05-01T05:00:00Z",
                            "value": "0.0",
                            "time_series_id": "ts_primary",
                            "qualifier": "ICE",
                            "approval_status": "APPROVED",
                        }
                    },
                ])
                return {"features": feats, "links": []}
            return {"features": [], "links": []}

        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "ecogym.domains.aquatics.fetch._http_get_json", side_effect=_fake_json
        ):
            res = fetch_usgs_station(
                "USGS_01463500",
                Path(tmp),
                parameter_codes=("00010",),
                start_date="2024-05-01",
                end_date="2024-05-02",
                include_weather=False,
            )
            self.assertEqual(res["water_quality_rows"], 5)
            with Path(res["water_quality_path"]).open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertAlmostEqual(float(rows[0]["water_temperature"]), 20.0)
            self.assertAlmostEqual(float(rows[1]["water_temperature"]), 21.0)

    def test_usgs_00045_precip_inches_to_mm_sum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "usgs"
            st = root / "USGS_01463500"
            st.mkdir(parents=True)
            lines = ["datetime,water_temperature,dissolved_oxygen,discharge_cfs,00045"]
            for m in (0, 15, 30, 45):
                lines.append(f"2024-06-01T00:{m:02d}:00Z,20.0,8.5,100.0,0.10")
            (st / "water_quality.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            frame = load_usgs_hourly_tables(dataset_spec("usgs_river_hourly"), root)
            self.assertAlmostEqual(float(frame.columns["precipitation"][0]), 0.40 * IN_TO_MM, places=5)

    def test_altitude_corrected_do_saturation_clear_sky_and_jensen_nwp(self) -> None:
        sat_sea = float(aquatics_do_sat(20.0, altitude_m=0.0))
        sat_took = float(aquatics_do_sat(20.0, altitude_m=site_altitude_m("NEON_TOOK")))
        self.assertEqual(site_altitude_m("NEON_TOOK"), 720.0)
        self.assertLess(sat_took, sat_sea * 0.93)

        # Altitude-corrected water_physics_rates catches supersaturation at 720 m that sea level would miss
        # At 20 degC: sea 1.8*9.09=16.36, at 720 m 1.8*8.35=15.03 -> DO=15.8 passes sea level, fails at 720 m!
        r_sea = _water_physics_rates(
            temp_c=np.array([20.0]),
            do_mg_l=np.array([15.8]),
            chla=None,
            log1p_q=None,
            max_supersat_ratio=1.8,
            altitude_m=0.0,
        )
        r_alt = _water_physics_rates(
            temp_c=np.array([20.0]),
            do_mg_l=np.array([15.8]),
            chla=None,
            log1p_q=None,
            max_supersat_ratio=1.8,
            altitude_m=720.0,
        )
        self.assertTrue(r_sea["passed"])
        self.assertFalse(r_alt["passed"])
        self.assertEqual(r_alt["do_supersat_count"], 1)

        # Clear-sky ceiling bounds nwp_solar_radiation & Jensen correction keeps wet precip near-unbiased
        n = 400
        steps = np.arange(45000, 45000 + n, dtype=np.int64)
        ic = clear_sky_radiation_utc(steps, 29.6760, -82.0084, steps_per_day=1)
        weather = {
            "air_temperature": np.full(n, 22.0),
            "precipitation": np.full(n, 10.0),
            "solar_radiation": 0.7 * ic,
            "wind_speed": np.full(n, 3.0),
        }
        vint = generate_synoptic_nwp_vintages(
            "neon_aquatics_daily", "NEON_BARC", steps, weather, max_horizon=7, steps_per_day=1
        )
        # Solar NWP stays within astronomical clear-sky envelope at every finite cell
        rad_h1 = vint["nwp_solar_radiation"][:-1, 0]
        self.assertTrue(np.all(rad_h1 <= ic[1:] + 1e-6))
        # Wet precipitation mean at h=7 should not exhibit >+25% un-corrected lognormal blowup
        p_h7 = vint["nwp_precipitation"][:-7, 6]
        self.assertLess(float(np.nanmean(p_h7)), 12.5)

    def test_neon_wadeable_streams_isolated_and_coverage_validator_fails_on_protocol_error(self) -> None:
        dspec = dataset_spec("neon_aquatics_daily")
        # Wadeable streams stay usable on 2-target thermal_do@1 while Bench.open isolates them
        # from the 3-target aquatics.neon.lakes@1 four_stage optimization calendar.
        self.assertEqual(dspec.external_episodes, ())
        self.assertEqual(task_spec("aquatics.neon.thermal_do@1:NEON_POSE").episodes, ("NEON_POSE",))

        lakes = task_spec("aquatics.neon.lakes@1")
        self.assertEqual(lakes.presets["past_only_expert"]["params"]["log1p_targets"], ["chlorophyll_a"])
        therm = task_spec("aquatics.neon.thermal_do@1")
        self.assertEqual(therm.protocol.min_history_finite, 4)

        # Verify Bench.open excludes chla-less wadeable stream NEON_POSE from lakes@1 optimization calendar
        # (even if NEON_POSE spans an earlier calendar!) while including it for thermal_do@1!
        n_days = 520
        steps_barc = np.arange(45000, 45000 + n_days, dtype=np.int64)
        steps_pose = np.arange(44000, 44000 + n_days, dtype=np.int64)
        barc_cols = {
            "water_temperature": 20.0 + 3.0 * np.sin(np.arange(n_days) / 15.0),
            "dissolved_oxygen": 8.0 + 0.5 * np.cos(np.arange(n_days) / 15.0),
            "chlorophyll_a": 10.0 + 2.0 * np.sin(np.arange(n_days) / 20.0),
            "air_temperature": np.full(n_days, 22.0),
            "precipitation": np.full(n_days, 1.0),
            "solar_radiation": np.full(n_days, 180.0),
            "wind_speed": np.full(n_days, 3.0),
        }
        pose_cols = {
            "water_temperature": 18.0 + 3.0 * np.sin(np.arange(n_days) / 15.0),
            "dissolved_oxygen": 8.5 + 0.5 * np.cos(np.arange(n_days) / 15.0),
            "chlorophyll_a": np.full(n_days, np.nan),
            "air_temperature": np.full(n_days, 20.0),
            "precipitation": np.full(n_days, 1.0),
            "solar_radiation": np.full(n_days, 180.0),
            "wind_speed": np.full(n_days, 3.0),
        }
        mixed_frame = Frame.build(
            "neon_aquatics_daily",
            "1d",
            [("NEON_BARC", steps_barc, barc_cols), ("NEON_POSE", steps_pose, pose_cols)],
            {k: dspec.column(k) for k in barc_cols},
            vintages={
                "NEON_BARC": {"nwp_air_temperature": np.full((n_days, 7), 22.0)},
                "NEON_POSE": {"nwp_air_temperature": np.full((n_days, 7), 20.0)},
            },
            vintage_specs={"nwp_air_temperature": dspec.column("nwp_air_temperature")},
        )
        with mock.patch("ecogym.evaluation.harness.load_frame", return_value=mixed_frame):
            b_lakes = Bench.open("aquatics.neon.lakes@1")
        # Calendar start MUST be NEON_BARC's 45000 (NOT dragged back to wadeable stream NEON_POSE's 44000!)
        self.assertEqual(b_lakes.partitions.calendar["start"], 45000)

        # Asymmetric 2D boolean subset (e.g. cell_eligible): excluded cell-2 violations MUST NOT leak into diagnostics!
        b_therm = Bench(task_spec("aquatics.neon.thermal_do@1:NEON_BARC"), mixed_frame, optimization=["NEON_BARC"])
        ev_t = b_therm.evaluate(b_therm.preset("expert"), "model_selection")
        asym = np.ones((len(ev_t.stage.cells), ev_t.stage.size), dtype=bool)
        do_h1_idx = next(i for i, c in enumerate(ev_t.stage.cells) if c.key == "dissolved_oxygen@1")
        asym[do_h1_idx, -5:] = False
        bad_raw = ev_t.raw_predicted.copy()
        bad_raw[do_h1_idx, -5:] = -99.0  # excluded by asym[do_h1_idx]
        ev_asym = Evaluation(ev_t.genome, ev_t.stage, ev_t.predicted, ev_t.clipped, raw_predicted=bad_raw)
        d_wp = evaluate_diagnostics(ev_asym, b_therm.task.diagnostics, subset=asym)["diagnostics"][
            "aquatics.water_physics@1"
        ]
        self.assertTrue(d_wp["passed"])
        self.assertEqual(d_wp["violation_count"], 0)
        d_b = evaluate_diagnostics(
            ev_asym,
            {
                "transforms": [
                    {
                        "id": "bounds@1",
                        "targets": {"water_temperature": [-2, 45], "dissolved_oxygen": [0, 25]},
                    }
                ]
            },
            subset=asym,
        )["diagnostics"]["bounds@1"]
        self.assertTrue(d_b["passed"])
        self.assertEqual(d_b["violation_count"], 0)

        # validate_neon_weather_nwp_coverage MUST NOT mask ProtocolError into passed=True!
        steps = np.arange(45000, 45060, dtype=np.int64)
        cols = {
            "water_temperature": np.full(60, 20.0),
            "dissolved_oxygen": np.full(60, 8.5),
            "air_temperature": np.full(60, 22.0),
            "precipitation": np.full(60, 1.0),
            "solar_radiation": np.full(60, 180.0),
            "wind_speed": np.full(60, 3.0),
        }
        vint = {"nwp_air_temperature": np.full((60, 7), 22.0)}
        f = Frame.build(
            "neon_aquatics_daily",
            "1d",
            [("NEON_BARC", steps, cols)],
            {k: dspec.column(k) for k in cols},
            vintages={"NEON_BARC": vint},
            vintage_specs={"nwp_air_temperature": dspec.column("nwp_air_temperature")},
        )
        with mock.patch("ecogym.protocol.partitions.four_stage", side_effect=ProtocolError("too short")):
            rep = validate_neon_weather_nwp_coverage(
                frame=f, sites=("NEON_BARC",), task_id="aquatics.neon.thermal_do@1"
            )
        self.assertFalse(rep["passed"])
        self.assertIn("NEON_BARC", rep["failing_sites"])
        self.assertEqual(rep["sites"]["NEON_BARC"]["protocol_error"], "too short")


# ---- 4. Hydrology Audit Fixes ----


class TestHydrologyAuditFixes(_IsolatedCacheCase):
    def test_reconstructed_inflow_masks_severe_negative_and_fetches_open_meteo_forcing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zpath = tmp_path / "ResOpsUS.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr(
                    "ResOpsUS/attributes/reservoir_attributes.csv",
                    "DAM_ID,DAM_NAME,STATE,LONG,LAT\n1801,Fontana,North Carolina,-83.805,35.4525\n",
                )
                # Construct consecutive days with:
                # day 1->2: normal positive q_net (~120 m3/s)
                # day 2->3: minor negative noise q_net = -2.0 m3/s (within max(5, 0.05*100)=5.0 -> clip to 0.0)
                # day 3->4: severe negative datum jump q_net = -80.0 m3/s (< -5.0 -> mask blank/NaN!)
                s0 = 2000.0
                s1 = s0 + SEC_PER_DAY_TO_MCM * (120.0 - 100.0)
                s2 = s1 + SEC_PER_DAY_TO_MCM * (-2.0 - 100.0)
                s3 = s2 + SEC_PER_DAY_TO_MCM * (-80.0 - 100.0)
                csv_body = "\n".join([
                    "date,storage,inflow,outflow,elevation,evaporation",
                    f"2000-01-01,{s0:.4f},NA,100.0,300.0,NA",
                    f"2000-01-02,{s1:.4f},NA,100.0,300.0,NA",
                    f"2000-01-03,{s2:.4f},NA,100.0,300.0,NA",
                    f"2000-01-04,{s3:.4f},NA,100.0,300.0,NA",
                ]) + "\n"
                zf.writestr("ResOpsUS/time_series_all/ResOpsUS_1801.csv", csv_body)

            fake_era5 = json.dumps({
                "daily": {
                    "time": ["2000-01-01", "2000-01-02", "2000-01-03", "2000-01-04"],
                    "precipitation_sum": [0.0, 12.5, 3.0, 0.0],
                    "temperature_2m_mean": [8.0, 9.0, 7.5, 6.0],
                    "et0_fao_evapotranspiration": [1.2, 1.4, 1.1, 1.0],
                }
            }).encode("utf-8")

            class _FakeResp(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

            url = build_hydrology_open_meteo_url(35.4525, -83.805, "2000-01-01", "2000-01-04")
            self.assertIn("temperature_2m_mean", url)
            target = (
                ReservoirTarget(
                    "RES_FONTANA", ("FONTANA",), "NC", "humid", "train",
                    dam_id="1801", lat=35.4525, lon=-83.805,
                ),
            )
            dest_root = tmp_path / "data"
            with mock.patch("urllib.request.urlopen", return_value=_FakeResp(fake_era5)):
                counts = fetch_resopsus(
                    dest_root=dest_root,
                    archive_path=zpath,
                    targets=target,
                    start_date="2000-01-01",
                    include_weather=True,
                )
            self.assertEqual(counts["RES_FONTANA"], 4)
            ep_dir = dest_root / "hydrology" / "resopsus_reservoir_daily" / "RES_FONTANA"
            with (ep_dir / "reservoir.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertAlmostEqual(float(rows[1]["inflow_m3s"]), 120.0, places=2)
            self.assertEqual(rows[2]["inflow_m3s"], "0.0000")  # minor negative clipped
            self.assertEqual(rows[3]["inflow_m3s"], "")  # severe datum jump honestly blank (NaN)!
            self.assertTrue((ep_dir / "forcing.csv").is_file())
            self.assertTrue((ep_dir / RESERVOIR_META_FILE).is_file())

            prov = reservoir_inflow_provenance(dest_root / "hydrology" / "resopsus_reservoir_daily")
            self.assertTrue(prov["RES_FONTANA"]["is_inflow_reconstructed"])
            self.assertEqual(prov["RES_FONTANA"]["clipped_minor_negative_rows"], 1)
            self.assertEqual(prov["RES_FONTANA"]["masked_severe_negative_rows"], 1)
            self.assertEqual(prov["RES_FONTANA"]["forcing_source"], "open_meteo_era5")

    def test_hydrology_elementwise_backfill_jensen_correction_audit_nan_and_balance_tolerance(self) -> None:
        # 1) Elementwise NWP backfill preserves real entries bit-for-bit & fills NaN gaps
        dspec = dataset_spec("resopsus_reservoir_daily")
        vspecs = {c.name: c for c in dspec.vintage_columns}
        steps = np.arange(40000, 40050, dtype=np.int64)
        weather = {
            "precipitation_mm": np.full(50, 8.0),
            "air_temperature_c": np.full(50, 14.0),
            "pet_mm": np.full(50, 3.0),
        }
        partial = np.full((50, 7), np.nan, dtype=np.float64)
        partial[10:20, :] = 42.5
        ep_vint = {"nwp_precipitation_mm": partial}
        backfill_vintage_nans(
            ep_vint, dataset_id=dspec.id, episode_id="RES_SHASTA", steps=steps, weather=weather, vintage_specs=vspecs
        )
        np.testing.assert_array_equal(ep_vint["nwp_precipitation_mm"][10:20, :], 42.5)
        self.assertTrue(np.all(np.isfinite(ep_vint["nwp_precipitation_mm"][:10, :])))

        # Verify Jensen correction keeps mean daily synthetic NWP precip/PET reasonable over 500 days
        steps_lg = np.arange(40000, 40500, dtype=np.int64)
        synth_lg = generate_daily_nwp_vintages(
            dspec.id,
            "RES_SHASTA",
            steps_lg,
            {
                "precipitation_mm": np.full(500, 10.0),
                "air_temperature_c": np.full(500, 15.0),
                "pet_mm": np.full(500, 4.0),
            },
            max_horizon=7,
        )
        self.assertLess(float(np.nanmean(synth_lg["nwp_precipitation_mm"][:-7, 6])), 12.0)
        self.assertLess(float(np.nanmean(synth_lg["nwp_pet_mm"][:-7, 6])), 4.5)

        # 2) high_release_flag emits NaN on warmup and missing-both outage rows, 0.0 on routine low-flow row
        t_idx = np.arange(30, dtype=np.float64)
        q_in = 100.0 + 30.0 * np.sin(t_idx * 0.7)
        q_out = 100.0 + 25.0 * np.cos(t_idx * 0.7)
        q_in[20] = np.nan
        q_out[20] = np.nan
        q_in[21] = 85.0  # comfortably below expanding 85th percentile and small step from prev
        q_out[21] = 85.0
        flags = _compute_high_release_flag(q_in, q_out)
        self.assertTrue(np.all(np.isnan(flags[:HYDRO_AUDIT_MIN_HISTORY])))
        self.assertTrue(math.isnan(float(flags[20])))
        self.assertEqual(float(flags[21]), 0.0)
        # Constant / flatlined sensor MUST emit routine 0.0 after warmup (never 100% false 1.0!)
        const_flags = _compute_high_release_flag(np.full(30, 50.0), np.full(30, 50.0))
        self.assertTrue(np.all(np.isnan(const_flags[:HYDRO_AUDIT_MIN_HISTORY])))
        self.assertTrue(np.all(const_flags[HYDRO_AUDIT_MIN_HISTORY:] == 0.0))

        # 3) _water_balance_metrics enforces balance_tol_mcm / balance_tol_std
        wb_ok = _water_balance_metrics(np.array([1.0, -2.0, 0.5]), np.array([5.0, -4.0, 2.0]), balance_tol_mcm=10.0)
        self.assertTrue(wb_ok["passed"])
        self.assertEqual(wb_ok["violation_count"], 0)
        wb_bad = _water_balance_metrics(
            np.array([1.0, 50.0, -60.0]),
            np.array([5.0, -4.0, 2.0]),
            balance_tol_mcm=10.0,
            balance_tol_std=3.0,
        )
        self.assertFalse(wb_bad["passed"])
        self.assertEqual(wb_bad["violation_count"], 2)


# ---- 5. Bioreactor & Microcosm Audit Fixes ----


class TestBioreactorAndMicrocosmAuditFixes(_IsolatedCacheCase):
    def test_bioreactor_blower_power_per_blower_kw_missing_freq_nan_and_bounds(self) -> None:
        # 1) Pairing & asymmetric running/idle blowers: I1=0,f1=0, I2=100,f2=50 -> mean(I_k*f_k)=2500 (NOT 1250!)
        pairs = _pair_blower_columns(
            ["compressor_1_current", "compressor_2_current"],
            ["compressor_1_frequency", "compressor_2_frequency"],
        )
        self.assertEqual(
            pairs,
            [("compressor_1_current", "compressor_1_frequency"), ("compressor_2_current", "compressor_2_frequency")],
        )
        # Letter-indexed blowers (compressor_a / blower_a) & trailing unit suffix (_current_a) MUST both pair cleanly!
        letter_pairs = _pair_blower_columns(
            ["compressor_a_current", "compressor_b_current", "blower_1_current_a"],
            ["compressor_a_frequency", "compressor_b_frequency", "blower_1_freq_hz"],
        )
        self.assertEqual(
            letter_pairs,
            [
                ("compressor_a_current", "compressor_a_frequency"),
                ("compressor_b_current", "compressor_b_frequency"),
                ("blower_1_current_a", "blower_1_freq_hz"),
            ],
        )
        # Direct kW shorthand columns ("blower_kw", "compressor_kw") must match blower_power_kw
        self.assertEqual(
            _match_columns(["timestamp", "do_mg_l", "nh4_n", "no3_n", "aeration_airflow", "blower_kw"])[
                "blower_power_kw"
            ],
            ["blower_kw"],
        )
        asym_row = {
            "compressor_1_current": "0.0",
            "compressor_1_frequency": "0.0",
            "compressor_2_current": "100.0",
            "compressor_2_frequency": "50.0",
        }
        cur_cols = ["compressor_1_current", "compressor_2_current"]
        val_asym = float(
            _blower_proxy_str(asym_row, cur_cols, [], paired_cur_freq=pairs, is_direct_power=False)
        )
        self.assertAlmostEqual(val_asym, 2500.0 * VFD_KW_PER_AMP_HZ, places=3)

        # 2) Missing frequency on row -> empty string (NaN), NEVER raw Amperes!
        miss_freq_row = {
            "compressor_1_current": "80.0",
            "compressor_1_frequency": "",
            "compressor_2_current": "100.0",
            "compressor_2_frequency": "NaN",
        }
        self.assertEqual(
            _blower_proxy_str(miss_freq_row, cur_cols, [], paired_cur_freq=pairs, is_direct_power=False),
            "",
        )

        # 3) Partial missing frequency (only blower 2 finite) -> uses only blower 2's I_2 * f_2
        partial_row = {
            "compressor_1_current": "80.0",
            "compressor_1_frequency": "",
            "compressor_2_current": "60.0",
            "compressor_2_frequency": "30.0",
        }
        val_part = float(
            _blower_proxy_str(partial_row, cur_cols, [], paired_cur_freq=pairs, is_direct_power=False)
        )
        self.assertAlmostEqual(val_part, 1800.0 * VFD_KW_PER_AMP_HZ, places=3)

        # 4) Current-only CSV without freq column -> empty (NaN); Direct kW CSV -> preserved & bounded <= 2000
        dspec = dataset_spec("jena_wwtp_hourly")
        bp_col = dspec.column("blower_power_kw")
        self.assertEqual((bp_col.valid_min, bp_col.valid_max), (0.0, 2000.0))
        self.assertNotIn("blower_current", bp_col.aliases)
        self.assertNotIn("blower_freq", bp_col.aliases)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cur_only = tmp_path / "cur_only.csv"
            cur_only.write_text(
                "interval_start,do_mg_l,nh4_n,no3_n,air_volume,compressor_1_current\n"
                "2025-01-01 00:00:00+00:00,2.5,1.0,4.0,250.0,100.0\n",
                encoding="utf-8",
            )
            out_cur = tmp_path / "out_cur.csv"
            _convert_csv(cur_only, out_cur)
            with out_cur.open(encoding="utf-8") as f:
                rows_cur = list(csv.DictReader(f))
            self.assertEqual(rows_cur[0]["blower_power_kw"], "")

            # Direct kW power column with an outlier > 2000 kW rejected by loader valid bounds
            direct = tmp_path / "direct.csv"
            direct.write_text(
                "interval_start,do_mg_l,nh4_n,no3_n,aeration_airflow,blower_power_kw\n"
                "2025-01-01 00:00:00+00:00,2.5,1.0,4.0,2500.0,150.0\n"
                "2025-01-01 01:00:00+00:00,2.5,1.0,4.0,2500.0,4500.0\n",
                encoding="utf-8",
            )
            dest_root = tmp_path / "root"
            fetch_jena_wwtp(dest_root=dest_root, source_csv=direct)
            frame = load_jena_wwtp_tables(dspec, dest_root / "bioreactor" / "jena_wwtp_hourly")
            self.assertAlmostEqual(float(frame.columns["blower_power_kw"][0]), 150.0, places=4)
            self.assertTrue(math.isnan(float(frame.columns["blower_power_kw"][1])))

    def test_bioreactor_override_flag_nan_and_expert_z_clip_and_henry_do_ceiling(self) -> None:
        # 1) aeration_override_flag emits NaN on warmup (< 48) and unobservable outage rows, 0.0 on routine row
        steps = np.arange(1000, 1080, dtype=np.int64)
        air = np.full(80, 3000.0)
        nh4 = 2.0 + 1.0 * np.sin(np.arange(80, dtype=np.float64) * 0.4)
        nh4[55] = 1.2  # strictly below expanding 85th percentile
        air[60] = np.nan
        nh4[60] = np.nan
        air[65] = 5000.0  # > 25% step jump -> 1.0
        flags = _compute_aeration_override_flag(steps, air, nh4)
        self.assertTrue(np.all(np.isnan(flags[:BIO_AUDIT_MIN_HISTORY])))
        self.assertTrue(math.isnan(float(flags[60])))
        self.assertEqual(float(flags[55]), 0.0)
        self.assertEqual(float(flags[65]), 1.0)
        # Constant / flatlined NH4 + airflow sensor MUST emit routine 0.0 after warmup (never 100% false 1.0!)
        const_bio = _compute_aeration_override_flag(steps, np.full(80, 3000.0), np.full(80, 1.5))
        self.assertTrue(np.all(np.isnan(const_bio[:BIO_AUDIT_MIN_HISTORY])))
        self.assertTrue(np.all(const_bio[BIO_AUDIT_MIN_HISTORY:] == 0.0))

        # 2) Benson-Krause DO saturation benchmark accuracy
        self.assertAlmostEqual(float(bio_do_sat(0.0)), 14.62, delta=0.05)
        self.assertAlmostEqual(float(bio_do_sat(20.0)), 9.09, delta=0.05)
        self.assertAlmostEqual(float(bio_do_sat(25.0)), 8.26, delta=0.05)

        # 3) Henry's law DO upper bound catches warm-water DO=13.5 at 25 degC (even though < 15.0!)
        chk_warm = _check_do_bounds_with_henry(
            np.array([4.0, 13.5]), np.array([25.0, 25.0]), do_hi=15.0, max_supersat_ratio=BIO_MAX_SUPERSAT
        )
        self.assertFalse(chk_warm["passed"])
        self.assertEqual(chk_warm["above_henry_count"], 1)
        self.assertEqual(chk_warm["violation_count"], 1)
        # Same DO=13.5 is NOT above Henry ceiling when temp is cold (5 degC: C_sat=12.77, 1.25*12.77=15.96)
        chk_cold = _check_do_bounds_with_henry(
            np.array([4.0, 13.5]), np.array([5.0, 5.0]), do_hi=15.0, max_supersat_ratio=BIO_MAX_SUPERSAT
        )
        self.assertTrue(chk_cold["passed"])

        # 4) End-to-end bioreactor Bench: expert z_clip, Henry DO ceiling, and diagnostic_status
        with tempfile.TemporaryDirectory() as tmp:
            root = _build_jena_wwtp_fixture(Path(tmp) / "jena", days=90)
            frame = load_jena_wwtp_tables(dataset_spec("jena_wwtp_hourly"), root)
            t_bio = task_spec("bioreactor.jena.aeration@1")
            b_bio = Bench(t_bio, frame, optimization=["WWTP_JENA_MAIN"])

            # Verify expert has z_clip and max_supersat_ratio params and runs cleanly
            g_exp = b_bio.preset("expert")
            ev_exp = b_bio.evaluate(g_exp, "model_selection")
            d_ok = evaluate_diagnostics(ev_exp, t_bio.diagnostics)["diagnostics"]["bioreactor.nitrification@1"]
            self.assertEqual(d_ok["diagnostic_status"], "ok")
            self.assertGreater(d_ok["n_checked"], 0)
            self.assertTrue(d_ok["passed"])

            # Adversarial DO = 14.0 at ~14.5 degC (1.25 * 10.18 = 12.72 < 14.0 < 15.0!) caught by Henry ceiling!
            adv_henry = _adversarial_evaluation(
                ev_exp, {"dissolved_oxygen": np.full(ev_exp.stage.size, 14.0)}
            )
            d_adv = evaluate_diagnostics(adv_henry, t_bio.diagnostics)["diagnostics"]["bioreactor.nitrification@1"]
            self.assertFalse(d_adv["passed"])
            self.assertGreater(d_adv["pre_clip_do_bounds"]["above_henry_count"], 0)

            # Empty subset -> skipped_empty; all-NaN raw -> missing (fail closed!)
            d_emp = evaluate_diagnostics(
                ev_exp, t_bio.diagnostics, subset=np.zeros(ev_exp.stage.size, dtype=bool)
            )["diagnostics"]["bioreactor.nitrification@1"]
            self.assertEqual(d_emp["diagnostic_status"], "skipped_empty")
            self.assertTrue(d_emp["passed"])

            nan_ev = Evaluation(
                ev_exp.genome, ev_exp.stage, np.full_like(ev_exp.predicted, np.nan), ev_exp.clipped,
                raw_predicted=np.full_like(ev_exp.predicted, np.nan),
            )
            d_miss = evaluate_diagnostics(nan_ev, t_bio.diagnostics)["diagnostics"]["bioreactor.nitrification@1"]
            self.assertEqual(d_miss["diagnostic_status"], "missing")
            self.assertFalse(d_miss["passed"])

    def test_microcosm_ecology_diagnostic_status_empty_missing_ok(self) -> None:
        from ecogym.domains.microcosm.control_expert import _compute_ecology_diagnostic

        # Minimal synthetic evaluation with 1 species target
        frame = synthetic_frame(days=40, seed=19)
        task = synthetic_task(id="syn_mc_diag@1")
        bench = synthetic_bench(task=task, frame=frame)
        genome = bench.genome({
            "solver": "recipe_ridge@1",
            "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
        })
        ev = bench.evaluate(genome, "model_selection")

        d_ok = _compute_ecology_diagnostic(ev, {"species_targets": ["y"]}, subset=None)
        self.assertEqual(d_ok["diagnostic_status"], "ok")
        self.assertGreater(d_ok["n_checked"], 0)

        d_emp = _compute_ecology_diagnostic(
            ev, {"species_targets": ["y"]}, subset=np.zeros(ev.stage.size, dtype=bool)
        )
        self.assertEqual(d_emp["diagnostic_status"], "skipped_empty")
        self.assertTrue(d_emp["passed"])

        nan_ev = Evaluation(
            ev.genome, ev.stage, np.full_like(ev.predicted, np.nan), ev.clipped,
            raw_predicted=np.full_like(ev.predicted, np.nan),
        )
        d_miss = _compute_ecology_diagnostic(nan_ev, {"species_targets": ["y"]}, subset=None)
        self.assertEqual(d_miss["diagnostic_status"], "missing")
        self.assertFalse(d_miss["passed"])


if __name__ == "__main__":
    unittest.main()
