"""V28 Aquatics data-pipeline, sparse-sonde origin/partition protocol, and empty-stage diagnostic tests.

Covers:
1. [P0-1] NEON weather auto-derived start/end dates, GEFS default start ``2020-09-25``,
   elementwise NaN backfill for partial/all-NaN/fully-finite real GEFS vintages,
   and post-fetch/load coverage validation.
2. [P0-2] Opt-in ``ProtocolSpec.min_history_finite`` (legacy ``None`` bit-for-bit unchanged;
   sparse-sonde eligibility recovery on 7%-missing & biweekly-gapped 3-target NEON series),
   eligibility-aware ``four_stage`` calibration boundary guard, and ``neon_lakes.toml`` config.
3. [P0-3] ``aquatics.water_physics@1`` empty-stage diagnostic producer contract
   (``diagnostic_status == "skipped_empty"`` and ``n_checked == 0`` when empty vs ``"ok"`` when ``n > 0``).
"""

from __future__ import annotations

import csv
import gzip
import math
import tempfile
import textwrap
import unittest
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.domains.aquatics.expert import (
    _compute_water_physics_diagnostic,
    _water_physics_rates,
)
from ecogym.domains.aquatics.fetch import (
    DEFAULT_GEFS_END_DATE,
    DEFAULT_GEFS_START_DATE,
    DEFAULT_WEATHER_END_DATE,
    DEFAULT_WEATHER_START_DATE,
    derive_neon_target_date_range,
    fetch_neon_dataset,
    validate_neon_weather_nwp_coverage,
)
from ecogym.domains.aquatics.loader import (
    NEON_CHLA_SITES,
    backfill_vintage_nans,
    calendar_doy_features,
    compute_aquatic_event_flag,
    do_saturation_mg_l,
    generate_synoptic_nwp_vintages,
    load_neon_aquatics_panel,
    utc_to_step,
)
from ecogym.episodes.judge import calibration_pre_stage
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evaluation.suite import summarize_probes
from ecogym.kernel.config import ConfigError
from ecogym.protocol.origins import eligible, eligible_per_target
from ecogym.protocol.partitions import STAGES, four_stage
from ecogym.protocol.views import Origins, open_stage
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec, check_task, load_task_spec, task_spec, variant

load_domains()


def _write_neon_panel_fixture(
    root: Path,
    *,
    start_day: date = date(2017, 8, 20),
    days: int = 1850,
    sites: tuple[str, ...] = ("NEON_BARC",),
    weather_start: date | None = date(2017, 8, 20),
    weather_end: date | None = None,
    gefs_start: date | None = date(2020, 9, 25),
    gefs_end: date | None = None,
    drop_gefs_days: set[int] | None = None,
    missing_prob: float = 0.0,
    biweekly_drop: bool = False,
    seed: int = 42,
) -> Path:
    """Create a realistic NEON daily panel directory with configurable weather/GEFS date ranges & sonde gaps."""

    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    end_day = start_day + timedelta(days=days - 1)
    eff_w_end = weather_end or end_day
    eff_g_end = gefs_end or end_day

    t_rows: list[list[str]] = []
    w_rows: list[list[str]] = []
    g_rows: list[list[str]] = []

    for s_idx, site in enumerate(sites):
        code = site.removeprefix("NEON_")
        air = np.zeros(days, dtype=np.float64)
        solar = np.zeros(days, dtype=np.float64)
        precip = np.zeros(days, dtype=np.float64)
        wind = np.zeros(days, dtype=np.float64)
        wt = np.zeros(days, dtype=np.float64)
        do = np.zeros(days, dtype=np.float64)
        chla = np.zeros(days, dtype=np.float64)

        for i in range(days):
            d = start_day + timedelta(days=i)
            doy = d.timetuple().tm_yday
            season = math.sin(2.0 * math.pi * (doy - 105) / 365.25)
            air[i] = 18.0 + 10.0 * season + float(rng.normal(0.0, 2.0)) + 0.3 * s_idx
            solar[i] = max(25.0, 210.0 + 110.0 * season + float(rng.normal(0.0, 25.0)))
            precip[i] = max(0.0, float(rng.exponential(2.5)) if rng.random() < 0.28 else 0.0)
            wind[i] = max(0.5, 3.2 + float(rng.normal(0.0, 0.9)))
            prev_wt = wt[i - 1] if i > 0 else (16.0 + 8.0 * season)
            wt[i] = np.clip(0.75 * prev_wt + 0.25 * air[i] + 0.008 * (solar[i] - 200.0), 1.0, 38.0)
            sat = float(do_saturation_mg_l(wt[i]))
            do[i] = np.clip(0.92 * sat + 0.004 * (solar[i] - 200.0) + float(rng.normal(0.0, 0.25)), 1.5, 18.0)
            prev_c = chla[i - 1] if i > 0 else 12.0
            chla[i] = np.clip(
                0.78 * prev_c + 2.5 + 0.025 * solar[i] + 0.12 * wt[i] + float(rng.normal(0.0, 1.0)),
                0.5,
                180.0,
            )

        for i in range(days):
            d = start_day + timedelta(days=i)
            ds = d.isoformat()
            # Optional realistic optical-sonde gaps (biweekly maintenance + independent daily sensor drops)
            is_maint = biweekly_drop and (i % 14 == 6)
            if not is_maint and rng.random() >= missing_prob:
                t_rows.append([ds, code, "temperature", f"{wt[i]:.3f}"])
            if not is_maint and rng.random() >= missing_prob:
                t_rows.append([ds, code, "oxygen", f"{do[i]:.3f}"])
            if not is_maint and rng.random() >= missing_prob:
                t_rows.append([ds, code, "chla", f"{chla[i]:.3f}"])

            if weather_start is not None and weather_start <= d <= eff_w_end:
                w_rows.append([ds, site, f"{air[i]:.3f}", f"{precip[i]:.3f}", f"{solar[i]:.3f}", f"{wind[i]:.3f}"])

            if gefs_start is not None and gefs_start <= d <= eff_g_end:
                if drop_gefs_days and i in drop_gefs_days:
                    continue
                for h in range(1, 8):
                    if i + h >= days:
                        break
                    td = (d + timedelta(days=h)).isoformat()
                    # Real GEFS forecast with distinct deterministic signature (+0.123 offset for exact assertions)
                    g_rows.append(
                        [
                            ds,
                            site,
                            td,
                            f"{air[i + h] + 0.123:.4f}",
                            f"{precip[i + h]:.4f}",
                            f"{solar[i + h]:.4f}",
                            f"{wind[i + h]:.4f}",
                        ]
                    )

    with gzip.open(root / "aquatics-targets.csv.gz", "wt", encoding="utf-8", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["datetime", "site_id", "variable", "observation"])
        w.writerows(t_rows)

    if w_rows:
        with (root / "weather.csv").open("w", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["datetime", "site_id", "air_temperature", "precipitation", "solar_radiation", "wind_speed"])
            w.writerows(w_rows)

    if g_rows:
        (root / "gefs").mkdir(parents=True, exist_ok=True)
        with gzip.open(root / "gefs" / "all_sites.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(
                [
                    "reference_datetime",
                    "site_id",
                    "datetime",
                    "air_temperature",
                    "precipitation",
                    "solar_radiation",
                    "wind_speed",
                ]
            )
            w.writerows(g_rows)

    return root


def _make_sparse_neon_frame(
    days: int = 1200,
    *,
    site_profiles: dict[str, dict[str, Any]],
    seed: int = 123,
) -> Frame:
    """Build an in-memory multi-site ``neon_aquatics_daily`` Frame with configurable per-site gap profiles."""

    dspec = dataset_spec("neon_aquatics_daily")
    specs_1d = {c.name: c for c in dspec.columns if c.max_horizon is None}
    vspecs = {c.name: c for c in dspec.vintage_columns}
    start_step = utc_to_step(datetime(2017, 8, 20, tzinfo=UTC), 1)
    rng = np.random.default_rng(seed)

    episodes = []
    vintages: dict[str, dict[str, np.ndarray]] = {}

    for s_idx, (site, cfg) in enumerate(site_profiles.items()):
        offset = int(cfg.get("start_offset", 0))
        n = days - offset
        steps = np.arange(start_step + offset, start_step + days, dtype=np.int64)
        doy_sin, doy_cos = calendar_doy_features(steps, 1)
        air = 18.0 + 10.0 * doy_sin + rng.normal(0.0, 1.5, n) + 0.2 * s_idx
        solar = np.clip(210.0 + 100.0 * doy_sin + rng.normal(0.0, 20.0, n), 20.0, 480.0)
        precip = np.where(rng.random(n) < 0.25, rng.exponential(3.0, n), 0.0)
        wind = np.clip(3.0 + rng.normal(0.0, 0.8, n), 0.3, 25.0)
        wt = np.clip(16.0 + 8.0 * doy_sin + 0.25 * (air - 18.0) + rng.normal(0.0, 0.5, n), 1.0, 38.0)
        do = np.clip(0.92 * do_saturation_mg_l(wt) + rng.normal(0.0, 0.3, n), 1.5, 18.0)
        chla = np.clip(12.0 + 4.0 * doy_sin + 0.03 * solar + rng.normal(0.0, 1.2, n), 0.5, 180.0)

        p_miss = float(cfg.get("missing_prob", 0.0))
        if p_miss > 0.0:
            wt[rng.random(n) < p_miss] = np.nan
            do[rng.random(n) < p_miss] = np.nan
            chla[rng.random(n) < p_miss] = np.nan

        if cfg.get("biweekly_drop"):
            drop_idx = np.arange(6, n, 14)
            chla[drop_idx] = np.nan

        for lo, hi in cfg.get("chla_outages", ()):
            chla[lo:hi] = np.nan
        for lo, hi in cfg.get("do_outages", ()):
            do[lo:hi] = np.nan
        for lo, hi in cfg.get("all_target_outages", ()):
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
        episodes.append((site, steps, cols))
        vintages[site] = generate_synoptic_nwp_vintages(
            dspec.id, site, steps, cols, max_horizon=7, steps_per_day=1
        )

    return Frame.build(dspec.id, dspec.step, episodes, specs_1d, vintages=vintages, vintage_specs=vspecs)


# ---- [P0-1] NEON Weather & GEFS Temporal Alignment + Elementwise NaN Backfill ----


class TestP01NeonWeatherGefsAlignmentAndBackfill(unittest.TestCase):
    def test_default_dates_cover_neon_history_and_earliest_gefs(self) -> None:
        self.assertEqual(DEFAULT_WEATHER_START_DATE, "2017-01-01")
        self.assertEqual(DEFAULT_GEFS_START_DATE, "2020-09-25")
        self.assertLessEqual(DEFAULT_WEATHER_START_DATE, "2017-08-01")
        self.assertLessEqual(DEFAULT_GEFS_START_DATE, "2020-10-01")

    def test_derive_neon_target_date_range_and_fetch_auto_derivation(self) -> None:
        csv_text = (
            b"datetime,site_id,variable,observation\n"
            b"2017-08-19,SUGG,temperature,28.1\n"
            b"2017-08-27,BARC,temperature,27.5\n"
            b"2022-09-11,BARC,oxygen,7.4\n"
            b"2023-05-01,POSE,temperature,15.0\n"
        )
        gz_bytes = gzip.compress(csv_text)

        self.assertEqual(derive_neon_target_date_range(csv_text), ("2017-08-19", "2023-05-01"))
        self.assertEqual(derive_neon_target_date_range(gz_bytes, sites=["BARC"]), ("2017-08-27", "2022-09-11"))
        self.assertEqual(derive_neon_target_date_range(gz_bytes, sites=["BARC", "SUGG"]), ("2017-08-19", "2022-09-11"))
        # Unknown site falls back cleanly to overall date range
        self.assertEqual(derive_neon_target_date_range(gz_bytes, sites=["TOMB"]), ("2017-08-19", "2023-05-01"))
        self.assertIsNone(derive_neon_target_date_range(b""))

        # dry_run without existing targets file falls back to safe DEFAULT_WEATHER_START_DATE ("2017-01-01")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dry_fallback = fetch_neon_dataset(
                root=root, sites=["BARC"], include_weather=True, include_gefs=True, dry_run=True
            )
            self.assertEqual(dry_fallback["weather_date_range"], [DEFAULT_WEATHER_START_DATE, DEFAULT_WEATHER_END_DATE])
            self.assertEqual(dry_fallback["gefs_date_range"], [DEFAULT_GEFS_START_DATE, DEFAULT_GEFS_END_DATE])
            self.assertIn("start_date=2017-01-01", dry_fallback["weather_sample_urls"][0])

            # dry_run WITH pre-existing targets file derives exact range from targets
            neon_dir = root / "aquatics" / "neon_aquatics_daily"
            neon_dir.mkdir(parents=True)
            (neon_dir / "aquatics-targets.csv.gz").write_bytes(gz_bytes)
            dry_derived = fetch_neon_dataset(
                root=root, sites=["BARC"], include_weather=True, include_gefs=False, dry_run=True
            )
            self.assertEqual(dry_derived["weather_date_range"], ["2017-08-27", "2022-09-11"])
            self.assertIn("start_date=2017-08-27", dry_derived["weather_sample_urls"][0])
            self.assertIn("end_date=2022-09-11", dry_derived["weather_sample_urls"][0])

        # Non-dry-run downloads targets first, derives weather_start_date from earliest target date
        seen_weather_urls: list[str] = []

        def _fake_json(url: str, **_kw: Any) -> dict[str, Any]:
            seen_weather_urls.append(url)
            return {
                "daily": {
                    "time": ["2017-08-27", "2022-09-11"],
                    "temperature_2m_mean": [27.0, 26.5],
                    "precipitation_sum": [1.2, 0.0],
                    "shortwave_radiation_sum": [18.0, 17.0],
                    "wind_speed_10m_mean": [3.0, 2.5],
                }
            }

        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "ecogym.domains.aquatics.fetch._http_get_bytes", return_value=gz_bytes
        ), mock.patch("ecogym.domains.aquatics.fetch._http_get_json", side_effect=_fake_json):
            res = fetch_neon_dataset(
                root=Path(tmp), sites=["BARC"], include_weather=True, include_gefs=False, dry_run=False
            )
            self.assertEqual(res["weather_date_range"], ["2017-08-27", "2022-09-11"])
            self.assertEqual(len(seen_weather_urls), 1)
            self.assertIn("start_date=2017-08-27", seen_weather_urls[0])
            self.assertIn("end_date=2022-09-11", seen_weather_urls[0])

    def test_backfill_vintage_nans_handles_all_nan_partial_and_fully_finite(self) -> None:
        dspec = dataset_spec("neon_aquatics_daily")
        vspecs = {c.name: c for c in dspec.vintage_columns}
        n = 60
        steps = np.arange(43000, 43000 + n, dtype=np.int64)
        weather = {
            "air_temperature": np.linspace(15.0, 25.0, n),
            "precipitation": np.full(n, 2.0),
            "solar_radiation": np.full(n, 220.0),
            "wind_speed": np.full(n, 3.5),
        }
        expected_synth = generate_synoptic_nwp_vintages(
            dspec.id, "NEON_BARC", steps, weather, max_horizon=7, steps_per_day=1
        )

        # Case 1: All-NaN real GEFS arrays -> backfilled elementwise from synoptic weather NWP
        all_nan = {vcol: np.full((n, 7), np.nan, dtype=np.float64) for vcol in vspecs}
        backfill_vintage_nans(
            all_nan,
            dataset_id=dspec.id,
            episode="NEON_BARC",
            steps=steps,
            weather=weather,
            vintage_specs=vspecs,
            max_horizon=7,
            steps_per_day=1,
        )
        for vcol in vspecs:
            np.testing.assert_array_equal(all_nan[vcol], expected_synth[vcol])

        # Case 2: Partially-NaN real GEFS (finite on rows 30..59 except hole at (40, 2); NaN on rows 0..29)
        real_partial = np.full((n, 7), np.nan, dtype=np.float64)
        real_partial[30:, :] = 29.8765
        real_partial[40, 2] = np.nan
        ep_partial = {"nwp_air_temperature": real_partial.copy()}
        backfill_vintage_nans(
            ep_partial,
            dataset_id=dspec.id,
            episode="NEON_BARC",
            steps=steps,
            weather=weather,
            vintage_specs=vspecs,
            max_horizon=7,
            steps_per_day=1,
        )
        merged_t = ep_partial["nwp_air_temperature"]
        # Pre-GEFS NaN rows filled identically to deterministic synoptic NWP
        np.testing.assert_array_equal(merged_t[:30, :], expected_synth["nwp_air_temperature"][:30, :])
        # Isolated NaN hole inside GEFS span filled cleanly
        self.assertEqual(float(merged_t[40, 2]), float(expected_synth["nwp_air_temperature"][40, 2]))
        # Every finite real GEFS entry preserved bit-for-bit!
        real_fin = np.isfinite(real_partial)
        np.testing.assert_array_equal(merged_t[real_fin], real_partial[real_fin])
        # Missing other channels also filled
        for other in ("nwp_precipitation", "nwp_solar_radiation", "nwp_wind_speed"):
            np.testing.assert_array_equal(ep_partial[other], expected_synth[other])

        # Case 3: Fully-finite real GEFS -> 100% untouched (never overwritten)
        fully_finite = {vcol: np.full((n, 7), 11.25, dtype=np.float64) for vcol in vspecs}
        snapshot = {vcol: arr.copy() for vcol, arr in fully_finite.items()}
        backfill_vintage_nans(
            fully_finite,
            dataset_id=dspec.id,
            episode="NEON_BARC",
            steps=steps,
            weather=weather,
            vintage_specs=vspecs,
            max_horizon=7,
            steps_per_day=1,
        )
        for vcol in vspecs:
            np.testing.assert_array_equal(fully_finite[vcol], snapshot[vcol])

    def test_end_to_end_neon_partial_gefs_backfill_coverage_validator_and_probes(self) -> None:
        dspec = dataset_spec("neon_aquatics_daily")
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Reproduce V27 broken temporal-mismatch bundle: weather starts 2020-01-01, GEFS starts 2023-01-01
            broken_dir = _write_neon_panel_fixture(
                Path(tmp) / "broken_v27",
                start_day=date(2017, 8, 20),
                days=2000,
                sites=("NEON_BARC",),
                weather_start=date(2020, 1, 1),
                gefs_start=date(2023, 1, 1),
                seed=7,
            )
            broken_rep = validate_neon_weather_nwp_coverage(broken_dir, sites=["NEON_BARC"], raise_on_failure=False)
            self.assertFalse(broken_rep["passed"])
            self.assertIn("NEON_BARC", broken_rep["failing_sites"])
            fit_stage = broken_rep["sites"]["NEON_BARC"]["stages"]["calibration_fit"]
            self.assertEqual(fit_stage["min_weather_coverage"], 0.0)
            self.assertEqual(fit_stage["min_nwp_coverage"], 0.0)
            with self.assertRaises(ValueError):
                validate_neon_weather_nwp_coverage(broken_dir, sites=["NEON_BARC"], raise_on_failure=True)

            # 2) Fixed V28 bundle: weather from 2017-08-20, real GEFS from 2020-09-25 with dropped shard day 1200
            fixed_dir = _write_neon_panel_fixture(
                Path(tmp) / "fixed_v28",
                start_day=date(2017, 8, 20),
                days=2000,
                sites=("NEON_BARC",),
                weather_start=date(2017, 8, 20),
                gefs_start=date(2020, 9, 25),
                drop_gefs_days={1200},
                seed=7,
            )
            frame = load_neon_aquatics_panel(dspec, fixed_dir)
            r_barc = frame.episode_rows("NEON_BARC")
            nwp_t = frame.vintages["nwp_air_temperature"][r_barc]
            # Pre-GEFS rows (2017-08..2020-09-24, idx 0..1130) are elementwise-backfilled (finite!)
            self.assertTrue(np.all(np.isfinite(nwp_t[:1130, :])))
            # Dropped GEFS shard at day 1200 is ALSO elementwise-backfilled (finite!)
            self.assertTrue(np.all(np.isfinite(nwp_t[1200, :])))
            # Real GEFS day (e.g. idx 1140 = 2020-10-03) preserves exact real GEFS signature (+0.123 over air[1141])
            air_obs = frame.columns["air_temperature"][r_barc]
            self.assertAlmostEqual(float(nwp_t[1140, 0] - air_obs[1141]), 0.123, places=3)

            # Coverage validator passes across visible + scored windows
            ok_rep = validate_neon_weather_nwp_coverage(frame=frame, sites=["NEON_BARC"], raise_on_failure=True)
            self.assertTrue(ok_rep["passed"])
            self.assertGreater(ok_rep["min_weather_coverage_observed"], 0.95)
            self.assertGreater(ok_rep["min_nwp_coverage_observed"], 0.95)

            # Expert strictly differs from & beats past_only_expert, and ALL 3 physical probes evaluate & pass!
            b_barc = Bench(task_spec("aquatics.neon.lakes@1"), frame, optimization=["NEON_BARC"])
            ev_exp = b_barc.evaluate(b_barc.preset("expert"), "model_selection")
            ev_po = b_barc.evaluate(b_barc.preset("past_only_expert"), "model_selection")
            self.assertNotAlmostEqual(ev_exp.score(), ev_po.score(), places=4)
            self.assertGreater(ev_exp.score(), ev_po.score())
            psum = summarize_probes(
                b_barc.run_counterfactual_probe(b_barc.preset("expert"), "model_selection", sample_size=24)
            )
            assert psum is not None
            self.assertEqual(psum["evaluated"], 3)
            self.assertTrue(psum["probe_passed"], psum)


# ---- [P0-2] Sparse Optical-Sonde Eligibility & Eligibility-Aware Partitions ----


class TestP02SparseSondeOriginsAndPartitions(unittest.TestCase):
    def test_protocol_spec_min_history_finite_parsing_validation_and_legacy_digest_parity(self) -> None:
        # neon_lakes.toml opts into min_history_finite = 4 with history_steps = 14
        neon_task = task_spec("aquatics.neon.lakes@1")
        self.assertEqual(neon_task.history_steps, 14)
        self.assertEqual(neon_task.protocol.min_history_finite, 4)

        # Non-NEON tasks keep min_history_finite = None (legacy contiguous behavior & identical digest!)
        usgs_task = task_spec("aquatics.usgs.river@1")
        self.assertIsNone(usgs_task.protocol.min_history_finite)
        self.assertNotIn("min_history_finite", usgs_task.protocol.identity())
        self.assertIn("min_history_finite", neon_task.protocol.identity())
        self.assertEqual(neon_task.protocol.identity()["min_history_finite"], 4)

        # Invalid min_history_finite values fail loudly
        with self.assertRaises(ValueError):
            ProtocolSpec(min_history_finite=0)
        with self.assertRaises(ValueError):
            ProtocolSpec(min_history_finite=-2)
        with self.assertRaises(ValueError):
            ProtocolSpec(min_history_finite=True)  # type: ignore[arg-type]

        # Exceeding history_steps fails loudly on load_task_spec & check_task
        with tempfile.TemporaryDirectory() as tmp:
            bad_card = Path(tmp) / "bad_min_hist.toml"
            bad_card.write_text(
                textwrap.dedent(
                    """
                    id = "syn.bad_hist@1"
                    title = "Bad min_history_finite"
                    dataset = "neon_aquatics_daily"
                    episodes = ["NEON_BARC"]
                    horizons = [1, 3]
                    history_steps = 7
                    block_steps = 7
                    season_steps = 1

                    [[targets]]
                    name = "water_temperature"
                    weight = 1.0

                    [exogenous]
                    roles = ["calendar"]
                    [exogenous.max_fill_age]
                    calendar = 0

                    [protocol]
                    min_history_finite = 8
                    """
                ).lstrip(),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_task_spec(bad_card)

        too_big = replace(neon_task, protocol=replace(neon_task.protocol, min_history_finite=15))
        with self.assertRaises(ConfigError):
            check_task(too_big, dataset_spec("neon_aquatics_daily"))

    def test_eligible_sparse_vs_legacy_exact_semantics_and_zero_leakage(self) -> None:
        n = 40
        steps = np.arange(1000, 1000 + n, dtype=np.int64)
        y1 = np.arange(n, dtype=np.float64) + 10.0
        y2 = np.arange(n, dtype=np.float64) + 20.0
        # Insert sparse gaps: drop y1 at index 10, drop y2 at index 15 (breaks 14-day contiguous window!)
        y1[10] = np.nan
        y2[15] = np.nan
        specs = {
            "y1": ColumnSpec("y1", "state", "u", required=True),
            "y2": ColumnSpec("y2", "state", "u", required=True),
        }
        frame = Frame.build("syn_sparse", "1d", [("A", steps, {"y1": y1, "y2": y2})], specs)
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
        base_task = TaskSpec(
            id="syn.sparse@1",
            title="Sparse",
            dataset="syn_sparse",
            episodes=("A",),
            targets=(Target("y1", 0.5), Target("y2", 0.5)),
            horizons=(1, 3, 7),
            history_steps=14,
            history_scope="partition",
            exogenous_roles=(),
            fill_age={},
            min_coverage=0.2,
            block_steps=7,
            season_steps=1,
            periods=(),
            baselines=("persistence",),
            tie_tolerance=1e-12,
            protocol=ProtocolSpec(min_history_finite=None),
            gates=GateSpec(),
        )

        # 1) Legacy None preserves strict contiguous cross-target conjunction bit-for-bit;
        #    under V30 per-cell sparse eligibility (min_history_finite=14), origins with finite h=1/h=3 survive
        #    even when h=7 is offline, so full_per_tgt["y1"] & full_per_tgt["y2"] is a superset of legacy_mask.
        legacy_mask = eligible(origins, base_task)
        full_hist_task = replace(base_task, protocol=replace(base_task.protocol, min_history_finite=14))
        full_per_tgt = eligible_per_target(origins, full_hist_task)
        self.assertTrue(np.all(legacy_mask <= (full_per_tgt["y1"] & full_per_tgt["y2"])))
        # Under legacy contiguous 14/14, gaps at 10 & 15 kill every origin from 0..28!
        self.assertFalse(np.any(legacy_mask[:29]))

        # 2) Sparse min_history_finite=4 (V30 per-cell eligibility):
        sparse_task = replace(base_task, protocol=replace(base_task.protocol, min_history_finite=4))
        sparse_per_tgt = eligible_per_target(origins, sparse_task)
        sparse_mask = eligible(origins, sparse_task)
        np.testing.assert_array_equal(sparse_mask, sparse_per_tgt["y1"] | sparse_per_tgt["y2"])
        # First 3 rows (idx 0, 1, 2) can have at most 1, 2, 3 readable steps inside partition -> MUST be ineligible!
        self.assertFalse(np.any(sparse_mask[:3]))
        # idx 3: y1[10] (h=7) is NaN, while h=1 (y1[4]) and h=3 (y1[6]) are finite -> under V30 per-cell
        # eligibility, y1 is retained for h=1/h=3 and y2 is eligible for all horizons!
        self.assertTrue(bool(sparse_per_tgt["y1"][3]))
        self.assertTrue(bool(sparse_per_tgt["y2"][3]))
        self.assertTrue(bool(sparse_mask[3]))
        # idx 4 has lags 0..4 finite (count=5 >= 4) AND labels at 5, 7, 11 all finite -> BOTH targets ELIGIBLE!
        self.assertTrue(bool(sparse_per_tgt["y1"][4]))
        self.assertTrue(bool(sparse_per_tgt["y2"][4]))
        self.assertTrue(bool(sparse_mask[4]))
        # idx 10 (y1 lag-0 is NaN -> y1 ineligible, y2 still eligible) and idx 15 (y2 lag-0 is NaN -> y2 ineligible)
        self.assertFalse(bool(sparse_per_tgt["y1"][10]))
        self.assertTrue(bool(sparse_per_tgt["y2"][10]))
        self.assertTrue(bool(sparse_mask[10]))
        self.assertTrue(bool(sparse_per_tgt["y1"][15]))
        self.assertFalse(bool(sparse_per_tgt["y2"][15]))
        self.assertTrue(bool(sparse_mask[15]))
        # idx 11 has lag-0 finite (y1[11], y2[11]), 11 finite in last 12d (>= 4), labels 12/14/18 finite -> ELIGIBLE!
        self.assertTrue(bool(sparse_per_tgt["y1"][11]))
        self.assertTrue(bool(sparse_per_tgt["y2"][11]))
        self.assertTrue(bool(sparse_mask[11]))
        # Verify every per-target eligible origin has finite lag-0, >= 4 finite in 14d lookback, and finite labels
        self.assertGreater(int(np.count_nonzero(sparse_mask)), int(np.count_nonzero(legacy_mask)))
        for tgt in ("y1", "y2"):
            chosen_tgt = origins.take(sparse_per_tgt[tgt])
            self.assertGreater(chosen_tgt.size, int(np.count_nonzero(legacy_mask)))
            self.assertTrue(np.all(np.isfinite(chosen_tgt.past(tgt, 0))))
            counts = sum(np.isfinite(chosen_tgt.past(tgt, k)).astype(int) for k in range(14))
            self.assertTrue(np.all(counts >= 4))
            any_h_finite = np.zeros(chosen_tgt.size, dtype=bool)
            for h in (1, 3, 7):
                any_h_finite |= np.isfinite(chosen_tgt.label(tgt, h))
            self.assertTrue(np.all(any_h_finite))

        # 3) Exact threshold test: 3 finite values in 14d window -> ineligible; 4 finite -> eligible
        y_thresh = np.full(n, np.nan, dtype=np.float64)
        # At origin idx 20: set lag-0 (20) + 2 past (18, 12) + labels (21, 23, 27) -> only 3 finite in [7..20]
        y_thresh[[12, 18, 20, 21, 23, 27]] = 5.0
        f_th = Frame.build("syn_th", "1d", [("A", steps, {"y1": y_thresh, "y2": y_thresh.copy()})], specs)
        o_th = Origins(
            f_th, np.arange(n, dtype=np.int64), stage="s", history=mask, labels=mask, target_names=("y1", "y2")
        )
        self.assertFalse(bool(eligible(o_th, sparse_task)[20]))
        # Add one more finite point inside lookback [7..20] at idx 7 (lag 13) -> now 4 finite -> ELIGIBLE!
        y_thresh[7] = 5.0
        f_th2 = Frame.build("syn_th2", "1d", [("A", steps, {"y1": y_thresh, "y2": y_thresh.copy()})], specs)
        o_th2 = Origins(
            f_th2, np.arange(n, dtype=np.int64), stage="s", history=mask, labels=mask, target_names=("y1", "y2")
        )
        self.assertTrue(bool(eligible(o_th2, sparse_task)[20]))
        # If that 4th point were at idx 6 (lag 14, OUTSIDE history_steps=14) -> ineligible!
        y_thresh[7] = np.nan
        y_thresh[6] = 5.0
        f_th3 = Frame.build("syn_th3", "1d", [("A", steps, {"y1": y_thresh, "y2": y_thresh.copy()})], specs)
        o_th3 = Origins(
            f_th3, np.arange(n, dtype=np.int64), stage="s", history=mask, labels=mask, target_names=("y1", "y2")
        )
        self.assertFalse(bool(eligible(o_th3, sparse_task)[20]))

    def test_neon_8_site_sparse_sonde_suite_recovers_healthy_origins_across_all_stages(self) -> None:
        # Simulate the 8 training NEON sites including sparse sonde profiles matching BLWA, CRAM, LIRO, TOMB
        profiles = {
            "NEON_BARC": {"missing_prob": 0.03},
            "NEON_SUGG": {"missing_prob": 0.04},
            "NEON_FLNT": {"missing_prob": 0.06, "biweekly_drop": True},
            "NEON_PRPO": {"missing_prob": 0.07, "biweekly_drop": True},
            "NEON_BLWA": {"missing_prob": 0.07, "biweekly_drop": True, "start_offset": 120},
            "NEON_CRAM": {"missing_prob": 0.07, "biweekly_drop": True, "chla_outages": [(40, 110)]},
            "NEON_LIRO": {"missing_prob": 0.07, "biweekly_drop": True, "do_outages": [(50, 120)]},
            "NEON_TOMB": {"missing_prob": 0.07, "biweekly_drop": True, "start_offset": 150},
        }
        frame = _make_sparse_neon_frame(days=1800, site_profiles=profiles, seed=2026)
        opt_sites = list(NEON_CHLA_SITES[:8])
        v28_base = task_spec("aquatics.neon.lakes@1")
        legacy_base = replace(v28_base, protocol=replace(v28_base.protocol, min_history_finite=None))

        legacy_uq_zeros = 0
        for site in opt_sites:
            t_leg = variant(legacy_base, site)
            b_leg = Bench(t_leg, frame, optimization=opt_sites)
            leg_uq_n = b_leg.stage("calibration_uq").size
            if leg_uq_n == 0:
                legacy_uq_zeros += 1

            t_v28 = variant(v28_base, site)
            b_v28 = Bench(t_v28, frame, optimization=opt_sites)
            fit_n = b_v28.stage("calibration_fit").size
            uq_n = b_v28.stage("calibration_uq").size
            sel_n = b_v28.stage("model_selection").size
            pre_res = calibration_pre_stage(b_v28)

            self.assertGreater(fit_n, 40, f"{site} calibration_fit too small: {fit_n}")
            self.assertGreaterEqual(uq_n, 15, f"{site} calibration_uq collapsed: {uq_n}")
            self.assertGreaterEqual(uq_n, leg_uq_n, f"{site} v28 uq origins regressed vs legacy")
            self.assertGreater(sel_n, 40, f"{site} model_selection collapsed: {sel_n}")
            self.assertIsNotNone(pre_res, f"{site} calibration_pre collapsed to None")
            assert pre_res is not None
            self.assertGreater(pre_res[1].size, 10, f"{site} calibration_pre too small: {pre_res[1].size}")

        # Confirm the fixture actually reproduced the legacy biweekly-gap collapse (at least 4 sites with n=0!)
        self.assertGreaterEqual(legacy_uq_zeros, 4)

    def test_partitions_eligibility_guard_rescues_outage_and_preserves_dense_boundaries(self) -> None:
        # 1) Dense series: exact bit-for-bit identical intervals for legacy None AND min_history_finite=4
        dense_frame = _make_sparse_neon_frame(days=1400, site_profiles={"NEON_BARC": {}}, seed=11)
        t_v28 = task_spec("aquatics.neon.lakes@1")
        t_legacy = replace(t_v28, protocol=replace(t_v28.protocol, min_history_finite=None))
        p_dense_legacy = four_stage(dense_frame, t_legacy, ["NEON_BARC"])
        p_dense_v28 = four_stage(dense_frame, t_v28, ["NEON_BARC"])
        for stage in STAGES:
            self.assertEqual(p_dense_v28.intervals[stage]["NEON_BARC"], p_dense_legacy.intervals[stage]["NEON_BARC"])
            self.assertEqual(p_dense_v28.rows[stage]["NEON_BARC"], p_dense_legacy.rows[stage]["NEON_BARC"])

        # 2) Late-visible outage wiping out default calibration_uq (e.g., winter freeze / sensor outage):
        #    Visible = first 30% of 1400d = 420d; default calibration_percent=70 -> uq = [301, 420).
        #    Wipe out chla on rows 275..420 so default calibration_uq has 0 eligible origins!
        outage_frame = _make_sparse_neon_frame(
            days=1400,
            site_profiles={"NEON_BARC": {"chla_outages": [(275, 420)]}},
            seed=12,
        )
        # Legacy None MUST NOT shift boundaries (exact backward compatibility)
        p_out_legacy = four_stage(outage_frame, t_legacy, ["NEON_BARC"])
        self.assertEqual(
            p_out_legacy.intervals["calibration_uq"]["NEON_BARC"],
            p_dense_legacy.intervals["calibration_uq"]["NEON_BARC"],
        )
        leg_uq = open_stage(outage_frame, p_out_legacy, t_legacy, "calibration_uq")
        self.assertEqual(int(np.count_nonzero(eligible(leg_uq, t_legacy))), 0)

        # V28 (min_history_finite=4) shifts cut minimally leftward, rescuing calibration_uq > 0
        # while keeping embargo intact and hidden/sealed boundaries bit-for-bit untouched!
        p_out_v28 = four_stage(outage_frame, t_v28, ["NEON_BARC"])
        b_out_v28 = Bench(t_v28, outage_frame, optimization=["NEON_BARC"])
        self.assertGreater(b_out_v28.stage("calibration_fit").size, 100)
        self.assertGreater(b_out_v28.stage("calibration_uq").size, 0)
        fit_start, fit_end = p_out_v28.intervals["calibration_fit"]["NEON_BARC"]
        uq_start, uq_end = p_out_v28.intervals["calibration_uq"]["NEON_BARC"]
        self.assertLess(fit_start, fit_end)
        self.assertGreaterEqual(uq_start - (fit_end - 1), t_v28.protocol.embargo)
        self.assertEqual(uq_end, p_out_legacy.intervals["calibration_uq"]["NEON_BARC"][1])
        for protected in ("model_selection", "validation", "final_test"):
            self.assertEqual(
                p_out_v28.intervals[protected]["NEON_BARC"],
                p_out_legacy.intervals[protected]["NEON_BARC"],
            )

        # 3) Mirror case: staggered deployment leaving early-visible calibration_fit empty (chla absent on 0..295)
        stagger_frame = _make_sparse_neon_frame(
            days=1400,
            site_profiles={"NEON_BARC": {"chla_outages": [(0, 295)]}},
            seed=13,
        )
        p_stag_v28 = four_stage(stagger_frame, t_v28, ["NEON_BARC"])
        b_stag_v28 = Bench(t_v28, stagger_frame, optimization=["NEON_BARC"])
        self.assertGreater(b_stag_v28.stage("calibration_fit").size, 0)
        self.assertGreater(b_stag_v28.stage("calibration_uq").size, 0)
        for protected in ("model_selection", "validation", "final_test"):
            self.assertEqual(
                p_stag_v28.intervals[protected]["NEON_BARC"],
                p_out_legacy.intervals[protected]["NEON_BARC"],
            )


# ---- [P0-3 Producer Contract] Aquatics Empty-Stage Diagnostics ----


class TestP03AquaticsEmptyStageDiagnosticsContract(unittest.TestCase):
    def test_water_physics_rates_emits_skipped_empty_when_empty_and_ok_when_populated(self) -> None:
        # 1) No arrays
        r_none = _water_physics_rates(
            temp_c=None, do_mg_l=None, chla=None, log1p_q=None, max_supersat_ratio=1.8
        )
        self.assertEqual(r_none["diagnostic_status"], "skipped_empty")
        self.assertEqual(r_none["n_checked"], 0)
        self.assertEqual(r_none["n"], 0)
        self.assertTrue(math.isnan(r_none["violation_rate"]))

        # 2) Empty (0,) arrays (n == 0 origins)
        empty = np.zeros(0, dtype=np.float64)
        r_zero = _water_physics_rates(
            temp_c=empty, do_mg_l=empty, chla=empty, log1p_q=None, max_supersat_ratio=1.8
        )
        self.assertEqual(r_zero["diagnostic_status"], "skipped_empty")
        self.assertEqual(r_zero["n_checked"], 0)
        self.assertEqual(r_zero["n"], 0)
        self.assertTrue(math.isnan(r_zero["violation_rate"]))

        # 3) All-NaN arrays (0 finite checked samples)
        all_nan = np.full(5, np.nan, dtype=np.float64)
        r_nan = _water_physics_rates(
            temp_c=all_nan, do_mg_l=all_nan, chla=all_nan, log1p_q=None, max_supersat_ratio=1.8
        )
        self.assertEqual(r_nan["diagnostic_status"], "skipped_empty")
        self.assertEqual(r_nan["n_checked"], 0)
        self.assertTrue(math.isnan(r_nan["violation_rate"]))

        # 4) Valid populated arrays -> diagnostic_status == "ok" and finite violation_rate
        r_ok = _water_physics_rates(
            temp_c=np.array([20.0, 21.0, 22.0]),
            do_mg_l=np.array([8.5, 8.2, 8.0]),
            chla=np.array([10.0, 12.0, 15.0]),
            log1p_q=None,
            max_supersat_ratio=1.8,
        )
        self.assertEqual(r_ok["diagnostic_status"], "ok")
        self.assertEqual(r_ok["n_checked"], 3)
        self.assertEqual(r_ok["violation_rate"], 0.0)
        self.assertTrue(r_ok["passed"])

        # 5) Violating populated arrays -> diagnostic_status == "ok", passed == False, finite violation_rate > 0
        r_bad = _water_physics_rates(
            temp_c=np.array([20.0, 21.0]),
            do_mg_l=np.array([-1.5, 8.0]),
            chla=np.array([10.0, 12.0]),
            log1p_q=None,
            max_supersat_ratio=1.8,
        )
        self.assertEqual(r_bad["diagnostic_status"], "ok")
        self.assertEqual(r_bad["n_checked"], 2)
        self.assertAlmostEqual(r_bad["violation_rate"], 0.5, places=6)
        self.assertFalse(r_bad["passed"])

    def test_compute_water_physics_diagnostic_on_empty_vs_nonempty_evaluation(self) -> None:
        frame = _make_sparse_neon_frame(days=1400, site_profiles={"NEON_BARC": {}}, seed=99)
        bench = Bench(task_spec("aquatics.neon.lakes@1"), frame, optimization=["NEON_BARC"])
        ev_real = bench.evaluate(bench.preset("expert"), "model_selection")

        # Real non-empty evaluation -> diagnostic_status == "ok", n_checked > 0, violation_rate == 0.0
        diag_real = bench.evaluate_diagnostics(ev_real)
        wp_real = diag_real["diagnostics"]["aquatics.water_physics@1"]
        self.assertEqual(wp_real["diagnostic_status"], "ok")
        self.assertGreater(wp_real["n_checked"], 0)
        self.assertEqual(wp_real["pre_clip_water_physics"]["diagnostic_status"], "ok")
        self.assertEqual(wp_real["violation_rate"], 0.0)
        self.assertTrue(wp_real["passed"])

        # Empty-stage evaluation (stage.size == 0) -> diagnostic_status == "skipped_empty", n_checked == 0
        empty_origins = ev_real.stage.origins.take(np.zeros(ev_real.stage.size, dtype=bool))
        n_cells = len(ev_real.stage.cells)
        empty_stage = StageData(
            name="calibration_uq",
            origins=empty_origins,
            cells=ev_real.stage.cells,
            observed=np.zeros((n_cells, 0), dtype=np.float64),
            baseline=np.zeros((n_cells, 0), dtype=np.float64),
            blocks=np.zeros(0, dtype=np.int64),
            scales=ev_real.stage.scales,
            weights=ev_real.stage.weights,
            strata=None,
        )
        empty_eval = Evaluation(
            genome=ev_real.genome,
            stage=empty_stage,
            predicted=np.zeros((n_cells, 0), dtype=np.float64),
            clipped=np.zeros(n_cells, dtype=np.int64),
            fit={},
            raw_predicted=np.zeros((n_cells, 0), dtype=np.float64),
        )
        wp_empty = _compute_water_physics_diagnostic(
            empty_eval,
            {"temp_target": "water_temperature", "do_target": "dissolved_oxygen", "chla_target": "chlorophyll_a"},
            subset=None,
        )
        self.assertEqual(wp_empty["diagnostic_status"], "skipped_empty")
        self.assertEqual(wp_empty["n_checked"], 0)
        self.assertEqual(wp_empty["pre_clip_water_physics"]["diagnostic_status"], "skipped_empty")
        self.assertEqual(wp_empty["pre_clip_water_physics"]["n_checked"], 0)
        self.assertTrue(math.isnan(wp_empty["violation_rate"]))
        self.assertNotEqual(wp_empty["diagnostic_status"], "ok")

        # Also check through Bench.evaluate_diagnostics(empty_eval)
        diag_empty = bench.evaluate_diagnostics(empty_eval)
        self.assertEqual(diag_empty["diagnostics"]["aquatics.water_physics@1"]["diagnostic_status"], "skipped_empty")
        self.assertEqual(diag_empty["diagnostics"]["aquatics.water_physics@1"]["n_checked"], 0)


if __name__ == "__main__":
    unittest.main()
