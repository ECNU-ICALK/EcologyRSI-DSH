"""V19 domain pack audit regression tests covering all 8 fixes across hydrology, aquatics, and greenhouse.

Verifies:
1. [P0] `ecology.world_model.4domain@2` & `ecology.world_model.5domain@2` bind `microcosm.b1/b2.control@2:*`
   and pass `check_suite_physical_isolation()` with 0 shared physical wells and 0 OOD treatment leakage
   while keeping legacy `@1` suites registered.
2. [P1] `build_open_meteo_url` passes `wind_speed_unit=ms` (fixing 3.6x km/h vs m/s mismatch).
3. [P1] `generate_synoptic_nwp_vintages` solar radiation is strictly slice-invariant (zero future `np.nanmax` leakage)
   on both daily NEON and hourly USGS schedules.
4. [P2] `aquatics.hydro_thermal@1` retains distinct-`past_col` `future_step` (`T_air_nwp - T_water`) at `h = 1`,
   disambiguates duplicate `(col, op)` feature names cleanly in `_describe()`, and still deduplicates truly
   redundant same-`(col, past_col)` pairs at `h = 1`.
5. [P2] `compute_storm_flow_flag` & `compute_aquatic_event_flag` are strictly causal (slice-invariant expanding p85)
   and `compute_aquatic_event_flag` requires consecutive daily steps (`steps[i] - steps[i-1] == 1`) for jumps.
6. [P2] Pure-Python `read_parquet_row_groups` decodes all-null V1 & V2 `RLE_DICTIONARY` pages without `IndexError`,
   and `_convert_nwp_value` / `_read_forecast_file` clamp tiny negative GRIB `precipitation_flux` noise to `0.0`.
7. [P2] `_integrate_inflow_volume_mcm` short-circuits exact knot hits (`day == h_hi` / `day == h_lo`) so `q0 = NaN`
   never poisons integrated inflow volume via IEEE-754 `0.0 * NaN = NaN`.
8. [P2] `saturation_vapor_pressure_kpa` clamps `T` away from the Tetens pole (`T <= -237.3 degC`) with zero
   `RuntimeWarning`, and `_thermodynamic_rates` flags non-physical raw temperatures so divergent predictions never
   false-pass pre-clip psychrometrics.
"""

from __future__ import annotations

import csv
import gzip
import struct
import tempfile
import unittest
import urllib.parse
import warnings
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ecogym.data.catalog import dataset_spec
from ecogym.data.frame import Frame
from ecogym.domains import load_domains
from ecogym.domains.aquatics.fetch import build_open_meteo_url
from ecogym.domains.aquatics.loader import (
    _convert_nwp_value,
    _read_forecast_file,
    compute_aquatic_event_flag,
    compute_storm_flow_flag,
    do_saturation_mg_l,
    generate_synoptic_nwp_vintages,
    load_neon_aquatics_panel,
    normalize_neon_site,
    read_parquet_row_groups,
    utc_to_step,
)
from ecogym.domains.greenhouse.control_expert import _thermodynamic_rates
from ecogym.domains.greenhouse.loader import reconstruct_rh_from_t_vpd, saturation_vapor_pressure_kpa
from ecogym.domains.hydrology.expert import _integrate_inflow_volume_mcm
from ecogym.domains.hydrology.loader import SEC_PER_DAY_TO_MCM
from ecogym.evaluation.harness import Bench
from ecogym.solvers.base import Genome
from ecogym.task.isolation import (
    check_suite_physical_isolation,
    dev_physical_units,
    sealed_physical_units,
    uses_strict_physical_isolation,
)
from ecogym.task.spec import task_spec
from ecogym.task.suite import check_suite, suite_spec

load_domains()


# ---- Minimal pure-Python Parquet writer supporting OPTIONAL V1/V2 RLE_DICTIONARY pages ----


def _uvarint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _svarint(val: int) -> bytes:
    return _uvarint((val << 1) ^ (val >> 63))


def _thrift_struct(fields: list[tuple[int, int, Any]]) -> bytes:
    out = bytearray()
    last_fid = 0
    for fid, ttype, val in sorted(fields, key=lambda x: x[0]):
        delta = fid - last_fid
        if 1 <= delta <= 15:
            out.append((delta << 4) | ttype)
        else:
            out.append(ttype)
            out.extend(_svarint(fid))
        last_fid = fid
        if ttype not in (1, 2):  # Thrift Compact booleans carry value in type nibble
            out.extend(_thrift_value(ttype, val))
    out.append(0)
    return bytes(out)


def _thrift_value(ttype: int, val: Any) -> bytes:
    if ttype in (5, 6):
        return _svarint(int(val))
    if ttype == 8:
        raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return _uvarint(len(raw)) + raw
    if ttype == 9:
        et, items = val
        n = len(items)
        hdr = bytes([(n << 4) | et]) if n < 15 else bytes([0xF0 | et]) + _uvarint(n)
        return hdr + b"".join(_thrift_value(et, item) for item in items)
    if ttype == 12:
        return _thrift_struct(val)
    raise ValueError(f"unsupported thrift ttype {ttype}")


def _build_all_null_dict_parquet(
    *,
    num_rows: int = 3,
    page_version: int = 1,
    codec: int = 0,
    omit_dict_page: bool = False,
) -> bytes:
    """Build a valid minimal Parquet file whose OPTIONAL DOUBLE column has an all-null RLE_DICTIONARY page.

    When all values in a dictionary-encoded page are NULL (`n_present == 0`), spec-compliant
    Parquet writers omit the dictionary-index bit-width byte and payload completely.
    """

    buf = bytearray(b"PAR1")
    schema_elems: list[list[tuple[int, int, Any]]] = [
        [(4, 8, b"schema"), (5, 5, 1)],
        [(1, 5, 5), (3, 5, 1), (4, 8, b"prediction")],  # DOUBLE, OPTIONAL (rep=1 -> max_def=1)
    ]

    dict_off: int | None = None
    chunk_start = len(buf)

    if not omit_dict_page:
        dict_off = len(buf)
        dict_body = struct.pack("<d", 42.0)
        dict_raw = gzip.compress(dict_body) if codec == 2 else dict_body
        dict_hdr = _thrift_struct(
            [
                (1, 5, 2),  # DICTIONARY_PAGE
                (2, 5, len(dict_body)),
                (3, 5, len(dict_raw)),
                (7, 12, [(1, 5, 1), (2, 5, 0)]),  # 1 value, PLAIN
            ]
        )
        buf.extend(dict_hdr)
        buf.extend(dict_raw)

    data_off = len(buf)
    # RLE run of `num_rows` zeros for definition levels (all NULLs -> def_level=0)
    rle_zeros = _uvarint(num_rows << 1) + b"\x00"

    if page_version == 1:
        # V1: [4-byte def-level len][def levels][OMITTED dict index bytes because n_present == 0]
        page_uncomp = struct.pack("<I", len(rle_zeros)) + rle_zeros
        page_raw = gzip.compress(page_uncomp) if codec == 2 else page_uncomp
        data_hdr = _thrift_struct(
            [
                (1, 5, 0),  # DATA_PAGE (V1)
                (2, 5, len(page_uncomp)),
                (3, 5, len(page_raw)),
                (5, 12, [(1, 5, num_rows), (2, 5, 8), (3, 5, 3), (4, 5, 3)]),  # RLE_DICTIONARY
            ]
        )
        buf.extend(data_hdr)
        buf.extend(page_raw)
    else:
        # V2: [def levels uncompressed][empty values payload because n_present == 0]
        page_raw = rle_zeros
        is_comp_ttype = 1 if codec != 0 else 2
        data_hdr = _thrift_struct(
            [
                (1, 5, 3),  # DATA_PAGE_V2
                (2, 5, len(page_raw)),
                (3, 5, len(page_raw)),
                (
                    8,
                    12,
                    [
                        (1, 5, num_rows),  # num_values
                        (2, 5, num_rows),  # num_nulls == num_values -> n_present == 0
                        (3, 5, num_rows),  # num_rows
                        (4, 5, 8),  # RLE_DICTIONARY
                        (5, 5, len(rle_zeros)),  # definition_levels_byte_length
                        (6, 5, 0),  # repetition_levels_byte_length
                        (7, is_comp_ttype, codec != 0),  # is_compressed
                    ],
                ),
            ]
        )
        buf.extend(data_hdr)
        buf.extend(page_raw)

    total_comp = len(buf) - chunk_start
    cm_fields: list[tuple[int, int, Any]] = [
        (1, 5, 5),  # DOUBLE
        (2, 9, (5, [0, 8])),
        (3, 9, (8, [b"prediction"])),
        (4, 5, codec),
        (5, 6, num_rows),
        (6, 6, total_comp),
        (7, 6, total_comp),
        (9, 6, data_off),
    ]
    if dict_off is not None:
        cm_fields.append((11, 6, dict_off))

    col_chunk = [(2, 6, chunk_start), (3, 12, cm_fields)]
    rg = [(1, 9, (12, [col_chunk])), (2, 6, total_comp), (3, 6, num_rows)]
    footer = _thrift_struct([(1, 5, 1), (2, 9, (12, schema_elems)), (3, 6, num_rows), (4, 9, (12, [rg]))])
    buf.extend(footer)
    buf.extend(struct.pack("<I", len(footer)))
    buf.extend(b"PAR1")
    return bytes(buf)


def _build_neon_panel_frame(
    *,
    days: int = 240,
    include_air_temp: bool = True,
    seed: int = 42,
) -> Frame:
    """Build a synthetic NEON daily Frame directly via `load_neon_aquatics_panel`."""

    rng = np.random.default_rng(seed)
    start = datetime(2023, 1, 1, tzinfo=UTC)
    d = np.arange(days, dtype=np.float64)
    annual = np.sin(2.0 * np.pi * (d - 105.0) / 365.25)
    air_t = 18.0 + 8.0 * annual + rng.normal(0.0, 2.0, days)
    solar = np.clip(200.0 + 85.0 * annual + rng.normal(0.0, 25.0, days), 20.0, 380.0)
    precip = np.where(rng.random(days) < 0.25, rng.exponential(6.0, days), 0.0)
    wind = np.clip(3.0 + rng.normal(0.0, 1.0, days), 0.2, 14.0)

    tw = np.zeros(days, dtype=np.float64)
    do = np.zeros(days, dtype=np.float64)
    chla = np.zeros(days, dtype=np.float64)
    tw[0] = 15.0
    do[0] = float(do_saturation_mg_l(tw[0])) * 0.98
    chla[0] = 9.0
    for t in range(1, days):
        tw[t] = np.clip(0.65 * tw[t - 1] + 0.35 * air_t[t] + 0.008 * solar[t] - 1.2 + rng.normal(0.0, 0.3), 1.0, 35.0)
        sat = float(do_saturation_mg_l(tw[t]))
        do[t] = np.clip(
            0.55 * do[t - 1] + 0.45 * (sat - 0.08 * (air_t[t] - tw[t]) + 0.004 * solar[t] - 0.4) + rng.normal(0.0, 0.2),
            1.0,
            min(22.0, 1.45 * sat),
        )
        chla[t] = np.clip(0.65 * chla[t - 1] + 0.04 * solar[t] + rng.normal(0.0, 0.6), 0.5, 100.0)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with gzip.open(root / "aquatics-targets.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["datetime", "site_id", "variable", "observation"])
            for t in range(days):
                ds = (start + timedelta(days=t)).strftime("%Y-%m-%d")
                w.writerow([ds, "BARC", "temperature", f"{tw[t]:.4f}"])
                w.writerow([ds, "BARC", "oxygen", f"{do[t]:.4f}"])
                w.writerow([ds, "BARC", "chla", f"{chla[t]:.4f}"])

        with (root / "weather.csv").open("w", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle)
            if include_air_temp:
                w.writerow(["datetime", "site_id", "air_temperature", "precipitation", "solar_radiation", "wind_speed"])
                for t in range(days):
                    ds = (start + timedelta(days=t)).strftime("%Y-%m-%d")
                    w.writerow(
                        [ds, "NEON_BARC", f"{air_t[t]:.4f}", f"{precip[t]:.4f}", f"{solar[t]:.4f}", f"{wind[t]:.4f}"]
                    )
            else:
                w.writerow(["datetime", "site_id", "precipitation", "solar_radiation", "wind_speed"])
                for t in range(days):
                    ds = (start + timedelta(days=t)).strftime("%Y-%m-%d")
                    w.writerow([ds, "NEON_BARC", f"{precip[t]:.4f}", f"{solar[t]:.4f}", f"{wind[t]:.4f}"])

        with gzip.open(root / "gefs_forecasts.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["reference_datetime", "datetime", "site_id", "variable", "parameter", "prediction"])
            for t in range(days):
                ref_s = (start + timedelta(days=t)).strftime("%Y-%m-%d")
                for h in range(1, 8):
                    if t + h >= days:
                        continue
                    val_s = (start + timedelta(days=t + h)).strftime("%Y-%m-%d")
                    t_fc = air_t[t + h] + 273.15 + rng.normal(0.0, 0.4 * h)
                    s_fc = max(0.0, solar[t + h] + rng.normal(0.0, 8.0 * h))
                    p_fc = max(0.0, precip[t + h]) / 86400.0
                    w_fc = max(0.1, wind[t + h] + rng.normal(0.0, 0.2 * h))
                    w.writerow([ref_s, val_s, "BARC", "air_temperature", "0", f"{t_fc:.4f}"])
                    w.writerow([ref_s, val_s, "BARC", "surface_downwelling_shortwave_flux_in_air", "0", f"{s_fc:.4f}"])
                    w.writerow([ref_s, val_s, "BARC", "precipitation_flux", "0", f"{p_fc:.8f}"])
                    w.writerow([ref_s, val_s, "BARC", "wind_speed", "0", f"{w_fc:.4f}"])

        return load_neon_aquatics_panel(dataset_spec("neon_aquatics_daily"), root)


class V19DomainsFixesTests(unittest.TestCase):
    # ---- Fix 1 [P0]: World-model 4-domain & 5-domain @2 suites with strict physical isolation ----

    def test_fix1_world_model_v2_suites_physical_isolation_and_legacy_parity(self) -> None:
        for sid_v2, sid_v1, n_train, n_hold in (
            ("ecology.world_model.4domain@2", "ecology.world_model.4domain@1", 8, 10),
            ("ecology.world_model.5domain@2", "ecology.world_model.5domain@1", 10, 11),
        ):
            with self.subTest(suite=sid_v2):
                s2 = suite_spec(sid_v2)
                s1 = suite_spec(sid_v1)  # legacy @1 preserved intact
                self.assertEqual(len(s2.train), n_train)
                self.assertEqual(len(s2.holdout), n_hold)
                self.assertEqual(set(s2.train) & set(s2.holdout), set())

                # Microcosm references strictly use @2 physically well-disjoint tasks
                mc_train = [r for r in s2.train if r.startswith("microcosm.")]
                mc_hold = [r for r in s2.holdout if r.startswith("microcosm.")]
                self.assertEqual(mc_train, ["microcosm.b1.control@2:B1_OOD_A", "microcosm.b2.control@2:B2_OOD_A"])
                self.assertEqual(mc_hold, ["microcosm.b1.control@2:B1_OOD_B", "microcosm.b2.control@2:B2_OOD_B"])

                # Strict isolation is active and passes with 0 shared physical wells & 0 OOD overlap
                self.assertTrue(uses_strict_physical_isolation((*s2.train, *s2.holdout)))
                self.assertEqual(check_suite_physical_isolation(s2.train, s2.holdout, suite_id=s2.id), [])
                check_suite(s2)

                # Gates match flagship probe & diagnostic calibration
                self.assertTrue(s2.gates.require_probes)
                self.assertAlmostEqual(s2.gates.min_probe_pass_rate or 0.0, 0.70)
                self.assertAlmostEqual(s2.gates.probe_regression_tol, 0.02)
                self.assertAlmostEqual(s2.gates.max_diagnostic_violation_rate or 0.0, 0.05)

                # Confirm legacy @1 indeed shared train/holdout physical wells (justifying @2),
                # stays exempt from self-only strict enforcement, and is blocked if smuggled into @2 holdout
                self.assertFalse(uses_strict_physical_isolation((*s1.train, *s1.holdout)))
                s1_train_dev = set().union(*(dev_physical_units(r) for r in s1.train))
                s1_hold_dev = set().union(*(dev_physical_units(r) for r in s1.holdout))
                self.assertGreater(len(s1_train_dev & s1_hold_dev), 0)
                s2_train_dev = set().union(*(dev_physical_units(r) for r in s2.train))
                s2_hold_dev = set().union(*(dev_physical_units(r) for r in s2.holdout))
                s2_sealed = set().union(*(sealed_physical_units(r) for r in (*s2.train, *s2.holdout)))
                self.assertEqual(s2_train_dev & s2_hold_dev, set())
                self.assertEqual((s2_train_dev | s2_hold_dev) & s2_sealed, set())
                smuggle_violations = check_suite_physical_isolation(s1.train, s2.holdout, suite_id="smuggle")
                self.assertTrue(smuggle_violations, f"Expected @1 train -> {sid_v2} holdout smuggling to be blocked")

    # ---- Fix 2 [P1]: Open-Meteo wind_speed_unit=ms ----

    def test_fix2_open_meteo_url_requests_wind_speed_unit_ms(self) -> None:
        daily_url = build_open_meteo_url(29.6760, -82.0084, "2023-01-01", "2023-12-31", hourly=False)
        daily_qs = urllib.parse.parse_qs(urllib.parse.urlsplit(daily_url).query)
        self.assertEqual(daily_qs.get("wind_speed_unit"), ["ms"])
        self.assertEqual(daily_qs.get("timezone"), ["UTC"])
        self.assertIn("wind_speed_10m_mean", daily_qs["daily"][0])

        hourly_url = build_open_meteo_url(40.2217, -74.7781, "2023-01-01", "2023-12-31", hourly=True)
        hourly_qs = urllib.parse.parse_qs(urllib.parse.urlsplit(hourly_url).query)
        self.assertEqual(hourly_qs.get("wind_speed_unit"), ["ms"])
        self.assertEqual(hourly_qs.get("timezone"), ["UTC"])

    # ---- Fix 3 [P1]: Slice-invariant synthetic NWP solar radiation (no np.nanmax future leakage) ----

    def test_fix3_generate_synoptic_nwp_solar_is_slice_invariant_daily_and_hourly(self) -> None:
        # 1) Daily NEON schedule: 200-day prefix max 250 W/m^2 + 165-day sealed future peak 420 W/m^2
        t0_daily = utc_to_step(datetime(2023, 1, 1, tzinfo=UTC), 1)
        steps_daily_full = np.arange(t0_daily, t0_daily + 365, dtype=np.int64)
        rad_daily_full = np.concatenate(
            [
                np.linspace(120.0, 250.0, 200),
                np.linspace(260.0, 420.0, 165),
            ]
        )
        rad_daily_full[10] = 0.0
        rad_daily_full[20] = np.nan

        v_daily_prefix = generate_synoptic_nwp_vintages(
            "neon_aquatics_daily",
            "NEON_BARC",
            steps_daily_full[:200],
            {"solar_radiation": rad_daily_full[:200]},
            max_horizon=7,
            steps_per_day=1,
            channels=("nwp_solar_radiation",),
        )["nwp_solar_radiation"]
        v_daily_full = generate_synoptic_nwp_vintages(
            "neon_aquatics_daily",
            "NEON_BARC",
            steps_daily_full,
            {"solar_radiation": rad_daily_full},
            max_horizon=7,
            steps_per_day=1,
            channels=("nwp_solar_radiation",),
        )["nwp_solar_radiation"]
        np.testing.assert_array_equal(v_daily_prefix[: 200 - 7], v_daily_full[: 200 - 7])
        # Zero irradiance stays strictly 0.0 and NaN stays NaN
        self.assertEqual(float(v_daily_full[9, 0]), 0.0)
        self.assertTrue(np.isnan(v_daily_full[19, 0]))
        self.assertTrue(np.nanmin(v_daily_full) >= 0.0 and np.nanmax(v_daily_full) <= 500.0)

        # 2) Hourly USGS schedule: 300-hour prefix max 600 W/m^2 + 200-hour sealed future peak 1050 W/m^2
        t0_hourly = utc_to_step(datetime(2024, 3, 1, tzinfo=UTC), 24)
        steps_hourly_full = np.arange(t0_hourly, t0_hourly + 500, dtype=np.int64)
        hrs = np.arange(500, dtype=np.float64) % 24.0
        day_mask = (hrs >= 6.0) & (hrs <= 18.0)
        diurnal = np.where(day_mask, np.sin(np.pi * (hrs - 6.0) / 12.0), 0.0)
        amp = np.where(np.arange(500) < 300, 600.0, 1050.0)
        rad_hourly_full = amp * diurnal

        v_hourly_prefix = generate_synoptic_nwp_vintages(
            "usgs_river_hourly",
            "USGS_01463500",
            steps_hourly_full[:300],
            {"solar_radiation": rad_hourly_full[:300]},
            max_horizon=24,
            steps_per_day=24,
            channels=("nwp_solar_radiation",),
        )["nwp_solar_radiation"]
        v_hourly_full = generate_synoptic_nwp_vintages(
            "usgs_river_hourly",
            "USGS_01463500",
            steps_hourly_full,
            {"solar_radiation": rad_hourly_full},
            max_horizon=24,
            steps_per_day=24,
            channels=("nwp_solar_radiation",),
        )["nwp_solar_radiation"]
        np.testing.assert_array_equal(v_hourly_prefix[: 300 - 24], v_hourly_full[: 300 - 24])
        # Nocturnal hours remain strictly 0.0
        self.assertEqual(float(v_hourly_full[0, 0]), 0.0)  # target hour 1 -> night
        self.assertTrue(np.nanmin(v_hourly_full) >= 0.0 and np.nanmax(v_hourly_full) <= 1400.0)

    # ---- Fix 4 [P2]: aquatics/expert.py distinct-past_col future_step at h=1 & name disambiguation ----

    def test_fix4_aquatics_expert_keeps_distinct_past_col_at_h1_and_disambiguates_names(self) -> None:
        # 1) Standard NEON preset WITH observed air_temperature: h=1 keeps BOTH future_mean & future_step
        frame_with_air = _build_neon_panel_frame(days=520, include_air_temp=True, seed=101)
        b_full = Bench(task_spec("aquatics.neon.lakes@1"), frame_with_air, optimization=["NEON_BARC"])
        ev = b_full.evaluate(b_full.preset("expert"), "model_selection")
        fit_desc = ev.fit["cells"]

        for tgt in ("water_temperature", "dissolved_oxygen"):
            feats_h1 = fit_desc[f"{tgt}@1"]["features"]
            self.assertIn("nwp_air_temperature:future_mean", feats_h1, f"{tgt}@1 missing future_mean")
            self.assertIn("nwp_air_temperature:future_step", feats_h1, f"{tgt}@1 silently dropped future_step")

        # 2) NEON panel WITHOUT observed air_temperature: h=1 still retains water_temperature-anchored future_step
        frame_no_air = _build_neon_panel_frame(days=520, include_air_temp=False, seed=102)
        b_no_air = Bench(task_spec("aquatics.neon.thermal_do@1:NEON_BARC"), frame_no_air, optimization=["NEON_BARC"])
        ev_no_air = b_no_air.evaluate(b_no_air.preset("expert"), "model_selection")
        for tgt in ("water_temperature", "dissolved_oxygen"):
            feats_h1 = ev_no_air.fit["cells"][f"{tgt}@1"]["features"]
            self.assertIn("nwp_air_temperature:future_step", feats_h1)

        # 3) Two future_step terms on same col with distinct past_col -> zero key collision in _describe()
        base_prog = b_full.preset("expert")
        dup_terms = dict(base_prog.params["terms"])
        dup_terms["water_temperature"] = [
            {"op": "target_level"},
            {
                "op": "future_step",
                "col": "nwp_air_temperature",
                "past_col": "air_temperature",
                "sign": 1,
                "clamp": 25.0,
            },
            {
                "op": "future_step",
                "col": "nwp_air_temperature",
                "past_col": "water_temperature",
                "sign": 1,
                "clamp": 25.0,
            },
        ]
        prog_dup = Genome.build(base_prog.solver, {**base_prog.params, "terms": dup_terms}, b_full.task)
        ev_dup = b_full.evaluate(prog_dup, "model_selection")
        cell_desc = ev_dup.fit["cells"]["water_temperature@1"]
        self.assertIn("nwp_air_temperature:future_step:air_temperature", cell_desc["features"])
        self.assertIn("nwp_air_temperature:future_step:water_temperature", cell_desc["features"])
        self.assertEqual(len(cell_desc["features"]), len(cell_desc["coefficients"]))
        active_signs = cell_desc["audit"]["active_sign_constraints"]
        self.assertIn("nwp_air_temperature:future_step:air_temperature", active_signs)
        self.assertIn("nwp_air_temperature:future_step:water_temperature", active_signs)

        # 4) Truly redundant (future_mean, future_step) with IDENTICAL (col, past_col) IS skipped at h=1, kept at h=3
        red_terms = dict(base_prog.params["terms"])
        red_terms["water_temperature"] = [
            {"op": "target_level"},
            {
                "op": "future_mean",
                "col": "nwp_air_temperature",
                "past_col": "air_temperature",
                "sign": 1,
                "clamp": 25.0,
            },
            {
                "op": "future_step",
                "col": "nwp_air_temperature",
                "past_col": "air_temperature",
                "sign": 1,
                "clamp": 25.0,
            },
        ]
        prog_red = Genome.build(base_prog.solver, {**base_prog.params, "terms": red_terms}, b_full.task)
        ev_red = b_full.evaluate(prog_red, "model_selection")
        c1 = ev_red.fit["cells"]["water_temperature@1"]
        c3 = ev_red.fit["cells"]["water_temperature@3"]
        self.assertIn("nwp_air_temperature:future_mean", c1["features"])
        self.assertNotIn("nwp_air_temperature:future_step", c1["features"])
        self.assertTrue(
            any(
                item.get("op") == "future_step" and item.get("reason") == "redundant_with_future_mean_at_h1"
                for item in c1["audit"]["skipped_terms"]
            )
        )
        self.assertIn("nwp_air_temperature:future_step", c3["features"])

    # ---- Fix 5 [P2]: Causal expanding p85 audit strata & gap-safe day-to-day diffs ----

    def test_fix5_causal_aquatics_audit_strata_and_gap_safe_event_diffs(self) -> None:
        # 1) compute_storm_flow_flag slice-invariance under extreme future flood
        steps_h = np.arange(10_000, 10_300, dtype=np.int64)
        q_prefix = 2.0 + 0.3 * np.sin(np.linspace(0.0, 10.0, 150))
        q_prefix[80] = 2.6  # > p85 of moderate prefix
        q_prefix[95] = np.nan
        q_future_flood = np.full(150, 9.5)  # massive flood in sealed tail
        q_full = np.concatenate([q_prefix, q_future_flood])

        sf_prefix = compute_storm_flow_flag(q_prefix, steps_h[:150])
        sf_full = compute_storm_flow_flag(q_full, steps_h)
        np.testing.assert_array_equal(sf_prefix, sf_full[:150])
        self.assertEqual(float(sf_prefix[80]), 1.0)
        self.assertTrue(np.isnan(sf_prefix[95]))

        # 2) compute_aquatic_event_flag slice-invariance under huge future chla bloom
        steps_d = np.arange(45_000, 45_080, dtype=np.int64)
        t_full = np.full(80, 18.0)
        do_full = np.full(80, 8.5)
        chla_prefix = np.concatenate([np.linspace(4.0, 14.0, 20), np.full(19, 10.0), [20.0]])
        chla_future = np.full(40, 150.0)  # massive bloom in future
        chla_full = np.concatenate([chla_prefix, chla_future])

        ev_prefix = compute_aquatic_event_flag(t_full[:40], do_full[:40], chla_prefix, steps=steps_d[:40])
        ev_full = compute_aquatic_event_flag(t_full, do_full, chla_full, steps=steps_d)
        np.testing.assert_array_equal(ev_prefix, ev_full[:40])
        self.assertEqual(float(ev_prefix[39]), 1.0)  # bloom at idx=39 triggers causally against past chla

        # 3) 30-day sensor outage with gradual warming must NOT fire day-to-day thermal/DO jump
        gap_steps = np.array([100, 130], dtype=np.int64)
        gap_flags = compute_aquatic_event_flag(
            np.array([10.0, 15.0]),
            np.array([9.0, 7.5]),
            steps=gap_steps,
        )
        np.testing.assert_array_equal(gap_flags, np.array([0.0, 0.0]))

        # Consecutive days with identical jumps DO fire
        consec_steps = np.array([100, 101], dtype=np.int64)
        consec_flags = compute_aquatic_event_flag(
            np.array([10.0, 15.0]),
            np.array([9.0, 7.5]),
            steps=consec_steps,
        )
        np.testing.assert_array_equal(consec_flags, np.array([0.0, 1.0]))

        # 4) End-to-end load_neon_aquatics_panel passes steps into compute_aquatic_event_flag
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with gzip.open(root / "aquatics-targets.csv.gz", "wt", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["datetime", "site_id", "variable", "observation"])
                w.writerow(["2023-01-01", "BARC", "temperature", "10.0"])
                w.writerow(["2023-01-01", "BARC", "oxygen", "9.0"])
                # 30-day gap -> gradual warming should NOT trigger event flag
                w.writerow(["2023-01-31", "BARC", "temperature", "15.0"])
                w.writerow(["2023-01-31", "BARC", "oxygen", "7.5"])
                # Consecutive day -> sharp 2.0 degC jump SHOULD trigger event flag
                w.writerow(["2023-02-01", "BARC", "temperature", "17.0"])
                w.writerow(["2023-02-01", "BARC", "oxygen", "7.4"])
            frame = load_neon_aquatics_panel(dataset_spec("neon_aquatics_daily"), root)
            sl = frame.episode_rows("NEON_BARC")
            flags = frame.columns["aquatic_event_flag"][sl]
            finite_flags = flags[np.isfinite(flags)]
            np.testing.assert_array_equal(finite_flags, np.array([0.0, 0.0, 1.0]))

    # ---- Fix 6 [P2]: All-null Parquet V1/V2 dictionary pages & negative-zero precip_flux ----

    def test_fix6_parquet_all_null_dict_pages_and_negative_zero_precip_flux(self) -> None:
        # 1) Pure-Python Parquet reader handles all-null V1 and V2 RLE_DICTIONARY pages cleanly
        for version, codec, omit_dict in (
            (1, 0, False),
            (1, 2, False),
            (1, 0, True),
            (2, 0, False),
            (2, 2, False),
            (2, 0, True),
        ):
            with self.subTest(page_version=version, codec=codec, omit_dict=omit_dict):
                raw = _build_all_null_dict_parquet(
                    num_rows=3, page_version=version, codec=codec, omit_dict_page=omit_dict
                )
                groups = list(read_parquet_row_groups(raw))
                self.assertEqual(len(groups), 1)
                cols, n_rows = groups[0]
                self.assertEqual(n_rows, 3)
                self.assertEqual(cols["prediction"], [None, None, None])

        # 2) Tiny negative GRIB noise on precip_flux clamps to 0.0; genuinely negative values stay negative
        self.assertEqual(_convert_nwp_value(-1e-12, "precip_flux", 1), 0.0)
        self.assertEqual(_convert_nwp_value(-1e-6, "precip_flux", 24), 0.0)
        self.assertEqual(_convert_nwp_value(0.0, "precip_flux", 1), 0.0)
        self.assertAlmostEqual(_convert_nwp_value(0.0001, "precip_flux", 1), 8.64, places=6)
        self.assertLess(_convert_nwp_value(-0.01, "precip_flux", 1), -100.0)

        # 3) End-to-end _read_forecast_file averages [-1e-12, 0.0001] to 4.32 mm/d (not 8.64 mm/d)
        spec = dataset_spec("neon_aquatics_daily")
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "gefs.csv"
            with fpath.open("w", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle)
                w.writerow(["reference_datetime", "datetime", "site_id", "variable", "parameter", "prediction"])
                w.writerow(["2023-05-01", "2023-05-02", "BARC", "precipitation_flux", "0", "-1e-12"])
                w.writerow(["2023-05-01", "2023-05-02", "BARC", "precipitation_flux", "1", "0.0001"])
                # Genuinely corrupt negative flux must still be dropped
                w.writerow(["2023-05-01", "2023-05-02", "BARC", "precipitation_flux", "2", "-0.05"])
            acc = _read_forecast_file(
                fpath,
                spec=spec,
                max_horizon=7,
                steps_per_day=1,
                site_normalizer=normalize_neon_site,
            )
            issue_step = utc_to_step(datetime(2023, 5, 1, tzinfo=UTC), 1)
            vals = acc["NEON_BARC"]["nwp_precipitation"][(issue_step, 1)]
            self.assertEqual(len(vals), 2)
            self.assertAlmostEqual(sum(vals) / len(vals), 4.32, places=6)

    # ---- Fix 7 [P2]: Hydrology _integrate_inflow_volume_mcm exact-knot short-circuit ----

    def test_fix7_integrate_inflow_volume_short_circuits_exact_knots_with_nan_q0(self) -> None:
        q0 = np.array([10.0, np.nan], dtype=np.float64)
        inflow_preds = {
            "inflow_m3s@1": np.array([12.0, 12.0], dtype=np.float64),
            "inflow_m3s@3": np.array([14.0, 14.0], dtype=np.float64),
            "inflow_m3s@7": np.array([18.0, 18.0], dtype=np.float64),
        }
        horizons = (1, 3, 7)

        v1 = _integrate_inflow_volume_mcm(q0, inflow_preds, "inflow_m3s", horizons, 1)
        v3 = _integrate_inflow_volume_mcm(q0, inflow_preds, "inflow_m3s", horizons, 3)
        v7 = _integrate_inflow_volume_mcm(q0, inflow_preds, "inflow_m3s", horizons, 7)

        self.assertTrue(np.all(np.isfinite(v1)), v1)
        self.assertTrue(np.all(np.isfinite(v3)), v3)
        self.assertTrue(np.all(np.isfinite(v7)), v7)

        # Row 1 (q0=NaN) must match row 0 (q0=10.0) exactly because days 1..7 depend only on knots @1, @3, @7
        np.testing.assert_allclose(v1, np.full(2, SEC_PER_DAY_TO_MCM * 12.0))
        # Days 1, 2, 3 -> 12, 13, 14 => sum = 39
        np.testing.assert_allclose(v3, np.full(2, SEC_PER_DAY_TO_MCM * 39.0))
        # Days 1..7 -> 12, 13, 14, 15, 16, 17, 18 => sum = 105
        np.testing.assert_allclose(v7, np.full(2, SEC_PER_DAY_TO_MCM * 105.0))

    # ---- Fix 8 [P2]: Greenhouse Tetens pole clamping & non-physical temperature flagging ----

    def test_fix8_tetens_pole_clamped_and_thermodynamic_rates_flags_divergent_temps(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            es = saturation_vapor_pressure_kpa(np.array([-300.0, -237.3, -100.0, 20.0, 100.0, 500.0, np.nan]))
            rh = reconstruct_rh_from_t_vpd(np.array([-300.0, -237.3, 20.0]), np.array([1.0, 1.0, 1.0]))
            rates_pole = _thermodynamic_rates(np.array([-237.3, -300.0, 20.0]), np.array([1.0, 1.0, 1.0]))
            rates_zero_vpd = _thermodynamic_rates(np.array([-300.0, 500.0, 20.0]), np.array([0.0, 1.0, 1.0]))

        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [], f"unexpected RuntimeWarnings: {runtime_warns}")

        # Pole values are safely clamped to [-100, 100] degC; NaN propagates cleanly
        self.assertTrue(np.all(np.isfinite(es[:6])))
        self.assertTrue(np.isnan(es[6]))
        self.assertAlmostEqual(float(es[0]), float(es[2]), places=12)
        self.assertAlmostEqual(float(es[1]), float(es[2]), places=12)
        self.assertLess(float(es[0]), 1e-4)
        self.assertAlmostEqual(float(es[3]), 2.338, delta=0.01)
        self.assertAlmostEqual(float(es[4]), float(es[5]), places=12)

        # Implied RH for (-300, 1.0) and (-237.3, 1.0) is deeply negative (out of bounds), never falsely in [0, 100]
        self.assertLess(float(rh[0]), 0.0)
        self.assertLess(float(rh[1]), 0.0)
        self.assertTrue(0.0 <= float(rh[2]) <= 100.0)

        # Both -237.3 and -300.0 are caught as violations (no false pass!)
        self.assertFalse(rates_pole["passed"])
        self.assertEqual(rates_pole["violation_count"], 2)
        self.assertEqual(rates_pole["temp_out_of_bounds_count"], 2)
        self.assertEqual(rates_pole["vpd_above_es_count"], 2)
        self.assertEqual(rates_pole["rh_out_of_bounds_count"], 2)

        # Even when VPD is inside [0, e_s(clipped_t)], non-physical temperatures (-300, +500) still fail
        self.assertFalse(rates_zero_vpd["passed"])
        self.assertEqual(rates_zero_vpd["temp_out_of_bounds_count"], 2)
        self.assertEqual(rates_zero_vpd["violation_count"], 2)


if __name__ == "__main__":
    unittest.main()
