"""Unit tests verifying Hydrology (ResOpsUS), Aquatics (USGS + NEON GEFS), Bioreactor (Jena WWTP),
and Greenhouse compact suite registration against exact real upstream schemas and archive quirks.

Every test isolates ``ECOGYM_CACHE_DIR`` inside a ``TemporaryDirectory`` so the user's cache is
never touched, and runs 100% offline with zero external network or ``pyarrow`` requirements.
"""

from __future__ import annotations

import csv
import gzip
import math
import os
import struct
import tempfile
import time
import unittest
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym import domains as domains_pkg
from ecogym.data.catalog import dataset_spec
from ecogym.domains import greenhouse as greenhouse_pkg
from ecogym.domains import load_domains
from ecogym.domains.aquatics.fetch import (
    DEFAULT_GEFS_END_DATE,
    DEFAULT_GEFS_START_DATE,
    GEFS_COMPACT_COLUMNS,
    aggregate_neon_gefs_parquet_bytes,
    fetch_neon_dataset,
    fetch_usgs_dataset,
)
from ecogym.domains.aquatics.loader import (
    USGS_STATION_METADATA,
    USGS_STATIONS,
    load_neon_aquatics_panel,
    parse_gefs_filename_metadata,
)
from ecogym.domains.bioreactor.fetch import (
    VFD_KW_PER_AMP_HZ,
    _convert_csv,
    _match_columns,
    _select_csv_asset,
    _select_zip_csv_member,
    fetch_jena_wwtp,
)
from ecogym.domains.bioreactor.loader import (
    AERATION_ACTIVE_THRESHOLD_M3H,
    AUDIT_MIN_HISTORY,
    HIGH_NH4_QUANTILE,
    OVERRIDE_STEP_REL_THRESHOLD,
    _compute_aeration_override_flag,
    load_jena_wwtp_tables,
)
from ecogym.domains.hydrology.fetch import (
    DEFAULT_RESERVOIRS,
    ReservoirTarget,
    _copy_caravan_forcing,
    _resolve_dam_ids,
    _state_matches,
    _token_match,
    fetch_resopsus,
)
from ecogym.domains.hydrology.loader import (
    AUDIT_MIN_HISTORY as HYDRO_AUDIT_MIN_HISTORY,
)
from ecogym.domains.hydrology.loader import (
    HIGH_FLOW_QUANTILE,
    RELEASE_STEP_REL_THRESHOLD,
    SEC_PER_DAY_TO_MCM,
    _compute_high_release_flag,
    load_resopsus_reservoir_tables,
)
from ecogym.task.spec import task_spec
from ecogym.task.suite import check_suite, suite_spec

load_domains()


# ---- Minimal pure-Python Parquet V1 writer for authentic 5-col NEON GEFS test fixtures ----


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
    """Encode a Thrift Compact Protocol struct from ``[(field_id, ttype, value), ...]``."""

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
        out.extend(_thrift_value(ttype, val))
    out.append(0)
    return bytes(out)


def _thrift_value(ttype: int, val: Any) -> bytes:
    if ttype in (5, 6):  # I32 / I64
        return _svarint(int(val))
    if ttype == 8:  # BINARY
        raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return _uvarint(len(raw)) + raw
    if ttype == 9:  # LIST: val is (elem_ttype, items)
        et, items = val
        n = len(items)
        hdr = bytes([(n << 4) | et]) if n < 15 else bytes([0xF0 | et]) + _uvarint(n)
        return hdr + b"".join(_thrift_value(et, item) for item in items)
    if ttype == 12:  # STRUCT
        return _thrift_struct(val)
    raise ValueError(f"unsupported test thrift ttype {ttype}")


def _build_parquet_bytes(columns: list[tuple[str, int, int | None, list[Any]]]) -> bytes:
    """Build a spec-compliant uncompressed Parquet V1 binary from ``(name, ptype, converted_type, values)``.

    ``ptype``: 2=INT64, 5=DOUBLE, 6=BYTE_ARRAY; ``converted_type``: 10=TIMESTAMP_MICROS or None.
    """

    num_rows = len(columns[0][3]) if columns else 0
    buf = bytearray(b"PAR1")
    schema_elems: list[list[tuple[int, int, Any]]] = [
        [(4, 8, b"schema"), (5, 5, len(columns))],
    ]
    col_chunks: list[list[tuple[int, int, Any]]] = []
    total_rg_bytes = 0

    for name, ptype, conv_type, vals in columns:
        elem: list[tuple[int, int, Any]] = [
            (1, 5, ptype),
            (3, 5, 0),  # REQUIRED (max_def == 0)
            (4, 8, name.encode("utf-8")),
        ]
        if conv_type is not None:
            elem.append((6, 5, conv_type))
        schema_elems.append(elem)

        # PLAIN-encode values
        if ptype == 2:
            payload = struct.pack(f"<{num_rows}q", *(int(v) for v in vals))
        elif ptype == 5:
            payload = struct.pack(f"<{num_rows}d", *(float(v) for v in vals))
        elif ptype == 6:
            parts = []
            for v in vals:
                b = str(v).encode("utf-8")
                parts.append(struct.pack("<I", len(b)) + b)
            payload = b"".join(parts)
        else:
            raise ValueError(f"unsupported ptype {ptype}")

        data_page_hdr = _thrift_struct([
            (1, 5, num_rows),
            (2, 5, 0),  # PLAIN
            (3, 5, 3),  # RLE
            (4, 5, 3),  # RLE
        ])
        page_hdr = _thrift_struct([
            (1, 5, 0),  # DATA_PAGE
            (2, 5, len(payload)),
            (3, 5, len(payload)),
            (5, 12, [(1, 5, num_rows), (2, 5, 0), (3, 5, 3), (4, 5, 3)]),
        ])
        _ = data_page_hdr
        data_off = len(buf)
        buf.extend(page_hdr)
        buf.extend(payload)
        chunk_size = len(page_hdr) + len(payload)
        total_rg_bytes += chunk_size

        col_meta: list[tuple[int, int, Any]] = [
            (1, 5, ptype),
            (2, 9, (5, [0])),
            (3, 9, (8, [name.encode("utf-8")])),
            (4, 5, 0),  # UNCOMPRESSED
            (5, 6, num_rows),
            (6, 6, chunk_size),
            (7, 6, chunk_size),
            (9, 6, data_off),
        ]
        col_chunks.append([(2, 6, data_off), (3, 12, col_meta)])

    row_group = [
        (1, 9, (12, col_chunks)),
        (2, 6, total_rg_bytes),
        (3, 6, num_rows),
    ]
    footer = _thrift_struct([
        (1, 5, 1),
        (2, 9, (12, schema_elems)),
        (3, 6, num_rows),
        (4, 9, (12, [row_group])),
    ])
    buf.extend(footer)
    buf.extend(struct.pack("<I", len(footer)))
    buf.extend(b"PAR1")
    return bytes(buf)


def _reference_aeration_override_flag(
    steps: np.ndarray,
    airflow: np.ndarray,
    ammonium: np.ndarray | None,
) -> np.ndarray:
    """Reference O(N^2 log N) numpy implementation for bit-for-bit causal equivalence checks."""

    n = steps.shape[0]
    flags = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return flags
    t0 = int(steps[0])
    span = int(steps[-1] - t0) + 1
    lookup = np.full(span, -1, dtype=np.int64)
    lookup[steps - t0] = np.arange(n, dtype=np.int64)
    past_air: list[float] = []
    past_nh4: list[float] = []
    for i in range(n):
        step_i = int(steps[i])
        air_i = float(airflow[i]) if np.isfinite(airflow[i]) else None
        nh4_i = float(ammonium[i]) if (ammonium is not None and np.isfinite(ammonium[i])) else None
        evaluable_air = False
        evaluable_nh4 = nh4_i is not None and len(past_nh4) >= AUDIT_MIN_HISTORY
        flagged = False
        if air_i is not None and len(past_air) >= AUDIT_MIN_HISTORY:
            med_air = float(np.median(np.asarray(past_air, dtype=np.float64)))
            for lag in (24, 1):
                rel = step_i - lag - t0
                if 0 <= rel < span:
                    prev_idx = int(lookup[rel])
                    if prev_idx >= 0 and np.isfinite(airflow[prev_idx]):
                        evaluable_air = True
                        prev_val = float(airflow[prev_idx])
                        denom = max(abs(prev_val), med_air, 100.0)
                        if abs(air_i - prev_val) / denom >= OVERRIDE_STEP_REL_THRESHOLD:
                            flagged = True
                            break
        if (
            not flagged
            and evaluable_nh4
            and nh4_i is not None
            and (max(past_nh4) - min(past_nh4)) > 1e-6
            and nh4_i >= float(np.quantile(np.asarray(past_nh4, dtype=np.float64), HIGH_NH4_QUANTILE))
        ):
            flagged = True
        if evaluable_air or evaluable_nh4:
            flags[i] = 1.0 if flagged else 0.0
        if air_i is not None:
            past_air.append(air_i)
        if nh4_i is not None:
            past_nh4.append(nh4_i)
    return flags


def _reference_high_release_flag(inflow: np.ndarray, outflow: np.ndarray) -> np.ndarray:
    n = inflow.shape[0]
    flags = np.full(n, np.nan, dtype=np.float64)
    past_in: list[float] = []
    past_out: list[float] = []
    prev_out: float | None = None
    for i in range(n):
        qi = float(inflow[i]) if np.isfinite(inflow[i]) else None
        qo = float(outflow[i]) if np.isfinite(outflow[i]) else None
        evaluable_out = len(past_out) >= HYDRO_AUDIT_MIN_HISTORY and qo is not None
        evaluable_in = len(past_in) >= HYDRO_AUDIT_MIN_HISTORY and qi is not None
        flagged = False
        if evaluable_out:
            assert qo is not None
            q_arr = np.asarray(past_out, dtype=np.float64)
            if (float(np.max(q_arr)) - float(np.min(q_arr))) > 1e-6 and qo >= float(
                np.quantile(q_arr, HIGH_FLOW_QUANTILE)
            ):
                flagged = True
            elif prev_out is not None:
                denom = max(abs(prev_out), float(np.median(q_arr)), 1.0)
                if abs(qo - prev_out) / denom >= RELEASE_STEP_REL_THRESHOLD:
                    flagged = True
        if (
            not flagged
            and evaluable_in
            and qi is not None
            and (max(past_in) - min(past_in)) > 1e-6
            and qi >= float(np.quantile(np.asarray(past_in, dtype=np.float64), HIGH_FLOW_QUANTILE))
        ):
            flagged = True
        if evaluable_out or evaluable_in:
            flags[i] = 1.0 if flagged else 0.0
        if qi is not None:
            past_in.append(qi)
        if qo is not None:
            past_out.append(qo)
            prev_out = qo
    return flags


class _IsolatedCacheTestCase(unittest.TestCase):
    """Base test case isolating ``ECOGYM_CACHE_DIR`` inside a per-test ``TemporaryDirectory``."""

    def setUp(self) -> None:
        self._cache_tmp = tempfile.TemporaryDirectory()
        self._env_patch = mock.patch.dict(os.environ, {"ECOGYM_CACHE_DIR": self._cache_tmp.name})
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()
        self._cache_tmp.cleanup()


# ---- 1. Hydrology: ResOpsUS real schema (Zenodo 5893641) ----


class TestResOpsUSRealSchema(_IsolatedCacheTestCase):
    def _write_real_schema_resopsus_zip(self, zip_path: Path) -> None:
        """Create a realistic ResOpsUS.zip matching Zenodo 5893641 quirks:
        - ``__MACOSX/`` & ``._`` AppleDouble entries placed BEFORE real CSVs;
        - Full US state names (``California``, ``North Carolina``, ``Nevada``, ...);
        - ``New Spicer Meadow`` (``DAM_ID=544``) placed BEFORE ``Hoover`` (``DAM_ID=610``);
        - ``Elephant Butte Dike`` (``DAM_ID=657``) with full series;
        - Agency-omitted ``inflow=NA`` on Fontana (1801), Buford (1863), Hoover (610) + trailing NA rows.
        """

        attr_rows = [
            # Trap row placed BEFORE Hoover to test word-boundary matching against "MEAD"
            ("544", "New Spicer Meadow", "California"),
            ("132", "Shasta", "California"),
            ("1801", "Fontana", "North Carolina"),
            ("310", "Grand Coulee", "Washington"),
            ("597", "Glen Canyon", "Arizona"),
            ("753", "Garrison Dam", "North Dakota"),
            ("1863", "Buford", "Georgia"),
            ("148", "Oroville", "California"),
            ("657", "Elephant Butte Dike", "New Mexico"),
            ("182", "Folsom", "California"),
            ("610", "Hoover", "Nevada"),
        ]
        no_inflow_dams = {"1801", "1863", "610"}
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            # AppleDouble macOS traps placed FIRST in archive order!
            zf.writestr("__MACOSX/ResOpsUS/attributes/._reservoir_attributes.csv", b"\x00\x05\x16\x07corrupt-mac-fork")
            zf.writestr("__MACOSX/ResOpsUS/time_series_all/._ResOpsUS_132.csv", b"\x00\x05\x16\x07corrupt-mac-fork")
            zf.writestr("ResOpsUS/time_series_all/._ResOpsUS_610.csv", b"\x00\x05\x16\x07corrupt-mac-fork")

            # Real attribute table (exact Zenodo 5893641 columns, full state names, no RES_NAME)
            attr_lines = ["DAM_ID,DAM_NAME,STATE,AGENCY_CODE,LONG,LAT"]
            for did, name, st in attr_rows:
                attr_lines.append(f"{did},{name},{st},BOR,-115.0,36.0")
            zf.writestr("ResOpsUS/attributes/reservoir_attributes.csv", "\n".join(attr_lines) + "\n")

            start = datetime(1999, 12, 30)
            for did, _, _ in attr_rows:
                lines = ["date,storage,inflow,outflow,elevation,evaporation"]
                storage = 2000.0
                for d in range(45):
                    day = (start + timedelta(days=d)).strftime("%Y-%m-%d")
                    outflow = 100.0 + 10.0 * math.sin(d / 4.0)
                    true_inflow = 120.0 + 15.0 * math.cos(d / 5.0)
                    storage = storage + SEC_PER_DAY_TO_MCM * (true_inflow - outflow)
                    inflow_cell = "NA" if did in no_inflow_dams else f"{true_inflow:.4f}"
                    lines.append(f"{day},{storage:.4f},{inflow_cell},{outflow:.4f},300.0,NA")
                # Trailing all-NA rows (like Fontana 2016-2018 / Folsom 2019-2020)
                lines.append("2000-02-20,NA,NA,NA,NA,NA")
                lines.append("2000-02-21,NA,NA,NA,NA,NA")
                zf.writestr(f"ResOpsUS/time_series_all/ResOpsUS_{did}.csv", "\n".join(lines) + "\n")

    def test_state_and_word_boundary_matching_and_no_meadow_collision(self) -> None:
        self.assertTrue(_state_matches("CA", "California"))
        self.assertTrue(_state_matches("NC", "North Carolina"))
        self.assertTrue(_state_matches("NM", "New Mexico"))
        self.assertTrue(_state_matches("NV", "Nevada"))
        self.assertFalse(_state_matches("VA", "Nevada"))
        self.assertFalse(_state_matches("CA", "Nevada"))
        self.assertFalse(_token_match("NEW SPICER MEADOW", "MEAD"))
        self.assertTrue(_token_match("LAKE MEAD", "MEAD"))
        self.assertTrue(_token_match("ELEPHANT BUTTE DIKE", "ELEPHANT BUTTE"))

    def test_fetch_and_load_real_resopsus_archive_with_macosx_and_caravan_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            zpath = tmp_path / "ResOpsUS.zip"
            self._write_real_schema_resopsus_zip(zpath)

            # Verify resolution works EVEN when dam_id pins are cleared (pure token + full-state resolution)
            unpinned = tuple(
                ReservoirTarget(t.episode_id, t.dam_name_tokens, t.state, t.regime, t.split_role, dam_id=None)
                for t in DEFAULT_RESERVOIRS
            )
            with zipfile.ZipFile(zpath) as zf:
                pinned_map = _resolve_dam_ids(zf, DEFAULT_RESERVOIRS)
                unpinned_map = _resolve_dam_ids(zf, unpinned)

            expected = {
                "RES_SHASTA": "132",
                "RES_FONTANA": "1801",
                "RES_GRAND_COULEE": "310",
                "RES_GLEN_CANYON": "597",
                "RES_GARRISON": "753",
                "RES_BUFORD": "1863",
                "RES_OROVILLE": "148",
                "RES_ELEPHANT_BUTTE": "657",
                "RES_FOLSOM": "182",
                "RES_HOOVER": "610",
            }
            self.assertEqual(pinned_map, expected)
            self.assertEqual(unpinned_map, expected)

            # Set up a mock Caravan directory with an unrelated gauge ending in _132 + an explicitly mapped gauge
            caravan_dir = tmp_path / "caravan"
            (caravan_dir / "camels").mkdir(parents=True)
            (caravan_dir / "camels" / "camels_132.csv").write_text("date,total_precipitation_sum\n2000-01-01,999\n")
            (caravan_dir / "camels" / "camels_11367500.csv").write_text(
                "date,total_precipitation_sum,temperature_2m_mean,potential_evaporation_sum\n"
                "2000-01-01,12.5,8.0,1.5\n"
            )

            # Without explicit mapping, _copy_caravan_forcing must NOT blindly match camels_132.csv!
            self.assertFalse(_copy_caravan_forcing(caravan_dir, "132", tmp_path / "should_not_exist.csv"))
            self.assertFalse((tmp_path / "should_not_exist.csv").exists())

            # With explicit DAM_ID -> caravan_gauge_id mapping, forcing IS copied accurately
            dest_root = tmp_path / "data_root"
            counts = fetch_resopsus(
                dest_root=dest_root,
                archive_path=zpath,
                caravan_dir=caravan_dir,
                caravan_gauge_map={"132": "camels_11367500"},
                start_date="2000-01-01",
            )
            self.assertEqual(set(counts), set(expected))
            for ep, n_rows in counts.items():
                self.assertEqual(n_rows, 43, f"{ep} should keep 43 valid rows and skip 2 trailing all-NA rows")

            res_root = dest_root / "hydrology" / "resopsus_reservoir_daily"
            self.assertTrue((res_root / "RES_SHASTA" / "forcing.csv").is_file())
            self.assertIn("12.5", (res_root / "RES_SHASTA" / "forcing.csv").read_text(encoding="utf-8"))
            self.assertFalse((res_root / "RES_HOOVER" / "forcing.csv").exists())

            # Load all 10 reservoirs through the real loader (including Fontana/Buford/Hoover derived net inflow!)
            frame = load_resopsus_reservoir_tables(dataset_spec("resopsus_reservoir_daily"), res_root)
            self.assertEqual(set(frame.episode_ids), set(expected))
            for ep in ("RES_FONTANA", "RES_BUFORD", "RES_HOOVER"):
                sl = frame.episode_rows(ep)
                inflow = frame.columns["inflow_m3s"][sl]
                self.assertTrue(np.all(np.isfinite(inflow)), f"{ep} derived net inflow should be finite")
                self.assertGreater(float(np.median(inflow)), 80.0)

    def test_hydrology_fast_high_release_flag_matches_reference(self) -> None:
        rng = np.random.default_rng(123)
        inflow = np.abs(rng.normal(120.0, 45.0, 400))
        outflow = np.abs(rng.normal(115.0, 40.0, 400))
        inflow[50] = np.nan
        outflow[75] = np.nan
        fast = _compute_high_release_flag(inflow, outflow)
        ref = _reference_high_release_flag(inflow, outflow)
        np.testing.assert_array_equal(fast, ref)


# ---- 2. Aquatics: NEON GEFS 5-col Parquet + u/v wind & Updated USGS 10 Stations ----


class TestAquaticsRealSchemasAndUsgsStations(_IsolatedCacheTestCase):
    def _make_real_5col_gefs_parquet(self, ref_date_str: str = "2024-06-01") -> bytes:
        """Build a real 5-column NEON GEFS Stage-2 Parquet (no reference_datetime, no site_id, u/v wind)."""

        ref_dt = datetime.fromisoformat(f"{ref_date_str}T00:00:00+00:00")
        unix_epoch = datetime(1970, 1, 1, tzinfo=UTC)
        params: list[float] = []
        dts_us: list[int] = []
        variables: list[str] = []
        predictions: list[float] = []
        families: list[str] = []

        # Emit day 0 (must be skipped), days 1..7 (must be aggregated), and day 10 (must be skipped)
        for day_offset in (0, 1, 2, 3, 4, 5, 6, 7, 10):
            for hr in (0, 12):
                dt = ref_dt + timedelta(days=day_offset, hours=hr)
                us = int((dt - unix_epoch).total_seconds() * 1_000_000)
                for ens in (0.0, 1.0):
                    # hypot(3, 4) == 5.0 (ens=0) and hypot(-6, -8) == 10.0 (ens=1) -> mean 7.5!
                    u = 3.0 if ens == 0.0 else -6.0
                    v = 4.0 if ens == 0.0 else -8.0
                    rows = [
                        ("air_temperature", 273.15 + 20.0 + day_offset + ens),
                        ("precipitation_flux", (2.0 * day_offset) / 86400.0),
                        ("surface_downwelling_shortwave_flux_in_air", 200.0 + 10.0 * day_offset),
                        ("eastward_wind", u),
                        ("northward_wind", v),
                        ("air_pressure", 101325.0),  # extra variable ignored cleanly
                    ]
                    for var_name, val in rows:
                        params.append(ens)
                        dts_us.append(us)
                        variables.append(var_name)
                        predictions.append(val)
                        families.append("ensemble")

        return _build_parquet_bytes([
            ("parameter", 5, None, params),
            ("datetime", 2, 10, dts_us),  # INT64 TIMESTAMP_MICROS
            ("variable", 6, None, variables),
            ("prediction", 5, None, predictions),
            ("family", 6, None, families),
        ])

    def test_neon_gefs_5col_parquet_aggregation_and_default_date_range(self) -> None:
        raw_pq = self._make_real_5col_gefs_parquet("2024-06-01")

        # 1) Direct streaming aggregation of 5-col Parquet -> compact 7 daily rows with explicit metadata & hypot(u,v)
        rows = aggregate_neon_gefs_parquet_bytes(raw_pq, reference_date="2024-06-01", site_id="BARC")
        self.assertEqual(len(rows), 7)
        self.assertEqual(tuple(rows[0].keys()), GEFS_COMPACT_COLUMNS)
        self.assertEqual(rows[0]["reference_datetime"], "2024-06-01")
        self.assertEqual(rows[0]["site_id"], "NEON_BARC")
        self.assertEqual(rows[0]["datetime"], "2024-06-02")
        self.assertAlmostEqual(float(rows[0]["air_temperature"]), 21.5, places=3)  # mean(21, 22) degC
        self.assertAlmostEqual(float(rows[0]["precipitation"]), 2.0, places=3)  # 2 mm/d
        self.assertAlmostEqual(float(rows[0]["solar_radiation"]), 210.0, places=3)
        # Crucial: per-member hypot(3,4)=5 and hypot(-6,-8)=10 -> scalar mean 7.5 (NOT vector mean hypot(-1.5,-2)=2.5!)
        self.assertAlmostEqual(float(rows[0]["wind_speed"]), 7.5, places=3)

        # 2) --include-gefs dry-run without explicit --gefs-start/--gefs-end uses sensible default date range!
        with tempfile.TemporaryDirectory() as tmp:
            dry = fetch_neon_dataset(root=Path(tmp), sites=["BARC"], include_gefs=True, dry_run=True)
            self.assertEqual(dry["gefs_date_range"], [DEFAULT_GEFS_START_DATE, DEFAULT_GEFS_END_DATE])
            self.assertGreater(dry["gefs_shards_planned"], 365)
            self.assertTrue(dry["gefs_output_paths"][0].endswith("NEON_BARC.csv.gz"))

        # 3) Full mocked fetch_neon_dataset streams Parquet -> compact .csv.gz -> loader (zero pyarrow)
        targets_buf = gzip.compress(
            b"datetime,site_id,variable,observation\n"
            + b"".join(
                f"2024-06-{d:02d},BARC,temperature,{22.0 + 0.1 * d:.2f}\n"
                f"2024-06-{d:02d},BARC,oxygen,{8.0 - 0.05 * d:.2f}\n"
                f"2024-06-{d:02d},BARC,chla,{10.0 + 0.2 * d:.2f}\n".encode()
                for d in range(1, 15)
            )
        )

        def _fake_http(url: str, **_kw: Any) -> bytes:
            if "aquatics-targets.csv.gz" in url:
                return targets_buf
            return raw_pq

        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "ecogym.domains.aquatics.fetch._http_get_bytes", side_effect=_fake_http
        ):
            root = Path(tmp)
            res = fetch_neon_dataset(
                root=root,
                sites=["BARC"],
                include_weather=False,
                include_gefs=True,
                gefs_start_date="2024-06-01",
                gefs_end_date="2024-06-01",
            )
            self.assertEqual(res["gefs_downloaded"], 1)
            self.assertEqual(res["gefs_rows_written"], 7)
            neon_dir = root / "aquatics" / "neon_aquatics_daily"
            # Must write compact .csv.gz and NEVER leave huge raw .parquet shards on disk
            self.assertTrue((neon_dir / "gefs" / "NEON_BARC.csv.gz").is_file())
            self.assertEqual(list((neon_dir / "gefs").glob("*.parquet")), [])

            frame = load_neon_aquatics_panel(dataset_spec("neon_aquatics_daily"), neon_dir)
            r_barc = frame.episode_rows("NEON_BARC")
            self.assertAlmostEqual(float(frame.vintages["nwp_air_temperature"][r_barc][0, 0]), 21.5, places=3)
            self.assertAlmostEqual(float(frame.vintages["nwp_wind_speed"][r_barc][0, 0]), 7.5, places=3)

    def test_neon_loader_filename_and_hive_fallback_with_5col_parquet_and_uv_wind(self) -> None:
        raw_pq = self._make_real_5col_gefs_parquet("2024-06-01")

        # Filename & Hive metadata parser checks
        s1, d1 = parse_gefs_filename_metadata(Path("/tmp/gefs/NEON_BARC_2024-06-01.parquet"))
        self.assertEqual((s1, d1), ("NEON_BARC", datetime(2024, 6, 1, tzinfo=UTC)))
        s2, d2 = parse_gefs_filename_metadata(
            Path("/tmp/gefs/reference_datetime=2024-06-01/site_id=CRAM/part-0.parquet")
        )
        self.assertEqual((s2, d2), ("NEON_CRAM", datetime(2024, 6, 1, tzinfo=UTC)))

        with tempfile.TemporaryDirectory() as tmp:
            neon_dir = Path(tmp) / "neon"
            (neon_dir / "gefs").mkdir(parents=True)
            with gzip.open(neon_dir / "aquatics-targets.csv.gz", "wt", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["datetime", "site_id", "variable", "observation"])
                for d in range(1, 15):
                    w.writerow([f"2024-06-{d:02d}", "BARC", "temperature", f"{22.0 + 0.1 * d:.2f}"])
                    w.writerow([f"2024-06-{d:02d}", "BARC", "oxygen", "8.0"])
                    w.writerow([f"2024-06-{d:02d}", "CRAM", "temperature", "19.0"])
                    w.writerow([f"2024-06-{d:02d}", "CRAM", "oxygen", "9.0"])

            # 1) Flat NEON_<SITE>_<YYYY-MM-DD>.parquet filename fallback (5-col Parquet, no site/ref cols)
            (neon_dir / "gefs" / "NEON_BARC_2024-06-01.parquet").write_bytes(raw_pq)
            # 2) Hive-partitioned reference_datetime=.../site_id=.../part-0.parquet fallback
            hive_dir = neon_dir / "gefs" / "reference_datetime=2024-06-01" / "site_id=CRAM"
            hive_dir.mkdir(parents=True)
            (hive_dir / "part-0.parquet").write_bytes(raw_pq)

            frame = load_neon_aquatics_panel(dataset_spec("neon_aquatics_daily"), neon_dir)
            for site in ("NEON_BARC", "NEON_CRAM"):
                sl = frame.episode_rows(site)
                self.assertAlmostEqual(float(frame.vintages["nwp_air_temperature"][sl][0, 0]), 21.5, places=3)
                self.assertAlmostEqual(float(frame.vintages["nwp_precipitation"][sl][0, 0]), 2.0, places=3)
                self.assertAlmostEqual(float(frame.vintages["nwp_solar_radiation"][sl][0, 0]), 210.0, places=3)
                self.assertAlmostEqual(float(frame.vintages["nwp_wind_speed"][sl][0, 0]), 7.5, places=3)

    def test_usgs_updated_10_stations_consistency_and_no_broken_stations(self) -> None:
        broken = {"USGS_02169500", "USGS_02236000", "USGS_03287500", "USGS_08066500", "USGS_07010000"}
        self.assertEqual(len(USGS_STATIONS), 10)
        self.assertEqual(set(USGS_STATIONS) & broken, set())
        self.assertEqual(set(USGS_STATION_METADATA), set(USGS_STATIONS))

        usgs_suite = suite_spec("aquatics.usgs.hourly@1")
        check_suite(usgs_suite)
        train_eps = [task_spec(ref).episodes[0] for ref in usgs_suite.train]
        holdout_eps = [task_spec(ref).episodes[0] for ref in usgs_suite.holdout]
        self.assertEqual(len(train_eps), 8)
        self.assertEqual(len(holdout_eps), 2)
        self.assertEqual(set(train_eps) | set(holdout_eps), set(USGS_STATIONS))
        self.assertEqual(set(train_eps) & set(holdout_eps), set())

        # Verify 5-domain flagship suite uses ONLY valid USGS stations (train + holdout)
        s5 = suite_spec("ecology.world_model.5domain@1")
        check_suite(s5)
        s5_usgs_train = [task_spec(r).episodes[0] for r in s5.train if r.startswith("aquatics.usgs.")]
        s5_usgs_hold = [task_spec(r).episodes[0] for r in s5.holdout if r.startswith("aquatics.usgs.")]
        self.assertEqual(len(s5_usgs_train), 2)
        self.assertEqual(len(s5_usgs_hold), 2)
        self.assertTrue(set(s5_usgs_train) <= set(train_eps))
        self.assertTrue(set(s5_usgs_hold) <= set(holdout_eps))
        self.assertEqual((set(s5_usgs_train) | set(s5_usgs_hold)) & broken, set())

        # Verify dry-run builds OGC URLs for all 10 verified stations
        with tempfile.TemporaryDirectory() as tmp:
            plan = fetch_usgs_dataset(root=Path(tmp), dry_run=True)
            self.assertEqual(len(plan), 10)
            self.assertEqual([item["site"] for item in plan], list(USGS_STATIONS))


# ---- 3. Bioreactor: Jena WWTP real schema (Zenodo 24832738) ----


class TestJenaWwptRealSchema(_IsolatedCacheTestCase):
    REAL_JENA_HEADER: tuple[str, ...] = (
        "interval_start",
        "air_volume_l1_t1_1",
        "air_volume_l1_t1_2",
        "air_volume_l1_t2_1",
        "air_volume_l1_t2_2",
        "air_volume_l2_t1_1",
        "air_volume_l2_t1_2",
        "air_volume_l2_t2_1",
        "air_volume_l2_t2_2",
        "total_effluent_flow",
        "primary_clarifier_effluent_flow",
        "do_concentration_l1_t1",
        "do_concentration_l1_t2",
        "do_concentration_l2_t1",
        "do_concentration_l2_t2",
        "air_header_pressure_1",
        "air_header_pressure_2",
        "temperature_aeration_eff",
        "nitrate_no3_deni_l1_t2",
        "nitrate_no3_deni_l2_t1",
        "nitrate_no3_nitri_l2_t2",
        "nitrate_no3_nitri_l1_t2",
        "nitrate_no3_nitri_l1_t1",
        "nitrate_no3_nitri_l2_t1",
        "ammonium_aeration_eff",
        "compressor_1_current",
        "compressor_1_frequency",
        "compressor_2_current",
        "compressor_2_frequency",
        "compressor_1_operating_hours",
        "valve_opening_1",
        "valve_opening_2",
        # Adversarial substring-trap columns that MUST NOT match do/o2/flow/temp
        "window_size",
        "co2_ppm",
        "overflow_rate",
        "outdoor_temp_flag",
    )

    def test_zenodo_asset_selection_avoids_variables_and_masks_csv(self) -> None:
        zenodo_files = [
            ("variables.csv", "https://zenodo.org/files/variables.csv/content"),
            ("MANIFEST.json", "https://zenodo.org/files/MANIFEST.json/content"),
            ("observation_masks.csv", "https://zenodo.org/files/observation_masks.csv/content"),
            ("README.md", "https://zenodo.org/files/README.md/content"),
            ("cleaned_signals.csv", "https://zenodo.org/files/cleaned_signals.csv/content"),
        ]
        chosen = _select_csv_asset(zenodo_files)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen[0], "cleaned_signals.csv")

        # Also verify ZIP member selector avoids __MACOSX and variables.csv
        zip_members = [
            "__MACOSX/._cleaned_signals.csv",
            "jena/variables.csv",
            "jena/observation_masks.csv",
            "jena/cleaned_signals.csv",
        ]
        self.assertEqual(_select_zip_csv_member(zip_members), "jena/cleaned_signals.csv")

    def test_token_boundary_matching_nitri_separation_and_hourly_airflow_conversion(self) -> None:
        col_map = _match_columns(list(self.REAL_JENA_HEADER))
        self.assertEqual(col_map["timestamp"], ["interval_start"])
        self.assertEqual(
            col_map["dissolved_oxygen"],
            ["do_concentration_l1_t1", "do_concentration_l1_t2", "do_concentration_l2_t1", "do_concentration_l2_t2"],
        )
        # Must strictly isolate nitrification zone (nitri) and NEVER include denitrification zone (deni)!
        self.assertEqual(
            col_map["nitrate_n"],
            [
                "nitrate_no3_nitri_l2_t2",
                "nitrate_no3_nitri_l1_t2",
                "nitrate_no3_nitri_l1_t1",
                "nitrate_no3_nitri_l2_t1",
            ],
        )
        self.assertEqual(col_map["influent_flow"], ["total_effluent_flow"])
        self.assertEqual(col_map["blower_power_kw"], ["compressor_1_current", "compressor_2_current"])
        self.assertEqual(col_map["water_temperature"], ["temperature_aeration_eff"])
        self.assertEqual(col_map["valve_opening_pct"], ["valve_opening_1", "valve_opening_2"])

        # Adversarial substring traps must NEVER appear in any matched column list
        all_matched = {c for cols in col_map.values() for c in cols}
        traps = {
            "window_size",
            "co2_ppm",
            "overflow_rate",
            "outdoor_temp_flag",
            "compressor_1_operating_hours",
        }
        self.assertEqual(all_matched & traps, set())

        # Convert real-schema 15-min CSV -> canonical aeration.csv and load via jena_wwtp_tables
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_csv = tmp_path / "cleaned_signals.csv"
            start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
            with raw_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(self.REAL_JENA_HEADER)
                for idx in range(24):  # 6 hours of 15-min rows
                    ts = (start + timedelta(minutes=15 * idx)).strftime("%Y-%m-%d %H:%M:%S+00:00")
                    w.writerow([
                        ts,
                        # 8 air_volume zones each = 100 m^3/15min -> sum = 800 m^3/15min -> x4 = 3200 m^3/h!
                        "100", "100", "100", "100", "100", "100", "100", "100",
                        "150",  # total_effluent_flow m^3/15min -> x4 = 600 m^3/h
                        "2126968735",  # known real corrupted outlier in primary_clarifier_effluent_flow!
                        "2.0", "2.2", "1.8", "2.0",  # DO mean = 2.0
                        "550", "550",  # air header pressure
                        "12.5",  # temperature
                        "0.5", "0.5",  # deni nitrate (MUST NOT dilute nitri nitrate!)
                        "5.0", "5.0", "5.0", "5.0",  # nitri nitrate = 5.0
                        "0.8",  # ammonium
                        "40.0", "20.0", "60.0", "30.0",  # per-blower mean(I_k*f_k) = (800+1800)/2 = 1300 A*Hz -> kW
                        "9999.0",  # operating hours (ignored)
                        "30.0", "30.0",  # valve opening
                        "999", "999", "999", "999",  # traps
                    ])

            dest_root = tmp_path / "data_root"
            out_csv = fetch_jena_wwtp(dest_root=dest_root, source_csv=raw_csv)
            self.assertTrue(out_csv.is_file())

            frame = load_jena_wwtp_tables(
                dataset_spec("jena_wwtp_hourly"),
                dest_root / "bioreactor" / "jena_wwtp_hourly",
            )
            r = frame.episode_rows("WWTP_JENA_MAIN")
            self.assertEqual(r.stop - r.start, 6)
            self.assertAlmostEqual(float(frame.columns["aeration_airflow"][r][0]), 3200.0, places=3)
            self.assertAlmostEqual(float(frame.columns["nitrate_n"][r][0]), 5.0, places=4)
            self.assertAlmostEqual(float(frame.columns["influent_flow"][r][0]), 600.0, places=3)
            self.assertAlmostEqual(
                float(frame.columns["blower_power_kw"][r][0]), 1300.0 * VFD_KW_PER_AMP_HZ, places=3
            )
            self.assertAlmostEqual(float(frame.columns["aeration_duty_cycle"][r][0]), 1.0, places=6)

            # Verify alignment with task probe delta & AERATION_ACTIVE_THRESHOLD_M3H
            bio_task = task_spec("bioreactor.jena.aeration@1")
            self.assertGreater(float(frame.columns["aeration_airflow"][r][0]), AERATION_ACTIVE_THRESHOLD_M3H)
            for probe in bio_task.probes:
                self.assertEqual(probe["column"], "aeration_airflow")
                self.assertAlmostEqual(float(probe["delta"]), 1000.0)

    def test_bioreactor_fast_override_flag_matches_reference_and_is_fast(self) -> None:
        rng = np.random.default_rng(42)
        steps = np.arange(10_000, 10_000 + 600, dtype=np.int64)
        airflow = np.clip(2800.0 + rng.normal(0.0, 900.0, 600), 100.0, 12000.0)
        ammonium = np.clip(0.5 + rng.exponential(0.4, 600), 0.0, 20.0)
        airflow[120] = np.nan
        ammonium[240] = np.nan

        fast = _compute_aeration_override_flag(steps, airflow, ammonium)
        ref = _reference_aeration_override_flag(steps, airflow, ammonium)
        np.testing.assert_array_equal(fast, ref)

        # Performance regression check: 9,000 hourly steps (~1 year) must complete well under 0.5s
        steps_yr = np.arange(10_000, 10_000 + 9_000, dtype=np.int64)
        air_yr = np.clip(2800.0 + rng.normal(0.0, 900.0, 9_000), 100.0, 12000.0)
        nh4_yr = np.clip(0.5 + rng.exponential(0.4, 9_000), 0.0, 20.0)
        t0 = time.perf_counter()
        flags_yr = _compute_aeration_override_flag(steps_yr, air_yr, nh4_yr)
        elapsed = time.perf_counter() - t0
        self.assertEqual(flags_yr.shape, (9_000,))
        self.assertLess(elapsed, 0.5, f"incremental override flag took {elapsed:.3f}s (expected < 0.5s)")

    def test_single_basin_air_volume_multiplies_by_four(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "single.csv"
            out = Path(tmp) / "out.csv"
            raw.write_text(
                "interval_start,do_mg_l,nh4_n,no3_n,air_volume\n"
                "2025-01-01 00:00:00+00:00,2.5,1.0,4.0,250.0\n",
                encoding="utf-8",
            )
            n = _convert_csv(raw, out)
            self.assertEqual(n, 1)
            with out.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertAlmostEqual(float(rows[0]["aeration_airflow"]), 1000.0, places=4)


# ---- 4. Greenhouse Compact Suite Registration ----


class TestGreenhouseCompactSuiteRegistration(_IsolatedCacheTestCase):
    def test_control_climate_compact_moved_to_greenhouse_suites(self) -> None:
        self.assertFalse(hasattr(domains_pkg, "EXTRA_SUITES"))
        suite_names = {p.name for p in greenhouse_pkg.SUITES}
        self.assertIn("control_climate_compact.toml", suite_names)
        compact = suite_spec("greenhouse.control.compact@1")
        check_suite(compact)
        self.assertEqual(len(compact.train), 4)
        self.assertEqual(len(compact.holdout), 2)


if __name__ == "__main__":
    unittest.main()
