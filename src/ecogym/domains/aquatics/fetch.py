"""Real public data downloader for the Aquatics domain pack (USGS OGC API & NEON EFI / NOAA GEFS).

Downloads authentic public environmental datasets into ``$ECOGYM_DATA_ROOT/aquatics/``:
* **USGS Continuous Hourly Rivers** (``usgs_river_hourly``): pulls continuous 15-minute / hourly
  water quality and discharge observations from the USGS Water Data OGC API
  (``https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items``), plus optional
  collocated hourly UTC surface meteorology from the public Open-Meteo ERA5 archive.
* **NEON EFI Freshwater Aquatics** (``neon_aquatics_daily``): pulls the official daily target
  archive ``aquatics-targets.csv.gz`` from NEON4Cast OSN object storage and optional NOAA GEFS
  v12 Stage-2 forecast shards, streaming and aggregating each 5-column OSN Parquet shard
  (``parameter, datetime, variable, prediction, family``) on the fly into compact daily
  ensemble-mean ``.csv.gz`` tables with explicit ``reference_datetime``, ``site_id``,
  ``datetime``, and derived ``wind_speed = hypot(eastward_wind, northward_wind)``.

This module NEVER generates synthetic or fabricated records; every file written comes directly
from a public scientific endpoint. Use ``--dry-run`` to inspect planned URLs and output paths.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ...data.catalog import data_root, dataset_spec
from ...data.frame import Frame
from .loader import (
    KELVIN_OFFSET,
    NEON_CHLA_SITES,
    NEON_SITE_METADATA,
    USGS_STATION_METADATA,
    USGS_STATIONS,
    load_neon_aquatics_panel,
    normalize_neon_site,
    normalize_usgs_site,
    parse_utc_datetime,
    read_parquet_row_groups,
)

USGS_OGC_CONTINUOUS_URL = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
NEON_EFI_TARGETS_URL = (
    "https://sdsc.osn.xsede.org/bio230014-bucket01/challenges/targets/"
    "project_id=neon4cast/duration=P1D/aquatics-targets.csv.gz"
)
NEON_GEFS_STAGE2_BASE_URL = (
    "https://sdsc.osn.xsede.org/bio230014-bucket01/neon4cast-drivers/noaa/gefs-v12/stage2"
)

DEFAULT_WEATHER_START_DATE = "2017-01-01"
DEFAULT_WEATHER_END_DATE = "2025-12-31"
DEFAULT_GEFS_START_DATE = "2020-09-25"
DEFAULT_GEFS_END_DATE = "2024-12-31"
DEFAULT_GEFS_MAX_HORIZON = 7

GEFS_COMPACT_COLUMNS: tuple[str, ...] = (
    "reference_datetime",
    "site_id",
    "datetime",
    "air_temperature",
    "precipitation",
    "solar_radiation",
    "wind_speed",
)

USGS_PARAMETER_CODES: dict[str, str] = {
    "00010": "water_temperature",
    "00300": "dissolved_oxygen",
    "00060": "discharge_cfs",
    "00065": "gage_height_ft",
    "00095": "specific_conductance",
    "00400": "ph",
    "63680": "turbidity_fnu",
}

_USER_AGENT = "EcologyRSI-DSH-AquaticsFetcher/1.0 (+https://github.com/ECNU-ICALK/EcologyRSI-DSH)"

# USGS OGC API data-quality qualifiers indicating corrupted, frozen, equipment-fault, or rejected readings.
_USGS_EXCLUDED_QUALIFIERS = frozenset({
    "ICE",
    "EQP",
    "DIS",
    "REJ",
    "MNT",
    "DRY",
    "BKW",
    "SSN",
    "FLG",
    "RAT",
    "FLD",
})
_USGS_EXCLUDED_APPROVAL = frozenset({"REJECTED", "DELETED", "INVALID"})


def _usgs_feature_is_valid(props: dict[str, Any]) -> bool:
    """Reject USGS OGC features flagged with ice/equipment/rejected qualifiers or sentinel values."""

    approval = str(props.get("approval_status") or "").strip().upper()
    if approval in _USGS_EXCLUDED_APPROVAL:
        return False
    raw_qual = props.get("qualifier")
    if raw_qual is None:
        raw_qual = props.get("qualifiers")
    if raw_qual is not None:
        parts = raw_qual if isinstance(raw_qual, (list, tuple)) else [raw_qual]
        tokens: set[str] = set()
        for part in parts:
            if part is None:
                continue
            for tok in re.split(r"[\s,;|/]+", str(part).strip().upper()):
                if tok:
                    tokens.add(tok)
        if tokens & _USGS_EXCLUDED_QUALIFIERS:
            return False
    val = props.get("value")
    try:
        fval = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return math.isfinite(fval) and abs(fval + 999999.0) > 1e-3


def _http_get_bytes(url: str, *, headers: dict[str, str] | None = None, timeout: float = 60.0) -> bytes:
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    raw = _http_get_bytes(url, headers=headers, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def build_usgs_ogc_url(
    site_id: str,
    parameter_code: str,
    start_date: str,
    end_date: str,
    *,
    limit: int = 10000,
) -> str:
    """Build an official USGS Water Data OGC API request URL for one station & parameter."""

    norm = normalize_usgs_site(site_id)
    site_no = norm.removeprefix("USGS_")
    params = urllib.parse.urlencode(
        {
            "f": "json",
            "monitoring_location_id": f"USGS-{site_no}",
            "parameter_code": parameter_code,
            "time": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
            "limit": int(limit),
        }
    )
    return f"{USGS_OGC_CONTINUOUS_URL}?{params}"


def build_open_meteo_url(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    *,
    hourly: bool = True,
) -> str:
    """Build an Open-Meteo ERA5 archive URL for collocated UTC meteorology."""

    query: dict[str, Any] = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    if hourly:
        query["hourly"] = "temperature_2m,precipitation,shortwave_radiation"
    else:
        query["daily"] = "temperature_2m_mean,precipitation_sum,shortwave_radiation_sum,wind_speed_10m_mean"
    return f"{OPEN_METEO_ARCHIVE_URL}?{urllib.parse.urlencode(query)}"


def build_neon_gefs_parquet_url(reference_date: str, site_id: str) -> str:
    """Build the public NEON4Cast OSN URL for one NOAA GEFS v12 Stage-2 forecast Parquet shard."""

    code = normalize_neon_site(site_id).removeprefix("NEON_")
    return (
        f"{NEON_GEFS_STAGE2_BASE_URL}/reference_datetime={reference_date}/"
        f"site_id={code}/part-0.parquet"
    )


def _iter_gefs_parquet_columns(raw_bytes: bytes) -> list[dict[str, list[Any]]]:
    """Read required columns from a NEON GEFS Stage-2 Parquet shard (pyarrow if installed, else pure Python)."""

    wanted = {"parameter", "datetime", "variable", "prediction"}
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        return [cols for cols, _ in read_parquet_row_groups(raw_bytes, columns=wanted)]

    pf = pq.ParquetFile(io.BytesIO(raw_bytes))
    available = [c for c in ("parameter", "datetime", "variable", "prediction") if c in pf.schema_arrow.names]
    out: list[dict[str, list[Any]]] = []
    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=available)
        out.append({col: tbl[col].to_pylist() for col in available})
    return out


def aggregate_neon_gefs_parquet_bytes(
    raw_bytes: bytes,
    *,
    reference_date: str,
    site_id: str,
    max_horizon: int = DEFAULT_GEFS_MAX_HORIZON,
) -> list[dict[str, str]]:
    """Aggregate one 5-column NOAA GEFS Stage-2 Parquet shard into compact daily ensemble-mean rows.

    Real NEON4Cast OSN Stage-2 shards contain ONLY ``(parameter, datetime, variable, prediction, family)``
    (omitting Hive partition keys ``reference_datetime`` and ``site_id``) and provide wind as
    ``eastward_wind`` / ``northward_wind`` rather than scalar ``wind_speed``. This function streams
    row groups, filters strictly to lead days ``1..max_horizon``, converts Kelvin -> degC and
    ``kg m-2 s-1`` -> ``mm/d``, computes per-hour/per-member ``wind_speed = hypot(u, v)``, and
    returns up to ``max_horizon`` compact daily ensemble-mean rows.
    """

    ref_day = date.fromisoformat(reference_date[:10])
    norm_site = normalize_neon_site(site_id)

    sums: dict[tuple[date, str], float] = defaultdict(float)
    counts: dict[tuple[date, str], int] = defaultdict(int)
    uv_pairs: dict[tuple[date, str, str], dict[str, float]] = defaultdict(dict)

    for rg_cols in _iter_gefs_parquet_columns(raw_bytes):
        dts = rg_cols.get("datetime") or []
        vars_col = rg_cols.get("variable") or []
        preds = rg_cols.get("prediction") or []
        params = rg_cols.get("parameter") or ([""] * len(dts))

        for raw_dt, raw_var, raw_val, raw_param in zip(dts, vars_col, preds, params, strict=False):
            if raw_dt is None or raw_var is None or raw_val is None:
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(val):
                continue

            dt = parse_utc_datetime(raw_dt)
            if dt is None:
                continue
            target_day = dt.date()
            horizon = (target_day - ref_day).days
            if horizon < 1 or horizon > max_horizon:
                continue

            var_name = str(raw_var).strip().lower()
            if var_name == "air_temperature":
                conv = val - KELVIN_OFFSET if val > 120.0 else val
                sums[(target_day, "air_temperature")] += conv
                counts[(target_day, "air_temperature")] += 1
            elif var_name == "precipitation_flux":
                sums[(target_day, "precipitation")] += max(0.0, val * 86400.0)
                counts[(target_day, "precipitation")] += 1
            elif var_name in ("precipitation", "precipitation_mm", "precipitation_mm_d"):
                sums[(target_day, "precipitation")] += max(0.0, val)
                counts[(target_day, "precipitation")] += 1
            elif var_name in ("surface_downwelling_shortwave_flux_in_air", "solar_radiation", "shortwave_radiation"):
                sums[(target_day, "solar_radiation")] += max(0.0, val)
                counts[(target_day, "solar_radiation")] += 1
            elif var_name in ("wind_speed", "windspeed"):
                sums[(target_day, "wind_speed")] += max(0.0, val)
                counts[(target_day, "wind_speed")] += 1
            elif var_name in ("eastward_wind", "u10", "ugrd", "wind_u"):
                uv_pairs[(target_day, dt.isoformat(), str(raw_param))]["u"] = val
            elif var_name in ("northward_wind", "v10", "vgrd", "wind_v"):
                uv_pairs[(target_day, dt.isoformat(), str(raw_param))]["v"] = val

    for (target_day, _, _), uv in uv_pairs.items():
        if "u" in uv and "v" in uv:
            sums[(target_day, "wind_speed")] += math.hypot(uv["u"], uv["v"])
            counts[(target_day, "wind_speed")] += 1

    rows: list[dict[str, str]] = []
    for h in range(1, max_horizon + 1):
        td = ref_day + timedelta(days=h)
        rec: dict[str, str] = {
            "reference_datetime": ref_day.isoformat(),
            "site_id": norm_site,
            "datetime": td.isoformat(),
            "air_temperature": "",
            "precipitation": "",
            "solar_radiation": "",
            "wind_speed": "",
        }
        any_val = False
        for col in ("air_temperature", "precipitation", "solar_radiation", "wind_speed"):
            cnt = counts.get((td, col), 0)
            if cnt > 0:
                rec[col] = f"{sums[(td, col)] / cnt:.4f}"
                any_val = True
        if any_val:
            rows.append(rec)
    return rows


def fetch_usgs_station(
    site_id: str,
    dest_dir: Path,
    *,
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    parameter_codes: Sequence[str] = ("00010", "00300", "00060", "00065", "00095", "00400", "63680"),
    include_weather: bool = True,
    api_key: str | None = None,
    dry_run: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download continuous USGS OGC API observations (and optional UTC meteorology) for one station."""

    norm_site = normalize_usgs_site(site_id)
    station_dir = dest_dir / norm_site
    wq_path = station_dir / "water_quality.csv"
    weather_path = station_dir / "weather.csv"
    urls = [build_usgs_ogc_url(norm_site, pcode, start_date, end_date) for pcode in parameter_codes]

    meta = USGS_STATION_METADATA.get(norm_site)
    weather_url = (
        build_open_meteo_url(float(meta["lat"]), float(meta["lon"]), start_date, end_date, hourly=True)
        if include_weather and meta is not None
        else None
    )

    if dry_run:
        return {
            "site": norm_site,
            "water_quality_path": str(wq_path),
            "weather_path": str(weather_path) if weather_url else None,
            "urls": urls,
            "weather_url": weather_url,
            "dry_run": True,
        }

    headers: dict[str, str] = {}
    key = api_key or os.environ.get("USGS_API_KEY")
    if key:
        headers["X-Api-Key"] = key

    rows_by_ts: dict[str, dict[str, str]] = defaultdict(dict)
    for pcode, initial_url in zip(parameter_codes, urls, strict=True):
        col_name = USGS_PARAMETER_CODES.get(pcode, pcode)
        # Bucket observations by time_series_id so secondary/backup sensors never overwrite the primary series.
        by_series: dict[str, dict[str, tuple[int, str]]] = defaultdict(dict)
        next_url: str | None = initial_url
        while next_url:
            payload = _http_get_json(next_url, headers=headers, timeout=timeout)
            for feature in payload.get("features") or ():
                props = feature.get("properties") or {}
                raw_ts = props.get("time") or props.get("datetime")
                val = props.get("value")
                if raw_ts is None or val is None or not _usgs_feature_is_valid(props):
                    continue
                dt = parse_utc_datetime(raw_ts)
                if dt is None:
                    continue
                iso_ts = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                ts_id = str(props.get("time_series_id") or props.get("statistic_id") or "primary")
                approval = str(props.get("approval_status") or "").strip().upper()
                priority = 2 if approval == "APPROVED" else (1 if approval == "PROVISIONAL" else 0)
                existing = by_series[ts_id].get(iso_ts)
                if existing is None or priority >= existing[0]:
                    by_series[ts_id][iso_ts] = (priority, str(val))
            next_url = None
            for link in payload.get("links") or ():
                if isinstance(link, dict) and link.get("rel") == "next" and link.get("href"):
                    next_url = str(link["href"])
                    break
        if by_series:
            # Select primary time series: most valid observations, tie-broken deterministically by series ID.
            primary_id = sorted(by_series, key=lambda sid: (-len(by_series[sid]), sid))[0]
            for iso_ts, (_prio, sval) in by_series[primary_id].items():
                rows_by_ts[iso_ts][col_name] = sval

    station_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["datetime", *[USGS_PARAMETER_CODES.get(c, c) for c in parameter_codes]]
    with wq_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ts in sorted(rows_by_ts):
            row = {"datetime": ts, **rows_by_ts[ts]}
            writer.writerow(row)

    weather_rows = 0
    if weather_url is not None:
        w_payload = _http_get_json(weather_url, timeout=timeout)
        hourly = w_payload.get("hourly") or {}
        times = hourly.get("time") or []
        temps = hourly.get("temperature_2m") or []
        precips = hourly.get("precipitation") or []
        rads = hourly.get("shortwave_radiation") or []
        with weather_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["datetime", "air_temperature", "precipitation", "solar_radiation"])
            for idx, ts in enumerate(times):
                t_val = temps[idx] if idx < len(temps) else ""
                p_val = precips[idx] if idx < len(precips) else ""
                r_val = rads[idx] if idx < len(rads) else ""
                writer.writerow([f"{ts}:00Z" if len(str(ts)) == 16 else ts, t_val, p_val, r_val])
                weather_rows += 1

    return {
        "site": norm_site,
        "water_quality_path": str(wq_path),
        "water_quality_rows": len(rows_by_ts),
        "weather_path": str(weather_path) if weather_url else None,
        "weather_rows": weather_rows,
        "dry_run": False,
    }


def fetch_usgs_dataset(
    *,
    root: Path | None = None,
    sites: Sequence[str] = USGS_STATIONS,
    start_date: str = "2023-01-01",
    end_date: str = "2024-12-31",
    include_weather: bool = True,
    api_key: str | None = None,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Download the verified USGS continuous hourly river dataset into ``$ECOGYM_DATA_ROOT``."""

    dest = (root or data_root()) / "aquatics" / "usgs_river_hourly"
    return [
        fetch_usgs_station(
            site,
            dest,
            start_date=start_date,
            end_date=end_date,
            include_weather=include_weather,
            api_key=api_key,
            dry_run=dry_run,
        )
        for site in sites
    ]


def derive_neon_target_date_range(
    source: Path | bytes,
    *,
    sites: Sequence[str] | None = None,
) -> tuple[str, str] | None:
    """Derive ``(earliest_date, latest_date)`` ISO dates from NEON ``aquatics-targets.csv(.gz)`` bytes or file."""

    if isinstance(source, Path):
        if not source.is_file():
            return None
        raw = source.read_bytes()
    else:
        raw = bytes(source)
    if not raw:
        return None

    try:
        text = (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode("utf-8-sig", errors="replace")
    except OSError:
        return None

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return None

    norm_fields = {str(k).strip().lower(): k for k in reader.fieldnames if k is not None}
    time_key = next((norm_fields[c] for c in ("datetime", "date", "time", "timestamp") if c in norm_fields), None)
    if time_key is None:
        return None
    site_key = next((norm_fields[c] for c in ("site_id", "site", "station", "episode") if c in norm_fields), None)
    wanted = {normalize_neon_site(s) for s in sites if s} if sites else None

    min_matched: date | None = None
    max_matched: date | None = None
    min_all: date | None = None
    max_all: date | None = None

    for row in reader:
        dt = parse_utc_datetime(row.get(time_key))
        if dt is None:
            continue
        day = dt.date()
        if min_all is None or day < min_all:
            min_all = day
        if max_all is None or day > max_all:
            max_all = day
        if wanted is not None and site_key is not None:
            raw_site = row.get(site_key)
            if raw_site and normalize_neon_site(str(raw_site)) in wanted:
                if min_matched is None or day < min_matched:
                    min_matched = day
                if max_matched is None or day > max_matched:
                    max_matched = day

    if min_matched is not None and max_matched is not None:
        return min_matched.isoformat(), max_matched.isoformat()
    if min_all is not None and max_all is not None:
        return min_all.isoformat(), max_all.isoformat()
    return None


def validate_neon_weather_nwp_coverage(
    root: Path | None = None,
    *,
    frame: Frame | None = None,
    sites: Sequence[str] | None = None,
    task_id: str = "aquatics.neon.lakes@1",
    min_weather_coverage: float = 0.2,
    min_nwp_coverage: float = 0.2,
    stages: Sequence[str] = ("calibration_fit", "calibration_uq", "model_selection"),
    raise_on_failure: bool = False,
) -> dict[str, Any]:
    """Validate observed weather and 3D ``nwp_*`` finite coverage across visible & scored NEON stages.

    Prevents silent temporal-mismatch regressions (0% weather/NWP coverage) from shipping unnoticed.
    Accepts either a loaded ``Frame`` or a directory ``root`` (either the dataset directory directly
    or ``ECOGYM_DATA_ROOT`` containing ``aquatics/neon_aquatics_daily``).
    """

    import numpy as np

    from ...protocol.origins import eligible_cells
    from ...protocol.partitions import ProtocolError, four_stage
    from ...protocol.views import open_stage
    from ...task.spec import task_spec, variant

    dspec = dataset_spec("neon_aquatics_daily")
    if frame is None:
        if root is None:
            neon_dir = data_root() / "aquatics" / "neon_aquatics_daily"
        else:
            cand = root / "aquatics" / "neon_aquatics_daily"
            neon_dir = cand if cand.is_dir() else root
        frame = load_neon_aquatics_panel(dspec, neon_dir)

    weather_cols = tuple(col.name for col in dspec.columns if col.role == "outside_weather" and col.max_horizon is None)
    nwp_cols = tuple(col.name for col in dspec.vintage_columns if col.role == "weather_forecast")

    available = set(frame.episode_ids)
    if sites is not None:
        target_sites = [normalize_neon_site(s) for s in sites if normalize_neon_site(s) in available]
    else:
        target_sites = [s for s in NEON_CHLA_SITES if s in available] or list(frame.episode_ids)

    opt_episodes = [ep for ep in frame.episode_ids if not dspec.is_external(ep)] or list(frame.episode_ids)
    try:
        base_task = task_spec(task_id)
    except KeyError:
        base_task = None

    def _window_cov(mask: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        present_mask = mask & frame.present
        eff = present_mask if np.any(present_mask) else mask
        rows = np.flatnonzero(eff)
        if rows.size == 0:
            return ({c: 0.0 for c in weather_cols}, {c: 0.0 for c in nwp_cols})
        w_cov: dict[str, float] = {}
        for col in weather_cols:
            arr = frame.columns.get(col)
            w_cov[col] = float(np.mean(np.isfinite(arr[rows]))) if arr is not None else 0.0
        n_cov: dict[str, float] = {}
        for vcol in nwp_cols:
            mat = frame.vintages.get(vcol)
            n_cov[vcol] = float(np.mean(np.isfinite(mat[rows]))) if mat is not None else 0.0
        return w_cov, n_cov

    site_reports: dict[str, dict[str, Any]] = {}
    failing_sites: list[str] = []
    all_w_mins: list[float] = []
    all_n_mins: list[float] = []

    for site in target_sites:
        stage_reports: dict[str, dict[str, Any]] = {}
        partitioned = False
        protocol_error: str | None = None
        if base_task is not None:
            try:
                site_task = variant(base_task, site)
                parts = four_stage(frame, site_task, opt_episodes if site in opt_episodes else [site])
                partitioned = True
                for st in stages:
                    st_mask = parts.mask(frame, st)
                    w_cov, n_cov = _window_cov(st_mask)
                    opened = open_stage(frame, parts, site_task, st)
                    cell_elig = eligible_cells(opened, site_task)
                    elig_n = int(np.count_nonzero(np.any(cell_elig, axis=0))) if cell_elig.shape[0] > 0 else 0
                    w_min = min(w_cov.values()) if w_cov else 0.0
                    n_min = min(n_cov.values()) if n_cov else 0.0
                    st_ok = w_min >= min_weather_coverage and n_min >= min_nwp_coverage
                    stage_reports[st] = {
                        "rows": int(np.count_nonzero(st_mask & frame.present)),
                        "eligible_origins": elig_n,
                        "eligible_cells": int(np.count_nonzero(cell_elig)),
                        "weather_coverage": {k: round(v, 4) for k, v in w_cov.items()},
                        "nwp_coverage": {k: round(v, 4) for k, v in n_cov.items()},
                        "min_weather_coverage": round(w_min, 4),
                        "min_nwp_coverage": round(n_min, 4),
                        "passed": st_ok,
                    }
            except (ProtocolError, KeyError, ValueError) as exc:
                partitioned = False
                protocol_error = str(exc)

        if not partitioned:
            ep_mask = frame.episode == frame.episode_code(site)
            w_cov, n_cov = _window_cov(ep_mask)
            w_min = min(w_cov.values()) if w_cov else 0.0
            n_min = min(n_cov.values()) if n_cov else 0.0
            # Never silently mask a ProtocolError into a passing unpartitioned report.
            stage_reports["all"] = {
                "rows": int(np.count_nonzero(ep_mask & frame.present)),
                "weather_coverage": {k: round(v, 4) for k, v in w_cov.items()},
                "nwp_coverage": {k: round(v, 4) for k, v in n_cov.items()},
                "min_weather_coverage": round(w_min, 4),
                "min_nwp_coverage": round(n_min, 4),
                "passed": (protocol_error is None) and w_min >= min_weather_coverage and n_min >= min_nwp_coverage,
                **({"protocol_error": protocol_error} if protocol_error is not None else {}),
            }

        site_w_min = min(r["min_weather_coverage"] for r in stage_reports.values())
        site_n_min = min(r["min_nwp_coverage"] for r in stage_reports.values())
        site_ok = (protocol_error is None) and all(r["passed"] for r in stage_reports.values())
        all_w_mins.append(site_w_min)
        all_n_mins.append(site_n_min)
        if not site_ok:
            failing_sites.append(site)
        site_reports[site] = {
            "partitioned": partitioned,
            **({"protocol_error": protocol_error} if protocol_error is not None else {}),
            "min_weather_coverage": site_w_min,
            "min_nwp_coverage": site_n_min,
            "passed": site_ok,
            "stages": stage_reports,
        }

    overall_passed = bool(site_reports) and not failing_sites
    report: dict[str, Any] = {
        "passed": overall_passed,
        "sites_checked": len(site_reports),
        "failing_sites": failing_sites,
        "min_weather_coverage_threshold": float(min_weather_coverage),
        "min_nwp_coverage_threshold": float(min_nwp_coverage),
        "min_weather_coverage_observed": min(all_w_mins) if all_w_mins else 0.0,
        "min_nwp_coverage_observed": min(all_n_mins) if all_n_mins else 0.0,
        "sites": site_reports,
    }
    if raise_on_failure and not overall_passed:
        details = ", ".join(
            f"{s}(weather={site_reports[s]['min_weather_coverage']:.2f},"
            f"nwp={site_reports[s]['min_nwp_coverage']:.2f})"
            for s in failing_sites
        )
        raise ValueError(
            f"NEON weather/NWP coverage check failed (thresholds weather>={min_weather_coverage:.2f}, "
            f"nwp>={min_nwp_coverage:.2f}): {details or 'no sites found'}"
        )
    return report


def fetch_neon_dataset(
    *,
    root: Path | None = None,
    sites: Sequence[str] = NEON_CHLA_SITES,
    include_weather: bool = False,
    include_gefs: bool = False,
    gefs_start_date: str | None = None,
    gefs_end_date: str | None = None,
    gefs_max_horizon: int = DEFAULT_GEFS_MAX_HORIZON,
    weather_start_date: str | None = None,
    weather_end_date: str | None = None,
    dry_run: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download real NEON EFI ``aquatics-targets.csv.gz`` and optional compact daily NOAA GEFS ``.csv.gz``.

    When ``include_weather=True`` and ``weather_start_date`` / ``weather_end_date`` are omitted,
    the Open-Meteo ERA5 window is automatically derived from the earliest/latest observation date
    present in ``aquatics-targets.csv.gz`` (falling back to ``DEFAULT_WEATHER_START_DATE`` =
    ``"2017-01-01"`` / ``DEFAULT_WEATHER_END_DATE`` = ``"2025-12-31"``).
    """

    dest = (root or data_root()) / "aquatics" / "neon_aquatics_daily"
    targets_path = dest / "aquatics-targets.csv.gz"
    norm_sites = [normalize_neon_site(s) for s in sites]

    gefs_dates: list[str] = []
    gefs_jobs_by_site: dict[str, list[tuple[str, str]]] = {}
    eff_gefs_start: str | None = None
    eff_gefs_end: str | None = None
    if include_gefs:
        eff_gefs_start = gefs_start_date or DEFAULT_GEFS_START_DATE
        eff_gefs_end = gefs_end_date or DEFAULT_GEFS_END_DATE
        cur = date.fromisoformat(eff_gefs_start)
        end = date.fromisoformat(eff_gefs_end)
        while cur <= end:
            gefs_dates.append(cur.isoformat())
            cur += timedelta(days=1)
        for site in norm_sites:
            gefs_jobs_by_site[site] = [(ds, build_neon_gefs_parquet_url(ds, site)) for ds in gefs_dates]

    def _build_weather_jobs(w_start: str, w_end: str) -> list[tuple[str, str, str]]:
        jobs: list[tuple[str, str, str]] = []
        if include_weather:
            for site in norm_sites:
                meta = NEON_SITE_METADATA.get(site)
                if meta is not None:
                    url = build_open_meteo_url(
                        float(meta["lat"]), float(meta["lon"]), w_start, w_end, hourly=False
                    )
                    jobs.append((site, url, str(dest / "weather.csv")))
        return jobs

    if dry_run:
        derived_range = (
            derive_neon_target_date_range(targets_path, sites=norm_sites)
            if include_weather and (weather_start_date is None or weather_end_date is None) and targets_path.is_file()
            else None
        )
        eff_weather_start = (
            weather_start_date
            or (derived_range[0] if derived_range is not None else None)
            or DEFAULT_WEATHER_START_DATE
        )
        eff_weather_end = (
            weather_end_date
            or (derived_range[1] if derived_range is not None else None)
            or DEFAULT_WEATHER_END_DATE
        )
        if eff_weather_start > eff_weather_end:
            eff_weather_end = eff_weather_start
        weather_jobs = _build_weather_jobs(eff_weather_start, eff_weather_end)
        sample_urls = [u for jobs in gefs_jobs_by_site.values() for _, u in jobs][:3]
        return {
            "targets_url": NEON_EFI_TARGETS_URL,
            "targets_path": str(targets_path),
            "gefs_date_range": [eff_gefs_start, eff_gefs_end] if include_gefs else None,
            "gefs_shards_planned": sum(len(jobs) for jobs in gefs_jobs_by_site.values()),
            "gefs_output_paths": [str(dest / "gefs" / f"{site}.csv.gz") for site in gefs_jobs_by_site],
            "gefs_sample_urls": sample_urls,
            "weather_date_range": [eff_weather_start, eff_weather_end] if include_weather else None,
            "weather_sites_planned": [s for s, _, _ in weather_jobs],
            "weather_sample_urls": [u for _, u, _ in weather_jobs][:3],
            "dry_run": True,
        }

    dest.mkdir(parents=True, exist_ok=True)
    raw_targets = _http_get_bytes(NEON_EFI_TARGETS_URL, timeout=timeout)
    targets_path.write_bytes(raw_targets)

    derived_range = (
        derive_neon_target_date_range(raw_targets, sites=norm_sites)
        if include_weather and (weather_start_date is None or weather_end_date is None)
        else None
    )
    eff_weather_start = (
        weather_start_date
        or (derived_range[0] if derived_range is not None else None)
        or DEFAULT_WEATHER_START_DATE
    )
    eff_weather_end = (
        weather_end_date
        or (derived_range[1] if derived_range is not None else None)
        or DEFAULT_WEATHER_END_DATE
    )
    if eff_weather_start > eff_weather_end:
        eff_weather_end = eff_weather_start
    weather_jobs = _build_weather_jobs(eff_weather_start, eff_weather_end)

    gefs_downloaded = 0
    gefs_rows_written = 0
    gefs_failed: list[str] = []
    gefs_output_paths: list[str] = []
    if gefs_jobs_by_site:
        gefs_dir = dest / "gefs"
        gefs_dir.mkdir(parents=True, exist_ok=True)
        for site, jobs in gefs_jobs_by_site.items():
            out_gz = gefs_dir / f"{site}.csv.gz"
            tmp_gz = gefs_dir / f".{site}.csv.gz.part"
            site_rows = 0
            with gzip.open(tmp_gz, mode="wt", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(GEFS_COMPACT_COLUMNS))
                writer.writeheader()
                for ref_date, url in jobs:
                    try:
                        raw_pq = _http_get_bytes(url, timeout=timeout)
                        agg_rows = aggregate_neon_gefs_parquet_bytes(
                            raw_pq,
                            reference_date=ref_date,
                            site_id=site,
                            max_horizon=gefs_max_horizon,
                        )
                        writer.writerows(agg_rows)
                        site_rows += len(agg_rows)
                        gefs_downloaded += 1
                    except (OSError, ValueError):
                        gefs_failed.append(url)
            if site_rows > 0:
                tmp_gz.replace(out_gz)
                gefs_output_paths.append(str(out_gz))
                gefs_rows_written += site_rows
            elif tmp_gz.exists():
                tmp_gz.unlink()

    weather_rows = 0
    if weather_jobs:
        weather_path = dest / "weather.csv"
        with weather_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["datetime", "site_id", "air_temperature", "precipitation", "solar_radiation", "wind_speed"]
            )
            for site, url, _ in weather_jobs:
                payload = _http_get_json(url, timeout=timeout)
                daily = payload.get("daily") or {}
                times = daily.get("time") or []
                temps = daily.get("temperature_2m_mean") or []
                precips = daily.get("precipitation_sum") or []
                rad_mj = daily.get("shortwave_radiation_sum") or []
                winds = daily.get("wind_speed_10m_mean") or []
                for idx, ds in enumerate(times):
                    t_val = temps[idx] if idx < len(temps) else ""
                    p_val = precips[idx] if idx < len(precips) else ""
                    # Open-Meteo daily shortwave_radiation_sum is MJ/m^2/day -> daily mean W/m^2 = MJ * 1e6 / 86400
                    r_raw = rad_mj[idx] if idx < len(rad_mj) else None
                    r_val = f"{float(r_raw) * 1e6 / 86400.0:.3f}" if r_raw is not None else ""
                    w_val = winds[idx] if idx < len(winds) else ""
                    writer.writerow([ds, site, t_val, p_val, r_val, w_val])
                    weather_rows += 1

    coverage_report: dict[str, Any] | None = None
    if include_weather or include_gefs:
        try:
            coverage_report = validate_neon_weather_nwp_coverage(
                dest,
                sites=norm_sites,
                raise_on_failure=False,
            )
        except (FileNotFoundError, ValueError, KeyError):
            coverage_report = None

    return {
        "targets_path": str(targets_path),
        "targets_bytes": len(raw_targets),
        "gefs_date_range": [eff_gefs_start, eff_gefs_end] if include_gefs else None,
        "gefs_downloaded": gefs_downloaded,
        "gefs_rows_written": gefs_rows_written,
        "gefs_output_paths": gefs_output_paths,
        "gefs_failed": len(gefs_failed),
        "weather_date_range": [eff_weather_start, eff_weather_end] if include_weather else None,
        "weather_rows": weather_rows,
        "coverage_report": coverage_report,
        "dry_run": False,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download real public USGS hourly river and NEON EFI aquatics datasets into $ECOGYM_DATA_ROOT."
    )
    parser.add_argument("--dataset", choices=("usgs", "neon", "all"), default="all")
    parser.add_argument("--root", "--dest", dest="root", type=Path, default=None, help="override ECOGYM_DATA_ROOT")
    parser.add_argument("--sites", type=str, default="", help="comma-separated USGS_* or NEON_* site IDs")
    parser.add_argument("--start-date", type=str, default="2023-01-01", help="start date YYYY-MM-DD (USGS)")
    parser.add_argument("--end-date", type=str, default="2024-12-31", help="end date YYYY-MM-DD (USGS)")
    parser.add_argument("--no-weather", action="store_true", help="skip Open-Meteo collocated weather download")
    parser.add_argument(
        "--include-gefs",
        action="store_true",
        help=(
            "also download & stream-aggregate NEON4Cast NOAA GEFS Stage-2 shards into compact daily .csv.gz "
            f"(default range: {DEFAULT_GEFS_START_DATE}..{DEFAULT_GEFS_END_DATE})"
        ),
    )
    parser.add_argument(
        "--gefs-start",
        type=str,
        default=None,
        help=f"GEFS issue start date YYYY-MM-DD (default with --include-gefs: {DEFAULT_GEFS_START_DATE})",
    )
    parser.add_argument(
        "--gefs-end",
        type=str,
        default=None,
        help=f"GEFS issue end date YYYY-MM-DD (default with --include-gefs: {DEFAULT_GEFS_END_DATE})",
    )
    parser.add_argument(
        "--weather-start",
        type=str,
        default=None,
        help=(
            "NEON Open-Meteo start date YYYY-MM-DD "
            f"(default: auto-derived from targets, fallback {DEFAULT_WEATHER_START_DATE})"
        ),
    )
    parser.add_argument(
        "--weather-end",
        type=str,
        default=None,
        help=(
            "NEON Open-Meteo end date YYYY-MM-DD "
            f"(default: auto-derived from targets, fallback {DEFAULT_WEATHER_END_DATE})"
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print planned URLs and output paths without downloading"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    site_list = [s.strip() for s in args.sites.split(",") if s.strip()]
    summary: dict[str, Any] = {}
    if args.dataset in ("usgs", "all"):
        usgs_sites = site_list or list(USGS_STATIONS)
        summary["usgs_river_hourly"] = fetch_usgs_dataset(
            root=args.root,
            sites=usgs_sites,
            start_date=args.start_date,
            end_date=args.end_date,
            include_weather=not args.no_weather,
            dry_run=args.dry_run,
        )
    if args.dataset in ("neon", "all"):
        neon_sites = site_list or list(NEON_CHLA_SITES)
        summary["neon_aquatics_daily"] = fetch_neon_dataset(
            root=args.root,
            sites=neon_sites,
            include_weather=not args.no_weather,
            include_gefs=args.include_gefs,
            gefs_start_date=args.gefs_start,
            gefs_end_date=args.gefs_end,
            weather_start_date=args.weather_start,
            weather_end_date=args.weather_end,
            dry_run=args.dry_run,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "DEFAULT_GEFS_END_DATE",
    "DEFAULT_GEFS_MAX_HORIZON",
    "DEFAULT_GEFS_START_DATE",
    "DEFAULT_WEATHER_END_DATE",
    "DEFAULT_WEATHER_START_DATE",
    "GEFS_COMPACT_COLUMNS",
    "NEON_EFI_TARGETS_URL",
    "NEON_GEFS_STAGE2_BASE_URL",
    "OPEN_METEO_ARCHIVE_URL",
    "USGS_OGC_CONTINUOUS_URL",
    "USGS_PARAMETER_CODES",
    "aggregate_neon_gefs_parquet_bytes",
    "build_neon_gefs_parquet_url",
    "build_open_meteo_url",
    "build_usgs_ogc_url",
    "derive_neon_target_date_range",
    "fetch_neon_dataset",
    "fetch_usgs_dataset",
    "fetch_usgs_station",
    "main",
    "validate_neon_weather_nwp_coverage",
]

if __name__ == "__main__":
    raise SystemExit(main())
