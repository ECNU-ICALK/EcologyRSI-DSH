"""Aquatics domain loaders: USGS continuous hourly rivers and NEON EFI daily freshwater aquatics.

Registers two loaders:
* ``usgs_hourly_tables``: reads 15-minute or hourly USGS river water quality and discharge
  tables (per-station ``*/water_quality.csv`` plus optional ``weather.csv``, ``dam_release.csv``,
  and real NWP forecast files), performs strict UTC timestamp alignment (zero DST jump bugs),
  pre-aggregation sentinel/bounds cleaning, ``log1p_discharge`` transform, Benson-Krause Henry's
  law DO saturation, deterministic ``doy_sin``/``doy_cos``, evaluation-only ``storm_flow_flag``
  audit markers, and 3D ``Frame.vintages`` ``(N, 24)`` NWP forecasts.
* ``neon_aquatics_panel``: reads real NEON EFI ``aquatics-targets.csv.gz`` (long or wide format,
  or per-site CSVs), preserves the verified ecological rule that ``chlorophyll_a`` is monitored
  ONLY at NEON's 7 lakes + 3 non-wadeable rivers (never fabricating ``chla`` for wadeable streams
  such as ``NEON_POSE``), and loads real NOAA GEFS 3D forecast ``vintages`` ``(N, 7)`` from
  Parquet or CSV/CSV.GZ files keyed by ``(issue_time, horizon)`` (with automatic Kelvin -> degC
  and ``kg m-2 s-1`` -> ``mm/d`` unit normalization and synoptic-bounded fallback when only
  observed daily meteorology is present).
"""

from __future__ import annotations

import bisect
import csv
import gzip
import math
import re
import struct
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from ...data.frame import Frame
from ...data.loaders import register_loader
from ...data.spec import ColumnSpec, DatasetSpec
from .._loader_utils import sorted_quantile as _sorted_quantile
from .._nwp_utils import make_horizon_gatherer, synoptic_error_matrix
from .._nwp_utils import sigmoid as _sigmoid

_EPOCH_UTC = datetime(1899, 12, 30, tzinfo=UTC)
_NORMALIZE = re.compile(r"[^a-z0-9]+")
_MISSING_TOKENS = frozenset(
    {
        "",
        "nan",
        "na",
        "n/a",
        "none",
        "null",
        "ice",
        "eqp",
        "ssn",
        "bkw",
        "rat",
        "dis",
        "fld",
        "dry",
        "m",
        "***",
        "-999999",
        "-999999.0",
    }
)

CFS_TO_CMS = 0.028316846592
FT_TO_M = 0.3048
IN_TO_MM = 25.4
KELVIN_OFFSET = 273.15

# Ten geographically diverse, low-ice US USGS continuous river water-quality + discharge stations.
# Prefixed with ``USGS_`` to prevent bare-number collisions and keep forbidden_terms clean.
USGS_STATION_METADATA: dict[str, dict[str, Any]] = {
    "USGS_01463500": {
        "site_no": "01463500",
        "name": "Delaware River at Trenton, NJ",
        "state": "NJ",
        "lat": 40.2217,
        "lon": -74.7781,
        "altitude_m": 3.0,
        "region": "mid_atlantic",
    },
    "USGS_01646500": {
        "site_no": "01646500",
        "name": "Potomac River near Washington, DC Little Falls Pump Sta",
        "state": "MD",
        "lat": 38.9498,
        "lon": -77.1276,
        "altitude_m": 12.0,
        "region": "mid_atlantic",
    },
    "USGS_02110500": {
        "site_no": "02110500",
        "name": "Waccamaw River near Longs, SC",
        "state": "SC",
        "lat": 33.9127,
        "lon": -78.7150,
        "altitude_m": 3.0,
        "region": "southeast_coastal_plain",
    },
    "USGS_02301500": {
        "site_no": "02301500",
        "name": "Alafia River at Lithia, FL",
        "state": "FL",
        "lat": 27.8722,
        "lon": -82.2112,
        "altitude_m": 7.0,
        "region": "subtropical_florida",
    },
    "USGS_02336300": {
        "site_no": "02336300",
        "name": "Peachtree Creek at Atlanta, GA",
        "state": "GA",
        "lat": 33.8203,
        "lon": -84.4078,
        "altitude_m": 240.0,
        "region": "urban_piedmont",
    },
    "USGS_03378500": {
        "site_no": "03378500",
        "name": "Wabash River at New Harmony, IN",
        "state": "IN",
        "lat": 38.1309,
        "lon": -87.9414,
        "altitude_m": 108.0,
        "region": "ohio_valley",
    },
    "USGS_08062500": {
        "site_no": "08062500",
        "name": "Trinity River near Rosser, TX",
        "state": "TX",
        "lat": 32.4265,
        "lon": -96.4630,
        "altitude_m": 96.0,
        "region": "gulf_coast",
    },
    "USGS_11447650": {
        "site_no": "11447650",
        "name": "Sacramento River at Freeport, CA",
        "state": "CA",
        "lat": 38.4560,
        "lon": -121.5013,
        "altitude_m": 1.0,
        "region": "mediterranean_west",
    },
    "USGS_06934500": {
        "site_no": "06934500",
        "name": "Missouri River at Hermann, MO",
        "state": "MO",
        "lat": 38.7098,
        "lon": -91.4385,
        "altitude_m": 147.0,
        "region": "continental_mainstem",
    },
    "USGS_14211720": {
        "site_no": "14211720",
        "name": "Willamette River at Portland, OR",
        "state": "OR",
        "lat": 45.5175,
        "lon": -122.6692,
        "altitude_m": 1.0,
        "region": "pacific_northwest",
    },
}
USGS_STATIONS: tuple[str, ...] = tuple(USGS_STATION_METADATA)

# Verified NEON EFI chlorophyll_a monitoring network: strictly 7 lakes + 3 non-wadeable rivers.
# Wadeable streams (e.g. POSE, ARIK, HOPB, KING, SYCA) DO NOT monitor chlorophyll_a in NEON EFI!
NEON_CHLA_SITES: tuple[str, ...] = (
    "NEON_BARC",
    "NEON_SUGG",
    "NEON_BLWA",
    "NEON_FLNT",
    "NEON_TOMB",
    "NEON_CRAM",
    "NEON_LIRO",
    "NEON_PRPO",
    "NEON_PRLA",
    "NEON_TOOK",
)
NEON_SITE_METADATA: dict[str, dict[str, Any]] = {
    "NEON_BARC": {
        "code": "BARC",
        "name": "Lake Barco, FL",
        "type": "lake",
        "lat": 29.6760,
        "lon": -82.0084,
        "altitude_m": 27.0,
    },
    "NEON_SUGG": {
        "code": "SUGG",
        "name": "Lake Suggs, FL",
        "type": "lake",
        "lat": 29.6878,
        "lon": -82.0177,
        "altitude_m": 28.0,
    },
    "NEON_BLWA": {
        "code": "BLWA",
        "name": "Black Warrior River, AL",
        "type": "non_wadeable_river",
        "lat": 32.5415,
        "lon": -87.7982,
        "altitude_m": 22.0,
    },
    "NEON_FLNT": {
        "code": "FLNT",
        "name": "Flint River, GA",
        "type": "non_wadeable_river",
        "lat": 31.1854,
        "lon": -84.4374,
        "altitude_m": 30.0,
    },
    "NEON_TOMB": {
        "code": "TOMB",
        "name": "Lower Tombigbee River, AL",
        "type": "non_wadeable_river",
        "lat": 31.8534,
        "lon": -88.1589,
        "altitude_m": 20.0,
    },
    "NEON_CRAM": {
        "code": "CRAM",
        "name": "Crampton Lake, WI",
        "type": "lake",
        "lat": 46.2097,
        "lon": -89.4737,
        "altitude_m": 512.0,
    },
    "NEON_LIRO": {
        "code": "LIRO",
        "name": "Little Rock Lake, WI",
        "type": "lake",
        "lat": 45.9983,
        "lon": -89.7048,
        "altitude_m": 496.0,
    },
    "NEON_PRPO": {
        "code": "PRPO",
        "name": "Prairie Pothole, ND",
        "type": "lake",
        "lat": 47.1298,
        "lon": -99.2531,
        "altitude_m": 576.0,
    },
    "NEON_PRLA": {
        "code": "PRLA",
        "name": "Prairie Lake, ND",
        "type": "lake",
        "lat": 47.1591,
        "lon": -99.1139,
        "altitude_m": 562.0,
    },
    "NEON_TOOK": {
        "code": "TOOK",
        "name": "Toolik Lake, AK",
        "type": "lake",
        "lat": 68.6307,
        "lon": -149.6106,
        "altitude_m": 720.0,
    },
}


def site_altitude_m(episode_id: str) -> float:
    """Return site elevation in meters above sea level (0.0 fallback for unknown sites)."""

    meta = NEON_SITE_METADATA.get(episode_id) or USGS_STATION_METADATA.get(episode_id)
    if meta is None:
        return 0.0
    val = meta.get("altitude_m", 0.0)
    return float(val) if isinstance(val, (int, float)) and math.isfinite(float(val)) else 0.0


def site_lat_lon(episode_id: str) -> tuple[float, float] | None:
    """Return ``(lat_deg, lon_deg)`` for a known USGS/NEON station, or None."""

    meta = NEON_SITE_METADATA.get(episode_id) or USGS_STATION_METADATA.get(episode_id)
    if meta is None:
        return None
    lat, lon = meta.get("lat"), meta.get("lon")
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        return float(lat), float(lon)
    return None

_CYCLE_MEMORY = 10


# ---- Aquatic physics helpers -------------------------------------------------


def do_saturation_mg_l(temp_c: np.ndarray | float, *, altitude_m: np.ndarray | float = 0.0) -> np.ndarray:
    """Freshwater dissolved oxygen saturation concentration ``C*(T)`` in mg/L (Benson & Krause 1980).

    Standard APHA / USGS freshwater Henry's law equilibrium formulation at 1 atm sea-level
    pressure with barometric altitude correction ``exp(-altitude_m / 8434.5)``. Supports scalar
    or array ``altitude_m``. Non-finite temperatures yield NaN.
    Benchmark values at 0 m: 0 degC -> 14.62 mg/L, 10 degC -> 11.29 mg/L, 20 degC -> 9.09 mg/L,
    25 degC -> 8.26 mg/L, 30 degC -> 7.56 mg/L.
    """

    arr = np.asarray(temp_c, dtype=np.float64)
    fin = np.isfinite(arr)
    safe_c = np.where(fin, np.clip(arr, -2.0, 50.0), 20.0)
    tk = safe_c + KELVIN_OFFSET
    ln_c = (
        -139.34411
        + 1.575701e5 / tk
        - 6.642308e7 / (tk * tk)
        + 1.243800e10 / (tk * tk * tk)
        - 8.621949e11 / (tk * tk * tk * tk)
    )
    alt = np.asarray(altitude_m, dtype=np.float64)
    alt_safe = np.where(np.isfinite(alt), np.maximum(0.0, alt), 0.0)
    pressure_factor = np.exp(-alt_safe / 8434.5)
    sat = np.exp(ln_c) * pressure_factor
    return np.where(fin, sat, np.nan)


def do_percent_saturation(
    do_mg_l: np.ndarray,
    temp_c: np.ndarray,
    *,
    altitude_m: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Dissolved oxygen percent saturation ``100 * DO / DO_sat(T, altitude_m)``."""

    do_arr = np.asarray(do_mg_l, dtype=np.float64)
    sat = do_saturation_mg_l(temp_c, altitude_m=altitude_m)
    ok = np.isfinite(do_arr) & np.isfinite(sat) & (sat > 1e-6)
    out = np.full(np.broadcast_shapes(do_arr.shape, sat.shape), np.nan, dtype=np.float64)
    safe_sat = np.where(ok, sat, 1.0)
    return np.where(ok, 100.0 * do_arr / safe_sat, out)


def clear_sky_radiation_utc(
    steps: np.ndarray,
    lat_deg: float,
    lon_deg: float,
    *,
    steps_per_day: int,
) -> np.ndarray:
    """Astronomical Haurwitz clear-sky global horizontal irradiance (W/m^2) on UTC integer steps.

    For hourly steps (``steps_per_day >= 24``), averages over 4 15-min substeps within the UTC hour;
    for daily steps (``steps_per_day == 1``), averages over 24 hourly substeps across the UTC day.
    """

    steps_arr = np.asarray(steps, dtype=np.int64)
    out = np.zeros(steps_arr.shape[0], dtype=np.float64)
    if steps_arr.size == 0:
        return out

    lat_rad = math.radians(lat_deg)
    sin_lat = math.sin(lat_rad)
    cos_lat = math.cos(lat_rad)
    step_sec = 86400 // int(steps_per_day)
    substeps = 4 if steps_per_day >= 24 else 24
    sub_sec = float(step_sec) / float(substeps)
    offsets_hr = tuple((i + 0.5) * sub_sec / 3600.0 for i in range(substeps))

    for idx, st in enumerate(steps_arr):
        base_utc = _EPOCH_UTC + timedelta(seconds=int(st) * step_sec)
        total = 0.0
        for dh in offsets_hr:
            dt_utc = base_utc + timedelta(hours=dh)
            doy = dt_utc.timetuple().tm_yday
            utc_hr = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
            gamma = 2.0 * math.pi * (doy - 1.0 + (utc_hr - 12.0) / 24.0) / 365.0
            cos_g = math.cos(gamma)
            sin_g = math.sin(gamma)
            cos_2g = math.cos(2.0 * gamma)
            sin_2g = math.sin(2.0 * gamma)
            cos_3g = math.cos(3.0 * gamma)
            sin_3g = math.sin(3.0 * gamma)
            decl = (
                0.006918
                - 0.399912 * cos_g
                + 0.070257 * sin_g
                - 0.006758 * cos_2g
                + 0.000907 * sin_2g
                - 0.002697 * cos_3g
                + 0.001480 * sin_3g
            )
            eot_min = 229.18 * (
                0.000075
                + 0.001868 * cos_g
                - 0.032077 * sin_g
                - 0.014615 * cos_2g
                - 0.040849 * sin_2g
            )
            solar_time = utc_hr + lon_deg / 15.0 + eot_min / 60.0
            hour_angle = math.radians(15.0 * (solar_time - 12.0))
            cos_z = sin_lat * math.sin(decl) + cos_lat * math.cos(decl) * math.cos(hour_angle)
            if cos_z > 0.0:
                total += 1160.0 * cos_z * math.exp(-0.057 / max(cos_z, 1e-4))
        mean_ghi = total / substeps
        out[idx] = 0.0 if mean_ghi <= 1e-3 else mean_ghi
    return out


# ---- Parsing & UTC alignment helpers -----------------------------------------


def _norm(name: str) -> str:
    return _NORMALIZE.sub("_", name.strip().lower().lstrip("%")).strip("_")


def _number(text: Any) -> float | None:
    if text is None:
        return None
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        val = float(text)
        return val if math.isfinite(val) and abs(val + 999999.0) > 1e-3 else None
    stripped = str(text).strip()
    if not stripped or stripped.casefold() in _MISSING_TOKENS:
        return None
    try:
        val = float(stripped)
    except ValueError:
        return None
    if not math.isfinite(val) or abs(val + 999999.0) <= 1e-3:
        return None
    return val


def parse_utc_datetime(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp, date string, datetime, or serial day into strict UTC."""

    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            return None
        return _EPOCH_UTC + timedelta(days=float(value))
    text = str(value).strip()
    if not text or text.casefold() in _MISSING_TOKENS:
        return None
    num = _number(text)
    if num is not None and abs(num) < 1e6:
        return _EPOCH_UTC + timedelta(days=num)
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso)
        return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%m/%d/%Y %H:%M", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def utc_to_step(dt_utc: datetime, steps_per_day: int) -> int:
    """Convert a UTC datetime into an exact integer EcoGym step index (zero DST drift)."""

    dt = dt_utc.astimezone(UTC) if dt_utc.tzinfo is not None else dt_utc.replace(tzinfo=UTC)
    delta_seconds = round((dt - _EPOCH_UTC).total_seconds())
    step_seconds = 86400 // int(steps_per_day)
    return delta_seconds // step_seconds


def step_to_utc(step: int, steps_per_day: int) -> datetime:
    """Convert an integer EcoGym step index back into a UTC datetime."""

    step_seconds = 86400 // int(steps_per_day)
    return _EPOCH_UTC + timedelta(seconds=int(step) * step_seconds)


def calendar_doy_features(steps: np.ndarray, steps_per_day: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic UTC annual-cycle features ``(doy_sin, doy_cos)`` for integer steps."""

    steps_arr = np.asarray(steps, dtype=np.int64)
    n = steps_arr.shape[0]
    doy_sin = np.empty(n, dtype=np.float64)
    doy_cos = np.empty(n, dtype=np.float64)
    two_pi_over_year = 2.0 * math.pi / 365.25
    for idx, st in enumerate(steps_arr):
        dt = step_to_utc(int(st), steps_per_day)
        doy = float(dt.timetuple().tm_yday - 1) + (dt.hour + dt.minute / 60.0) / 24.0
        angle = two_pi_over_year * doy
        doy_sin[idx] = math.sin(angle)
        doy_cos[idx] = math.cos(angle)
    return doy_sin, doy_cos


def normalize_neon_site(site_id: str) -> str:
    """Normalize a NEON site code (e.g. ``BARC`` or ``NEON_BARC``) to ``NEON_<CODE>``."""

    raw = site_id.strip().upper()
    if not raw:
        return ""
    if raw.startswith("NEON_"):
        return raw
    return f"NEON_{raw}"


def normalize_usgs_site(site_id: str) -> str:
    """Normalize a USGS gauge identifier (e.g. ``01463500`` or ``USGS-01463500``) to ``USGS_<ID>``."""

    raw = site_id.strip().upper().replace("-", "_")
    if not raw:
        return ""
    if raw.startswith("USGS_"):
        return raw
    return f"USGS_{raw}"


# ---- Evaluation-only audit strata markers ------------------------------------


_STORM_AUDIT_MIN_HISTORY = 48
_EVENT_CHLA_MIN_HISTORY = 5


def compute_storm_flow_flag(log1p_discharge: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Strictly causal hourly storm-flow vs baseflow audit marker (``1.0`` storm, ``0.0`` baseflow).

    Flags either a rapid 24-hour rising-limb discharge surge
    (``log1p_q(t) - min_{s in [t-24, t]} log1p_q(s) >= 0.35``) or a sustained high-flow
    regime exceeding the causal expanding 85th percentile of past finite discharge
    (after ``_STORM_AUDIT_MIN_HISTORY`` finite observations with past range ``> 0.1``).
    """

    q = np.asarray(log1p_discharge, dtype=np.float64)
    st = np.asarray(steps, dtype=np.int64)
    n = q.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    fin = np.isfinite(q)
    if not np.any(fin):
        return out

    past_q: list[float] = []
    left = 0
    for idx in range(n):
        if not fin[idx]:
            continue
        q_i = float(q[idx])
        cur_step = int(st[idx])
        while left < idx and int(st[left]) < cur_step - 24:
            left += 1
        window = q[left : idx + 1]
        win_fin = window[np.isfinite(window)]
        surge = float(q_i - float(np.min(win_fin))) if win_fin.size > 0 else 0.0
        high_thresh = (
            _sorted_quantile(past_q, 0.85)
            if len(past_q) >= _STORM_AUDIT_MIN_HISTORY and (past_q[-1] - past_q[0]) > 0.1
            else float("inf")
        )
        is_storm = (surge >= 0.35) or (q_i >= high_thresh)
        out[idx] = 1.0 if is_storm else 0.0
        bisect.insort(past_q, q_i)
    return out


def compute_aquatic_event_flag(
    water_temp: np.ndarray,
    dissolved_oxygen: np.ndarray,
    chlorophyll_a: np.ndarray | None = None,
    steps: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal daily aquatic event audit marker (thermal jump, hypoxia/DO swing, or bloom).

    Uses a causal expanding 85th percentile for chlorophyll blooms and, when ``steps`` is
    provided, requires strictly consecutive daily steps (``steps[idx] - steps[idx - 1] == 1``)
    before firing day-to-day temperature or dissolved-oxygen jump flags.
    """

    t = np.asarray(water_temp, dtype=np.float64)
    do = np.asarray(dissolved_oxygen, dtype=np.float64)
    n = t.shape[0]
    st = np.asarray(steps, dtype=np.int64) if steps is not None else None
    if st is not None and st.shape[0] != n:
        raise ValueError(f"steps length {st.shape[0]} does not match water_temp length {n}")
    out = np.full(n, np.nan, dtype=np.float64)
    chla = np.asarray(chlorophyll_a, dtype=np.float64) if chlorophyll_a is not None else None

    past_chla: list[float] = []
    for idx in range(n):
        t_ok = bool(np.isfinite(t[idx]))
        do_ok = bool(np.isfinite(do[idx]))
        chla_val = float(chla[idx]) if (chla is not None and np.isfinite(chla[idx])) else None
        if t_ok or do_ok:
            is_consecutive = idx > 0 and (st is None or int(st[idx] - st[idx - 1]) == 1)
            chla_thresh = (
                max(15.0, _sorted_quantile(past_chla, 0.85))
                if len(past_chla) >= _EVENT_CHLA_MIN_HISTORY and (past_chla[-1] - past_chla[0]) > 1.0
                else float("inf")
            )
            event = False
            if t_ok and is_consecutive and np.isfinite(t[idx - 1]) and abs(float(t[idx] - t[idx - 1])) >= 1.5:
                event = True
            if do_ok and float(do[idx]) < 5.0:
                event = True
            if do_ok and is_consecutive and np.isfinite(do[idx - 1]) and abs(float(do[idx] - do[idx - 1])) >= 1.0:
                event = True
            if chla_val is not None and chla_val >= chla_thresh:
                event = True
            out[idx] = 1.0 if event else 0.0
        if chla_val is not None:
            bisect.insort(past_chla, chla_val)
    return out


# ---- Synoptic-cycle coherent 3D NWP fallback generator -----------------------


def _synoptic_error_matrix(
    dataset_id: str,
    episode: str,
    channel: str,
    steps: np.ndarray,
    max_horizon: int,
    *,
    cycle_steps: int,
    rho_cycle: float,
    rho_time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice-invariant, synoptic-cycle coherent AR(1) error matrix ``(N, max_horizon)``."""

    return synoptic_error_matrix(
        ("ecogym.aquatics.nwp/1", dataset_id, episode, channel),
        steps,
        max_horizon,
        cycle_steps=cycle_steps,
        cycle_memory=_CYCLE_MEMORY,
        rho_cycle=rho_cycle,
        rho_time=rho_time,
    )


def _lead_sigma(
    leads: np.ndarray, sigma_min: float, sigma_max: float, max_ref: float, gamma: float = 0.72
) -> np.ndarray:
    return sigma_min + (sigma_max - sigma_min) * np.power(np.maximum(leads, 1.0) / float(max_ref), gamma)


def generate_synoptic_nwp_vintages(
    dataset_id: str,
    episode: str,
    steps: np.ndarray,
    weather: Mapping[str, np.ndarray],
    *,
    max_horizon: int,
    steps_per_day: int,
    channels: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Generate deterministic, physically bounded 3D NWP vintages ``(N, max_horizon)`` from observed met.

    Used strictly as a fallback for channels absent from bundled real NWP/GEFS forecast files.
    Preserves exact timestamp lookup across missing gaps, synoptic-cycle anti-cheat coherence,
    strictly non-negative precipitation & wind, and zero nocturnal solar radiation.
    """

    steps_arr = np.asarray(steps, dtype=np.int64)
    n = steps_arr.shape[0]
    target_channels = set(channels) if channels is not None else {
        "nwp_air_temperature",
        "nwp_precipitation",
        "nwp_solar_radiation",
        "nwp_wind_speed",
    }
    if n == 0:
        return {}

    _target_steps, gather = make_horizon_gatherer(steps_arr, max_horizon, weather)

    is_hourly = steps_per_day >= 24
    cycle_steps = 6 if is_hourly else 1
    rho_cycle = 0.70 if is_hourly else 0.65
    rho_time = 0.85 if is_hourly else 0.70
    max_ref = float(max_horizon)

    vintages: dict[str, np.ndarray] = {}

    if "nwp_air_temperature" in target_channels:
        t_obs = gather("air_temperature")
        if t_obs is not None and np.any(np.isfinite(t_obs)):
            err, leads = _synoptic_error_matrix(
                dataset_id, episode, "air_temperature", steps_arr, max_horizon,
                cycle_steps=cycle_steps, rho_cycle=rho_cycle, rho_time=rho_time,
            )
            sigma = _lead_sigma(leads, 0.30 if is_hourly else 0.85, 2.0 if is_hourly else 3.0, max_ref)
            lo, hi = (-45.0, 55.0) if is_hourly else (-50.0, 55.0)
            pred = np.clip(t_obs + sigma * err, lo, hi)
            vintages["nwp_air_temperature"] = np.where(np.isfinite(t_obs), pred, np.nan)

    if "nwp_precipitation" in target_channels:
        p_obs = gather("precipitation")
        if p_obs is not None and np.any(np.isfinite(p_obs)):
            err, leads = _synoptic_error_matrix(
                dataset_id, episode, "precipitation", steps_arr, max_horizon,
                cycle_steps=cycle_steps, rho_cycle=rho_cycle, rho_time=0.65 if is_hourly else 0.55,
            )
            sigma = _lead_sigma(leads, 0.14 if is_hourly else 0.22, 0.55 if is_hourly else 0.68, max_ref)
            hi = 200.0 if is_hourly else 500.0
            safe_p = np.maximum(0.0, np.where(np.isfinite(p_obs), p_obs, 0.0))
            wet = safe_p > 1e-6
            # Lognormal Jensen mean-correction (-0.5 * sigma^2) prevents +13%..+25% systematic wet bias.
            y_wet = np.maximum(0.0, np.log1p(safe_p) - 0.5 * sigma * sigma + sigma * err)
            # Dry steps remain strictly 0.0 except rare small drizzle false alarms at high positive z.
            drizzle_scale = 0.25 if is_hourly else 0.6
            false_alarm = np.where(err > 1.85, drizzle_scale * (err - 1.85) * (leads / max_ref), 0.0)
            pred = np.where(wet, np.expm1(y_wet), false_alarm)
            pred = np.clip(pred, 0.0, hi)
            vintages["nwp_precipitation"] = np.where(np.isfinite(p_obs), pred, np.nan)

    if "nwp_solar_radiation" in target_channels:
        rad_obs = gather("solar_radiation")
        if rad_obs is not None and np.any(np.isfinite(rad_obs)):
            err, leads = _synoptic_error_matrix(
                dataset_id, episode, "solar_radiation", steps_arr, max_horizon,
                cycle_steps=cycle_steps, rho_cycle=rho_cycle, rho_time=0.75 if is_hourly else 0.65,
            )
            sigma = _lead_sigma(leads, 0.16 if is_hourly else 0.20, 0.90 if is_hourly else 0.80, max_ref)
            flat_cap = 1400.0 if is_hourly else 500.0
            safe_rad = np.maximum(0.0, np.where(np.isfinite(rad_obs), rad_obs, 0.0))
            coords = site_lat_lon(episode)
            if coords is not None:
                t_min = int(_target_steps.min())
                t_max = int(_target_steps.max())
                grid_steps = np.arange(t_min, t_max + 1, dtype=np.int64)
                grid_ic = clear_sky_radiation_utc(
                    grid_steps, coords[0], coords[1], steps_per_day=steps_per_day
                )
                i_clear = grid_ic[_target_steps - t_min]
                # Pointwise clear-sky upper bound (100% slice-invariant): caps dawn/dusk/winter
                # at astronomical clear sky while tolerating phase-unaligned synthetic test curves.
                local_night_cap = np.minimum(flat_cap, np.maximum(2.0 * safe_rad, 10.0))
                eff_cap = np.where(
                    i_clear > 1e-3,
                    np.minimum(flat_cap, np.maximum(i_clear, safe_rad)),
                    np.where(safe_rad > 5.0, local_night_cap, 0.0),
                )
            else:
                eff_cap = np.minimum(flat_cap, np.maximum(2.5 * safe_rad, 40.0))

            day = np.isfinite(rad_obs) & (rad_obs > 1e-3) & (eff_cap > 1e-3)
            safe_cap = np.where(day, eff_cap, 1.0)
            k_obs = np.clip(np.where(day, safe_rad / safe_cap, 0.0), 1e-3, 0.98)
            z_obs = np.log(k_obs / (1.0 - k_obs))
            reg = 0.10 * np.minimum(1.0, leads / max_ref)
            k_nwp = _sigmoid((1.0 - reg) * z_obs + sigma * err)
            pred = np.where(day, np.clip(k_nwp * eff_cap, 0.0, eff_cap), 0.0)
            vintages["nwp_solar_radiation"] = np.where(np.isfinite(rad_obs), pred, np.nan)

    if "nwp_wind_speed" in target_channels:
        w_obs = gather("wind_speed")
        if w_obs is not None and np.any(np.isfinite(w_obs)):
            err, leads = _synoptic_error_matrix(
                dataset_id, episode, "wind_speed", steps_arr, max_horizon,
                cycle_steps=cycle_steps, rho_cycle=rho_cycle, rho_time=rho_time,
            )
            sigma = _lead_sigma(leads, 0.08 if is_hourly else 0.14, 0.30 if is_hourly else 0.42, max_ref)
            safe_w = np.maximum(0.0, np.where(np.isfinite(w_obs), w_obs, 0.0))
            pred = np.clip(np.expm1(np.maximum(0.0, np.log1p(safe_w) + sigma * err)), 0.0, 50.0)
            vintages["nwp_wind_speed"] = np.where(np.isfinite(w_obs), pred, np.nan)

    return vintages


# ---- Pure-Python Parquet reader fallback (zero runtime pyarrow dependency) ---


def _snappy_decompress(data: bytes) -> bytes:
    """Decompress a Snappy block (used by NEON4Cast NOAA GEFS Stage-2 Parquet pages)."""

    mv = memoryview(data)
    n = len(mv)
    pos = 0
    uncomp_len = 0
    shift = 0
    while pos < n:
        b = mv[pos]
        pos += 1
        uncomp_len |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    out = bytearray()
    out_extend = out.extend
    while pos < n:
        tag = mv[pos]
        pos += 1
        kind = tag & 0x03
        if kind == 0:
            lit_len = tag >> 2
            if lit_len < 60:
                lit_len += 1
            else:
                nbytes = lit_len - 59
                lit_len = int.from_bytes(mv[pos : pos + nbytes], "little") + 1
                pos += nbytes
            out_extend(mv[pos : pos + lit_len])
            pos += lit_len
        else:
            if kind == 1:
                length = ((tag >> 2) & 0x07) + 4
                offset = ((tag & 0xE0) << 3) | mv[pos]
                pos += 1
            elif kind == 2:
                length = (tag >> 2) + 1
                offset = mv[pos] | (mv[pos + 1] << 8)
                pos += 2
            else:
                length = (tag >> 2) + 1
                offset = int.from_bytes(mv[pos : pos + 4], "little")
                pos += 4
            if offset == 0 or offset > len(out):
                raise ValueError(f"invalid Snappy back-reference offset={offset}")
            start = len(out) - offset
            if offset >= length:
                out_extend(out[start : start + length])
            else:
                while length > 0:
                    chunk = out[start : start + min(offset, length)]
                    out_extend(chunk)
                    length -= len(chunk)
    if len(out) != uncomp_len:
        raise ValueError(f"Snappy length mismatch: got {len(out)}, expected {uncomp_len}")
    return bytes(out)


class _ThriftCompactReader:
    """Minimal Thrift Compact Protocol decoder for Parquet FileMetaData & PageHeader structs."""

    def __init__(self, buf: bytes | memoryview, pos: int = 0) -> None:
        self.buf = buf
        self.pos = pos

    def uvarint(self) -> int:
        res = 0
        shift = 0
        while True:
            b = self.buf[self.pos]
            self.pos += 1
            res |= (b & 0x7F) << shift
            if not (b & 0x80):
                return res
            shift += 7

    def svarint(self) -> int:
        u = self.uvarint()
        return (u >> 1) ^ -(u & 1)

    def read_value(self, ttype: int) -> Any:
        if ttype == 1:
            return True
        if ttype == 2:
            return False
        if ttype == 3:
            val = struct.unpack_from("<b", self.buf, self.pos)[0]
            self.pos += 1
            return val
        if ttype in (4, 5, 6):
            return self.svarint()
        if ttype == 7:
            val = struct.unpack_from("<d", self.buf, self.pos)[0]
            self.pos += 8
            return val
        if ttype == 8:
            ln = self.uvarint()
            raw = bytes(self.buf[self.pos : self.pos + ln])
            self.pos += ln
            return raw
        if ttype in (9, 10):
            hdr = self.buf[self.pos]
            self.pos += 1
            sz = (hdr >> 4) & 0x0F
            et = hdr & 0x0F
            if sz == 15:
                sz = self.uvarint()
            return [self.read_value(et) for _ in range(sz)]
        if ttype == 11:
            sz = self.uvarint()
            if sz == 0:
                return {}
            kt_vt = self.buf[self.pos]
            self.pos += 1
            kt, vt = (kt_vt >> 4) & 0x0F, kt_vt & 0x0F
            return {self.read_value(kt): self.read_value(vt) for _ in range(sz)}
        if ttype == 12:
            return self.read_struct()
        raise ValueError(f"unsupported Thrift compact type {ttype}")

    def read_struct(self) -> dict[int, Any]:
        out: dict[int, Any] = {}
        last_fid = 0
        while True:
            b = self.buf[self.pos]
            self.pos += 1
            if b == 0:
                return out
            delta = (b >> 4) & 0x0F
            ttype = b & 0x0F
            fid = (last_fid + delta) if delta else self.svarint()
            last_fid = fid
            out[fid] = self.read_value(ttype)


def _decompress_parquet_page(raw: bytes, codec: int) -> bytes:
    if codec == 0:  # UNCOMPRESSED
        return raw
    if codec == 1:  # SNAPPY
        return _snappy_decompress(raw)
    if codec == 2:  # GZIP
        return gzip.decompress(raw)
    raise ImportError(f"Parquet compression codec {codec} requires 'pyarrow' or 'pandas'")


def _decode_rle_hybrid(buf: memoryview, pos: int, end: int, bit_width: int, count: int) -> tuple[list[int], int]:
    if bit_width == 0:
        return [0] * count, end
    mask = (1 << bit_width) - 1
    out: list[int] = []
    byte_w = (bit_width + 7) // 8
    while len(out) < count and pos < end:
        hdr = 0
        shift = 0
        while True:
            b = buf[pos]
            pos += 1
            hdr |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        if hdr & 1:
            n_vals = (hdr >> 1) * 8
            n_bytes = (n_vals * bit_width + 7) // 8
            bits = int.from_bytes(buf[pos : pos + n_bytes], "little")
            pos += n_bytes
            take = min(n_vals, count - len(out))
            for _ in range(take):
                out.append(bits & mask)
                bits >>= bit_width
        else:
            run_len = hdr >> 1
            val = int.from_bytes(buf[pos : pos + byte_w], "little")
            pos += byte_w
            take = min(run_len, count - len(out))
            out.extend([val] * take)
    return out, pos


def _decode_plain_values(buf: memoryview, pos: int, ptype: int, count: int) -> tuple[list[Any], int]:
    if ptype == 0:  # BOOLEAN
        n_bytes = (count + 7) // 8
        bits = int.from_bytes(buf[pos : pos + n_bytes], "little")
        return [bool((bits >> i) & 1) for i in range(count)], pos + n_bytes
    if ptype == 1:  # INT32
        return list(struct.unpack_from(f"<{count}i", buf, pos)), pos + 4 * count
    if ptype == 2:  # INT64
        return list(struct.unpack_from(f"<{count}q", buf, pos)), pos + 8 * count
    if ptype == 4:  # FLOAT
        return list(struct.unpack_from(f"<{count}f", buf, pos)), pos + 4 * count
    if ptype == 5:  # DOUBLE
        return list(struct.unpack_from(f"<{count}d", buf, pos)), pos + 8 * count
    if ptype == 6:  # BYTE_ARRAY
        vals: list[str] = []
        for _ in range(count):
            ln = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            vals.append(bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace"))
            pos += ln
        return vals, pos
    raise ImportError(f"Parquet physical type {ptype} requires 'pyarrow' or 'pandas'")


def read_parquet_row_groups(
    raw: bytes,
    *,
    columns: set[str] | None = None,
) -> Iterable[tuple[dict[str, list[Any]], int]]:
    """Stream flat Parquet row groups as ``({col_name: values}, num_rows)`` using pure stdlib Python.

    Supports Uncompressed/Snappy/GZIP pages, PLAIN & RLE_DICTIONARY encodings, V1 & V2 data pages,
    and UTC timestamp logical types — covering NOAA GEFS Stage-2 OSN shards without requiring ``pyarrow``.
    """

    if len(raw) < 12 or raw[:4] != b"PAR1" or raw[-4:] != b"PAR1":
        raise ValueError("not a valid Parquet byte stream")
    footer_len = struct.unpack_from("<I", raw, len(raw) - 8)[0]
    footer_start = len(raw) - 8 - footer_len
    meta = _ThriftCompactReader(raw, footer_start).read_struct()
    schema = meta.get(2) or []

    leaf_info: dict[str, tuple[int, int, Any, Any]] = {}
    for elem in schema[1:]:
        raw_name = elem.get(4, b"")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        if 1 in elem:
            leaf_info[name] = (int(elem[1]), int(elem.get(3, 1)), elem.get(10), elem.get(6))

    mv = memoryview(raw)
    unix_epoch = datetime(1970, 1, 1, tzinfo=UTC)
    for rg in meta.get(4) or []:
        n_rows = int(rg.get(3, 0))
        rg_cols: dict[str, list[Any]] = {}
        for cc in rg.get(1) or []:
            cm = cc[3]
            ptype = int(cm[1])
            path_parts = [
                p.decode("utf-8", errors="replace") if isinstance(p, bytes) else str(p) for p in (cm.get(3) or [])
            ]
            cname = ".".join(path_parts)
            if columns is not None and cname not in columns:
                continue
            codec = int(cm[4])
            num_values = int(cm[5])
            total_comp = int(cm[7])
            data_off = int(cm[9])
            dict_off = cm.get(11)
            start_off = int(dict_off) if (dict_off is not None and int(dict_off) < data_off) else data_off
            end_off = start_off + total_comp
            _, rep, logical, converted = leaf_info.get(cname, (ptype, 1, None, None))
            max_def = 0 if rep == 0 else 1
            def_bw = max_def.bit_length()

            pos = start_off
            dictionary: list[Any] | None = None
            vals: list[Any] = []
            while pos < end_off and len(vals) < num_values:
                cr = _ThriftCompactReader(raw, pos)
                ph = cr.read_struct()
                pos = cr.pos
                page_type = int(ph[1])
                comp_sz = int(ph[3])
                page_raw = bytes(mv[pos : pos + comp_sz])
                pos += comp_sz
                if page_type == 2:  # DICTIONARY_PAGE
                    dh = ph[7]
                    page_data = memoryview(_decompress_parquet_page(page_raw, codec))
                    dictionary, _ = _decode_plain_values(page_data, 0, ptype, int(dh[1]))
                elif page_type == 0:  # DATA_PAGE (V1)
                    dh = ph[5]
                    p_cnt = int(dh[1])
                    enc = int(dh[2])
                    page_data = memoryview(_decompress_parquet_page(page_raw, codec))
                    ppos = 0
                    if max_def > 0:
                        dl_len = struct.unpack_from("<I", page_data, ppos)[0]
                        ppos += 4
                        def_levels, _ = _decode_rle_hybrid(page_data, ppos, ppos + dl_len, def_bw, p_cnt)
                        ppos += dl_len
                        n_present = sum(1 for d in def_levels if d == max_def)
                    else:
                        def_levels = None
                        n_present = p_cnt
                    if n_present == 0:
                        present = []
                    elif enc in (2, 8):
                        assert dictionary is not None
                        bw = page_data[ppos]
                        ppos += 1
                        idxs, _ = _decode_rle_hybrid(page_data, ppos, len(page_data), bw, n_present)
                        present = [dictionary[i] for i in idxs]
                    elif enc == 0:
                        present, _ = _decode_plain_values(page_data, ppos, ptype, n_present)
                    else:
                        raise ImportError(f"Parquet encoding {enc} requires 'pyarrow' or 'pandas'")
                    if def_levels is None:
                        vals.extend(present)
                    else:
                        it = iter(present)
                        vals.extend(next(it) if d == max_def else None for d in def_levels)
                elif page_type == 3:  # DATA_PAGE_V2
                    dh = ph[8]
                    p_cnt = int(dh[1])
                    n_nulls = int(dh[2])
                    enc = int(dh[4])
                    dl_len = int(dh[5])
                    rl_len = int(dh[6])
                    is_comp = bool(dh.get(7, True))
                    dl_bytes = memoryview(page_raw[rl_len : rl_len + dl_len])
                    val_raw = page_raw[rl_len + dl_len :]
                    if max_def > 0 and dl_len > 0:
                        def_levels, _ = _decode_rle_hybrid(dl_bytes, 0, dl_len, def_bw, p_cnt)
                        n_present = p_cnt - n_nulls
                    else:
                        def_levels = None
                        n_present = p_cnt
                    if n_present == 0:
                        present = []
                    else:
                        val_data = memoryview(
                            _decompress_parquet_page(val_raw, codec) if (is_comp and val_raw) else val_raw
                        )
                        if enc in (2, 8):
                            assert dictionary is not None
                            bw = val_data[0]
                            idxs, _ = _decode_rle_hybrid(val_data, 1, len(val_data), bw, n_present)
                            present = [dictionary[i] for i in idxs]
                        elif enc == 0:
                            present, _ = _decode_plain_values(val_data, 0, ptype, n_present)
                        else:
                            raise ImportError(f"Parquet V2 encoding {enc} requires 'pyarrow' or 'pandas'")
                    if def_levels is None:
                        vals.extend(present)
                    else:
                        it = iter(present)
                        vals.extend(next(it) if d == max_def else None for d in def_levels)

            # Convert INT64 timestamp logical/converted types into UTC datetimes
            if ptype == 2 and (converted in (9, 10) or (isinstance(logical, dict) and 8 in logical)):
                ts_unit = logical.get(8, {}).get(2, {}) if isinstance(logical, dict) else {}
                if converted == 9 or (isinstance(ts_unit, dict) and 1 in ts_unit):
                    vals = [unix_epoch + timedelta(milliseconds=v) if v is not None else None for v in vals]
                elif isinstance(ts_unit, dict) and 3 in ts_unit:
                    vals = [unix_epoch + timedelta(microseconds=v // 1000) if v is not None else None for v in vals]
                else:
                    vals = [unix_epoch + timedelta(microseconds=v) if v is not None else None for v in vals]
            elif ptype == 1 and (converted == 6 or (isinstance(logical, dict) and 6 in logical)):
                vals = [datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=v) if v is not None else None for v in vals]
            rg_cols[cname] = vals
        yield rg_cols, n_rows


# ---- Generic CSV / CSV.GZ / Parquet row iterator -----------------------------


def _iter_table_rows(path: Path) -> Iterable[dict[str, Any]]:
    """Yield dict rows from ``.csv``, ``.csv.gz``, or ``.parquet`` (pyarrow/pandas or pure-Python fallback)."""

    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError:
            try:
                import pandas as pd  # type: ignore[import-not-found]
            except ImportError:
                raw = path.read_bytes()
                for rg_cols, n_rows in read_parquet_row_groups(raw):
                    col_names = list(rg_cols)
                    col_lists = [rg_cols[c] for c in col_names]
                    for idx in range(n_rows):
                        yield {c: col_lists[j][idx] for j, c in enumerate(col_names)}
                return
            df = pd.read_parquet(path)
            yield from df.to_dict(orient="records")
            return
        table = pq.read_table(path)
        yield from table.to_pylist()
        return

    if suffixes[-2:] == [".csv", ".gz"] or (suffixes and suffixes[-1] == ".gz"):
        with gzip.open(path, mode="rt", encoding="utf-8-sig", errors="replace", newline="") as stream:
            yield from csv.DictReader(stream)
        return

    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        yield from csv.DictReader(stream)


# ---- Real 3D Forecast (NOAA GEFS / NWP) reader -------------------------------


_NWP_VAR_ALIASES: dict[str, tuple[str, str]] = {
    # normalized alias -> (canonical_vintage_column, unit_hint)
    "nwp_air_temperature": ("nwp_air_temperature", "temp"),
    "air_temperature": ("nwp_air_temperature", "temp"),
    "tmp2m": ("nwp_air_temperature", "temp"),
    "t2m": ("nwp_air_temperature", "temp"),
    "temp_air": ("nwp_air_temperature", "temp"),
    "nwp_precipitation": ("nwp_precipitation", "precip"),
    "precipitation": ("nwp_precipitation", "precip"),
    "precipitation_mm": ("nwp_precipitation", "precip"),
    "precipitation_mm_h": ("nwp_precipitation", "precip"),
    "precipitation_mm_d": ("nwp_precipitation", "precip"),
    "precip_mm": ("nwp_precipitation", "precip"),
    "precipitation_flux": ("nwp_precipitation", "precip_flux"),
    "nwp_solar_radiation": ("nwp_solar_radiation", "solar"),
    "solar_radiation": ("nwp_solar_radiation", "solar"),
    "shortwave_radiation": ("nwp_solar_radiation", "solar"),
    "surface_downwelling_shortwave_flux_in_air": ("nwp_solar_radiation", "solar"),
    "dswrf": ("nwp_solar_radiation", "solar"),
    "ghi": ("nwp_solar_radiation", "solar"),
    "nwp_wind_speed": ("nwp_wind_speed", "wind"),
    "wind_speed": ("nwp_wind_speed", "wind"),
    "windspeed": ("nwp_wind_speed", "wind"),
}

_ISSUE_TIME_ALIASES = (
    "reference_datetime",
    "issue_time",
    "issue_datetime",
    "issue_date",
    "forecast_time",
    "init_time",
    "origin_time",
)
_TARGET_TIME_ALIASES = ("datetime", "target_time", "valid_time", "valid_datetime", "target_date", "time")
_HORIZON_ALIASES = ("horizon", "lead_time", "lead_steps", "lead_hours", "lead_days", "step_ahead")
_SITE_ALIASES = ("site_id", "site", "station", "station_id", "episode")
_VAR_ALIASES = ("variable", "var", "parameter_name", "metric")
_VAL_ALIASES = ("prediction", "value", "mean", "forecast", "obs")


_WIND_U_ALIASES = frozenset({"eastward_wind", "u10", "ugrd", "wind_u", "u_wind", "nwp_eastward_wind"})
_WIND_V_ALIASES = frozenset({"northward_wind", "v10", "vgrd", "wind_v", "v_wind", "nwp_northward_wind"})
_PARAM_ALIASES = ("parameter", "ensemble", "member", "ens")
_GEFS_STEM_RE = re.compile(r"^(?P<site>(?:NEON_)?[A-Za-z]{4})_(?P<date>\d{4}-\d{2}-\d{2})$", re.IGNORECASE)
_HIVE_REF_RE = re.compile(r"reference_datetime=(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_HIVE_SITE_RE = re.compile(r"site_id=([A-Za-z0-9_-]+)", re.IGNORECASE)


def parse_gefs_filename_metadata(path: Path) -> tuple[str | None, datetime | None]:
    """Extract fallback ``(site_id, reference_datetime_utc)`` from GEFS shard filenames or Hive paths.

    Recognizes both flat ``NEON_<SITE>_<YYYY-MM-DD>.parquet`` / ``<SITE>_<YYYY-MM-DD>.csv.gz``
    and Hive-partitioned ``reference_datetime=<YYYY-MM-DD>/site_id=<SITE>/part-0.parquet`` paths.
    """

    site: str | None = None
    ref_dt: datetime | None = None

    # Check Hive partition directories first
    full_str = path.as_posix()
    m_ref = _HIVE_REF_RE.search(full_str)
    if m_ref:
        try:
            d = date.fromisoformat(m_ref.group(1))
            ref_dt = datetime(d.year, d.month, d.day, tzinfo=UTC)
        except ValueError:
            pass
    m_site = _HIVE_SITE_RE.search(full_str)
    if m_site:
        site = normalize_neon_site(m_site.group(1))

    # Strip .gz / .csv / .parquet suffixes cleanly
    stem = path.name
    for ext in (".parquet", ".csv.gz", ".csv", ".gz"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break

    m_stem = _GEFS_STEM_RE.match(stem)
    if m_stem:
        if site is None:
            site = normalize_neon_site(m_stem.group("site"))
        if ref_dt is None:
            try:
                d = date.fromisoformat(m_stem.group("date"))
                ref_dt = datetime(d.year, d.month, d.day, tzinfo=UTC)
            except ValueError:
                pass
    return site, ref_dt


_INSTANTANEOUS_NWP_BOUNDS: Mapping[str, tuple[float, float]] = {
    "nwp_air_temperature": (-90.0, 70.0),
    "nwp_precipitation": (0.0, 5000.0),
    "nwp_solar_radiation": (0.0, 1500.0),
    "nwp_wind_speed": (0.0, 120.0),
}


def _admits_nwp_substep(
    vcol: str,
    conv: float,
    col_spec: ColumnSpec,
    steps_per_day: int,
) -> bool:
    """Validate an individual NWP sub-step before bin averaging.

    When aggregating sub-daily/hourly NWP records onto daily steps (``steps_per_day < 24``),
    instantaneous hourly values (e.g. midday solar radiation 600-1050 W/m² or intense hourly
    storm bursts converted to mm/d) legitimately exceed daily-mean column bounds. Apply only
    loose instantaneous physical sanity bounds here and enforce the declared daily-mean
    ``col_spec.admits(mean_val)`` after averaging in ``_assemble_vintage_arrays``.
    """

    if not math.isfinite(conv):
        return False
    if col_spec.admits(conv):
        return True
    if steps_per_day < 24:
        bounds = _INSTANTANEOUS_NWP_BOUNDS.get(vcol)
        if bounds is not None:
            return bounds[0] <= conv <= bounds[1]
    return False


def _convert_nwp_value(value: float, unit_hint: str, steps_per_day: int) -> float:
    if unit_hint == "temp" and value > 120.0:
        return value - KELVIN_OFFSET
    if unit_hint == "precip_flux":
        if -1e-6 <= value < 0.0:
            return 0.0
        return value * (3600.0 if steps_per_day >= 24 else 86400.0)
    return value


def _read_forecast_file(
    path: Path,
    *,
    spec: DatasetSpec,
    max_horizon: int,
    steps_per_day: int,
    site_normalizer: Any,
    default_site: str | None = None,
    default_issue_dt: datetime | None = None,
) -> dict[str, dict[str, dict[tuple[int, int], list[float]]]]:
    """Read real 3D NWP / NOAA GEFS forecasts from CSV, CSV.GZ, or Parquet.

    Supports both long EFI format (``reference_datetime, datetime|horizon, variable, prediction``)
    and wide format (``issue_time, horizon|datetime, nwp_air_temperature, ...``), including raw
    5-column NEON GEFS Stage-2 Parquet shards (extracting ``site_id`` and ``reference_datetime``
    from filename/Hive-path metadata when absent from columns, and deriving ``nwp_wind_speed``
    as ``hypot(eastward_wind, northward_wind)`` from u/v wind components). Ensemble members sharing
    ``(site, issue_step, horizon, variable)`` are averaged cleanly.
    Returns ``{site_id: {vintage_col: {(issue_step, horizon): [values]}}}``.
    """

    declared_vintages = {col.name: col for col in spec.vintage_columns}
    acc: dict[str, dict[str, dict[tuple[int, int], list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )

    rows_iter = iter(_iter_table_rows(path))
    try:
        first = next(rows_iter)
    except StopIteration:
        return {}

    norm_map = {_norm(str(k)): k for k in first if k is not None}

    def pick_key(candidates: Sequence[str]) -> str | None:
        for cand in candidates:
            if cand in norm_map:
                return norm_map[cand]
        return None

    issue_key = pick_key(_ISSUE_TIME_ALIASES)
    target_key = pick_key(_TARGET_TIME_ALIASES)
    horizon_key = pick_key(_HORIZON_ALIASES)
    site_key = pick_key(_SITE_ALIASES)
    var_key = pick_key(_VAR_ALIASES)
    val_key = pick_key(_VAL_ALIASES)
    param_key = pick_key(_PARAM_ALIASES)

    if issue_key is None and default_issue_dt is None:
        return {}
    if horizon_key is None and target_key is None:
        return {}

    default_issue_step = utc_to_step(default_issue_dt, steps_per_day) if default_issue_dt is not None else None
    is_long = var_key is not None and val_key is not None
    wide_cols: list[tuple[str, str, str]] = []
    wide_u_key: str | None = None
    wide_v_key: str | None = None
    if not is_long:
        for nkey, orig_key in norm_map.items():
            mapped = _NWP_VAR_ALIASES.get(nkey)
            if mapped is not None and mapped[0] in declared_vintages:
                wide_cols.append((orig_key, mapped[0], mapped[1]))
            elif nkey in _WIND_U_ALIASES and wide_u_key is None:
                wide_u_key = orig_key
            elif nkey in _WIND_V_ALIASES and wide_v_key is None:
                wide_v_key = orig_key
        has_uv_wind = "nwp_wind_speed" in declared_vintages and wide_u_key is not None and wide_v_key is not None
        if not wide_cols and not has_uv_wind:
            return {}

    # Pair u/v wind components per (site, issue_step, horizon, raw_target_ts, raw_param) for long-format files
    wind_uv: dict[tuple[str, int, int, str, str], dict[str, float]] = defaultdict(dict)
    want_wind = "nwp_wind_speed" in declared_vintages

    def process_row(row: Mapping[str, Any]) -> None:
        raw_site = row.get(site_key) if site_key is not None else default_site
        if raw_site is None or str(raw_site).strip() == "":
            if default_site is None:
                return
            site = default_site
        else:
            site = site_normalizer(str(raw_site))
        if not site:
            return

        if issue_key is not None:
            issue_dt = parse_utc_datetime(row.get(issue_key))
            if issue_dt is None:
                if default_issue_step is None:
                    return
                issue_step = default_issue_step
            else:
                issue_step = utc_to_step(issue_dt, steps_per_day)
        else:
            assert default_issue_step is not None
            issue_step = default_issue_step

        horizon_val: int | None = None
        if horizon_key is not None:
            h_num = _number(row.get(horizon_key))
            if h_num is not None:
                horizon_val = round(h_num)
        raw_target = row.get(target_key) if target_key is not None else None
        if horizon_val is None and raw_target is not None:
            target_dt = parse_utc_datetime(raw_target)
            if target_dt is not None:
                horizon_val = utc_to_step(target_dt, steps_per_day) - issue_step
        if horizon_val is None or horizon_val < 1 or horizon_val > max_horizon:
            return

        if is_long:
            assert var_key is not None and val_key is not None
            raw_var = row.get(var_key)
            if raw_var is None:
                return
            norm_var = _norm(str(raw_var))
            val = _number(row.get(val_key))
            if val is None:
                return
            mapped = _NWP_VAR_ALIASES.get(norm_var)
            if mapped is not None:
                vcol, unit_hint = mapped
                if vcol not in declared_vintages:
                    return
                conv = _convert_nwp_value(val, unit_hint, steps_per_day)
                if _admits_nwp_substep(vcol, conv, declared_vintages[vcol], steps_per_day):
                    acc[site][vcol][(issue_step, horizon_val)].append(conv)
            elif want_wind and (norm_var in _WIND_U_ALIASES or norm_var in _WIND_V_ALIASES):
                ts_token = str(raw_target) if raw_target is not None else ""
                p_token = str(row.get(param_key)) if param_key is not None else ""
                slot = "u" if norm_var in _WIND_U_ALIASES else "v"
                wind_uv[(site, issue_step, horizon_val, ts_token, p_token)][slot] = val
        else:
            wrote_wind = False
            for orig_key, vcol, unit_hint in wide_cols:
                val = _number(row.get(orig_key))
                if val is None:
                    continue
                conv = _convert_nwp_value(val, unit_hint, steps_per_day)
                if _admits_nwp_substep(vcol, conv, declared_vintages[vcol], steps_per_day):
                    acc[site][vcol][(issue_step, horizon_val)].append(conv)
                    if vcol == "nwp_wind_speed":
                        wrote_wind = True
            if want_wind and not wrote_wind and wide_u_key is not None and wide_v_key is not None:
                u_val = _number(row.get(wide_u_key))
                v_val = _number(row.get(wide_v_key))
                if u_val is not None and v_val is not None:
                    speed = math.hypot(u_val, v_val)
                    if _admits_nwp_substep(
                        "nwp_wind_speed", speed, declared_vintages["nwp_wind_speed"], steps_per_day
                    ):
                        acc[site]["nwp_wind_speed"][(issue_step, horizon_val)].append(speed)

    process_row(first)
    for row in rows_iter:
        process_row(row)

    if want_wind and wind_uv:
        wind_spec = declared_vintages["nwp_wind_speed"]
        for (site, issue_step, horizon_val, _, _), uv in wind_uv.items():
            if "u" in uv and "v" in uv:
                speed = math.hypot(uv["u"], uv["v"])
                if _admits_nwp_substep("nwp_wind_speed", speed, wind_spec, steps_per_day):
                    acc[site]["nwp_wind_speed"][(issue_step, horizon_val)].append(speed)
    return acc


def backfill_vintage_nans(
    ep_vint: dict[str, np.ndarray],
    *,
    dataset_id: str,
    episode: str,
    steps: np.ndarray,
    weather: Mapping[str, np.ndarray],
    vintage_specs: Mapping[str, ColumnSpec],
    max_horizon: int,
    steps_per_day: int,
) -> dict[str, np.ndarray]:
    """Elementwise NaN backfill for 3D NWP forecast vintages.

    Preserves every finite real NWP/NOAA GEFS forecast entry bit-for-bit and fills only NaN
    gaps (e.g., pre-GEFS historical dates or missing forecast shards) from deterministic,
    slice-invariant synoptic weather-derived NWP vintages when observed meteorology is available.
    """

    need_backfill = [
        vcol
        for vcol in vintage_specs
        if vcol not in ep_vint or not np.all(np.isfinite(ep_vint[vcol]))
    ]
    if not need_backfill:
        return ep_vint

    synth = generate_synoptic_nwp_vintages(
        dataset_id,
        episode,
        steps,
        weather,
        max_horizon=max_horizon,
        steps_per_day=steps_per_day,
        channels=need_backfill,
    )
    for vcol, synth_arr in synth.items():
        if vcol not in ep_vint:
            ep_vint[vcol] = synth_arr
            continue
        real_arr = ep_vint[vcol]
        if real_arr.shape != synth_arr.shape:
            merged = synth_arr.copy()
            if real_arr.ndim == 2 and synth_arr.ndim == 2:
                rows = min(real_arr.shape[0], synth_arr.shape[0])
                width = min(real_arr.shape[1], synth_arr.shape[1])
                if rows > 0 and width > 0:
                    merged[:rows, :width] = np.where(
                        np.isfinite(real_arr[:rows, :width]),
                        real_arr[:rows, :width],
                        synth_arr[:rows, :width],
                    )
            elif real_arr.ndim == 1 and synth_arr.ndim == 1:
                rows = min(real_arr.shape[0], synth_arr.shape[0])
                if rows > 0:
                    merged[:rows] = np.where(np.isfinite(real_arr[:rows]), real_arr[:rows], synth_arr[:rows])
        else:
            merged = np.where(np.isfinite(real_arr), real_arr, synth_arr)
        if np.any(np.isfinite(merged)):
            ep_vint[vcol] = merged
    return ep_vint


def _assemble_vintage_arrays(
    site_records: Mapping[str, Mapping[tuple[int, int], Sequence[float]]],
    steps: np.ndarray,
    max_horizon: int,
    *,
    vintage_specs: Mapping[str, ColumnSpec] | None = None,
) -> dict[str, np.ndarray]:
    """Pack ``{vcol: {(issue_step, horizon): [vals]}}`` into ``(len(steps), max_horizon)`` arrays."""

    step_to_pos = {int(st): idx for idx, st in enumerate(steps)}
    n = steps.shape[0]
    out: dict[str, np.ndarray] = {}
    for vcol, entries in site_records.items():
        vspec = vintage_specs.get(vcol) if vintage_specs is not None else None
        mat = np.full((n, max_horizon), np.nan, dtype=np.float64)
        any_valid = False
        for (issue_step, horizon), vals in entries.items():
            pos = step_to_pos.get(int(issue_step))
            if pos is None or not vals or horizon < 1 or horizon > max_horizon:
                continue
            mean_val = fmean(vals)
            if vspec is not None and not vspec.admits(mean_val):
                continue
            mat[pos, horizon - 1] = mean_val
            any_valid = True
        if any_valid:
            out[vcol] = mat
    return out


# ---- Loader 1: USGS Continuous Hourly River Tables ---------------------------


_USGS_TIME_ALIASES = ("datetime", "timestamp", "time", "datetime_utc", "utc_time", "date_time")
_USGS_FORECAST_NAMES = (
    "nwp_forecast.parquet",
    "nwp_forecast.csv.gz",
    "nwp_forecast.csv",
    "gefs_forecast.parquet",
    "gefs_forecast.csv.gz",
    "gefs_forecast.csv",
)
_USGS_SHARED_FORECAST_NAMES = (
    "nwp_forecasts.parquet",
    "nwp_forecasts.csv.gz",
    "nwp_forecasts.csv",
)


def _discover_usgs_episode_dirs(spec: DatasetSpec, root: Path) -> list[tuple[str, Path, Path]]:
    """Find ``(episode_name, directory, primary_file)`` entries under ``root``."""

    found: dict[str, tuple[Path, Path]] = {}
    for match in sorted(root.glob(spec.episodes)):
        if match.is_file():
            ep_name = normalize_usgs_site(match.parent.name)
            found[ep_name] = (match.parent, match)
    if not found:
        for match in sorted(root.glob("*/water_quality.csv.gz")):
            if match.is_file():
                ep_name = normalize_usgs_site(match.parent.name)
                found[ep_name] = (match.parent, match)
    return [(name, pair[0], pair[1]) for name, pair in sorted(found.items())]


def usgs_source_files(spec: DatasetSpec, root: Path) -> list[Path]:
    files: list[Path] = []
    for name in _USGS_SHARED_FORECAST_NAMES:
        shared = root / name
        if shared.is_file():
            files.append(shared)
    for _, directory, primary in _discover_usgs_episode_dirs(spec, root):
        files.append(primary)
        for extra in ("weather.csv", "weather.csv.gz", "dam_release.csv", "dam_release.csv.gz", *_USGS_FORECAST_NAMES):
            cand = directory / extra
            if cand.is_file():
                files.append(cand)
    return sorted(set(files))


def _read_usgs_csv_into_bins(
    path: Path,
    spec: DatasetSpec,
    bins: dict[int, dict[str, list[float]]],
    *,
    precip_sum_bins: dict[int, list[float]],
) -> None:
    """Read one USGS 15-min or hourly CSV/CSV.GZ file with pre-aggregation cleaning onto 1h UTC bins."""

    if not path.is_file():
        return
    rows_iter = iter(_iter_table_rows(path))
    try:
        first = next(rows_iter)
    except StopIteration:
        return

    norm_map = {_norm(str(k)): k for k in first if k is not None}
    time_key = next((norm_map[a] for a in _USGS_TIME_ALIASES if a in norm_map), None)
    if time_key is None:
        raise ValueError(f"{spec.id}: no UTC timestamp column found in {path}")

    col_specs = {col.name: col for col in spec.columns if col.max_horizon is None}

    # Build source-column dispatch: (orig_col_key, canonical_target, transform_kind)
    # transform_kind: "direct", "cfs_to_cms", "cms_direct", "ft_to_m", "rel_cfs", "rel_cms", "precip_sum"
    dispatch: list[tuple[str, str, str]] = []
    claimed: set[str] = set()

    def bind(aliases: Sequence[str], target: str, kind: str) -> None:
        if target not in col_specs:
            return
        for alias in aliases:
            if alias in norm_map and norm_map[alias] not in claimed:
                orig = norm_map[alias]
                dispatch.append((orig, target, kind))
                claimed.add(orig)
                return

    bind(
        ("water_temperature", "00010", "temp_c", "twater", "water_temp_c", "temperature"),
        "water_temperature",
        "direct",
    )
    bind(("dissolved_oxygen", "00300", "do_mg_l", "oxygen", "do"), "dissolved_oxygen", "direct")
    bind(("log1p_discharge",), "log1p_discharge", "direct")
    bind(("specific_conductance", "00095", "sc_us_cm"), "specific_conductance", "direct")
    bind(("turbidity_fnu", "63680", "turbidity"), "turbidity_fnu", "direct")
    bind(("ph", "00400"), "ph", "direct")
    bind(("gage_height_m", "stage_m"), "gage_height_m", "direct")
    bind(("gage_height_ft", "00065", "stage_ft"), "gage_height_m", "ft_to_m")
    bind(("upstream_release_log1p",), "upstream_release_log1p", "direct")
    bind(("air_temperature", "tair", "temp_air_c", "air_temp_c"), "air_temperature", "direct")
    bind(("00045", "precip_15m_in", "precipitation_15m_in", "precip_in"), "precipitation", "precip_sum_in")
    bind(("precipitation_15m_mm", "precip_inc_mm"), "precipitation", "precip_sum")
    bind(("precipitation", "precipitation_mm_h", "precip_mm_h", "precip_mm"), "precipitation", "direct")
    bind(("solar_radiation", "shortwave_radiation", "ghi_w_m2", "ghi"), "solar_radiation", "direct")

    special_targets = {"_discharge_m3s", "_upstream_release_m3s"}
    for aliases, target, kind in (
        (("discharge_m3s", "discharge_cms", "q_m3s", "discharge"), "_discharge_m3s", "cms_direct"),
        (("discharge_cfs", "00060", "q_cfs", "streamflow_cfs"), "_discharge_m3s", "cfs_to_cms"),
        (("upstream_release_m3s", "dam_release_m3s", "release_m3s"), "_upstream_release_m3s", "rel_cms"),
        (("upstream_release_cfs", "dam_release_cfs", "release_cfs"), "_upstream_release_m3s", "rel_cfs"),
    ):
        for alias in aliases:
            if alias in norm_map and norm_map[alias] not in claimed:
                orig = norm_map[alias]
                dispatch.append((orig, target, kind))
                claimed.add(orig)
                break

    def process(row: Mapping[str, Any]) -> None:
        dt = parse_utc_datetime(row.get(time_key))
        if dt is None:
            return
        step = utc_to_step(dt, 24)
        for orig_key, target, kind in dispatch:
            val = _number(row.get(orig_key))
            if val is None:
                continue
            if kind == "cfs_to_cms" or kind == "rel_cfs":
                val = val * CFS_TO_CMS
                if val < 0.0:
                    continue
            elif kind == "cms_direct" or kind == "rel_cms":
                if val < 0.0:
                    continue
            elif kind == "ft_to_m":
                val = val * FT_TO_M
            elif kind == "precip_sum_in":
                val = val * IN_TO_MM
                if val < 0.0 or val > 200.0:
                    continue
                precip_sum_bins[step].append(val)
                continue
            elif kind == "precip_sum":
                if val < 0.0 or val > 200.0:
                    continue
                precip_sum_bins[step].append(val)
                continue

            if target in special_targets:
                bins[step][target].append(val)
            else:
                cspec = col_specs[target]
                if cspec.admits(val):
                    bins[step][target].append(val)

    process(first)
    for row in rows_iter:
        process(row)


def load_usgs_hourly_tables(spec: DatasetSpec, root: Path) -> Frame:
    """Load USGS 15-min/hourly river tables into a strict UTC ``1h`` ``Frame`` with 3D NWP vintages."""

    discovered = _discover_usgs_episode_dirs(spec, root)
    if not discovered:
        raise FileNotFoundError(f"{spec.id}: no station water_quality.csv files found under {root}")

    specs_1d = {col.name: col for col in spec.columns if col.max_horizon is None}
    vintage_specs = {col.name: col for col in spec.vintage_columns}
    max_h = max((col.max_horizon or 24 for col in spec.vintage_columns), default=24)

    # Load optional dataset-wide real NWP forecast file
    shared_forecasts: dict[str, dict[str, dict[tuple[int, int], list[float]]]] = {}
    for fname in _USGS_SHARED_FORECAST_NAMES:
        cand = root / fname
        if cand.is_file():
            shared_forecasts = _read_forecast_file(
                cand,
                spec=spec,
                max_horizon=max_h,
                steps_per_day=24,
                site_normalizer=normalize_usgs_site,
            )
            break

    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages_by_ep: dict[str, dict[str, np.ndarray]] = {}

    for ep_name, directory, primary in discovered:
        bins: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        precip_sum_bins: dict[int, list[float]] = defaultdict(list)

        _read_usgs_csv_into_bins(primary, spec, bins, precip_sum_bins=precip_sum_bins)
        all_steps = sorted(set(bins) | set(precip_sum_bins))
        if not all_steps:
            raise ValueError(f"{spec.id}: station {ep_name} has no valid hourly observations in {primary}")
        for aux_name in ("weather.csv", "weather.csv.gz", "dam_release.csv", "dam_release.csv.gz"):
            aux_path = directory / aux_name
            if aux_path.is_file():
                _read_usgs_csv_into_bins(aux_path, spec, bins, precip_sum_bins=precip_sum_bins)

        steps = np.asarray(all_steps, dtype=np.int64)
        n = steps.shape[0]
        out: dict[str, np.ndarray] = {name: np.full(n, np.nan, dtype=np.float64) for name in specs_1d}

        q_spec = specs_1d["log1p_discharge"]
        rel_spec = specs_1d.get("upstream_release_log1p")
        precip_spec = specs_1d.get("precipitation")

        for idx, st in enumerate(all_steps):
            row_bins = bins.get(st, {})
            for col_name, vals in row_bins.items():
                if not vals:
                    continue
                if col_name == "_discharge_m3s":
                    if not np.isfinite(out["log1p_discharge"][idx]):
                        lv = math.log1p(max(0.0, fmean(vals)))
                        if q_spec.admits(lv):
                            out["log1p_discharge"][idx] = lv
                elif col_name == "_upstream_release_m3s":
                    if rel_spec is not None and not np.isfinite(out["upstream_release_log1p"][idx]):
                        lv = math.log1p(max(0.0, fmean(vals)))
                        if rel_spec.admits(lv):
                            out["upstream_release_log1p"][idx] = lv
                elif col_name in out:
                    out[col_name][idx] = fmean(vals)
            if st in precip_sum_bins and precip_spec is not None and not np.isfinite(out["precipitation"][idx]):
                total_p = float(sum(precip_sum_bins[st]))
                if precip_spec.admits(total_p):
                    out["precipitation"][idx] = total_p

        # Derived physical state, calendar features, and evaluation-only audit column
        if "do_saturation" in out:
            out["do_saturation"] = do_saturation_mg_l(
                out["water_temperature"], altitude_m=site_altitude_m(ep_name)
            )
        doy_sin, doy_cos = calendar_doy_features(steps, 24)
        if "doy_sin" in out:
            out["doy_sin"] = doy_sin
        if "doy_cos" in out:
            out["doy_cos"] = doy_cos
        if "storm_flow_flag" in out:
            out["storm_flow_flag"] = compute_storm_flow_flag(out["log1p_discharge"], steps)

        kept = {name: arr for name, arr in out.items() if np.any(np.isfinite(arr))}
        missing_req = [col.name for col in spec.columns if col.required and col.name not in kept]
        if missing_req:
            raise ValueError(f"{spec.id}: episode {ep_name} lacks required columns: {', '.join(missing_req)}")

        # 3D NWP vintages: real per-station or shared forecast file first, synoptic fallback for missing channels
        ep_vint: dict[str, np.ndarray] = {}
        for fname in _USGS_FORECAST_NAMES:
            f_path = directory / fname
            if f_path.is_file():
                f_recs = _read_forecast_file(
                    f_path,
                    spec=spec,
                    max_horizon=max_h,
                    steps_per_day=24,
                    site_normalizer=normalize_usgs_site,
                    default_site=ep_name,
                )
                ep_vint.update(
                    _assemble_vintage_arrays(
                        f_recs.get(ep_name, {}), steps, max_h, vintage_specs=vintage_specs
                    )
                )
                break
        if ep_name in shared_forecasts:
            shared_arrs = _assemble_vintage_arrays(
                shared_forecasts[ep_name], steps, max_h, vintage_specs=vintage_specs
            )
            for vcol, arr in shared_arrs.items():
                if vcol not in ep_vint:
                    ep_vint[vcol] = arr
                else:
                    existing = ep_vint[vcol]
                    ep_vint[vcol] = np.where(np.isfinite(existing), existing, arr)

        backfill_vintage_nans(
            ep_vint,
            dataset_id=spec.id,
            episode=ep_name,
            steps=steps,
            weather=kept,
            vintage_specs=vintage_specs,
            max_horizon=max_h,
            steps_per_day=24,
        )

        episodes.append((ep_name, steps, kept))
        if ep_vint:
            vintages_by_ep[ep_name] = ep_vint

    return Frame.build(
        spec.id,
        spec.step,
        episodes,
        specs_1d,
        vintages=vintages_by_ep or None,
        vintage_specs=vintage_specs if vintages_by_ep else None,
    )


# ---- Loader 2: NEON EFI Daily Freshwater Aquatics + NOAA GEFS Vintages -------


_NEON_TARGET_FILES = ("aquatics-targets.csv.gz", "aquatics-targets.csv")
_NEON_WEATHER_FILES = ("weather.csv.gz", "weather.csv", "neon_weather.csv.gz", "neon_weather.csv")
_NEON_GEFS_FILES = (
    "gefs_forecasts.parquet",
    "gefs_forecasts.csv.gz",
    "gefs_forecasts.csv",
    "noaa_gefs.parquet",
    "noaa_gefs.csv.gz",
    "noaa_gefs.csv",
)
_NEON_VAR_MAP = {
    "temperature": "water_temperature",
    "water_temperature": "water_temperature",
    "temp": "water_temperature",
    "oxygen": "dissolved_oxygen",
    "dissolved_oxygen": "dissolved_oxygen",
    "do": "dissolved_oxygen",
    "chla": "chlorophyll_a",
    "chlorophyll_a": "chlorophyll_a",
    "chlorophyll": "chlorophyll_a",
}


def _discover_neon_gefs_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for name in _NEON_GEFS_FILES:
        cand = root / name
        if cand.is_file():
            found.append(cand)
    gefs_dir = root / "gefs"
    if gefs_dir.is_dir():
        for pat in ("*.parquet", "*.csv.gz", "*.csv"):
            for cand in sorted(gefs_dir.rglob(pat)):
                if cand.is_file() and not cand.name.startswith("._") and "__MACOSX" not in cand.parts:
                    found.append(cand)
    for pat in ("*/gefs_forecasts.parquet", "*/gefs_forecasts.csv.gz", "*/gefs_forecasts.csv"):
        found.extend(sorted(root.glob(pat)))
    return sorted(set(found))


def neon_source_files(spec: DatasetSpec, root: Path) -> list[Path]:
    files: list[Path] = []
    for name in (*_NEON_TARGET_FILES, *_NEON_WEATHER_FILES):
        cand = root / name
        if cand.is_file():
            files.append(cand)
    for pat in ("*/targets.csv", "*/targets.csv.gz", "*/aquatics.csv", "*/weather.csv", "*/weather.csv.gz"):
        files.extend(sorted(root.glob(pat)))
    files.extend(_discover_neon_gefs_files(root))
    return sorted(set(files))


def _read_neon_targets_file(
    path: Path,
    specs_1d: Mapping[str, ColumnSpec],
    site_bins: dict[str, dict[int, dict[str, list[float]]]],
    *,
    default_site: str | None = None,
) -> None:
    """Read NEON EFI ``aquatics-targets.csv(.gz)`` in either long EFI or wide format."""

    rows_iter = iter(_iter_table_rows(path))
    try:
        first = next(rows_iter)
    except StopIteration:
        return

    norm_map = {_norm(str(k)): k for k in first if k is not None}
    time_key = next((norm_map[a] for a in ("datetime", "date", "time", "timestamp") if a in norm_map), None)
    if time_key is None:
        raise ValueError(f"NEON targets table {path} lacks a datetime/date column")
    site_key = next((norm_map[a] for a in _SITE_ALIASES if a in norm_map), None)
    var_key = next((norm_map[a] for a in ("variable", "var") if a in norm_map), None)
    obs_key = next((norm_map[a] for a in ("observation", "value", "obs") if a in norm_map), None)

    is_long = var_key is not None and obs_key is not None
    wide_cols: list[tuple[str, str]] = []
    if not is_long:
        for nkey, orig_key in norm_map.items():
            canonical = _NEON_VAR_MAP.get(nkey)
            if canonical is not None and canonical in specs_1d:
                wide_cols.append((orig_key, canonical))
            elif nkey in ("air_temperature", "precipitation", "solar_radiation", "wind_speed") and nkey in specs_1d:
                wide_cols.append((orig_key, nkey))

    def process(row: Mapping[str, Any]) -> None:
        raw_site = row.get(site_key) if site_key is not None else default_site
        if raw_site is None or str(raw_site).strip() == "":
            return
        site = normalize_neon_site(str(raw_site))
        dt = parse_utc_datetime(row.get(time_key))
        if dt is None:
            return
        step = utc_to_step(dt, 1)

        if is_long:
            assert var_key is not None and obs_key is not None
            raw_var = row.get(var_key)
            if raw_var is None:
                return
            canonical = _NEON_VAR_MAP.get(_norm(str(raw_var)))
            if canonical is None or canonical not in specs_1d:
                return
            val = _number(row.get(obs_key))
            if val is not None and specs_1d[canonical].admits(val):
                site_bins[site][step][canonical].append(val)
        else:
            for orig_key, canonical in wide_cols:
                val = _number(row.get(orig_key))
                if val is not None and specs_1d[canonical].admits(val):
                    site_bins[site][step][canonical].append(val)

    process(first)
    for row in rows_iter:
        process(row)


def _read_neon_weather_file(
    path: Path,
    specs_1d: Mapping[str, ColumnSpec],
    site_bins: dict[str, dict[int, dict[str, list[float]]]],
    *,
    default_site: str | None = None,
) -> None:
    """Read optional daily observed meteorology for NEON sites."""

    if not path.is_file():
        return
    rows_iter = iter(_iter_table_rows(path))
    try:
        first = next(rows_iter)
    except StopIteration:
        return

    norm_map = {_norm(str(k)): k for k in first if k is not None}
    time_key = next((norm_map[a] for a in ("datetime", "date", "time", "timestamp") if a in norm_map), None)
    if time_key is None:
        return
    site_key = next((norm_map[a] for a in _SITE_ALIASES if a in norm_map), None)

    weather_aliases = {
        "air_temperature": ("air_temperature", "temp"),
        "tair": ("air_temperature", "temp"),
        "precipitation": ("precipitation", "precip"),
        "precipitation_mm": ("precipitation", "precip"),
        "precipitation_flux": ("precipitation", "precip_flux"),
        "solar_radiation": ("solar_radiation", "solar"),
        "surface_downwelling_shortwave_flux_in_air": ("solar_radiation", "solar"),
        "wind_speed": ("wind_speed", "wind"),
    }
    matched = [
        (orig_key, weather_aliases[nkey][0], weather_aliases[nkey][1])
        for nkey, orig_key in norm_map.items()
        if nkey in weather_aliases and weather_aliases[nkey][0] in specs_1d
    ]
    if not matched:
        return

    def process(row: Mapping[str, Any]) -> None:
        raw_site = row.get(site_key) if site_key is not None else default_site
        if raw_site is None or str(raw_site).strip() == "":
            return
        site = normalize_neon_site(str(raw_site))
        dt = parse_utc_datetime(row.get(time_key))
        if dt is None:
            return
        step = utc_to_step(dt, 1)
        for orig_key, col_name, unit_hint in matched:
            val = _number(row.get(orig_key))
            if val is None:
                continue
            conv = _convert_nwp_value(val, unit_hint, 1)
            if specs_1d[col_name].admits(conv):
                site_bins[site][step][col_name].append(conv)

    process(first)
    for row in rows_iter:
        process(row)


def load_neon_aquatics_panel(spec: DatasetSpec, root: Path) -> Frame:
    """Load NEON EFI daily aquatics targets and real NOAA GEFS 3D forecast vintages ``(N, 7)``."""

    specs_1d = {col.name: col for col in spec.columns if col.max_horizon is None}
    vintage_specs = {col.name: col for col in spec.vintage_columns}
    max_h = max((col.max_horizon or 7 for col in spec.vintage_columns), default=7)

    site_bins: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    found_targets = False

    for fname in _NEON_TARGET_FILES:
        cand = root / fname
        if cand.is_file():
            _read_neon_targets_file(cand, specs_1d, site_bins)
            found_targets = True
            break

    if not found_targets:
        for pat in ("*/targets.csv", "*/targets.csv.gz", "*/aquatics.csv"):
            for match in sorted(root.glob(pat)):
                if match.is_file():
                    _read_neon_targets_file(
                        match, specs_1d, site_bins, default_site=normalize_neon_site(match.parent.name)
                    )
                    found_targets = True

    if not found_targets or not site_bins:
        raise FileNotFoundError(
            f"{spec.id}: no aquatics-targets.csv(.gz) or per-site targets found under {root}"
        )

    # Snapshot target-anchored steps per site before merging optional auxiliary weather
    target_steps_by_site = {site: sorted(step_map) for site, step_map in site_bins.items()}

    # Read optional observed daily meteorology
    for fname in _NEON_WEATHER_FILES:
        cand = root / fname
        if cand.is_file():
            _read_neon_weather_file(cand, specs_1d, site_bins)
            break
    for pat in ("*/weather.csv", "*/weather.csv.gz"):
        for match in sorted(root.glob(pat)):
            if match.is_file():
                _read_neon_weather_file(match, specs_1d, site_bins, default_site=normalize_neon_site(match.parent.name))

    # Read real NOAA GEFS 3D forecast vintages (Parquet / CSV / CSV.GZ)
    gefs_acc: dict[str, dict[str, dict[tuple[int, int], list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for gpath in _discover_neon_gefs_files(root):
        fname_site, fname_issue_dt = parse_gefs_filename_metadata(gpath)
        parent_site = (
            normalize_neon_site(gpath.parent.name)
            if gpath.parent != root
            and gpath.parent.name.lower() != "gefs"
            and "=" not in gpath.parent.name
            else None
        )
        default_site = fname_site or parent_site
        part = _read_forecast_file(
            gpath,
            spec=spec,
            max_horizon=max_h,
            steps_per_day=1,
            site_normalizer=normalize_neon_site,
            default_site=default_site,
            default_issue_dt=fname_issue_dt,
        )
        for site, vmap in part.items():
            for vcol, entries in vmap.items():
                for key, vals in entries.items():
                    gefs_acc[site][vcol][key].extend(vals)

    required_cols = [col.name for col in spec.columns if col.required]
    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages_by_ep: dict[str, dict[str, np.ndarray]] = {}

    for site in sorted(target_steps_by_site):
        step_map = site_bins[site]
        all_steps = target_steps_by_site[site]
        if not all_steps:
            continue
        steps = np.asarray(all_steps, dtype=np.int64)
        n = steps.shape[0]
        out: dict[str, np.ndarray] = {name: np.full(n, np.nan, dtype=np.float64) for name in specs_1d}

        for idx, st in enumerate(all_steps):
            for col_name, vals in step_map[st].items():
                if vals and col_name in out:
                    out[col_name][idx] = fmean(vals)

        # Require finite water_temperature & dissolved_oxygen (chlorophyll_a stays optional for streams!)
        if any(not np.any(np.isfinite(out[req])) for req in required_cols):
            continue

        if "do_saturation" in out:
            out["do_saturation"] = do_saturation_mg_l(
                out["water_temperature"], altitude_m=site_altitude_m(site)
            )
        doy_sin, doy_cos = calendar_doy_features(steps, 1)
        if "doy_sin" in out:
            out["doy_sin"] = doy_sin
        if "doy_cos" in out:
            out["doy_cos"] = doy_cos
        if "aquatic_event_flag" in out:
            chla_arr = out["chlorophyll_a"] if np.any(np.isfinite(out.get("chlorophyll_a", np.empty(0)))) else None
            out["aquatic_event_flag"] = compute_aquatic_event_flag(
                out["water_temperature"], out["dissolved_oxygen"], chla_arr, steps=steps
            )

        kept = {name: arr for name, arr in out.items() if np.any(np.isfinite(arr))}

        ep_vint: dict[str, np.ndarray] = {}
        if site in gefs_acc:
            ep_vint.update(
                _assemble_vintage_arrays(gefs_acc[site], steps, max_h, vintage_specs=vintage_specs)
            )
        backfill_vintage_nans(
            ep_vint,
            dataset_id=spec.id,
            episode=site,
            steps=steps,
            weather=kept,
            vintage_specs=vintage_specs,
            max_horizon=max_h,
            steps_per_day=1,
        )

        episodes.append((site, steps, kept))
        if ep_vint:
            vintages_by_ep[site] = ep_vint

    if not episodes:
        raise ValueError(
            f"{spec.id}: no NEON sites under {root} contained required columns {required_cols}"
        )

    return Frame.build(
        spec.id,
        spec.step,
        episodes,
        specs_1d,
        vintages=vintages_by_ep or None,
        vintage_specs=vintage_specs if vintages_by_ep else None,
    )


register_loader("usgs_hourly_tables", load_usgs_hourly_tables, files=usgs_source_files, revision="v1.1")
register_loader("neon_aquatics_panel", load_neon_aquatics_panel, files=neon_source_files, revision="v1.1")

__all__ = [
    "CFS_TO_CMS",
    "FT_TO_M",
    "IN_TO_MM",
    "NEON_CHLA_SITES",
    "NEON_SITE_METADATA",
    "USGS_STATIONS",
    "USGS_STATION_METADATA",
    "backfill_vintage_nans",
    "calendar_doy_features",
    "clear_sky_radiation_utc",
    "compute_aquatic_event_flag",
    "compute_storm_flow_flag",
    "do_percent_saturation",
    "do_saturation_mg_l",
    "generate_synoptic_nwp_vintages",
    "load_neon_aquatics_panel",
    "load_usgs_hourly_tables",
    "neon_source_files",
    "normalize_neon_site",
    "normalize_usgs_site",
    "parse_gefs_filename_metadata",
    "parse_utc_datetime",
    "read_parquet_row_groups",
    "site_altitude_m",
    "site_lat_lon",
    "step_to_utc",
    "usgs_source_files",
    "utc_to_step",
]
