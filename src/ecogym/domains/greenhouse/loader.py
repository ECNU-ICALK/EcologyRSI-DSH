"""Greenhouse v2 dataset loader (``greenhouse_tables``) with 5-minute pre-aggregation cleaning.

Cleans raw 5-minute Autonomous Greenhouse Challenge (AGC 2018 cucumber / AGC 2019 tomato)
tables *before* hourly averaging, aligns cross-crop units and column names, derives indoor
psychrometric states (``vpd_kpa``, ``absolute_humidity``, ``dew_point``), enforces strict
causal role separation, marks target-time schedule overrides (``override_flag``, role
``audit``), and attaches deterministic synoptic-cycle coherent 3D NWP vintages.

Also exposes :func:`upgrade_v1_frame_to_v2` so cached hourly v1 ``Frame`` files (e.g.
from ``~/.cache/ecogym/``) can be upgraded to v2 frames for offline development-split
testing when raw 5-minute CSV archives are unavailable.
"""

from __future__ import annotations

import csv
import math
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean

import numpy as np

from ...data.frame import Frame
from ...data.loaders import _date_only, _normalize, _number, _step_of, _week_step, register_loader
from ...data.spec import DatasetSpec, TableSpec
from .nwp import (
    DEFAULT_MAX_HORIZON,
    NWP_COLUMN_MAP,
    WAGENINGEN_TZ,
    clear_sky_radiation_wageningen,
    generate_nwp_vintages,
)

_EPOCH = datetime(1899, 12, 30)
_DATE_PATTERNS = ("%m/%d/%Y %H:%M", "%m/%d/%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d")

# Physical constants (FAO-56 Tetens & ideal gas law for moist air / water vapour)
GAS_CONST_WATER = 2166.85  # g * K / (m^3 * kPa); HumDef = VPD_kPa * 2166.85 / (T_C + 273.15)
STD_PRESSURE_KPA = 101.325
R_DRY_AIR = 0.287058  # kJ / (kg * K)
DEFAULT_AIR_DENSITY = 1.20  # kg / m^3 fallback when reference temperature is unavailable
CO2_AMBIENT_FLOOR_PPM = 400.0
PIPE_ACTIVE_THRESHOLD_C = 5.0
KWH_TO_MJ = 3.6
MM_TO_CM = 0.1
MAX_5MIN_RADIATION_W_M2 = 1250.0
CLEAR_SKY_EXCESS_RATIO = 1.25
CLEAR_SKY_EXCESS_OFFSET_W_M2 = 40.0

# Physical thresholds for audit override_flag at target step T vs T - 24
OVERRIDE_HEAT_THRESHOLD_C = 1.0
OVERRIDE_VENT_THRESHOLD_C = 1.0
OVERRIDE_CO2_THRESHOLD_PPM = 100.0


# ---- psychrometrics (vectorized pure numpy) ---------------------------------


_TETENS_MIN_TEMP_C = -100.0
_TETENS_MAX_TEMP_C = 100.0


def saturation_vapor_pressure_kpa(temp_c: np.ndarray | float) -> np.ndarray:
    """Tetens saturation vapour pressure e_s(T) in kPa for temperature in degC.

    Clips temperatures to ``[-100, 100]`` degC to avoid the numerical pole at
    ``T = -237.3`` degC while preserving NaN propagation for non-finite inputs.
    """

    t = np.asarray(temp_c, dtype=np.float64)
    fin = np.isfinite(t)
    safe_t = np.where(fin, np.clip(t, _TETENS_MIN_TEMP_C, _TETENS_MAX_TEMP_C), 20.0)
    es = 0.61078 * np.exp((17.27 * safe_t) / (safe_t + 237.3))
    return np.where(fin, es, np.nan)


def vpd_from_t_rh(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Vapour pressure deficit (kPa) from air temperature (degC) and RH (%)."""

    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.asarray(rh_pct, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(rh)
    es = np.where(ok, saturation_vapor_pressure_kpa(np.where(ok, t, 20.0)), np.nan)
    vpd = np.maximum(0.0, es * (1.0 - rh / 100.0))
    return np.where(ok, vpd, np.nan)


def absolute_humidity_from_t_rh(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Absolute humidity (g/m^3) from air temperature (degC) and RH (%)."""

    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.asarray(rh_pct, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(rh)
    t_safe = np.where(ok, t, 20.0)
    ea = saturation_vapor_pressure_kpa(t_safe) * (np.where(ok, rh, 0.0) / 100.0)
    ah = GAS_CONST_WATER * ea / (t_safe + 273.15)
    return np.where(ok, np.maximum(0.0, ah), np.nan)


def dew_point_from_t_rh(temp_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Dew point temperature (degC) via inverse Tetens from T (degC) and RH (%)."""

    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.asarray(rh_pct, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(rh) & (rh > 0.0)
    t_safe = np.where(ok, t, 20.0)
    rh_safe = np.clip(np.where(ok, rh, 50.0), 1e-3, 100.0)
    gamma = (17.27 * t_safe) / (t_safe + 237.3) + np.log(rh_safe / 100.0)
    td = (237.3 * gamma) / (17.27 - gamma)
    return np.where(ok, td, np.nan)


def reconstruct_rh_from_t_vpd(temp_c: np.ndarray, vpd_kpa: np.ndarray) -> np.ndarray:
    """Unclipped implied relative humidity (%) from (T, VPD); used for thermodynamic diagnostics."""

    t = np.asarray(temp_c, dtype=np.float64)
    vpd = np.asarray(vpd_kpa, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(vpd)
    es = saturation_vapor_pressure_kpa(np.where(ok, t, 20.0))
    rh = 100.0 * (1.0 - np.where(ok, vpd, 0.0) / np.maximum(es, 1e-9))
    return np.where(ok, rh, np.nan)


def reconstruct_ah_from_t_vpd(temp_c: np.ndarray, vpd_kpa: np.ndarray) -> np.ndarray:
    """Implied conserved absolute humidity (g/m^3) from (T, VPD); used for diagnostics."""

    t = np.asarray(temp_c, dtype=np.float64)
    vpd = np.asarray(vpd_kpa, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(vpd)
    t_safe = np.where(ok, t, 20.0)
    ea = saturation_vapor_pressure_kpa(t_safe) - np.where(ok, vpd, 0.0)
    ah = GAS_CONST_WATER * ea / (t_safe + 273.15)
    return np.where(ok, ah, np.nan)


def air_density_kg_m3(temp_c: float | None) -> float:
    """Dry/moist standard air density (kg/m^3) at sea level from a reference temperature."""

    if temp_c is None or not math.isfinite(temp_c) or not (-40.0 <= temp_c <= 60.0):
        return DEFAULT_AIR_DENSITY
    return STD_PRESSURE_KPA / (R_DRY_AIR * (temp_c + 273.15))


# ---- timestamp & CSV helpers ------------------------------------------------


def _substep_key(text: str | None, interval_minutes: int) -> float | None:
    """Exact chronological sort key in minutes since 1899-12-30 for 5-min ordering."""

    val = _number(text)
    if val is not None:
        return val * 1440.0
    if text is None:
        return None
    stripped = text.strip()
    for pattern in _DATE_PATTERNS:
        try:
            moment = datetime.strptime(stripped, pattern)
        except ValueError:
            continue
        return (moment - _EPOCH).total_seconds() / 60.0
    return None


def _is_cucumber_2018(spec: DatasetSpec) -> bool:
    return spec.id.startswith("agc_cucumber_2018")


def _match_sources(
    fieldnames: list[str],
    table: TableSpec,
    spec: DatasetSpec,
    *,
    exclude_sources: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, tuple[str, ...]]:
    normalized = {_normalize(name): name for name in fieldnames if name}
    sources: dict[str, tuple[str, ...]] = {}
    for name in table.columns:
        excluded = exclude_sources.get(name, frozenset()) if exclude_sources else frozenset()
        matches: set[str] = set()
        for alias in spec.column(name).aliases:
            key = _normalize(alias)
            for candidate, original in normalized.items():
                if candidate in excluded:
                    continue
                if candidate == key or (table.allow_suffix and candidate.startswith(key + "_")):
                    matches.add(original)
        sources[name] = tuple(sorted(matches))
    return sources


def _inspect_deepgreens_vip_corruption(
    root: Path,
    vip_path: Path,
) -> tuple[bool, dict[int, float] | None]:
    """Detect AGC 2018 ``DeepGreens/vip.csv`` corrupted ``VentLeew_Vip`` (duplicate of ``iGrow``).

    Returns ``(exclude_vent_leew, verified_vent_leew_2_by_5min_key)`` where the optional map
    supplies DeepGreens' true leeward setpoint ``VentLeew_Vip_2`` from ``AiCU/vip.csv`` when
    present and verified against ``DeepGreens/vip.csv``; otherwise falls back cleanly to
    DeepGreens' own ``VentWind_Vip``.
    """

    if not vip_path.is_file():
        return False, None

    dg_rows: dict[int, tuple[float | None, float | None, float | None]] = {}
    neg_leew = tot_leew = neg_wind = tot_wind = 0
    with vip_path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return False, None
        norm = {_normalize(n): n for n in reader.fieldnames if n}
        t_col = norm.get("time")
        h_col = norm.get("heattemp_vip")
        vl_col = norm.get("ventleew_vip")
        vw_col = norm.get("ventwind_vip")
        if not t_col or not vl_col or not vw_col:
            return False, None
        for row in reader:
            sk = _substep_key(row.get(t_col), 5)
            if sk is None:
                continue
            mkey = round(sk)
            h_v = _number(row.get(h_col)) if h_col else None
            vl_v = _number(row.get(vl_col))
            vw_v = _number(row.get(vw_col))
            dg_rows[mkey] = (h_v, vl_v, vw_v)
            if h_v is not None:
                if vl_v is not None:
                    tot_leew += 1
                    if vl_v < h_v - 1e-6:
                        neg_leew += 1
                if vw_v is not None:
                    tot_wind += 1
                    if vw_v < h_v - 1e-6:
                        neg_wind += 1

    corrupted = False
    igrow_vip = root / "iGrow" / "vip.csv"
    if igrow_vip.is_file():
        matched = 0
        max_diff = 0.0
        with igrow_vip.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames:
                norm_ig = {_normalize(n): n for n in reader.fieldnames if n}
                t_ig = norm_ig.get("time")
                vl_ig = norm_ig.get("ventleew_vip")
                if t_ig and vl_ig:
                    for row in reader:
                        sk = _substep_key(row.get(t_ig), 5)
                        if sk is None:
                            continue
                        entry = dg_rows.get(round(sk))
                        if entry is None or entry[1] is None:
                            continue
                        v_ig = _number(row.get(vl_ig))
                        if v_ig is None:
                            continue
                        matched += 1
                        diff = abs(entry[1] - v_ig)
                        if diff > max_diff:
                            max_diff = diff
        if matched >= 100 and max_diff <= 1e-4:
            corrupted = True

    if (
        not corrupted
        and tot_leew >= 100
        and tot_wind >= 100
        and (neg_leew / tot_leew) > 0.20
        and (neg_wind / tot_wind) < 0.10
    ):
        corrupted = True

    if not corrupted:
        return False, None

    # Attempt verified recovery of DeepGreens' true leeward setpoint (VentLeew_Vip_2) from AiCU/vip.csv
    aicu_vip = root / "AiCU" / "vip.csv"
    if not aicu_vip.is_file():
        return True, None

    vl2_map: dict[int, float] = {}
    vw_matched = 0
    vw_max_diff = 0.0
    neg_vl2 = tot_vl2 = 0
    with aicu_vip.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return True, None
        norm_ai = {_normalize(n): n for n in reader.fieldnames if n}
        t_ai = norm_ai.get("time")
        vl2_col = norm_ai.get("ventleew_vip_2")
        vw2_col = norm_ai.get("ventwind_vip_2")
        if not t_ai or not vl2_col or not vw2_col:
            return True, None
        for row in reader:
            sk = _substep_key(row.get(t_ai), 5)
            if sk is None:
                continue
            mkey = round(sk)
            dg_entry = dg_rows.get(mkey)
            if dg_entry is None:
                continue
            vl2 = _number(row.get(vl2_col))
            vw2 = _number(row.get(vw2_col))
            if vl2 is not None:
                vl2_map[mkey] = vl2
                if dg_entry[0] is not None:
                    tot_vl2 += 1
                    if vl2 < dg_entry[0] - 1e-6:
                        neg_vl2 += 1
            if vw2 is not None and dg_entry[2] is not None:
                vw_matched += 1
                diff = abs(vw2 - dg_entry[2])
                if diff > vw_max_diff:
                    vw_max_diff = diff

    if vw_matched >= 100 and vw_max_diff <= 1e-4 and tot_vl2 >= 100 and (neg_vl2 / tot_vl2) < 0.10:
        return True, vl2_map
    return True, None


def _dst_tolerant_clear_sky_wageningen(steps: np.ndarray) -> np.ndarray:
    """Clear-sky GHI envelope at Wageningen allowing Monday-00:00 SCADA DST transitions.

    In AGC 2018 (2018-10-28) and AGC 2019 (2020-03-29), the entire Wageningen SCADA system
    (indoor climate, VIP setpoints, AND outdoor weather) stayed synchronized on pre-DST local
    time throughout EU DST transition Sundays and switched together at Monday 00:00. We NEVER
    time-shift weather independently (which would desynchronize weather from indoor climate and
    inject 1-hour future leakage on fall-back Sundays); instead, on DST transition Sundays we
    use ``max(I_clear(t), I_clear(t + delta_h))`` as the spike-rejection ceiling so valid
    dawn/dusk radiation is preserved while pyranometer runaway spikes are still dropped.
    """

    steps_arr = np.asarray(steps, dtype=np.int64)
    ic = clear_sky_radiation_wageningen(steps_arr)
    if steps_arr.size == 0:
        return ic

    day_deltas: dict[int, int] = {}
    for day_idx in {int(st) // 24 for st in steps_arr}:
        day_start_dt = _EPOCH + timedelta(days=day_idx)
        off0 = day_start_dt.replace(tzinfo=WAGENINGEN_TZ).utcoffset()
        off23 = (day_start_dt + timedelta(hours=23)).replace(tzinfo=WAGENINGEN_TZ).utcoffset()
        if off0 is not None and off23 is not None and off0 != off23:
            dh = round((off23 - off0).total_seconds() / 3600.0)
            if dh in (-1, 1):
                day_deltas[day_idx] = dh

    if not day_deltas:
        return ic

    shifted_idx: list[int] = []
    shifted_steps: list[int] = []
    for idx, st in enumerate(steps_arr):
        dh = day_deltas.get(int(st) // 24)
        if dh is not None:
            shifted_idx.append(idx)
            shifted_steps.append(int(st) + dh)
    if shifted_idx:
        ic_alt = clear_sky_radiation_wageningen(np.asarray(shifted_steps, dtype=np.int64))
        out = ic.copy()
        for idx, alt_v in zip(shifted_idx, ic_alt, strict=True):
            if alt_v > out[idx]:
                out[idx] = alt_v
        return out
    return ic


def _clean_weather_radiation(
    hourly: dict[int, dict[str, float]],
    spec: DatasetSpec,
) -> dict[int, dict[str, float]]:
    """Drop unphysical clear-sky pyranometer runaway spikes without desynchronizing clocks."""

    if not hourly or "outside_radiation" not in {c.name for c in spec.columns}:
        return hourly

    rad_steps = np.asarray(
        sorted(st for st, by_col in hourly.items() if "outside_radiation" in by_col),
        dtype=np.int64,
    )
    if rad_steps.size > 0:
        ic_all = _dst_tolerant_clear_sky_wageningen(rad_steps)
        for st_np, ic_val in zip(rad_steps, ic_all, strict=True):
            st_int = int(st_np)
            rad_val = hourly[st_int]["outside_radiation"]
            upper = max(
                CLEAR_SKY_EXCESS_RATIO * float(ic_val) + CLEAR_SKY_EXCESS_OFFSET_W_M2,
                CLEAR_SKY_EXCESS_OFFSET_W_M2,
            )
            if rad_val > upper or rad_val > MAX_5MIN_RADIATION_W_M2:
                del hourly[st_int]["outside_radiation"]
    return hourly


def _raw_mean(
    row: Mapping[str, str | None],
    matched: tuple[str, ...],
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float | None:
    vals: list[float] = []
    for source in matched:
        v = _number(row.get(source))
        if v is None:
            continue
        if lo is not None and v < lo:
            continue
        if hi is not None and v > hi:
            continue
        vals.append(v)
    return fmean(vals) if vals else None


def _read_table_v2(
    path: Path,
    table: TableSpec,
    spec: DatasetSpec,
    *,
    exclude_sources: Mapping[str, frozenset[str]] | None = None,
    extra_vent_leew: Mapping[int, float] | None = None,
) -> dict[int, dict[str, float]]:
    """Read one CSV table with 5-minute pre-aggregation cleaning onto hourly steps."""

    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return {}
        fieldnames = list(reader.fieldnames)
        normalized = {_normalize(name): name for name in fieldnames if name}
        aliases = [_normalize(alias) for alias in table.time_columns]
        time_columns = [normalized[alias] for alias in aliases if alias in normalized]
        if not time_columns:
            raise ValueError(f"no time column {table.time_columns} in {path}")
        sources = _match_sources(fieldnames, table, spec, exclude_sources=exclude_sources)
        rows = list(reader)

    def stamp(row: Mapping[str, str | None]) -> str | None:
        return next((row.get(name) for name in time_columns if row.get(name)), None)

    per_day = spec.steps_per_day
    sub_daily = table.interval_minutes < 1440
    rows_per_day = 1440 // table.interval_minutes
    step_minutes = 1440 // per_day
    day_offsets: dict[str, int] = {}
    if rows and sub_daily and _date_only(stamp(rows[0])):
        # Right-align a partial first day (recording started mid-day) while left-aligning
        # a partial final day (e.g. AGC 2018 meteo.csv 12/7/2018 00:00..01:00).
        day_stamps = [str(stamp(row) or "").strip() for row in rows]
        counts = Counter(day for day in day_stamps if day)
        first_day = next((day for day in day_stamps if day), "")
        for day, count in counts.items():
            day_offsets[day] = max(0, rows_per_day - count) if day == first_day else 0

    occurrences: dict[str, int] = defaultdict(int)
    stamped_rows: list[tuple[float, int, int, Mapping[str, str | None]]] = []
    for row_idx, row in enumerate(rows):
        text = stamp(row)
        if table.time_format == "iso_week":
            step = _week_step(text, int(table.week_year or 0), per_day)
            sort_key = float(step * step_minutes) if step is not None else None
        else:
            step = _step_of(text, per_day)
            sort_key = _substep_key(text, table.interval_minutes)
        if step is None:
            continue
        if sub_daily and _date_only(text):
            day = str(text).strip()
            offset_slots = day_offsets.get(day, 0) + occurrences[day]
            step += offset_slots * table.interval_minutes // step_minutes
            sort_key = float(step * step_minutes + (offset_slots * table.interval_minutes) % step_minutes)
            occurrences[day] += 1
        step += table.delay_steps
        stamped_rows.append((sort_key if sort_key is not None else float(step * step_minutes), row_idx, step, row))

    # Chronological sort ensures 5-min cumulative diffs are always ordered in time.
    stamped_rows.sort(key=lambda item: (item[0], item[1]))

    is_2018 = _is_cucumber_2018(spec)
    declared_names = {col.name for col in spec.columns}
    table_col_set = set(table.columns)

    has_co2_sp = "co2_setpoint_effective" in table_col_set
    has_pipe = "heating_pipe_temperature_effective" in table_col_set
    has_cum_irr = "hourly_irrigation" in table_col_set
    has_heat_sp = "heating_setpoint" in table_col_set
    has_vent_sp = "ventilation_setpoint" in table_col_set
    has_hd_sp = "humidity_deficit_setpoint" in table_col_set
    has_tair = "air_temperature" in table_col_set

    special_cols = {
        "co2_setpoint_effective",
        "heating_pipe_temperature_effective",
        "hourly_irrigation",
        "heating_setpoint",
        "ventilation_setpoint",
        "humidity_deficit_setpoint",
    }
    regular_cols = [(name, spec.column(name), sources[name]) for name in table.columns if name not in special_cols]

    accumulator: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    irr_sum: dict[int, float] = {}
    prev_cum_irr: float | None = None

    for sort_key, _row_idx, step, row in stamped_rows:
        # Read Tair first (needed for 5-min heating pipe excess / effective pipe temp)
        tair_val: float | None = None
        if has_tair:
            tair_spec = spec.column("air_temperature")
            tair_val = _raw_mean(row, sources["air_temperature"], lo=tair_spec.valid_min, hi=tair_spec.valid_max)

        # 1. Regular columns (including air_temperature, relative_humidity, weather, actuators, VIPs, outcomes)
        for name, column, matched in regular_cols:
            if not matched:
                continue
            val = _raw_mean(row, matched)
            if val is None:
                continue
            if name == "outside_radiation" and val > MAX_5MIN_RADIATION_W_M2:
                continue
            if is_2018 and name == "heating_energy_use":
                val = val * KWH_TO_MJ
            elif is_2018 and name == "stem_elongation":
                val = val * MM_TO_CM
            if column.admits(val):
                accumulator[step][name].append(val)

        # 2. Heating & ventilation setpoints (5-min valid-bounded BEFORE hourly averaging + deadband/midpoint)
        heat_val: float | None = None
        if has_heat_sp and sources["heating_setpoint"]:
            heat_spec = spec.column("heating_setpoint")
            heat_val = _raw_mean(
                row, sources["heating_setpoint"], lo=heat_spec.valid_min, hi=heat_spec.valid_max
            )
            if heat_val is not None and heat_spec.admits(heat_val):
                accumulator[step]["heating_setpoint"].append(heat_val)

        vent_val: float | None = None
        if has_vent_sp and (sources["ventilation_setpoint"] or extra_vent_leew is not None):
            vent_spec = spec.column("ventilation_setpoint")
            v_parts: list[float] = []
            for source in sources["ventilation_setpoint"]:
                vv = _number(row.get(source))
                if vv is not None and vent_spec.admits(vv):
                    v_parts.append(vv)
            if extra_vent_leew is not None:
                sup_v = extra_vent_leew.get(round(sort_key))
                if sup_v is not None and vent_spec.admits(sup_v):
                    v_parts.append(sup_v)
            if v_parts:
                vent_val = fmean(v_parts)
                if vent_spec.admits(vent_val):
                    accumulator[step]["ventilation_setpoint"].append(vent_val)

        if heat_val is not None and vent_val is not None:
            if "temp_deadband" in declared_names:
                deadband = vent_val - heat_val
                if spec.column("temp_deadband").admits(deadband):
                    accumulator[step]["temp_deadband"].append(deadband)
            if "temp_target_mid" in declared_names:
                mid = 0.5 * (heat_val + vent_val)
                if spec.column("temp_target_mid").admits(mid):
                    accumulator[step]["temp_target_mid"].append(mid)

        # 3. Humidity deficit setpoint (2018 g/kg -> g/m^3 via leak-free action-temp density)
        if has_hd_sp and sources["humidity_deficit_setpoint"]:
            hd_raw = _raw_mean(row, sources["humidity_deficit_setpoint"], lo=0.0, hi=30.0)
            if hd_raw is not None:
                # Use heating_setpoint (an action, zero realized-Tair leakage) with 1.20 kg/m^3 fallback
                hd_val = hd_raw * air_density_kg_m3(heat_val) if is_2018 else hd_raw
                if spec.column("humidity_deficit_setpoint").admits(hd_val):
                    accumulator[step]["humidity_deficit_setpoint"].append(hd_val)

        # 4. CO2 setpoint 5-min pre-aggregation (eliminate 0/300 ppm off-sentinel distortion)
        if has_co2_sp and sources["co2_setpoint_effective"]:
            co2_raw = _raw_mean(row, sources["co2_setpoint_effective"], lo=0.0, hi=5000.0)
            if co2_raw is not None:
                eff = max(CO2_AMBIENT_FLOOR_PPM, co2_raw)
                if spec.column("co2_setpoint_effective").admits(eff):
                    accumulator[step]["co2_setpoint_effective"].append(eff)
                if "co2_dosing_duty_cycle" in declared_names:
                    accumulator[step]["co2_dosing_duty_cycle"].append(
                        1.0 if co2_raw > CO2_AMBIENT_FLOOR_PPM else 0.0
                    )

        # 5. Heating pipe 5-min pre-aggregation (eliminate 0 degC off-pipe sentinel distortion)
        if has_pipe and sources["heating_pipe_temperature_effective"]:
            pipe_raw = _raw_mean(row, sources["heating_pipe_temperature_effective"], lo=0.0, hi=100.0)
            if pipe_raw is not None:
                active = pipe_raw > PIPE_ACTIVE_THRESHOLD_C
                if "heating_pipe_duty_cycle" in declared_names:
                    accumulator[step]["heating_pipe_duty_cycle"].append(1.0 if active else 0.0)
                if tair_val is not None:
                    if "heating_pipe_excess" in declared_names:
                        excess = max(0.0, pipe_raw - tair_val)
                        if spec.column("heating_pipe_excess").admits(excess):
                            accumulator[step]["heating_pipe_excess"].append(excess)
                    pipe_eff = pipe_raw if active else tair_val
                    if spec.column("heating_pipe_temperature_effective").admits(pipe_eff):
                        accumulator[step]["heating_pipe_temperature_effective"].append(pipe_eff)
                elif active and spec.column("heating_pipe_temperature_effective").admits(pipe_raw):
                    accumulator[step]["heating_pipe_temperature_effective"].append(pipe_raw)

        # 6. Hourly irrigation: 5-min non-negative diff summed per hour.
        #    On a genuine daily accumulator reset (cum_raw <= 0.5 * prev_cum_irr), record the
        #    post-reset first dose `cum_raw`; on minor negative counter jitter (e.g. 2.0 -> 1.9
        #    just before reset), record 0.0 to avoid phantom irrigation spikes.
        if has_cum_irr and sources["hourly_irrigation"]:
            cum_raw = _raw_mean(row, sources["hourly_irrigation"], lo=0.0, hi=1000.0)
            if cum_raw is not None:
                if step not in irr_sum:
                    irr_sum[step] = 0.0
                if prev_cum_irr is not None:
                    if cum_raw < prev_cum_irr:
                        delta_irr = cum_raw if cum_raw <= 0.5 * prev_cum_irr else 0.0
                    else:
                        delta_irr = cum_raw - prev_cum_irr
                    irr_sum[step] += max(0.0, delta_irr)
                prev_cum_irr = cum_raw

    hourly: dict[int, dict[str, float]] = {
        step: {name: fmean(vals) for name, vals in by_col.items() if vals}
        for step, by_col in accumulator.items()
    }
    if irr_sum:
        irr_spec = spec.column("hourly_irrigation")
        for step, total in irr_sum.items():
            if irr_spec.admits(total):
                hourly.setdefault(step, {})["hourly_irrigation"] = total
    if table.scope == "dataset" and "outside_radiation" in table_col_set:
        hourly = _clean_weather_radiation(hourly, spec)
    return hourly


def _apply_declared_derived(arrays: dict[str, np.ndarray], spec: DatasetSpec) -> None:
    for item in spec.derived:
        parts = [arrays.get(name) for name in item.inputs]
        if item.op == "sum":
            if any(part is None for part in parts):
                continue
            out = np.zeros_like(parts[0], dtype=np.float64)
            ok = np.ones(out.shape[0], dtype=bool)
            for part in parts:
                assert part is not None
                ok &= np.isfinite(part)
                out = out + np.where(np.isfinite(part), part, 0.0)
            arrays[item.name] = np.where(ok, out, np.nan)
        else:
            left, right = parts
            if left is None or right is None:
                continue
            ok = np.isfinite(left) & np.isfinite(right)
            arrays[item.name] = np.where(ok, left - right, np.nan)


def _clip_or_mask_valid(values: np.ndarray, spec: DatasetSpec, name: str) -> np.ndarray:
    col = spec.column(name)
    ok = np.isfinite(values)
    if col.valid_min is not None:
        ok &= values >= col.valid_min
    if col.valid_max is not None:
        ok &= values <= col.valid_max
    return np.where(ok, values, np.nan)


def _compute_override_flag(steps: np.ndarray, arrays: Mapping[str, np.ndarray], season_steps: int = 24) -> np.ndarray:
    """Compute target-time ``override_flag`` at each step T relative to T - 24 (DST-gap safe).

    Flags step ``T`` as ``1.0`` (override) if any atomic climate setpoint deviates from its
    same-clock value 24 hours earlier by at least a physical threshold:
    - ``|heating_setpoint(T) - heating_setpoint(T - 24)| >= 1.0 degC``
    - ``|ventilation_setpoint(T) - ventilation_setpoint(T - 24)| >= 1.0 degC``
    - ``|co2_setpoint_effective(T) - co2_setpoint_effective(T - 24)| >= 100.0 ppm``

    Emits ``NaN`` strictly when NO monitored setpoint has a finite ``(T, T - 24)`` pair
    (e.g. warmup hours or all-NaN setpoint windows), while remaining finite whenever at
    least one setpoint pair is observed (preserving single-column winter missingness).
    """

    n = steps.shape[0]
    flags = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return flags

    t0 = int(steps[0])
    span = int(steps[-1] - t0) + 1
    lookup = np.full(span, -1, dtype=np.int64)
    lookup[steps - t0] = np.arange(n, dtype=np.int64)

    prev_steps = steps - season_steps
    in_span = (prev_steps >= t0) & (prev_steps <= int(steps[-1]))
    safe_rel = np.where(in_span, prev_steps - t0, 0)
    prev_idx = np.where(in_span, lookup[safe_rel], -1)
    has_prev = prev_idx >= 0
    safe_prev = np.where(has_prev, prev_idx, 0)

    thresholds = (
        ("heating_setpoint", OVERRIDE_HEAT_THRESHOLD_C),
        ("ventilation_setpoint", OVERRIDE_VENT_THRESHOLD_C),
        ("co2_setpoint_effective", OVERRIDE_CO2_THRESHOLD_PPM),
    )
    any_evaluable = np.zeros(n, dtype=bool)
    override = np.zeros(n, dtype=bool)
    for col, threshold in thresholds:
        arr = arrays.get(col)
        if arr is None:
            continue
        pair_ok = has_prev & np.isfinite(arr) & np.isfinite(arr[safe_prev])
        any_evaluable |= pair_ok
        diff = np.abs(arr - arr[safe_prev])
        override |= pair_ok & (diff >= threshold)
    flags[any_evaluable] = 0.0
    flags[override] = 1.0
    return flags


def _add_hourly_derived_columns(
    steps: np.ndarray,
    arrays: dict[str, np.ndarray],
    spec: DatasetSpec,
) -> None:
    """Add hourly psychrometric states, fallback deadband/mid, declared derived columns, and audit flag."""

    declared = {col.name for col in spec.columns}
    _apply_declared_derived(arrays, spec)

    # Fallback hourly deadband/midpoint if heat & vent arrived from separate tables
    if "heating_setpoint" in arrays and "ventilation_setpoint" in arrays:
        h = arrays["heating_setpoint"]
        v = arrays["ventilation_setpoint"]
        both = np.isfinite(h) & np.isfinite(v)
        if "temp_deadband" in declared:
            calc = _clip_or_mask_valid(np.where(both, v - h, np.nan), spec, "temp_deadband")
            if "temp_deadband" not in arrays:
                arrays["temp_deadband"] = calc
            else:
                arrays["temp_deadband"] = np.where(np.isfinite(arrays["temp_deadband"]), arrays["temp_deadband"], calc)
        if "temp_target_mid" in declared:
            calc = _clip_or_mask_valid(np.where(both, 0.5 * (h + v), np.nan), spec, "temp_target_mid")
            if "temp_target_mid" not in arrays:
                arrays["temp_target_mid"] = calc
            else:
                arrays["temp_target_mid"] = np.where(
                    np.isfinite(arrays["temp_target_mid"]), arrays["temp_target_mid"], calc
                )

    # Derived indoor physical states from cleaned hourly T and RH (exact algebraic identity at hourly level)
    if "air_temperature" in arrays and "relative_humidity" in arrays:
        t_arr = arrays["air_temperature"]
        rh_arr = arrays["relative_humidity"]
        if "vpd_kpa" in declared:
            arrays["vpd_kpa"] = _clip_or_mask_valid(vpd_from_t_rh(t_arr, rh_arr), spec, "vpd_kpa")
        if "absolute_humidity" in declared:
            arrays["absolute_humidity"] = _clip_or_mask_valid(
                absolute_humidity_from_t_rh(t_arr, rh_arr), spec, "absolute_humidity"
            )
        if "dew_point" in declared:
            arrays["dew_point"] = _clip_or_mask_valid(dew_point_from_t_rh(t_arr, rh_arr), spec, "dew_point")

    # Evaluation-only audit marker (never an input)
    if "override_flag" in declared:
        arrays["override_flag"] = _compute_override_flag(steps, arrays)


def _episode_nwp_vintages(
    spec: DatasetSpec,
    steps: np.ndarray,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    vintage_cols = {col.name: col for col in spec.vintage_columns}
    if not vintage_cols:
        return {}
    max_h = max((col.max_horizon or DEFAULT_MAX_HORIZON) for col in vintage_cols.values())
    weather = {
        past_col: arrays[past_col]
        for past_col, nwp_col in NWP_COLUMN_MAP
        if nwp_col in vintage_cols and past_col in arrays
    }
    if not weather:
        return {}
    generated = generate_nwp_vintages(spec.id, steps, weather, max_horizon=max_h)
    return {
        name: generated[name][:, : (vintage_cols[name].max_horizon or max_h)]
        for name in vintage_cols
        if name in generated
    }


def greenhouse_source_files(spec: DatasetSpec, root: Path) -> list[Path]:
    files: list[Path] = []
    for directory in sorted(path.parent for path in root.glob(spec.episodes)):
        for table in spec.tables:
            path = (root if table.scope == "dataset" else directory) / table.file
            if path.is_file():
                files.append(path)
    return sorted(set(files))


def load_greenhouse_tables(spec: DatasetSpec, root: Path) -> Frame:
    """Load AGC 2018/2019 greenhouse tables into a v2 ``Frame`` with 3D NWP vintages."""

    if not spec.tables:
        raise ValueError(f"{spec.id} declares no tables")
    primary = spec.tables[0]
    if primary.scope != "episode":
        raise ValueError(f"{spec.id}: the first table must be per episode")
    directories = sorted(path.parent for path in root.glob(spec.episodes))
    if not directories:
        raise FileNotFoundError(f"no episodes match {spec.episodes} under {root}")

    shared: dict[Path, dict[int, dict[str, float]]] = {}
    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages_by_ep: dict[str, dict[str, np.ndarray]] = {}
    vintage_names = {col.name for col in spec.vintage_columns}

    for directory in directories:
        tables = []
        for table in spec.tables:
            path = (root if table.scope == "dataset" else directory) / table.file
            if table.scope == "dataset":
                if path not in shared:
                    shared[path] = _read_table_v2(path, table, spec)
                tables.append(shared[path])
            else:
                exclude_sources: dict[str, frozenset[str]] | None = None
                extra_vent_leew: dict[int, float] | None = None
                if _is_cucumber_2018(spec) and directory.name == "DeepGreens" and table.file == "vip.csv":
                    exclude_vl, vl2_map = _inspect_deepgreens_vip_corruption(root, path)
                    if exclude_vl:
                        exclude_sources = {"ventilation_setpoint": frozenset({"ventleew_vip"})}
                        extra_vent_leew = vl2_map
                tables.append(
                    _read_table_v2(
                        path,
                        table,
                        spec,
                        exclude_sources=exclude_sources,
                        extra_vent_leew=extra_vent_leew,
                    )
                )
        if not tables[0]:
            raise ValueError(f"primary table {primary.file} is empty for {directory.name}")

        steps = np.asarray(sorted(tables[0]), dtype=np.int64)
        position = {int(step): index for index, step in enumerate(steps)}
        values: dict[str, np.ndarray] = {}
        for table_values in tables:
            for step, by_column in table_values.items():
                index = position.get(int(step))
                if index is None:
                    continue
                for name, value in by_column.items():
                    if name in vintage_names:
                        continue
                    buf = values.get(name)
                    if buf is None:
                        buf = np.full(steps.size, np.nan, dtype=np.float64)
                        values[name] = buf
                    buf[index] = value

        _add_hourly_derived_columns(steps, values, spec)
        kept = {name: arr for name, arr in values.items() if np.any(np.isfinite(arr))}
        missing = [
            col.name
            for col in spec.columns
            if col.required and col.name not in vintage_names and col.name not in kept
        ]
        if missing:
            raise ValueError(f"episode {directory.name} lacks required columns: {', '.join(missing)}")

        ep_vint = _episode_nwp_vintages(spec, steps, kept)
        episodes.append((directory.name, steps, kept))
        if ep_vint:
            vintages_by_ep[directory.name] = ep_vint

    specs_1d = {col.name: col for col in spec.columns if col.name not in vintage_names}
    vintage_specs = {col.name: col for col in spec.vintage_columns}
    return Frame.build(
        spec.id,
        spec.step,
        episodes,
        specs_1d,
        vintages=vintages_by_ep or None,
        vintage_specs=vintage_specs or None,
    )


def upgrade_v1_frame_to_v2(
    v1_frame: Frame,
    spec: DatasetSpec,
    *,
    raw_root: Path | None = None,
    prefer_raw: bool = True,
) -> Frame:
    """Upgrade a cached hourly v1 greenhouse ``Frame`` to a v2 ``Frame`` matching ``spec``.

    When ``prefer_raw=True`` (default) and raw 5-minute CSV archives are available under
    ``raw_root`` or ``$ECOGYM_DATA_ROOT/<spec.path>``, prefers direct :func:`load_greenhouse_tables`
    to avoid degraded hourly approximations (2019 ``*_sp``/``*_vip`` mixing and uncleaned 5-min
    sentinels). Falls back to hourly upgrade with an explicit ``UserWarning`` only when raw CSVs
    are absent.
    """

    is_2018 = _is_cucumber_2018(spec)
    v1_is_2018 = v1_frame.dataset_id.startswith("agc_cucumber_2018")
    v1_is_2019 = v1_frame.dataset_id.startswith("agc_tomato_2019")
    if (is_2018 and v1_is_2019) or ((not is_2018) and v1_is_2018):
        raise ValueError(
            f"cannot upgrade v1 frame {v1_frame.dataset_id!r} to mismatched v2 spec {spec.id!r}"
        )

    if prefer_raw:
        from ...data.catalog import data_root

        cand_root = raw_root if raw_root is not None else (data_root() / spec.path)
        if cand_root.is_dir():
            raw_eps = {p.parent.name for p in cand_root.glob(spec.episodes) if p.is_file()}
            if v1_frame.episode_ids and set(v1_frame.episode_ids).issubset(raw_eps):
                loaded = load_greenhouse_tables(spec, cand_root)
                if set(v1_frame.episode_ids) != set(loaded.episode_ids):
                    return loaded.select(v1_frame.episode_ids)
                return loaded

    warnings.warn(
        f"upgrade_v1_frame_to_v2({v1_frame.dataset_id!r} -> {spec.id!r}): raw 5-minute CSVs "
        "not found; falling back to approximate hourly v1 upgrade (2019 *_sp/*_vip separation "
        "and 5-minute off-sentinel cleaning are degraded relative to load_greenhouse_tables).",
        UserWarning,
        stacklevel=2,
    )

    declared_1d = {col.name for col in spec.columns if col.max_horizon is None}
    vintage_specs = {col.name: col for col in spec.vintage_columns}
    specs_1d = {col.name: col for col in spec.columns if col.max_horizon is None}

    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages_by_ep: dict[str, dict[str, np.ndarray]] = {}

    for ep_name in v1_frame.episode_ids:
        rows = v1_frame.episode_rows(ep_name)
        keep = v1_frame.present[rows]
        steps = np.asarray(v1_frame.time[rows][keep], dtype=np.int64)
        src = {name: np.asarray(arr[rows][keep], dtype=np.float64) for name, arr in v1_frame.columns.items()}
        out: dict[str, np.ndarray] = {}

        # Copy directly matching columns with v2 validity bounds
        skip_direct = {
            "co2_setpoint",
            "heating_pipe_temperature",
            "ventilation_temperature_setpoint",
            "cumulative_irrigation",
            "humidity_deficit_setpoint",
            "heating_energy_use",
            "stem_elongation",
            "heating_setpoint",
            "ventilation_setpoint",
        }
        for name, arr in src.items():
            if name in skip_direct or name not in declared_1d:
                continue
            out[name] = _clip_or_mask_valid(arr, spec, name)

        # Clear-sky upper plausibility guard on outside_radiation (DST-Sunday tolerant)
        if "outside_radiation" in out and steps.size > 0:
            ic = _dst_tolerant_clear_sky_wageningen(steps)
            upper = np.maximum(
                CLEAR_SKY_EXCESS_RATIO * ic + CLEAR_SKY_EXCESS_OFFSET_W_M2,
                CLEAR_SKY_EXCESS_OFFSET_W_M2,
            )
            rad = out["outside_radiation"]
            out["outside_radiation"] = np.where(
                np.isfinite(rad) & (rad <= upper) & (rad <= MAX_5MIN_RADIATION_W_M2), rad, np.nan
            )

        # Heating & ventilation setpoints (cross-crop unified names + bounds)
        if "heating_setpoint" in src and "heating_setpoint" in declared_1d:
            out["heating_setpoint"] = _clip_or_mask_valid(src["heating_setpoint"], spec, "heating_setpoint")
        vent_src = src.get("ventilation_setpoint")
        if vent_src is None:
            vent_src = src.get("ventilation_temperature_setpoint")
        if vent_src is not None and "ventilation_setpoint" in declared_1d:
            out["ventilation_setpoint"] = _clip_or_mask_valid(vent_src, spec, "ventilation_setpoint")

        # Humidity deficit setpoint (2018 g/kg -> g/m^3 using leak-free heating_setpoint density)
        if "humidity_deficit_setpoint" in src and "humidity_deficit_setpoint" in declared_1d:
            hd_raw = src["humidity_deficit_setpoint"]
            if is_2018:
                heat_ref = out.get("heating_setpoint", np.full(steps.size, np.nan))
                rho = np.array(
                    [air_density_kg_m3(float(x) if np.isfinite(x) else None) for x in heat_ref],
                    dtype=np.float64,
                )
                hd_conv = hd_raw * rho
            else:
                hd_conv = hd_raw
            out["humidity_deficit_setpoint"] = _clip_or_mask_valid(hd_conv, spec, "humidity_deficit_setpoint")

        # Heating energy use (2018 kWh -> MJ) and stem_elongation (2018 mm/week -> cm/week)
        if "heating_energy_use" in src and "heating_energy_use" in declared_1d:
            energy = src["heating_energy_use"] * (KWH_TO_MJ if is_2018 else 1.0)
            out["heating_energy_use"] = _clip_or_mask_valid(energy, spec, "heating_energy_use")
        if "stem_elongation" in src and "stem_elongation" in declared_1d:
            stem = src["stem_elongation"] * (MM_TO_CM if is_2018 else 1.0)
            out["stem_elongation"] = _clip_or_mask_valid(stem, spec, "stem_elongation")

        # CO2 setpoint effective & duty cycle (hourly fallback from v1 co2_setpoint)
        if "co2_setpoint" in src:
            co2_raw = src["co2_setpoint"]
            ok = np.isfinite(co2_raw) & (co2_raw >= 0.0) & (co2_raw <= 5000.0)
            if "co2_setpoint_effective" in declared_1d:
                out["co2_setpoint_effective"] = _clip_or_mask_valid(
                    np.where(ok, np.maximum(CO2_AMBIENT_FLOOR_PPM, co2_raw), np.nan),
                    spec,
                    "co2_setpoint_effective",
                )
            if "co2_dosing_duty_cycle" in declared_1d:
                out["co2_dosing_duty_cycle"] = np.where(
                    ok, np.where(co2_raw > CO2_AMBIENT_FLOOR_PPM, 1.0, 0.0), np.nan
                )

        # Heating pipe effective, duty cycle & excess (hourly fallback from v1 PipeLow)
        if "heating_pipe_temperature" in src:
            pipe = src["heating_pipe_temperature"]
            tair = out.get("air_temperature", np.full(steps.size, np.nan))
            ok_p = np.isfinite(pipe) & (pipe >= 0.0) & (pipe <= 100.0)
            active = ok_p & (pipe > PIPE_ACTIVE_THRESHOLD_C)
            if "heating_pipe_duty_cycle" in declared_1d:
                out["heating_pipe_duty_cycle"] = np.where(ok_p, np.where(active, 1.0, 0.0), np.nan)
            if "heating_pipe_excess" in declared_1d:
                ok_both = ok_p & np.isfinite(tair)
                out["heating_pipe_excess"] = _clip_or_mask_valid(
                    np.where(ok_both, np.maximum(0.0, pipe - tair), np.nan), spec, "heating_pipe_excess"
                )
            if "heating_pipe_temperature_effective" in declared_1d:
                eff_pipe = np.where(active, pipe, np.where(ok_p & np.isfinite(tair), tair, np.nan))
                out["heating_pipe_temperature_effective"] = _clip_or_mask_valid(
                    eff_pipe, spec, "heating_pipe_temperature_effective"
                )

        # Hourly irrigation (hourly non-negative diff from v1 Cum_irr; preserve genuine reset dose)
        if "cumulative_irrigation" in src and "hourly_irrigation" in declared_1d:
            cum = src["cumulative_irrigation"]
            irr = np.full(steps.size, np.nan, dtype=np.float64)
            prev: float | None = None
            for idx, val in enumerate(cum):
                if np.isfinite(val) and val >= 0.0:
                    fval = float(val)
                    if prev is None:
                        irr[idx] = 0.0
                    elif fval < prev:
                        irr[idx] = fval if fval <= 0.5 * prev else 0.0
                    else:
                        irr[idx] = max(0.0, fval - prev)
                    prev = fval
            out["hourly_irrigation"] = _clip_or_mask_valid(irr, spec, "hourly_irrigation")

        _add_hourly_derived_columns(steps, out, spec)
        kept = {name: arr for name, arr in out.items() if np.any(np.isfinite(arr))}
        ep_vint = _episode_nwp_vintages(spec, steps, kept)
        episodes.append((ep_name, steps, kept))
        if ep_vint:
            vintages_by_ep[ep_name] = ep_vint

    return Frame.build(
        spec.id,
        spec.step,
        episodes,
        specs_1d,
        vintages=vintages_by_ep or None,
        vintage_specs=vintage_specs or None,
    )


register_loader("greenhouse_tables", load_greenhouse_tables, files=greenhouse_source_files, revision="v2.2")

__all__ = [
    "CLEAR_SKY_EXCESS_OFFSET_W_M2",
    "CLEAR_SKY_EXCESS_RATIO",
    "CO2_AMBIENT_FLOOR_PPM",
    "DEFAULT_AIR_DENSITY",
    "GAS_CONST_WATER",
    "KWH_TO_MJ",
    "MAX_5MIN_RADIATION_W_M2",
    "MM_TO_CM",
    "OVERRIDE_CO2_THRESHOLD_PPM",
    "OVERRIDE_HEAT_THRESHOLD_C",
    "OVERRIDE_VENT_THRESHOLD_C",
    "PIPE_ACTIVE_THRESHOLD_C",
    "absolute_humidity_from_t_rh",
    "air_density_kg_m3",
    "dew_point_from_t_rh",
    "greenhouse_source_files",
    "load_greenhouse_tables",
    "reconstruct_ah_from_t_vpd",
    "reconstruct_rh_from_t_vpd",
    "saturation_vapor_pressure_kpa",
    "upgrade_v1_frame_to_v2",
    "vpd_from_t_rh",
]
