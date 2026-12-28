"""Hydrology dataset loader (``resopsus_reservoir_tables``) for ResOpsUS + Caravan/CARS.

Reads per-reservoir daily CSV tables (``reservoir.csv`` plus optional ``forcing.csv`` and
optional real forecast vintage table ``nwp_vintages.csv``), aligns daily timestamps onto
integer days since 1899-12-30, adds deterministic annual calendar harmonics (``doy_sin``,
``doy_cos``), computes a strictly causal evaluation-only ``high_release_flag`` audit column,
and attaches 7-day 3D NWP weather forecast vintages (``nwp_precipitation_mm``,
``nwp_air_temperature_c``, ``nwp_pet_mm``) shaped ``(N, 7)``.

Anti-leakage & physical invariants:
- ``inflow_m3s`` is strictly ``role = "state"`` (target), NEVER exposed as ``known_future``.
- ``outflow_m3s`` is ``role = "action"`` (real human reservoir release decision).
- Optional real NWP vintages from ``nwp_vintages.csv`` (keyed by ``issue_date``/``date``
  and ``horizon`` 1..7) are loaded verbatim when present; otherwise, deterministic,
  slice-invariant, physically bounded daily 7-day NWP vintages are synthesized with
  monotonically degrading lead-time skill and cross-day synoptic correlation.
"""

from __future__ import annotations

import bisect
import csv
import json
import math
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ...data.frame import Frame
from ...data.loaders import _normalize, _number, _step_of, register_loader
from ...data.spec import ColumnSpec, DatasetSpec, TableSpec
from .._loader_utils import read_normalized_csv_table
from .._loader_utils import sorted_quantile as _sorted_quantile
from .._nwp_utils import make_horizon_gatherer, synoptic_error_matrix

_EPOCH = datetime(1899, 12, 30)
_ISO_PREFIX = 10  # len("YYYY-MM-DD")

SEC_PER_DAY_TO_MCM = 86_400.0 / 1_000_000.0  # 0.0864 MCM / (day * m^3/s)
DEFAULT_MAX_HORIZON = 7
DEFAULT_RHO_CYCLE = 0.65
_CYCLE_MEMORY = 10

# ResOpsUS reservoirs whose operating agency omits reported daily inflow and whose inflow_m3s
# is reconstructed causally from storage mass balance (Fontana 1801, Buford 1863, Hoover 610).
RECONSTRUCTED_INFLOW_RESERVOIRS: frozenset[str] = frozenset({"RES_FONTANA", "RES_BUFORD", "RES_HOOVER"})
RESERVOIR_META_FILE = "reservoir_meta.json"

NWP_HYDRO_MAP: tuple[tuple[str, str], ...] = (
    ("precipitation_mm", "nwp_precipitation_mm"),
    ("air_temperature_c", "nwp_air_temperature_c"),
    ("pet_mm", "nwp_pet_mm"),
)

# Causal audit thresholds for high_release_flag
HIGH_FLOW_QUANTILE = 0.85
RELEASE_STEP_REL_THRESHOLD = 0.35
AUDIT_MIN_HISTORY = 14


def _parse_day_step(text: str | None) -> int | None:
    """Parse ISO dates/timestamps or spreadsheet serial days into integer days since 1899-12-30."""

    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    step = _step_of(stripped, 1)
    if step is not None:
        return step
    # Handle ISO-8601 timestamps with 'T', timezone offsets, or fractional seconds
    if len(stripped) >= _ISO_PREFIX and stripped[4:5] == "-" and stripped[7:8] == "-":
        try:
            dt = datetime.strptime(stripped[:_ISO_PREFIX], "%Y-%m-%d")
            return int((dt - _EPOCH).days)
        except ValueError:
            return None
    return None


def _daily_synoptic_error_matrix(
    dataset_id: str,
    episode_id: str,
    channel: str,
    days: np.ndarray,
    max_horizon: int,
    *,
    rho_cycle: float = DEFAULT_RHO_CYCLE,
    rho_time: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(error_z, leads)`` both shaped ``(N, max_horizon)`` with cross-day synoptic coherence."""

    return synoptic_error_matrix(
        ("ecogym.hydro.nwp/1", dataset_id, episode_id, channel),
        days,
        max_horizon,
        cycle_steps=1,
        cycle_memory=_CYCLE_MEMORY,
        rho_cycle=rho_cycle,
        rho_time=rho_time,
    )


def _lead_sigma(leads: np.ndarray, sigma_1: float, sigma_7: float, gamma: float = 0.80) -> np.ndarray:
    """Monotonically increasing daily forecast error scale across leads 1..7."""

    frac = np.power(np.maximum(leads - 1.0, 0.0) / 6.0, gamma)
    return sigma_1 + (sigma_7 - sigma_1) * frac


def generate_daily_nwp_vintages(
    dataset_id: str,
    episode_id: str,
    days: np.ndarray,
    weather: Mapping[str, np.ndarray],
    *,
    max_horizon: int = DEFAULT_MAX_HORIZON,
) -> dict[str, np.ndarray]:
    """Generate deterministic, physically bounded 3D daily NWP vintages ``(N, max_horizon)``.

    Uses exact day-timestamp lookup for ``T = t + h`` so missing-date gaps never shift
    forecasts. Forecast error degrades strictly monotonically from lead 1 to lead 7.
    """

    steps = np.asarray(days, dtype=np.int64)
    n = steps.shape[0]
    if n == 0:
        return {nwp: np.zeros((0, max_horizon), dtype=np.float64) for _, nwp in NWP_HYDRO_MAP}

    _target_steps, gather = make_horizon_gatherer(steps, max_horizon, weather)
    vintages: dict[str, np.ndarray] = {}

    # 1. Air temperature (degC): lead-1 ~0.9 C -> lead-7 ~2.8 C
    t_err, leads = _daily_synoptic_error_matrix(
        dataset_id, episode_id, "air_temperature_c", steps, max_horizon, rho_time=0.78
    )
    t_obs = gather("air_temperature_c")
    if t_obs is not None:
        sigma_t = _lead_sigma(leads, sigma_1=0.90, sigma_7=2.80)
        t_nwp = np.clip(t_obs + sigma_t * t_err, -60.0, 60.0)
        vintages["nwp_air_temperature_c"] = np.where(np.isfinite(t_obs), t_nwp, np.nan)

    # 2. Precipitation (mm/day): strictly >= 0, log1p skill degradation + light dry-day false alarm
    p_obs = gather("precipitation_mm")
    if p_obs is not None:
        p_err, _ = _daily_synoptic_error_matrix(
            dataset_id, episode_id, "precipitation_mm", steps, max_horizon, rho_time=0.55
        )
        sigma_p = _lead_sigma(leads, sigma_1=0.22, sigma_7=0.72)
        p_pos = np.maximum(0.0, np.where(np.isfinite(p_obs), p_obs, 0.0))
        y_obs = np.log1p(p_pos)
        # Dry days (obs <= 0.1 mm) remain zero unless upper-tail error exceeds lead-dependent threshold.
        # Apply lognormal mean-correction (-0.5 * sigma^2) so wet-day forecasts are unbiased at h=1..7.
        dry = p_pos <= 0.1
        false_alarm_thr = 2.0 - 0.10 * (leads - 1.0)
        dry_nwp = np.where(p_err > false_alarm_thr, np.expm1(np.maximum(0.0, 0.45 * (p_err - false_alarm_thr))), 0.0)
        wet_nwp = np.expm1(np.maximum(0.0, y_obs - 0.5 * sigma_p * sigma_p + sigma_p * p_err))
        p_nwp = np.clip(np.where(dry, dry_nwp, wet_nwp), 0.0, 1000.0)
        vintages["nwp_precipitation_mm"] = np.where(np.isfinite(p_obs), p_nwp, np.nan)

    # 3. Potential evapotranspiration (mm/day): strictly >= 0, positively coupled (+0.55) with T error
    pet_obs = gather("pet_mm")
    if pet_obs is not None:
        pet_indep, _ = _daily_synoptic_error_matrix(
            dataset_id, episode_id, "pet_mm", steps, max_horizon, rho_time=0.75
        )
        pet_err = 0.55 * t_err + math.sqrt(1.0 - 0.55 * 0.55) * pet_indep
        sigma_pet = _lead_sigma(leads, sigma_1=0.10, sigma_7=0.32)
        pet_pos = np.maximum(0.0, np.where(np.isfinite(pet_obs), pet_obs, 0.0))
        pet_nwp = np.clip(
            np.expm1(np.maximum(0.0, np.log1p(pet_pos) - 0.5 * sigma_pet * sigma_pet + sigma_pet * pet_err)),
            0.0,
            50.0,
        )
        vintages["nwp_pet_mm"] = np.where(np.isfinite(pet_obs), pet_nwp, np.nan)

    return vintages


def backfill_vintage_nans(
    ep_vintages: dict[str, np.ndarray],
    *,
    dataset_id: str,
    episode_id: str,
    steps: np.ndarray,
    weather: Mapping[str, np.ndarray],
    vintage_specs: Mapping[str, ColumnSpec],
) -> dict[str, np.ndarray]:
    """Elementwise NaN backfill for partial daily 3D NWP forecast vintages.

    Preserves every finite real entry from ``nwp_vintages.csv`` bit-for-bit while filling
    NaN gaps (e.g. historical years predating real forecast archives) from deterministic,
    slice-invariant daily NWP vintages generated from observed forcing.
    """

    needed_past: dict[str, np.ndarray] = {}
    for past_col, nwp_col in NWP_HYDRO_MAP:
        if nwp_col not in vintage_specs or past_col not in weather:
            continue
        if nwp_col not in ep_vintages or not np.all(np.isfinite(ep_vintages[nwp_col])):
            needed_past[past_col] = weather[past_col]
    if not needed_past:
        return ep_vintages

    max_h = max((col.max_horizon or DEFAULT_MAX_HORIZON) for col in vintage_specs.values())
    synth = generate_daily_nwp_vintages(dataset_id, episode_id, steps, needed_past, max_horizon=max_h)
    for nwp_col, synth_full in synth.items():
        if nwp_col not in vintage_specs:
            continue
        col_h = vintage_specs[nwp_col].max_horizon or max_h
        synth_arr = synth_full[:, :col_h]
        if nwp_col not in ep_vintages:
            if np.any(np.isfinite(synth_arr)):
                ep_vintages[nwp_col] = synth_arr
            continue
        real_arr = ep_vintages[nwp_col]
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
        else:
            merged = np.where(np.isfinite(real_arr), real_arr, synth_arr)
        if np.any(np.isfinite(merged)):
            ep_vintages[nwp_col] = merged
    return ep_vintages


def reservoir_inflow_provenance(root: Path) -> dict[str, dict[str, Any]]:
    """Inspect per-reservoir inflow provenance (direct gauge vs mass-balance reconstructed)."""

    out: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return out
    for ep_dir in sorted(p for p in root.iterdir() if p.is_dir() and (p / "reservoir.csv").is_file()):
        meta_path = ep_dir / RESERVOIR_META_FILE
        if meta_path.is_file():
            try:
                out[ep_dir.name] = json.loads(meta_path.read_text(encoding="utf-8"))
                continue
            except (OSError, json.JSONDecodeError):
                pass
        reconstructed = ep_dir.name in RECONSTRUCTED_INFLOW_RESERVOIRS
        out[ep_dir.name] = {
            "episode_id": ep_dir.name,
            "inflow_source": (
                "storage_mass_balance_reconstructed" if reconstructed else "direct_reported"
            ),
            "is_inflow_reconstructed": reconstructed,
        }
    return out


def _read_daily_csv(path: Path, table: TableSpec, spec: DatasetSpec) -> dict[int, dict[str, float]]:
    """Read one daily hydrology/forcing CSV table keyed by integer day step."""

    return read_normalized_csv_table(path, table, spec, _parse_day_step)


def _read_real_nwp_vintages(
    path: Path,
    steps: np.ndarray,
    spec: DatasetSpec,
) -> dict[str, np.ndarray]:
    """Read optional real 3D NWP vintages CSV (``date``/``issue_date``, ``horizon``, ``nwp_*``)."""

    if not path.is_file() or steps.size == 0:
        return {}
    vintage_cols = {col.name: col for col in spec.vintage_columns}
    if not vintage_cols:
        return {}

    position = {int(day): idx for idx, day in enumerate(steps)}
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return {}
        normalized = {_normalize(name): name for name in reader.fieldnames if name}
        date_col = next(
            (normalized[k] for k in ("issue_date", "date", "time", "timestamp") if k in normalized),
            None,
        )
        h_col = next((normalized[k] for k in ("horizon", "lead", "lead_days", "h") if k in normalized), None)
        if date_col is None or h_col is None:
            return {}

        col_map: dict[str, str] = {}
        for vname, vspec in vintage_cols.items():
            for alias in (vname, *vspec.aliases):
                key = _normalize(alias)
                if key in normalized:
                    col_map[vname] = normalized[key]
                    break
        if not col_map:
            return {}

        buffers = {
            vname: np.full(
                (steps.size, vintage_cols[vname].max_horizon or DEFAULT_MAX_HORIZON), np.nan, dtype=np.float64
            )
            for vname in col_map
        }
        for row in reader:
            day = _parse_day_step(row.get(date_col))
            h_val = _number(row.get(h_col))
            if day is None or h_val is None:
                continue
            idx = position.get(day)
            h_int = round(h_val)
            if idx is None or h_int < 1:
                continue
            for vname, src in col_map.items():
                max_h = vintage_cols[vname].max_horizon or DEFAULT_MAX_HORIZON
                if h_int > max_h:
                    continue
                v = _number(row.get(src))
                if v is not None and vintage_cols[vname].admits(v):
                    buffers[vname][idx, h_int - 1] = v
    return {name: arr for name, arr in buffers.items() if np.any(np.isfinite(arr))}


def _calendar_harmonics(days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic annual day-of-year sine and cosine harmonics."""

    n = days.shape[0]
    doy_sin = np.empty(n, dtype=np.float64)
    doy_cos = np.empty(n, dtype=np.float64)
    two_pi_year = 2.0 * math.pi / 365.25
    for idx, day in enumerate(days):
        dt = _EPOCH + timedelta(days=int(day))
        angle = two_pi_year * float(dt.timetuple().tm_yday - 1)
        doy_sin[idx] = math.sin(angle)
        doy_cos[idx] = math.cos(angle)
    return doy_sin, doy_cos


def _compute_high_release_flag(
    inflow: np.ndarray,
    outflow: np.ndarray,
    steps: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal audit marker for flood-release / high-inflow operational events.

    Marks day ``i`` as ``1.0`` when ANY of the following holds relative to past observations
    ``[0 .. i]`` (with ``AUDIT_MIN_HISTORY`` warmup):
    - ``outflow(i)`` exceeds the causal expanding 85th percentile of past outflows;
    - ``inflow(i)`` exceeds the causal expanding 85th percentile of past inflows;
    - ``|outflow(i) - outflow(i - 1)| / max(outflow(i - 1), median_past_outflow, 1.0) >= 0.35``
      on strictly consecutive valid days (reset across ``NaN`` or missing-date gaps).
    """

    n = inflow.shape[0]
    flags = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return flags
    st = np.asarray(steps, dtype=np.int64) if steps is not None else None
    if st is not None and st.shape[0] != n:
        raise ValueError(f"steps length {st.shape[0]} does not match inflow length {n}")

    past_in: list[float] = []
    past_out: list[float] = []
    prev_out: float | None = None
    prev_idx: int | None = None

    for i in range(n):
        qi = float(inflow[i]) if np.isfinite(inflow[i]) else None
        qo = float(outflow[i]) if np.isfinite(outflow[i]) else None
        evaluable_out = len(past_out) >= AUDIT_MIN_HISTORY and qo is not None
        evaluable_in = len(past_in) >= AUDIT_MIN_HISTORY and qi is not None
        flagged = False
        is_consecutive = (
            prev_idx is not None
            and prev_out is not None
            and (
                (st is not None and int(st[i] - st[prev_idx]) == 1)
                or (st is None and i - prev_idx == 1)
            )
        )

        if evaluable_out:
            assert qo is not None
            if (past_out[-1] - past_out[0]) > 1e-6 and qo >= _sorted_quantile(past_out, HIGH_FLOW_QUANTILE):
                flagged = True
            elif is_consecutive:
                assert prev_out is not None
                denom = max(abs(prev_out), _sorted_quantile(past_out, 0.5), 1.0)
                if abs(qo - prev_out) / denom >= RELEASE_STEP_REL_THRESHOLD:
                    flagged = True

        if (
            not flagged
            and evaluable_in
            and qi is not None
            and (past_in[-1] - past_in[0]) > 1e-6
            and qi >= _sorted_quantile(past_in, HIGH_FLOW_QUANTILE)
        ):
            flagged = True

        if evaluable_out or evaluable_in:
            flags[i] = 1.0 if flagged else 0.0

        if qi is not None:
            bisect.insort(past_in, qi)
        if qo is not None:
            bisect.insort(past_out, qo)
            prev_out = qo
            prev_idx = i
        else:
            prev_out = None
            prev_idx = None

    return flags


def hydrology_source_files(spec: DatasetSpec, root: Path) -> list[Path]:
    files: list[Path] = []
    for directory in sorted(path.parent for path in root.glob(spec.episodes)):
        for table in spec.tables:
            path = directory / table.file
            if path.is_file():
                files.append(path)
        nwp_path = directory / "nwp_vintages.csv"
        if nwp_path.is_file():
            files.append(nwp_path)
    return sorted(set(files))


def load_resopsus_reservoir_tables(spec: DatasetSpec, root: Path) -> Frame:
    """Load ResOpsUS + Caravan/CARS daily reservoir episodes into a ``Frame`` with 3D NWP vintages."""

    if not spec.tables:
        raise ValueError(f"{spec.id} declares no tables")
    directories = sorted(path.parent for path in root.glob(spec.episodes))
    if not directories:
        raise FileNotFoundError(f"no episodes match {spec.episodes} under {root}")

    vintage_specs = {col.name: col for col in spec.vintage_columns}
    vintage_names = set(vintage_specs)
    specs_1d = {col.name: col for col in spec.columns if col.name not in vintage_names}
    declared = set(specs_1d)

    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    vintages_by_ep: dict[str, dict[str, np.ndarray]] = {}

    for directory in directories:
        primary_rows = _read_daily_csv(directory / spec.tables[0].file, spec.tables[0], spec)
        if not primary_rows:
            raise ValueError(f"primary table {spec.tables[0].file} is empty for {directory.name}")
        extra_tables = [_read_daily_csv(directory / tbl.file, tbl, spec) for tbl in spec.tables[1:]]

        steps = np.asarray(sorted(primary_rows), dtype=np.int64)
        position = {int(day): idx for idx, day in enumerate(steps)}
        values: dict[str, np.ndarray] = {}

        for table_map in (primary_rows, *extra_tables):
            for day, by_col in table_map.items():
                idx = position.get(int(day))
                if idx is None:
                    continue
                for col_name, val in by_col.items():
                    if col_name in vintage_names:
                        continue
                    buf = values.get(col_name)
                    if buf is None:
                        buf = np.full(steps.size, np.nan, dtype=np.float64)
                        values[col_name] = buf
                    if not np.isfinite(buf[idx]):
                        buf[idx] = val

        # Deterministic annual calendar harmonics
        if "doy_sin" in declared or "doy_cos" in declared:
            doy_sin, doy_cos = _calendar_harmonics(steps)
            if "doy_sin" in declared:
                values["doy_sin"] = doy_sin
            if "doy_cos" in declared:
                values["doy_cos"] = doy_cos

        # Causal audit marker (never exposed to models)
        if "high_release_flag" in declared and "inflow_m3s" in values and "outflow_m3s" in values:
            values["high_release_flag"] = _compute_high_release_flag(
                values["inflow_m3s"], values["outflow_m3s"], steps=steps
            )

        kept = {name: arr for name, arr in values.items() if np.any(np.isfinite(arr))}
        missing = [
            col.name
            for col in spec.columns
            if col.required and col.name not in vintage_names and col.name not in kept
        ]
        if missing:
            raise ValueError(f"episode {directory.name} lacks required columns: {', '.join(missing)}")

        # 3D NWP weather forecast vintages: prefer real nwp_vintages.csv, elementwise-backfill NaN gaps from forcing
        ep_vintages = _read_real_nwp_vintages(directory / "nwp_vintages.csv", steps, spec)
        backfill_vintage_nans(
            ep_vintages,
            dataset_id=spec.id,
            episode_id=directory.name,
            steps=steps,
            weather=kept,
            vintage_specs=vintage_specs,
        )

        episodes.append((directory.name, steps, kept))
        if ep_vintages:
            vintages_by_ep[directory.name] = ep_vintages

    return Frame.build(
        spec.id,
        spec.step,
        episodes,
        specs_1d,
        vintages=vintages_by_ep or None,
        vintage_specs=vintage_specs or None,
    )


register_loader(
    "resopsus_reservoir_tables",
    load_resopsus_reservoir_tables,
    files=hydrology_source_files,
    revision="v1.2",
)

__all__ = [
    "AUDIT_MIN_HISTORY",
    "DEFAULT_MAX_HORIZON",
    "DEFAULT_RHO_CYCLE",
    "HIGH_FLOW_QUANTILE",
    "NWP_HYDRO_MAP",
    "RECONSTRUCTED_INFLOW_RESERVOIRS",
    "RELEASE_STEP_REL_THRESHOLD",
    "RESERVOIR_META_FILE",
    "SEC_PER_DAY_TO_MCM",
    "backfill_vintage_nans",
    "generate_daily_nwp_vintages",
    "hydrology_source_files",
    "load_resopsus_reservoir_tables",
    "reservoir_inflow_provenance",
]
