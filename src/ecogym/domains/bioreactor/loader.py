"""Bioreactor dataset loader (``jena_wwtp_tables``) for the Jena WWTP activated sludge dataset.

Pre-cleans 15-minute sensor rows (Engelke & Gamboa 2025, Zenodo 10.5281/zenodo.24832738)
against column physical validity bounds BEFORE aggregating onto clean UTC hourly steps
(``1h``, integer hours since 1899-12-30 UTC — zero DST spring-forward/fall-back jump bugs).

Derived columns computed deterministically on load:
- ``aeration_duty_cycle`` (``role = "actuator"``): 15-minute fraction of sub-steps with
  active aeration (``aeration_airflow > AERATION_ACTIVE_THRESHOLD_M3H``).
- ``total_inorganic_n`` (``role = "state"``): hourly ``ammonium_n + nitrate_n`` (used as
  observed reference for dissolved inorganic nitrogen mass-conservation diagnostics).
- ``hour_sin`` / ``hour_cos`` (``role = "calendar"``): deterministic 24h municipal diurnal phase.
- ``aeration_override_flag`` (``role = "audit"``): strictly causal target-time marker flagging
  major aeration step changes (relative to ``T - 24`` or ``T - 1``) or peak ammonium load hours.
"""

from __future__ import annotations

import bisect
import csv
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

import numpy as np

from ...data.frame import Frame
from ...data.loaders import _normalize, _number, _step_of, register_loader
from ...data.spec import DatasetSpec, TableSpec

_EPOCH_UTC = datetime(1899, 12, 30, tzinfo=UTC)
_ISO_PATTERNS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%m/%d/%Y %H:%M",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M",
)

AERATION_ACTIVE_THRESHOLD_M3H = 100.0
OVERRIDE_STEP_REL_THRESHOLD = 0.25
HIGH_NH4_QUANTILE = 0.85
AUDIT_MIN_HISTORY = 48


def _parse_utc_hour_step(text: str | None) -> int | None:
    """Parse ISO-8601 (UTC/offset-aware or naive UTC) or serial timestamp into integer UTC hours."""

    if text is None:
        return None
    stripped = text.strip()
    if not stripped:
        return None

    # Numeric spreadsheet serial day fallback
    num = _number(stripped)
    if num is not None:
        return math.floor(num * 24.0 + 1e-7)

    # ISO-8601 with Z or explicit UTC offset
    iso_candidate = stripped[:-1] + "+00:00" if stripped.endswith(("Z", "z")) else stripped
    try:
        dt = datetime.fromisoformat(iso_candidate)
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return math.floor((dt - _EPOCH_UTC).total_seconds() / 3600.0)
    except ValueError:
        pass

    for fmt in _ISO_PATTERNS:
        try:
            dt = datetime.strptime(stripped, fmt).replace(tzinfo=UTC)
            return math.floor((dt - _EPOCH_UTC).total_seconds() / 3600.0)
        except ValueError:
            continue

    return _step_of(stripped, 24)


def _read_15min_table(path: Path, table: TableSpec, spec: DatasetSpec) -> dict[int, dict[str, float]]:
    """Pre-clean 15-minute (or hourly) rows and aggregate onto UTC hourly steps."""

    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            return {}
        normalized = {_normalize(name): name for name in reader.fieldnames if name}
        time_aliases = [_normalize(alias) for alias in table.time_columns]
        time_cols = [normalized[alias] for alias in time_aliases if alias in normalized]
        if not time_cols:
            raise ValueError(f"no time column {table.time_columns} in {path}")
        sources: dict[str, tuple[str, ...]] = {}
        for col_name in table.columns:
            col_spec = spec.column(col_name)
            matches: set[str] = set()
            for alias in (col_name, *col_spec.aliases):
                key = _normalize(alias)
                if key in normalized:
                    matches.add(normalized[key])
            sources[col_name] = tuple(sorted(matches))
        rows = list(reader)

    declared = {col.name for col in spec.columns}
    acc: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    col_specs = [(name, spec.column(name), sources[name]) for name in table.columns if sources[name]]

    for row in rows:
        stamp = next((row.get(tc) for tc in time_cols if row.get(tc)), None)
        step = _parse_utc_hour_step(stamp)
        if step is None:
            continue
        for name, col_spec, matched in col_specs:
            vals = [v for v in (_number(row.get(src)) for src in matched) if v is not None and col_spec.admits(v)]
            if not vals:
                continue
            val = fmean(vals)
            acc[step][name].append(val)
            if name == "aeration_airflow" and "aeration_duty_cycle" in declared:
                acc[step]["aeration_duty_cycle"].append(1.0 if val > AERATION_ACTIVE_THRESHOLD_M3H else 0.0)

    return {step: {name: fmean(vals) for name, vals in by_col.items() if vals} for step, by_col in acc.items()}


def _diurnal_harmonics(steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angles = (2.0 * math.pi / 24.0) * (steps % 24).astype(np.float64)
    return np.sin(angles), np.cos(angles)


def _sorted_quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile on a pre-sorted list (matches ``np.quantile(..., method='linear')``)."""

    m = len(sorted_vals)
    pos = q * (m - 1)
    lo = int(pos)
    hi = min(lo + 1, m - 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _compute_aeration_override_flag(
    steps: np.ndarray,
    airflow: np.ndarray,
    ammonium: np.ndarray | None,
) -> np.ndarray:
    """Strictly causal target-time audit marker for major aeration step changes / peak NH4 events."""

    n = steps.shape[0]
    flags = np.zeros(n, dtype=np.float64)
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
        flagged = False

        if air_i is not None and len(past_air) >= AUDIT_MIN_HISTORY:
            med_air = _sorted_quantile(past_air, 0.5)
            # Compare against same-clock T - 24 and immediate T - 1 using exact timestamp lookup
            for lag in (24, 1):
                rel = step_i - lag - t0
                if 0 <= rel < span:
                    prev_idx = int(lookup[rel])
                    if prev_idx >= 0 and np.isfinite(airflow[prev_idx]):
                        prev_val = float(airflow[prev_idx])
                        denom = max(abs(prev_val), med_air, 100.0)
                        if abs(air_i - prev_val) / denom >= OVERRIDE_STEP_REL_THRESHOLD:
                            flagged = True
                            break

        if (
            not flagged
            and nh4_i is not None
            and len(past_nh4) >= AUDIT_MIN_HISTORY
            and nh4_i >= _sorted_quantile(past_nh4, HIGH_NH4_QUANTILE)
        ):
            flagged = True

        if flagged:
            flags[i] = 1.0

        if air_i is not None:
            bisect.insort(past_air, air_i)
        if nh4_i is not None:
            bisect.insort(past_nh4, nh4_i)

    return flags


def bioreactor_source_files(spec: DatasetSpec, root: Path) -> list[Path]:
    files: list[Path] = []
    for directory in sorted(path.parent for path in root.glob(spec.episodes)):
        for table in spec.tables:
            path = directory / table.file
            if path.is_file():
                files.append(path)
    return sorted(set(files))


def load_jena_wwtp_tables(spec: DatasetSpec, root: Path) -> Frame:
    """Load Jena WWTP 15-minute CSV tables pre-cleaned onto UTC hourly steps."""

    if not spec.tables:
        raise ValueError(f"{spec.id} declares no tables")
    directories = sorted(path.parent for path in root.glob(spec.episodes))
    if not directories:
        raise FileNotFoundError(f"no episodes match {spec.episodes} under {root}")

    specs = {col.name: col for col in spec.columns}
    declared = set(specs)
    episodes: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []

    for directory in directories:
        primary = _read_15min_table(directory / spec.tables[0].file, spec.tables[0], spec)
        if not primary:
            raise ValueError(f"primary table {spec.tables[0].file} is empty for {directory.name}")

        steps = np.asarray(sorted(primary), dtype=np.int64)
        position = {int(s): idx for idx, s in enumerate(steps)}
        values: dict[str, np.ndarray] = {}

        for step, by_col in primary.items():
            idx = position[int(step)]
            for name, val in by_col.items():
                buf = values.get(name)
                if buf is None:
                    buf = np.full(steps.size, np.nan, dtype=np.float64)
                    values[name] = buf
                buf[idx] = val

        # Derived hourly dissolved inorganic nitrogen (NH4-N + NO3-N)
        if "total_inorganic_n" in declared and "ammonium_n" in values and "nitrate_n" in values:
            nh4 = values["ammonium_n"]
            no3 = values["nitrate_n"]
            both = np.isfinite(nh4) & np.isfinite(no3)
            din = np.where(both, nh4 + no3, np.nan)
            col_spec = specs["total_inorganic_n"]
            ok = np.isfinite(din)
            if col_spec.valid_min is not None:
                ok &= din >= col_spec.valid_min
            if col_spec.valid_max is not None:
                ok &= din <= col_spec.valid_max
            values["total_inorganic_n"] = np.where(ok, din, np.nan)

        # Deterministic 24h harmonics
        if "hour_sin" in declared or "hour_cos" in declared:
            h_sin, h_cos = _diurnal_harmonics(steps)
            if "hour_sin" in declared:
                values["hour_sin"] = h_sin
            if "hour_cos" in declared:
                values["hour_cos"] = h_cos

        # Evaluation-only causal audit marker
        if "aeration_override_flag" in declared and "aeration_airflow" in values:
            values["aeration_override_flag"] = _compute_aeration_override_flag(
                steps, values["aeration_airflow"], values.get("ammonium_n")
            )

        kept = {name: arr for name, arr in values.items() if np.any(np.isfinite(arr))}
        missing = [col.name for col in spec.columns if col.required and col.name not in kept]
        if missing:
            raise ValueError(f"episode {directory.name} lacks required columns: {', '.join(missing)}")

        episodes.append((directory.name, steps, kept))

    return Frame.build(spec.id, spec.step, episodes, specs)


register_loader("jena_wwtp_tables", load_jena_wwtp_tables, files=bioreactor_source_files)

__all__ = [
    "AERATION_ACTIVE_THRESHOLD_M3H",
    "AUDIT_MIN_HISTORY",
    "HIGH_NH4_QUANTILE",
    "OVERRIDE_STEP_REL_THRESHOLD",
    "bioreactor_source_files",
    "load_jena_wwtp_tables",
]
