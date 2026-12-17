"""Dataset specs: what a dataset contains and how to read it.

A spec is a TOML file shipped by a domain pack. It names the columns (with
role, unit and source aliases), the source tables and how they are timed, and
which episodes are external (never used for optimization). It says nothing
about forecasting; that is the task card's job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..kernel.canonical import digest
from ..kernel.config import ConfigError, Fields, load_toml

STEPS = {"1h": 24, "1d": 1}  # step name -> steps per day (legacy compatibility map)

_STEP_RE = re.compile(r"^\s*([+-]?\d+)\s*([a-zA-Z]+)\s*$")
_STEP_UNIT_TABLE: dict[str, tuple[int, str]] = {
    "s": (1, "s"),
    "sec": (1, "s"),
    "secs": (1, "s"),
    "second": (1, "s"),
    "seconds": (1, "s"),
    "m": (60, "min"),
    "min": (60, "min"),
    "mins": (60, "min"),
    "minute": (60, "min"),
    "minutes": (60, "min"),
    "h": (3600, "h"),
    "hr": (3600, "h"),
    "hrs": (3600, "h"),
    "hour": (3600, "h"),
    "hours": (3600, "h"),
    "d": (86400, "D"),
    "day": (86400, "D"),
    "days": (86400, "D"),
    "w": (7 * 86400, "W"),
    "wk": (7 * 86400, "W"),
    "wks": (7 * 86400, "W"),
    "week": (7 * 86400, "W"),
    "weeks": (7 * 86400, "W"),
}

CANONICAL_ROLES: tuple[str, ...] = (
    "target",
    "action",
    "forecast",
    "environment",
    "state",
    "calendar",
    "audit",
    "other",
)

_ROLE_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")
_AUDIT_ROLE_TOKENS = frozenset(
    {"audit", "strata", "stratum", "outcome", "diagnostic", "diagnostics", "meta", "metadata", "eval", "evaluation"}
)
_TARGET_ROLE_TOKENS = frozenset({"target", "targets", "response", "dependent"})
_FORECAST_ROLE_TOKENS = frozenset(
    {"forecast", "forecasts", "forecasted", "prediction", "predictions", "predicted", "outlook", "nwp"}
)
_ACTION_ROLE_TOKENS = frozenset(
    {
        "action",
        "actions",
        "control",
        "controls",
        "controller",
        "actuator",
        "actuators",
        "setpoint",
        "setpoints",
        "intervention",
        "interventions",
        "treatment",
        "treatments",
        "command",
        "commands",
        "policy",
        "decision",
        "manipulation",
        "manipulated",
        "vip",
    }
)
_CALENDAR_ROLE_TOKENS = frozenset(
    {"calendar", "time", "temporal", "clock", "cyclical", "seasonal", "seasonality", "date"}
)
_ENVIRONMENT_ROLE_TOKENS = frozenset(
    {
        "environment",
        "environmental",
        "env",
        "weather",
        "forcing",
        "forcings",
        "driver",
        "drivers",
        "exogenous",
        "external",
        "ambient",
        "boundary",
        "climate",
        "meteo",
        "meteorological",
        "disturbance",
        "input",
        "inputs",
        "resource",
        "resources",
    }
)
_STATE_ROLE_TOKENS = frozenset(
    {
        "state",
        "states",
        "status",
        "stock",
        "stocks",
        "inventory",
        "level",
        "levels",
        "sensor",
        "observation",
        "observations",
        "internal",
        "endogenous",
        "population",
        "composition",
        "static",
    }
)


def _parse_step_parts(step: str) -> tuple[int, int, str]:
    if not isinstance(step, str):
        raise ValueError(f"step must be a string, got {type(step).__name__}")
    match = _STEP_RE.match(step)
    if match is None:
        raise ValueError(
            f"unsupported step {step!r}: expected positive integer and unit (e.g. '30s', '5min', '1h', '1d', '1W')"
        )
    count = int(match.group(1))
    if count <= 0:
        raise ValueError(f"step must be positive, got {step!r}")
    entry = _STEP_UNIT_TABLE.get(match.group(2).lower())
    if entry is None:
        raise ValueError(f"unsupported step unit in {step!r}")
    unit_seconds, canonical_unit = entry
    return count, unit_seconds, canonical_unit


def parse_step_seconds(step: str) -> int:
    """Parse an arbitrary positive time step (e.g. ``'30s'``, ``'5min'``, ``'15m'``, ``'1h'``, ``'1W'``) to seconds."""

    count, unit_seconds, _ = _parse_step_parts(step)
    return count * unit_seconds


def steps_per_day(step: str) -> float:
    """Number of steps per 24-hour day for any valid time step string."""

    return 86400.0 / parse_step_seconds(step)


def step_timedelta_str(step: str) -> str:
    """Normalize a time step to a pandas-3.x safe timedelta string (e.g. ``'1D'``, ``'1h'``, ``'15min'``, ``'1W'``)."""

    count, _, canonical_unit = _parse_step_parts(step)
    return f"{count}{canonical_unit}"


def step_numpy_timedelta(step: str) -> np.timedelta64:
    """Exact ``np.timedelta64`` in seconds for timestamp arithmetic."""

    return np.timedelta64(parse_step_seconds(step), "s")


def canonical_role(role: str | None) -> str:
    """Map an arbitrary column role label to one of ``CANONICAL_ROLES`` without domain-specific vocab."""

    if role is None:
        return "other"
    raw = str(role).strip().lower()
    if not raw:
        return "other"
    tokens = frozenset(tok for tok in _ROLE_TOKEN_SPLIT.split(raw) if tok)
    if not tokens:
        return "other"
    if tokens & _AUDIT_ROLE_TOKENS:
        return "audit"
    if tokens & _TARGET_ROLE_TOKENS:
        return "target"
    if tokens & _FORECAST_ROLE_TOKENS:
        return "forecast"
    if tokens & _ACTION_ROLE_TOKENS:
        return "action"
    if tokens & _CALENDAR_ROLE_TOKENS:
        return "calendar"
    if tokens & _ENVIRONMENT_ROLE_TOKENS:
        return "environment"
    if tokens & _STATE_ROLE_TOKENS:
        return "state"
    return "other"


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    name: str
    role: str
    unit: str
    label: str = ""
    aliases: tuple[str, ...] = ()
    required: bool = False
    valid_min: float | None = None
    valid_max: float | None = None
    max_horizon: int | None = None

    def admits(self, value: float) -> bool:
        return not (
            (self.valid_min is not None and value < self.valid_min)
            or (self.valid_max is not None and value > self.valid_max)
        )


@dataclass(frozen=True, slots=True)
class TableSpec:
    file: str
    columns: tuple[str, ...]
    time_columns: tuple[str, ...]
    scope: str = "episode"  # "episode": one file per episode directory; "dataset": shared
    interval_minutes: int = 5
    delay_steps: int = 0  # availability delay: a value is usable this many steps later
    allow_suffix: bool = False  # alias "x" also matches "x_1", "x_2", ... (averaged)
    time_format: str = "auto"  # "auto" (serial days or dates) or "iso_week"
    week_year: int | None = None


@dataclass(frozen=True, slots=True)
class DerivedSpec:
    name: str
    op: str  # "sum" or "difference"
    inputs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    id: str
    title: str
    source: str
    path: str
    loader: str
    step: str
    episodes: str
    external_episodes: tuple[str, ...]
    columns: tuple[ColumnSpec, ...]
    tables: tuple[TableSpec, ...]
    derived: tuple[DerivedSpec, ...]
    digest: str
    bundled_dir: Path | None = None

    def __post_init__(self) -> None:
        parse_step_seconds(self.step)

    @property
    def steps_per_day(self) -> int | float:
        secs = parse_step_seconds(self.step)
        return 86400 // secs if 86400 % secs == 0 else 86400.0 / secs

    @property
    def vintage_columns(self) -> tuple[ColumnSpec, ...]:
        return tuple(column for column in self.columns if column.max_horizon is not None)

    def column(self, name: str) -> ColumnSpec:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(f"dataset {self.id} has no column {name}")

    def is_external(self, episode: str) -> bool:
        lowered = episode.casefold()
        return any(pattern.casefold() in lowered for pattern in self.external_episodes)


def _column(fields: Fields) -> ColumnSpec:
    valid = fields.raw("valid", None)
    if valid is not None and (
        not isinstance(valid, list) or len(valid) != 2 or not all(isinstance(v, (int, float)) for v in valid)
    ):
        raise ConfigError(f"{fields.where}.valid must be [min, max]")
    max_horizon = fields.int("max_horizon", lo=1) if "max_horizon" in fields else None
    column = ColumnSpec(
        name=fields.str("name"),
        role=fields.str("role"),
        unit=fields.str("unit"),
        label=fields.raw("label", ""),
        aliases=fields.strs("aliases", ()),
        required=fields.bool("required", False),
        valid_min=float(valid[0]) if valid else None,
        valid_max=float(valid[1]) if valid else None,
        max_horizon=max_horizon,
    )
    fields.done()
    return column


def _table(fields: Fields) -> TableSpec:
    table = TableSpec(
        file=fields.str("file"),
        columns=fields.strs("columns"),
        time_columns=fields.strs("time"),
        scope=fields.str("scope", "episode", choices=("episode", "dataset")),
        interval_minutes=fields.int("interval_minutes", 5, lo=1),
        delay_steps=fields.int("delay", 0, lo=0),
        allow_suffix=fields.bool("allow_suffix", False),
        time_format=fields.str("time_format", "auto", choices=("auto", "iso_week")),
        week_year=fields.raw("week_year", None),
    )
    fields.done()
    if table.time_format == "iso_week" and not isinstance(table.week_year, int):
        raise ConfigError(f"{fields.where}: iso_week tables need an integer week_year")
    return table


def _derived(fields: Fields) -> DerivedSpec:
    derived = DerivedSpec(
        name=fields.str("name"),
        op=fields.str("op", choices=("sum", "difference")),
        inputs=fields.strs("inputs"),
    )
    fields.done()
    if derived.op == "difference" and len(derived.inputs) != 2:
        raise ConfigError(f"{fields.where}: a difference takes exactly two inputs")
    return derived


def load_dataset_spec(path: str | Path) -> DatasetSpec:
    raw = load_toml(path)
    fields = Fields(raw, Path(path).name)
    columns = tuple(_column(item) for item in fields.tables("columns"))
    tables = tuple(_table(item) for item in fields.tables("tables", []))
    derived = tuple(_derived(item) for item in fields.tables("derived", []))
    bundled = fields.raw("bundled", "")
    if bundled and not isinstance(bundled, str):
        raise ConfigError(f"{fields.where}.bundled must be a relative path string")
    bundled_dir = (Path(path).resolve().parent / bundled).resolve() if bundled else None
    digest_body = {key: value for key, value in raw.items() if key != "bundled"}
    step = fields.str("step")
    try:
        parse_step_seconds(step)
    except ValueError as exc:
        raise ConfigError(f"{fields.where}.step: {exc}") from None
    spec = DatasetSpec(
        id=fields.str("id"),
        title=fields.str("title"),
        source=fields.raw("source", ""),
        path=fields.str("path"),
        loader=fields.str("loader"),
        step=step,
        episodes=fields.str("episodes"),
        external_episodes=fields.strs("external_episodes", ()),
        columns=columns,
        tables=tables,
        derived=derived,
        digest=digest(digest_body),
        bundled_dir=bundled_dir,
    )
    fields.done()
    names = [column.name for column in columns]
    if len(set(names)) != len(names):
        raise ConfigError(f"{spec.id}: duplicate column names")
    known = set(names)
    for table in tables:
        missing = sorted(set(table.columns) - known)
        if missing:
            raise ConfigError(f"{spec.id}: table {table.file} names unknown columns {missing}")
    for item in derived:
        if item.name not in known or not set(item.inputs) <= known:
            raise ConfigError(f"{spec.id}: derived column {item.name} uses undeclared columns")
    return spec


__all__ = [
    "CANONICAL_ROLES",
    "STEPS",
    "ColumnSpec",
    "DatasetSpec",
    "DerivedSpec",
    "TableSpec",
    "canonical_role",
    "load_dataset_spec",
    "parse_step_seconds",
    "step_numpy_timedelta",
    "step_timedelta_str",
    "steps_per_day",
]
