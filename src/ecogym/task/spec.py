"""Task cards: what to forecast, from what, and how success is judged.

A task card (TOML) binds a dataset to an objective grid (targets x horizons
in steps), an information set (history length and scope, admissible input
roles, forward-fill limits), a baseline menu, the partition protocol and the
promotion gates. Seed genomes ("presets") may be declared alongside.

A task reference ``<task id>:<episode>`` names the same card on another
episode (site, team) of its dataset, so one card serves every episode.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..data.catalog import dataset_spec
from ..data.spec import DatasetSpec
from ..kernel.canonical import digest
from ..kernel.config import ConfigError, Fields, load_toml

HISTORY_SCOPES = ("partition", "causal")
BASELINE_KINDS = ("persistence", "seasonal")
STRATA_MODES = ("target", "origin", "interval_any")


@dataclass(frozen=True, slots=True)
class Target:
    name: str
    weight: float
    lo: float | None = None
    hi: float | None = None


@dataclass(frozen=True, slots=True, order=True)
class Cell:
    target: str
    horizon: int

    @property
    def key(self) -> str:
        return f"{self.target}@{self.horizon}"


@dataclass(frozen=True, slots=True)
class ProtocolSpec:
    """Four-stage time-forward partitions (all durations in steps)."""

    kind: str = "four_stage"
    train_fraction: float = 0.6
    feedback_fraction: float = 0.5
    development_fraction: float = 0.2
    feedback_gap: int = 1
    embargo: int = 24
    calibration_percent: int = 70
    min_fit_origins: int = 80
    min_fit_blocks: int = 14
    min_uq_rows: int = 40
    min_uq_blocks: int = 8
    min_history_finite: int | None = None

    def __post_init__(self) -> None:
        if self.min_history_finite is not None and (
            isinstance(self.min_history_finite, bool)
            or not isinstance(self.min_history_finite, int)
            or self.min_history_finite < 1
        ):
            raise ValueError(
                f"min_history_finite must be an integer >= 1, got {self.min_history_finite!r}"
            )

    def identity(self) -> dict[str, Any]:
        """Canonical protocol identity (omits ``min_history_finite`` when unset for legacy digest parity)."""

        body: dict[str, Any] = {
            "kind": self.kind,
            "train_fraction": self.train_fraction,
            "feedback_fraction": self.feedback_fraction,
            "development_fraction": self.development_fraction,
            "feedback_gap": self.feedback_gap,
            "embargo": self.embargo,
            "calibration_percent": self.calibration_percent,
            "min_fit_origins": self.min_fit_origins,
            "min_fit_blocks": self.min_fit_blocks,
            "min_uq_rows": self.min_uq_rows,
            "min_uq_blocks": self.min_uq_blocks,
        }
        if self.min_history_finite is not None:
            body["min_history_finite"] = self.min_history_finite
        return body


@dataclass(frozen=True, slots=True)
class GateSpec:
    """Promotion gates; see ``ecogym.evaluation.gates``."""

    min_delta: float = 0.005
    confidence: float = 0.95
    resamples: int = 1000
    min_blocks: int = 8
    moving_block: int = 3
    min_starts: int = 4
    cell_alpha: float = 0.05
    cell_cap: float = 0.03


@dataclass(frozen=True, slots=True)
class TaskSpec:
    id: str
    title: str
    dataset: str
    episodes: tuple[str, ...]
    targets: tuple[Target, ...]
    horizons: tuple[int, ...]
    history_steps: int
    history_scope: str
    exogenous_roles: tuple[str, ...]
    fill_age: dict[str, int]
    min_coverage: float
    block_steps: int
    season_steps: int
    periods: tuple[int, ...]
    baselines: tuple[str, ...]
    tie_tolerance: float
    protocol: ProtocolSpec
    gates: GateSpec
    presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str = ""
    knowledge: str = ""  # domain knowledge for research agents; does not affect scores
    digest: str = ""
    known_future_roles: tuple[str, ...] = ()
    future_pairings: dict[str, str] = field(default_factory=dict)
    target_covariate_pairings: dict[str, str] = field(default_factory=dict)
    strata_column: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)
    probes: tuple[dict[str, Any], ...] = ()
    strata_mode: str = "target"

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(target.name for target in self.targets)

    @property
    def cells(self) -> tuple[Cell, ...]:
        return tuple(Cell(target.name, horizon) for target in self.targets for horizon in self.horizons)

    @property
    def max_horizon(self) -> int:
        return max(self.horizons)

    def target(self, name: str) -> Target:
        for target in self.targets:
            if target.name == name:
                return target
        raise KeyError(f"task {self.id} has no target {name}")

    def cell_weight(self, cell: Cell) -> float:
        """Target weight times an equal share of the horizons."""

        return self.target(cell.target).weight / len(self.horizons)

    def identity(self) -> dict[str, Any]:
        """Everything that changes what a score means (presets excluded)."""

        body: dict[str, Any] = {
            "schema": "ecogym.task/1",
            "id": self.id,
            "dataset": self.dataset,
            "episodes": list(self.episodes),
            "targets": [[t.name, t.weight, t.lo, t.hi] for t in self.targets],
            "horizons": list(self.horizons),
            "history_steps": self.history_steps,
            "history_scope": self.history_scope,
            "exogenous_roles": list(self.exogenous_roles),
            "fill_age": self.fill_age,
            "min_coverage": self.min_coverage,
            "block_steps": self.block_steps,
            "season_steps": self.season_steps,
            "periods": list(self.periods),
            "baselines": list(self.baselines),
            "tie_tolerance": self.tie_tolerance,
            "protocol": self.protocol.identity(),
            "gates": self.gates,
        }
        if self.known_future_roles:
            body["known_future_roles"] = list(self.known_future_roles)
        if self.future_pairings:
            body["future_pairings"] = dict(self.future_pairings)
        if self.strata_column:
            body["strata_column"] = self.strata_column
        if self.strata_mode != "target":
            body["strata_mode"] = self.strata_mode
        if self.diagnostics:
            body["diagnostics"] = self.diagnostics
        if self.probes:
            body["probes"] = list(self.probes)
        return body


def _protocol(fields: Fields, horizon: int) -> ProtocolSpec:
    raw_min_hist = fields.raw("min_history_finite", None)
    if raw_min_hist is None:
        min_history_finite = None
    elif isinstance(raw_min_hist, bool) or not isinstance(raw_min_hist, int) or raw_min_hist < 1:
        raise ConfigError(f"{fields.where}.min_history_finite must be an integer >= 1")
    else:
        min_history_finite = raw_min_hist
    spec = ProtocolSpec(
        kind=fields.str("kind", "four_stage", choices=("four_stage",)),
        train_fraction=fields.float("train_fraction", 0.6, lo=0.0, hi=1.0),
        feedback_fraction=fields.float("feedback_fraction", 0.5, lo=0.0, hi=1.0),
        development_fraction=fields.float("development_fraction", 0.2, lo=0.0, hi=1.0),
        feedback_gap=fields.int("feedback_gap", 1, lo=0),
        embargo=fields.int("embargo", horizon, lo=0),
        calibration_percent=fields.int("calibration_percent", 70, lo=1, hi=99),
        min_fit_origins=fields.int("min_fit_origins", 80, lo=1),
        min_fit_blocks=fields.int("min_fit_blocks", 14, lo=1),
        min_uq_rows=fields.int("min_uq_rows", 40, lo=1),
        min_uq_blocks=fields.int("min_uq_blocks", 8, lo=1),
        min_history_finite=min_history_finite,
    )
    fields.done()
    if spec.train_fraction + spec.development_fraction >= 1:
        raise ConfigError(f"{fields.where}: train and development fractions must leave a final test")
    return spec


def _gates(fields: Fields) -> GateSpec:
    spec = GateSpec(
        min_delta=fields.float("min_delta", 0.005, lo=0.0),
        confidence=fields.float("confidence", 0.95, lo=0.5, hi=0.999),
        resamples=fields.int("resamples", 1000, lo=100),
        min_blocks=fields.int("min_blocks", 8, lo=3),
        moving_block=fields.int("moving_block", 3, lo=1),
        min_starts=fields.int("min_starts", 4, lo=1),
        cell_alpha=fields.float("cell_alpha", 0.05, lo=0.001, hi=0.5),
        cell_cap=fields.float("cell_cap", 0.03, lo=0.0),
    )
    fields.done()
    return spec


def load_task_spec(path: str | Path) -> TaskSpec:
    raw = load_toml(path)
    fields = Fields(raw, Path(path).name)
    targets = []
    for item in fields.tables("targets"):
        bounds = item.raw("bounds", None)
        if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2):
            raise ConfigError(f"{item.where}.bounds must be [lo, hi]")
        targets.append(
            Target(
                name=item.str("name"),
                weight=item.float("weight", lo=0.0),
                lo=float(bounds[0]) if bounds else None,
                hi=float(bounds[1]) if bounds else None,
            )
        )
        item.done()
    horizons = fields.ints("horizons", lo=1)
    if not targets or not horizons or len(set(horizons)) != len(horizons):
        raise ConfigError(f"{fields.where}: needs targets and unique horizons")
    if sum(target.weight for target in targets) <= 0:
        raise ConfigError(f"{fields.where}: target weights must sum to a positive value")
    exogenous = fields.table("exogenous")
    fill_age = exogenous.table("max_fill_age")
    ages = {key: fill_age.int(key, lo=0) for key in fill_age}
    fill_age.done()
    roles = exogenous.strs("roles", ())
    min_coverage = exogenous.float("min_coverage", 0.2, lo=0.0, hi=1.0)
    target_pairings_table = exogenous.table("target_pairings")
    target_covariate_pairings = {key: target_pairings_table.str(key) for key in target_pairings_table}
    target_pairings_table.done()
    exogenous.done()
    future_table = fields.table("future")
    known_future_roles = future_table.strs("roles", ())
    pairings_table = future_table.table("pairings")
    future_pairings = {key: pairings_table.str(key) for key in pairings_table}
    pairings_table.done()
    future_table.done()
    strata_column = fields.raw("strata_column", "")
    if not isinstance(strata_column, str):
        raise ConfigError(f"{fields.where}.strata_column must be a string")
    strata_mode = fields.str("strata_mode", "target", choices=STRATA_MODES)
    diagnostics_table = fields.table("diagnostics")
    diagnostics = {key: diagnostics_table.raw(key) for key in diagnostics_table}
    diagnostics_table.done()
    probes: list[dict[str, Any]] = []
    for item in fields.tables("probes", []):
        probe = {key: item.raw(key) for key in item}
        item.done()
        if "name" in probe and (not isinstance(probe["name"], str) or not probe["name"].strip()):
            raise ConfigError(f"{item.where}.name must be a non-empty string")
        if "column" in probe and (not isinstance(probe["column"], str) or not probe["column"].strip()):
            raise ConfigError(f"{item.where}.column must be a non-empty string")
        if "target" in probe and (not isinstance(probe["target"], str) or not probe["target"].strip()):
            raise ConfigError(f"{item.where}.target must be a non-empty string")
        if "delta" in probe and (isinstance(probe["delta"], bool) or not isinstance(probe["delta"], (int, float))):
            raise ConfigError(f"{item.where}.delta must be a number")
        if "expected_sign" in probe and (
            isinstance(probe["expected_sign"], bool) or probe["expected_sign"] not in (-1, 0, 1)
        ):
            raise ConfigError(f"{item.where}.expected_sign must be -1, 0, or 1")
        if "horizons" in probe:
            hz = probe["horizons"]
            if not isinstance(hz, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in hz):
                raise ConfigError(f"{item.where}.horizons must be a list of positive integers")
        if "clip" in probe and probe["clip"] is not None:
            clip = probe["clip"]
            if (
                not isinstance(clip, list)
                or len(clip) != 2
                or any(isinstance(v, bool) or (v is not None and not isinstance(v, (int, float))) for v in clip)
            ):
                raise ConfigError(f"{item.where}.clip must be [lo, hi]")
        if "perturb_mode" in probe and probe["perturb_mode"] not in ("all", "step_1"):
            raise ConfigError(f"{item.where}.perturb_mode must be 'all' or 'step_1'")
        if "condition_column" in probe and (
            not isinstance(probe["condition_column"], str) or not probe["condition_column"].strip()
        ):
            raise ConfigError(f"{item.where}.condition_column must be a non-empty string")
        for ckey in ("condition_gt", "condition_lt", "condition_eq"):
            if ckey in probe and (isinstance(probe[ckey], bool) or not isinstance(probe[ckey], (int, float))):
                raise ConfigError(f"{item.where}.{ckey} must be a number")
        probes.append(probe)
    baseline = fields.table("baselines")
    baselines = baseline.strs("menu", BASELINE_KINDS)
    if not baselines or baselines[0] != "persistence" or not set(baselines) <= set(BASELINE_KINDS):
        raise ConfigError(f"{baseline.where}.menu must start with persistence and use {BASELINE_KINDS}")
    tie_tolerance = baseline.float("tie_tolerance", 1e-12, lo=0.0)
    baseline.done()
    presets_table = fields.table("presets")
    presets = {name: dict(presets_table.raw(name)) for name in presets_table}
    presets_table.done()
    max_horizon = max(horizons)
    spec = TaskSpec(
        id=fields.str("id"),
        title=fields.str("title"),
        dataset=fields.str("dataset"),
        episodes=fields.strs("episodes"),
        targets=tuple(targets),
        horizons=horizons,
        history_steps=fields.int("history_steps", lo=1),
        history_scope=fields.str("history_scope", "partition", choices=HISTORY_SCOPES),
        exogenous_roles=roles,
        fill_age=ages,
        min_coverage=min_coverage,
        block_steps=fields.int("block_steps", lo=1),
        season_steps=fields.int("season_steps", lo=1),
        periods=fields.ints("periods", (), lo=1),
        baselines=baselines,
        tie_tolerance=tie_tolerance,
        protocol=_protocol(fields.table("protocol"), max_horizon),
        gates=_gates(fields.table("gates")),
        presets=presets,
        notes=fields.raw("notes", ""),
        knowledge=_knowledge(Path(path), fields.strs("knowledge_files", ())),
        known_future_roles=known_future_roles,
        future_pairings=future_pairings,
        target_covariate_pairings=target_covariate_pairings,
        strata_column=strata_column,
        diagnostics=diagnostics,
        probes=tuple(probes),
        strata_mode=strata_mode,
    )
    fields.done()
    missing_ages = sorted(set(spec.exogenous_roles) - set(spec.fill_age))
    if missing_ages:
        raise ConfigError(f"{spec.id}: exogenous.max_fill_age lacks roles {missing_ages}")
    if "audit" in spec.exogenous_roles or "audit" in spec.known_future_roles:
        raise ConfigError(f"{spec.id}: role 'audit' cannot appear in exogenous_roles or known_future_roles")
    if "outcome" in spec.known_future_roles:
        raise ConfigError(f"{spec.id}: role 'outcome' cannot appear in known_future_roles")
    if (
        spec.protocol.min_history_finite is not None
        and spec.protocol.min_history_finite > spec.history_steps
    ):
        raise ConfigError(
            f"{spec.id}: protocol.min_history_finite ({spec.protocol.min_history_finite}) "
            f"cannot exceed history_steps ({spec.history_steps})"
        )
    return _with_digest(spec)


def _knowledge(card: Path, files: tuple[str, ...]) -> str:
    """Concatenated knowledge notes, paths relative to the card."""

    texts = []
    for relative in files:
        path = (card.parent / relative).resolve()
        if not path.is_file():
            raise ConfigError(f"{card.name}: knowledge file {relative} not found")
        texts.append(path.read_text(encoding="utf-8").strip())
    return "\n\n".join(texts)


def _with_digest(spec: TaskSpec) -> TaskSpec:
    return replace(spec, digest=digest(spec.identity()))


def check_task(spec: TaskSpec, dataset: DatasetSpec) -> None:
    """Fail if the card names columns or roles the dataset does not have."""

    if spec.dataset != dataset.id:
        raise ConfigError(f"task {spec.id} is for {spec.dataset}, not {dataset.id}")
    names = {column.name: column for column in dataset.columns}
    for target in spec.targets:
        if target.name not in names:
            raise ConfigError(f"task {spec.id}: target {target.name} is not a column of {dataset.id}")
    roles = {column.role for column in dataset.columns}
    unknown = sorted(set(spec.exogenous_roles) - roles)
    if unknown:
        raise ConfigError(f"task {spec.id}: dataset {dataset.id} has no roles {unknown}")
    unknown_future = sorted(set(spec.known_future_roles) - roles)
    if unknown_future:
        raise ConfigError(f"task {spec.id}: dataset {dataset.id} has no known_future_roles {unknown_future}")
    for target in spec.targets:
        if names[target.name].role in spec.known_future_roles:
            raise ConfigError(
                f"task {spec.id}: target {target.name} has role {names[target.name].role!r} in known_future_roles"
            )
    for fut_col, past_col in spec.future_pairings.items():
        if fut_col not in names:
            raise ConfigError(f"task {spec.id}: future pairing column {fut_col!r} is not a column of {dataset.id}")
        if past_col not in names:
            raise ConfigError(f"task {spec.id}: future pairing target {past_col!r} is not a column of {dataset.id}")
        if fut_col in spec.target_names:
            raise ConfigError(f"task {spec.id}: future pairing column {fut_col!r} cannot be a target")
        if names[fut_col].role not in spec.known_future_roles:
            raise ConfigError(
                f"task {spec.id}: future pairing column {fut_col!r} role {names[fut_col].role!r} "
                "is not in known_future_roles"
            )
        if names[past_col].max_horizon is not None:
            raise ConfigError(
                f"task {spec.id}: future pairing historical column {past_col!r} cannot be a vintage column"
            )
    for tgt_name, cov_col in spec.target_covariate_pairings.items():
        if tgt_name not in spec.target_names:
            raise ConfigError(
                f"task {spec.id}: target_covariate_pairings target {tgt_name!r} is not a target of {spec.id}"
            )
        if cov_col not in names:
            raise ConfigError(
                f"task {spec.id}: target_covariate_pairings column {cov_col!r} is not a column of {dataset.id}"
            )
        if cov_col in spec.target_names:
            raise ConfigError(
                f"task {spec.id}: target_covariate_pairings column {cov_col!r} cannot be a target"
            )
        cov_role = names[cov_col].role
        if cov_role == "audit" or (
            cov_role not in spec.exogenous_roles and cov_role not in spec.known_future_roles
        ):
            raise ConfigError(
                f"task {spec.id}: target_covariate_pairings column {cov_col!r} role {cov_role!r} "
                "must be an exposed exogenous or known-future role"
            )
    if spec.strata_mode not in STRATA_MODES:
        raise ConfigError(f"task {spec.id}: strata_mode must be one of {', '.join(STRATA_MODES)}")
    if spec.strata_column:
        if spec.strata_column not in names:
            raise ConfigError(f"task {spec.id}: strata_column {spec.strata_column!r} is not a column of {dataset.id}")
        if spec.strata_column in spec.target_names:
            raise ConfigError(f"task {spec.id}: strata_column {spec.strata_column!r} cannot be a target")
        strata_role = names[spec.strata_column].role
        if strata_role in spec.exogenous_roles or strata_role in spec.known_future_roles:
            raise ConfigError(
                f"task {spec.id}: strata_column {spec.strata_column!r} (role {strata_role!r}) "
                "must not be exposed in exogenous_roles or known_future_roles"
            )
    for probe in spec.probes:
        p_target = probe.get("target")
        if p_target is not None and p_target not in spec.target_names:
            raise ConfigError(f"task {spec.id}: probe target {p_target!r} is not a target of {spec.id}")
        p_col = probe.get("column")
        if p_col is not None:
            if p_col not in names:
                raise ConfigError(f"task {spec.id}: probe column {p_col!r} is not a column of {dataset.id}")
            if names[p_col].role not in spec.known_future_roles:
                raise ConfigError(
                    f"task {spec.id}: probe column {p_col!r} role {names[p_col].role!r} is not in known_future_roles"
                )
        c_col = probe.get("condition_column")
        if c_col is not None:
            if c_col not in names:
                raise ConfigError(f"task {spec.id}: probe condition_column {c_col!r} is not a column of {dataset.id}")
            if names[c_col].role == "audit" or (spec.strata_column and c_col == spec.strata_column):
                raise ConfigError(f"task {spec.id}: probe condition_column {c_col!r} cannot be an audit column")
    if spec.history_steps <= 0 or spec.season_steps > spec.history_steps:
        raise ConfigError(f"task {spec.id}: history_steps must cover one season ({spec.season_steps})")
    if (
        spec.protocol.min_history_finite is not None
        and spec.protocol.min_history_finite > spec.history_steps
    ):
        raise ConfigError(
            f"task {spec.id}: protocol.min_history_finite ({spec.protocol.min_history_finite}) "
            f"cannot exceed history_steps ({spec.history_steps})"
        )
    if any(dataset.is_external(name) for name in spec.episodes):
        raise ConfigError(f"task {spec.id}: external episodes cannot be optimized on")


_TASKS: dict[str, TaskSpec] = {}


def register_task(path: str | Path) -> TaskSpec:
    spec = load_task_spec(path)
    existing = _TASKS.get(spec.id)
    if existing is not None and existing.digest != spec.digest:
        raise ValueError(f"task {spec.id} is registered twice with different cards")
    _TASKS[spec.id] = spec
    return spec


def variant(task: TaskSpec, episode: str) -> TaskSpec:
    """The same card on another episode of its dataset (id ``<task id>:<episode>``)."""

    if task.episodes == (episode,):
        return task
    if dataset_spec(task.dataset).is_external(episode):
        raise ConfigError(f"task {task.id}: episode {episode} is external and cannot be optimized on")
    own = task.episodes[0] if len(task.episodes) == 1 else ""
    title = task.title.replace(own, episode) if own and own in task.title else f"{task.title} [{episode}]"
    return _with_digest(replace(task, id=f"{base_id(task.id)}:{episode}", title=title, episodes=(episode,)))


def base_id(task_id: str) -> str:
    """The card a task reference comes from (``a@1:episode`` -> ``a@1``)."""

    return task_id.partition(":")[0]


def task_spec(ref: str) -> TaskSpec:
    """A registered card, or ``<task id>:<episode>`` for that card on another episode."""

    if ref in _TASKS:
        return _TASKS[ref]
    card, sep, episode = ref.partition(":")
    if sep and episode and card in _TASKS:
        return variant(_TASKS[card], episode)
    raise KeyError(f"unknown task {ref}; known: {', '.join(sorted(_TASKS)) or 'none'} "
                   "(append :<episode> for another episode of a card's dataset)")


def task_specs() -> list[TaskSpec]:
    return [_TASKS[key] for key in sorted(_TASKS)]


__all__ = [
    "BASELINE_KINDS",
    "HISTORY_SCOPES",
    "STRATA_MODES",
    "Cell",
    "GateSpec",
    "ProtocolSpec",
    "Target",
    "TaskSpec",
    "base_id",
    "check_task",
    "load_task_spec",
    "register_task",
    "task_spec",
    "task_specs",
    "variant",
]
