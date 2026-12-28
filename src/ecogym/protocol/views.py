"""Causal access to data at forecast origins.

``Origins`` is the only way solvers see data. It holds a set of origin rows
and answers ``past(column, k)``: the value k >= 0 steps before each origin,
or NaN when that row lies outside the readable history (another episode,
outside the partition when the task's history scope is "partition", or
before the data). Future values are reachable only through ``label``, which
exists on training origins (calibration_fit) and on the scorer's private
copy; forecast origins handed to a solver carry no labels.

Sealed stages (validation, final_test) are opened only with a
``SealedAccess`` issued by ``ecogym.arena.sealed`` after the exposure has
been recorded in the ledger.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..data.frame import Frame
from ..data.spec import ColumnSpec
from ..task.spec import TaskSpec
from .partitions import SEALED_STAGES, Partitions


class LeakageError(PermissionError):
    """A read would use information not available at the forecast origin."""


@dataclass(frozen=True, slots=True)
class SealedAccess:
    """Permission to open one sealed stage, issued after the exposure is recorded."""

    stage: str
    exposure_key: str


def forward_fill(values: np.ndarray, time: np.ndarray, episode: np.ndarray, max_age: int) -> np.ndarray:
    """Carry the last finite value forward for at most ``max_age`` steps, within episodes."""

    n = values.shape[0]
    if n == 0:
        return values.copy()
    index = np.where(np.isfinite(values), np.arange(n), -1)
    last = np.maximum.accumulate(index)
    first_row = np.zeros(n, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    first_row[starts] = starts
    first_row = np.maximum.accumulate(first_row)
    usable = (last >= first_row) & (last >= 0)
    safe = np.where(usable, last, 0)
    usable &= (time - time[safe]) <= max_age
    return np.where(usable, values[safe], np.nan)


class Origins:
    """Forecast origins with causal reads; see the module docstring."""

    def __init__(
        self,
        frame: Frame,
        rows: np.ndarray,
        *,
        stage: str,
        history: np.ndarray,
        labels: np.ndarray | None = None,
        future_region: np.ndarray | None = None,
        known_future_roles: Sequence[str] = (),
        target_names: Sequence[str] = (),
        strata_column: str = "",
        _future_override: Callable[[Origins, str, int, np.ndarray], np.ndarray] | None = None,
        _fill_cache: dict | None = None,
    ) -> None:
        self._frame = frame
        self._rows = np.asarray(rows, dtype=np.int64)
        self._rows.setflags(write=False)
        self._episode = frame.episode[self._rows]
        self._history = history
        self._labels = labels
        self._future_region = future_region if future_region is not None else (
            labels if labels is not None else history
        )
        self._known_future_roles = frozenset(known_future_roles)
        self._target_names = frozenset(target_names)
        self._strata_column = str(strata_column or "")
        self._future_override = _future_override
        self._fill_cache = {} if _fill_cache is None else _fill_cache
        self.stage = stage

    @property
    def size(self) -> int:
        return int(self._rows.shape[0])

    def __len__(self) -> int:
        return self.size

    @property
    def time(self) -> np.ndarray:
        return self._frame.time[self._rows]

    @property
    def episode(self) -> np.ndarray:
        return self._episode

    @property
    def has_labels(self) -> bool:
        return self._labels is not None

    def _is_audit_column(self, column: str, spec: ColumnSpec) -> bool:
        return spec.role == "audit" or (bool(self._strata_column) and column == self._strata_column)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                name
                for name in self._frame.columns
                if not self._is_audit_column(name, self._frame.specs[name])
            )
        )

    @property
    def vintage_columns(self) -> tuple[str, ...]:
        return tuple(sorted(self._frame.vintages))

    @property
    def known_future_roles(self) -> tuple[str, ...]:
        return tuple(sorted(self._known_future_roles))

    def spec(self, column: str) -> ColumnSpec:
        if column in self._frame.specs:
            return self._frame.specs[column]
        if column in self._frame.vintage_specs:
            return self._frame.vintage_specs[column]
        raise KeyError(f"unknown column {column}")

    def identity(self) -> dict:
        """Which rows these are, for digests and cache keys."""

        return {"stage": self.stage, "time": self.time, "episode": self._episode}

    def _read(self, values: np.ndarray, offset: int, region: np.ndarray) -> np.ndarray:
        n = values.shape[0]
        source = self._rows + offset
        inside = (source >= 0) & (source < n)
        clipped = np.clip(source, 0, max(n - 1, 0))
        ok = inside & (self._frame.episode[clipped] == self._episode) & region[clipped]
        out = np.full(self.size, np.nan)
        out[ok] = values[clipped[ok]]
        return out

    def _column(self, column: str) -> np.ndarray:
        try:
            return self._frame.columns[column]
        except KeyError:
            raise KeyError(f"unknown column {column}") from None

    def past(self, column: str, k: int) -> np.ndarray:
        """Value ``k`` steps before each origin (k >= 0), NaN if not readable."""

        if k < 0:
            raise LeakageError(f"past() needs k >= 0, got {k}")
        values = self._column(column)
        if self._is_audit_column(column, self._frame.specs[column]):
            raise LeakageError(f"audit column {column!r} is not readable via past()")
        return self._read(values, -int(k), self._history)

    def past_filled(self, column: str, k: int, max_age: int) -> np.ndarray:
        """Like ``past`` on the column forward-filled (within the history) for ``max_age`` steps."""

        if k < 0:
            raise LeakageError(f"past_filled() needs k >= 0, got {k}")
        col_values = self._column(column)
        if self._is_audit_column(column, self._frame.specs[column]):
            raise LeakageError(f"audit column {column!r} is not readable via past_filled()")
        key = (column, int(max_age))
        filled = self._fill_cache.get(key)
        if filled is None:
            values = np.where(self._history, col_values, np.nan)
            filled = forward_fill(values, self._frame.time, self._frame.episode, int(max_age))
            self._fill_cache[key] = filled
        return self._read(filled, -int(k), self._history)

    def label(self, column: str, h: int) -> np.ndarray:
        """Value ``h`` steps after each origin; only on origins that carry labels."""

        if self._labels is None:
            raise LeakageError("labels are not available at forecast origins")
        if h < 1:
            raise ValueError("label horizons start at 1")
        return self._read(self._column(column), int(h), self._labels)

    def audit(self, column: str, h: int = 0, *, mode: str = "target") -> np.ndarray:
        """Audit/strata value aligned by ``mode`` (``target``, ``origin``, ``interval_any``); labeled origins only."""

        if self._labels is None:
            raise LeakageError("audit columns are not available at forecast origins")
        horizon = int(h)
        if horizon < 0:
            raise ValueError(f"audit() needs h >= 0, got {h}")
        if mode == "target":
            return self._read(self._column(column), horizon, self._labels)
        if mode == "origin":
            return self._read(self._column(column), 0, self._labels)
        if mode == "interval_any":
            values = self._column(column)
            if horizon == 0:
                step = self._read(values, 0, self._labels)
                return np.where(np.isfinite(step), np.where(step > 0.0, 1.0, 0.0), np.nan)
            any_pos = np.zeros(self.size, dtype=bool)
            all_fin = np.ones(self.size, dtype=bool)
            for k in range(1, horizon + 1):
                step = self._read(values, k, self._labels)
                fin = np.isfinite(step)
                any_pos |= fin & (step > 0.0)
                all_fin &= fin
            return np.where(any_pos, 1.0, np.where(all_fin, 0.0, np.nan))
        raise ValueError(f"unknown audit mode {mode!r}; expected 'target', 'origin', or 'interval_any'")

    def future_known(
        self,
        column: str,
        h: int,
        *,
        allowed_roles: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Known-future value ``h >= 1`` steps ahead, strictly bounded inside the readable stage."""

        horizon = int(h)
        if horizon < 1:
            raise LeakageError(f"future_known() needs h >= 1, got {h}")
        spec = self.spec(column)
        if column in self._target_names:
            raise LeakageError(f"future_known() cannot read target column {column!r}")
        if self._is_audit_column(column, spec) or spec.role == "outcome":
            raise LeakageError(f"future_known() cannot read forbidden column {column!r} (role {spec.role!r})")
        effective = (
            self._known_future_roles & frozenset(allowed_roles)
            if allowed_roles is not None
            else self._known_future_roles
        )
        if spec.role not in effective:
            raise LeakageError(
                f"future_known() denied for column {column!r} (role {spec.role!r}); "
                f"allowed roles: {sorted(effective)}"
            )

        n = len(self._frame)
        source = self._rows + horizon
        inside = (source >= 0) & (source < n)
        clipped = np.clip(source, 0, max(n - 1, 0))
        ok = inside & (self._frame.episode[clipped] == self._episode) & self._future_region[clipped]
        out = np.full(self.size, np.nan, dtype=np.float64)
        if column in self._frame.vintages:
            vintage = self._frame.vintages[column]
            if horizon <= vintage.shape[1]:
                out[ok] = vintage[self._rows[ok], horizon - 1]
        else:
            out[ok] = self._column(column)[clipped[ok]]

        if self._future_override is not None:
            modified = np.asarray(self._future_override(self, column, horizon, out.copy()), dtype=np.float64)
            if modified.shape != (self.size,):
                raise ValueError(
                    f"future override for {column!r} at h={horizon} returned shape {modified.shape}, "
                    f"expected {(self.size,)}"
                )
            out = np.where(ok, modified, np.nan)
        return out

    def with_future_override(
        self,
        override: Callable[[str, int, np.ndarray], np.ndarray] | Mapping[str, Any],
    ) -> Origins:
        """Return a new view overriding ``future_known`` outputs without mutating ``Frame``."""

        prior = self._future_override
        if callable(override):
            def _combined(orig: Origins, column: str, horizon: int, base: np.ndarray) -> np.ndarray:
                vals = prior(orig, column, horizon, base) if prior is not None else base
                return np.asarray(override(column, horizon, vals), dtype=np.float64)
        elif isinstance(override, Mapping):
            table = dict(override)

            def _combined(orig: Origins, column: str, horizon: int, base: np.ndarray) -> np.ndarray:
                vals = prior(orig, column, horizon, base) if prior is not None else base
                if column not in table:
                    return vals
                entry = table[column]
                if callable(entry):
                    return np.asarray(entry(vals, horizon), dtype=np.float64)
                arr = np.asarray(entry, dtype=np.float64)
                n = len(orig._frame)
                if arr.ndim == 1 and arr.shape[0] == n:
                    source = orig._rows + horizon
                    inside = (source >= 0) & (source < n)
                    clipped = np.clip(source, 0, max(n - 1, 0))
                    ok = inside & (orig._frame.episode[clipped] == orig._episode) & orig._future_region[clipped]
                    replaced = np.full(orig.size, np.nan, dtype=np.float64)
                    replaced[ok] = arr[clipped[ok]]
                    return replaced
                if arr.ndim == 2 and arr.shape[0] == n:
                    replaced = np.full(orig.size, np.nan, dtype=np.float64)
                    if horizon <= arr.shape[1]:
                        replaced[:] = arr[orig._rows, horizon - 1]
                    return replaced
                raise ValueError(f"unsupported future override for {column!r}: shape {arr.shape}")
        else:
            raise TypeError("with_future_override expects a callable or mapping")

        return Origins(
            self._frame,
            self._rows,
            stage=self.stage,
            history=self._history,
            labels=self._labels,
            future_region=self._future_region,
            known_future_roles=self._known_future_roles,
            target_names=self._target_names,
            strata_column=self._strata_column,
            _future_override=_combined,
            _fill_cache=self._fill_cache,
        )

    def with_stale_future(
        self,
        season_steps: int,
        *,
        roles: Sequence[str] = ("action",),
        columns: Sequence[str] | None = None,
    ) -> Origins:
        """Replace known-future values for matching 1D or 3D vintage columns with stale causal schedules/forecasts."""

        period = int(season_steps)
        if period < 1:
            raise ValueError(f"season_steps must be >= 1, got {season_steps}")
        role_set = frozenset(roles)
        col_set = frozenset(columns) if columns is not None else None
        prior = self._future_override

        def _stale(orig: Origins, column: str, horizon: int, base: np.ndarray) -> np.ndarray:
            vals = prior(orig, column, horizon, base) if prior is not None else base
            in_1d = column in orig._frame.columns
            in_3d = column in orig._frame.vintages
            if not in_1d and not in_3d:
                return vals
            col_spec = orig._frame.specs[column] if in_1d else orig._frame.vintage_specs[column]
            if col_set is not None:
                if column not in col_set:
                    return vals
            elif col_spec.role not in role_set:
                return vals
            if in_3d:
                vintage = orig._frame.vintages[column]
                out = np.full(orig.size, np.nan, dtype=np.float64)
                if horizon < 1 or horizon > vintage.shape[1] or orig.size == 0:
                    return out
                n_frame = len(orig._frame)
                prev_rows = orig._rows - period
                inside = (prev_rows >= 0) & (prev_rows < n_frame)
                clipped = np.clip(prev_rows, 0, max(n_frame - 1, 0))
                ok = inside & (orig._frame.episode[clipped] == orig._episode) & orig._history[clipped]
                out[ok] = vintage[clipped[ok], horizon - 1]
                return out
            if period == 1:
                return orig.past(column, 0)
            lag = (period - horizon) if horizon <= period else ((period - (horizon % period)) % period)
            return orig.past(column, lag)

        return Origins(
            self._frame,
            self._rows,
            stage=self.stage,
            history=self._history,
            labels=self._labels,
            future_region=self._future_region,
            known_future_roles=self._known_future_roles,
            target_names=self._target_names,
            strata_column=self._strata_column,
            _future_override=_stale,
            _fill_cache=self._fill_cache,
        )

    def take(self, selection: np.ndarray) -> Origins:
        """A subset by boolean mask or integer positions, sharing fill caches."""

        rows = self._rows[selection]
        return Origins(
            self._frame,
            rows,
            stage=self.stage,
            history=self._history,
            labels=self._labels,
            future_region=self._future_region,
            known_future_roles=self._known_future_roles,
            target_names=self._target_names,
            strata_column=self._strata_column,
            _future_override=self._future_override,
            _fill_cache=self._fill_cache,
        )

    def without_labels(self) -> Origins:
        return Origins(
            self._frame,
            self._rows,
            stage=self.stage,
            history=self._history,
            future_region=self._future_region,
            known_future_roles=self._known_future_roles,
            target_names=self._target_names,
            strata_column=self._strata_column,
            _future_override=self._future_override,
            _fill_cache=self._fill_cache,
        )


def open_stage(
    frame: Frame,
    partitions: Partitions,
    task: TaskSpec,
    stage: str,
    *,
    sealed: SealedAccess | None = None,
) -> Origins:
    """Every row of ``stage`` as origins with labels inside the stage.

    History is the stage itself ("partition" scope) or everything before
    ("causal" scope). Sealed stages require a matching ``SealedAccess``.
    """

    if stage in SEALED_STAGES and (sealed is None or sealed.stage != stage):
        raise PermissionError(f"{stage} is sealed; open it through ecogym.arena.sealed")
    mask = partitions.mask(frame, stage)
    history = mask if task.history_scope == "partition" else np.ones(len(frame), dtype=bool)
    return Origins(
        frame,
        np.flatnonzero(mask),
        stage=stage,
        history=history,
        labels=mask,
        future_region=mask,
        known_future_roles=task.known_future_roles,
        target_names=task.target_names,
        strata_column=task.strata_column,
    )


__all__ = ["LeakageError", "Origins", "SealedAccess", "forward_fill", "open_stage"]
