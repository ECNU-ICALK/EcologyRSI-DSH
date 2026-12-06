"""Presence-gated ecological community growth solver: the microcosm expert baseline.

In 12-day freshwater microalgae microcosm experiments, species population dynamics in
log10(1 + density) space follow four mechanistic principles:

1. Structural inoculation gating: a species that was not inoculated into a well
   (``inoc_<species>_frac == 0``) cannot spontaneously appear, so its density stays 0.
2. Density-dependent growth & saturation: daily log-growth depends on current density
   (logistic carrying capacity), recent growth rate ``y(t) - y(t-1)``, culture day, and
   initial inoculation share.
3. Scheduled serial dilution shock: after day 6 sampling, 500 uL of culture is diluted
   into 12 mL of fresh medium (~25x, roughly -1.4 in log10 density). Any horizon ``h``
   crossing day 6 -> day 7 sees the scheduled dilution indicator and its interaction
   with current density.
4. Community crowding & interspecific interactions: total community log-density,
   richness, co-occurring competitor densities (discrete Lotka-Volterra terms), and
   environmental drivers (nutrients, light attenuation) modulate net growth.

For every ``(target, horizon)`` cell, the solver fits a standardized ridge regression
on active inoculated rows of ``calibration_fit`` predicting ``y(t+h) - baseline(t, h)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...protocol.baselines import baseline_values
from ...protocol.origins import eligible
from ...protocol.views import Origins
from ...solvers.base import Param, SolverContext, SolverError, SolverSpec, register_solver
from ...solvers.features import ExogenousReads
from ...solvers.ridge import Standardizer, ridge
from ...task.spec import Cell, TaskSpec


def _validate_target_map(value: Any, task: TaskSpec, *, field: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise SolverError(f"{field} must map target names to column names")
    unknown = sorted(set(value) - set(task.target_names))
    if unknown:
        raise SolverError(f"{field} names unknown targets {unknown}")
    missing = sorted(set(task.target_names) - set(value))
    if missing:
        raise SolverError(f"{field} is missing targets {missing}")
    out: dict[str, str] = {}
    for target in task.target_names:
        col = value[target]
        if not isinstance(col, str) or not col:
            raise SolverError(f"{field}.{target} must be a non-empty column name")
        out[target] = col
    return out


def _validate_horizon_map(value: Any, task: TaskSpec, *, field: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise SolverError(f"{field} must map horizon steps (as strings) to column names")
    expected = {str(h) for h in task.horizons}
    unknown = sorted(set(value) - expected)
    if unknown:
        raise SolverError(f"{field} names unknown horizons {unknown}")
    out: dict[str, str] = {}
    for key, col in value.items():
        if not isinstance(col, str) or not col:
            raise SolverError(f"{field}.{key} must be a non-empty column name")
        out[str(key)] = col
    return out


def _validate_columns(value: Any, _task: TaskSpec) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        raise SolverError("drivers must be a list of column names")
    return list(dict.fromkeys(value))


@dataclass(frozen=True, slots=True)
class _CellGrowthModel:
    status: str
    scale: float
    inoc_column: str
    dilution_column: str | None
    drivers: tuple[str, ...]
    names: tuple[str, ...]
    exogenous: ExogenousReads
    standardizer: Standardizer | None
    intercept: float
    coefficients: np.ndarray
    rows: int

    def _design(self, origins: Origins, ctx: SolverContext, cell: Cell) -> tuple[np.ndarray, np.ndarray]:
        target = cell.target
        y0 = origins.past(target, 0)
        y1 = origins.past(target, 1)
        inoc = self.exogenous.read(origins, ctx, self.inoc_column, 0)
        cols: list[np.ndarray] = [y0, y0 - y1, inoc]
        if self.dilution_column is not None:
            dil = self.exogenous.read(origins, ctx, self.dilution_column, 0)
            cols.extend([dil, dil * y0])
        for col in self.drivers:
            cols.append(self.exogenous.read(origins, ctx, col, 0))
        for other in ctx.task.target_names:
            if other != target:
                cols.append(origins.past(other, 0))
        return np.column_stack(cols), inoc

    def predict(self, origins: Origins, ctx: SolverContext, cell: Cell) -> np.ndarray:
        anchor = baseline_values(origins, ctx.task, ctx.baselines)[cell.key]
        inoc = self.exogenous.read(origins, ctx, self.inoc_column, 0)
        absent = np.isfinite(inoc) & (inoc <= 0.0)
        if self.status != "fitted" or self.standardizer is None or self.scale == 0.0:
            return np.where(absent, 0.0, anchor)
        design, _ = self._design(origins, ctx, cell)
        ok = np.all(np.isfinite(design), axis=1) & np.isfinite(anchor) & (~absent)
        out = np.where(absent, 0.0, anchor)
        if ok.any():
            z = self.standardizer.transform(design[ok])
            out[ok] = anchor[ok] + self.scale * (self.intercept + z @ self.coefficients)
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "rows": self.rows,
            "scale": self.scale,
            "features": list(self.names),
            "intercept": self.intercept if self.status == "fitted" else None,
        }


def _fit(data: Origins, ctx: SolverContext, params: Mapping[str, Any]) -> dict[str, _CellGrowthModel]:
    elig_data = data.take(eligible(data, ctx.task))
    inoc_map: dict[str, str] = params["inoculation_columns"]
    dil_map: dict[str, str] = params["dilution_columns"]
    drivers: tuple[str, ...] = tuple(params["drivers"])
    alpha = float(params["alpha"])
    models: dict[str, _CellGrowthModel] = {}

    for cell in ctx.task.cells:
        inoc_col = inoc_map[cell.target]
        dil_col = dil_map.get(str(cell.horizon))
        needed_exog = {inoc_col, *drivers}
        if dil_col is not None:
            needed_exog.add(dil_col)
        exog = ExogenousReads.fit(elig_data, np.ones(elig_data.size, dtype=bool), ctx, needed_exog)

        names = ["y0", "dy1", inoc_col]
        if dil_col is not None:
            names.extend([dil_col, f"{dil_col}*y0"])
        names.extend(drivers)
        names.extend(f"comp:{other}" for other in ctx.task.target_names if other != cell.target)

        cell_scale = float(params["scale"][cell.key])
        template = _CellGrowthModel(
            status="baseline_only",
            scale=cell_scale,
            inoc_column=inoc_col,
            dilution_column=dil_col,
            drivers=drivers,
            names=tuple(names),
            exogenous=exog,
            standardizer=None,
            intercept=0.0,
            coefficients=np.zeros(len(names), dtype=np.float64),
            rows=0,
        )
        design, inoc = template._design(elig_data, ctx, cell)
        observed = elig_data.label(cell.target, cell.horizon)
        anchor = baseline_values(elig_data, ctx.task, ctx.baselines)[cell.key]
        active = np.isfinite(inoc) & (inoc > 0.0)
        ok = active & np.all(np.isfinite(design), axis=1) & np.isfinite(observed) & np.isfinite(anchor)
        count = int(ok.sum())
        if count < 5 or cell_scale == 0.0:
            models[cell.key] = _CellGrowthModel(
                status="baseline_only",
                scale=cell_scale,
                inoc_column=inoc_col,
                dilution_column=dil_col,
                drivers=drivers,
                names=tuple(names),
                exogenous=exog,
                standardizer=None,
                intercept=0.0,
                coefficients=np.zeros(len(names), dtype=np.float64),
                rows=count,
            )
            continue
        std = Standardizer.fit(design[ok])
        intercept, coef = ridge(std.transform(design[ok]), observed[ok] - anchor[ok], alpha)
        models[cell.key] = _CellGrowthModel(
            status="fitted",
            scale=cell_scale,
            inoc_column=inoc_col,
            dilution_column=dil_col,
            drivers=drivers,
            names=tuple(names),
            exogenous=exog,
            standardizer=std,
            intercept=intercept,
            coefficients=coef,
            rows=count,
        )
    return models


def _predict(models: dict[str, _CellGrowthModel], origins: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
    return {cell.key: models[cell.key].predict(origins, ctx, cell) for cell in ctx.task.cells}


def _describe(models: dict[str, _CellGrowthModel]) -> dict[str, Any]:
    return {key: model.describe() for key, model in models.items()}


COMMUNITY_GROWTH = register_solver(
    SolverSpec(
        id="microcosm.community_growth",
        version=1,
        title="Presence-gated microcosm community growth model",
        doc=__doc__.strip(),
        params=(
            Param("alpha", "float", 10.0, lo=1e-3, hi=500.0, doc="ridge penalty on standardized ecological features"),
            Param("scale", "cells", 1.0, lo=0.0, hi=1.0, doc="per-cell residual shrinkage (0 = baseline)"),
            Param(
                "inoculation_columns",
                "json",
                {},
                doc="target -> initial inoculation fraction column (0 gates uninoculated wells to 0)",
                validate=lambda v, t: _validate_target_map(v, t, field="inoculation_columns"),
            ),
            Param(
                "dilution_columns",
                "json",
                {},
                doc="horizon (string) -> scheduled dilution-crossing indicator column",
                validate=lambda v, t: _validate_horizon_map(v, t, field="dilution_columns"),
            ),
            Param(
                "drivers",
                "json",
                [],
                doc="causal exogenous driver columns (protocol day, crowding, richness, environment)",
                validate=_validate_columns,
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)

__all__ = ["COMMUNITY_GROWTH"]
