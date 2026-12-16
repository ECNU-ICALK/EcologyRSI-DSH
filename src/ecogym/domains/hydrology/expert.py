"""Physically grounded Reservoir Control World Model solver and water-balance diagnostic.

Implements ``hydrology.reservoir_balance@1``, a coupled catchment-runoff + reservoir
mass-balance control world model solver, and registers the declarative
``hydrology.water_balance@1`` post-prediction diagnostic.

Key causal & physical design properties of ``hydrology.reservoir_balance@1``:
1. **Strict causal decoupling for ``inflow_m3s`` (no downstream-to-upstream leakage)**:
   - Upstream catchment inflow NEVER reads ``future_known("outflow_m3s", k)``.
   - Consequently, counterfactual perturbations to reservoir release ``outflow_m3s`` yield
     exact zero change (``|Δinflow_hat| == 0.0``) on predicted upstream inflow.
   - When ``use_known_future == "on"``, inflow conditions on 3D NWP precipitation, air
     temperature, and PET vintages via strictly convex sign-constrained ridge regression
     (``nwp_precipitation_mm -> inflow_m3s`` constrained ``>= +precip_prior_min``;
     ``nwp_pet_mm -> inflow_m3s`` constrained ``<= 0``).
2. **Coupled mass balance for ``storage_mcm``**:
   - Integrates predicted upstream inflow volume ``V_in_hat`` (from the fitted inflow
     models, hence independent of ``outflow_m3s``), exact cumulative known-future human
     release volume ``V_out = 0.0864 * sum_{k=1..h} future_known("outflow_m3s", k)``,
     and historical/NWP evaporation proxy.
   - Enforces a strictly negative physical release slope (``∂S_hat / ∂V_out <= -outflow_prior_min``)
     via box-constrained coordinate descent, preventing closed-loop flood-operation
     confounding (high releases occurring during high inflows) from inverting sign.
3. **Physical non-negativity**:
   - Optionally enforces pre-clip physical bounds (``inflow >= 0``, ``storage >= 0``),
     yielding zero pre-clip negative violations under ``hydrology.water_balance@1``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...evaluation.harness import Evaluation
from ...evaluation.probes import (
    DiagnosticSpec,
    check_bounds,
    evaluation_horizon_slices,
    register_diagnostic,
    score_derived_series,
)
from ...protocol.baselines import baseline_values
from ...protocol.origins import eligible
from ...protocol.views import LeakageError, Origins
from ...solvers.base import Param, SolverContext, SolverError, SolverSpec, register_solver
from ...solvers.ridge import Standardizer
from ...task.spec import Cell, TaskSpec
from .loader import SEC_PER_DAY_TO_MCM

FeatureBuilder = Callable[[Origins, SolverContext, Mapping[str, np.ndarray]], np.ndarray]


def _projected_ridge(
    standardized: np.ndarray,
    response: np.ndarray,
    alpha: float,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_iter: int = 250,
    tol: float = 1e-10,
) -> tuple[float, np.ndarray]:
    """Solve min ||r - b0 - Z b||^2 + alpha ||b||^2 s.t. lower <= b <= upper via coordinate descent."""

    rows, width = standardized.shape
    if rows == 0:
        raise ArithmeticError("projected ridge fit has no rows")
    b0 = float(np.mean(response))
    if width == 0:
        return b0, np.zeros(0, dtype=np.float64)

    centered_r = response - b0
    gram = standardized.T @ standardized
    diag_idx = np.arange(width)
    gram[diag_idx, diag_idx] += alpha
    rhs = standardized.T @ centered_r

    try:
        unconstrained = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        unconstrained = np.zeros(width, dtype=np.float64)
    beta = np.clip(unconstrained, lower, upper)

    if np.all(np.isinf(lower) & (lower < 0)) and np.all(np.isinf(upper) & (upper > 0)):
        if not np.all(np.isfinite(beta)):
            raise ArithmeticError("ridge solution is not finite")
        return b0, beta

    diag = np.diag(gram)
    for _ in range(max_iter):
        max_change = 0.0
        for j in range(width):
            denom = float(diag[j])
            if denom <= 0.0:
                continue
            old = float(beta[j])
            residual_j = float(rhs[j] - float(np.dot(gram[j], beta)) + denom * old)
            new = residual_j / denom
            if new < lower[j]:
                new = float(lower[j])
            elif new > upper[j]:
                new = float(upper[j])
            beta[j] = new
            diff = abs(new - old)
            if diff > max_change:
                max_change = diff
        if max_change <= tol:
            break

    if not np.all(np.isfinite(beta)):
        raise ArithmeticError("projected ridge solution is not finite")
    return b0, beta


def _safe_past(origins: Origins, ctx: SolverContext, column: str, k: int) -> np.ndarray:
    if column in ctx.task.target_names:
        return origins.past(column, k)
    if column not in origins.columns:
        return np.full(origins.size, np.nan, dtype=np.float64)
    try:
        return ctx.exogenous(origins, column, k)
    except (KeyError, SolverError, LeakageError):
        return np.full(origins.size, np.nan, dtype=np.float64)


def _safe_future(origins: Origins, column: str, h: int) -> np.ndarray:
    try:
        return origins.future_known(column, h)
    except (KeyError, LeakageError):
        return np.full(origins.size, np.nan, dtype=np.float64)


def _coverage_and_std(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    fin = values[np.isfinite(values)]
    cov = float(fin.size) / float(values.size)
    if fin.size < 2:
        return cov, 0.0
    return cov, float(np.std(fin))


def _fill_median(values: np.ndarray, median: float) -> np.ndarray:
    return np.where(np.isfinite(values), values, median)


def _cum_future_sum(origins: Origins, column: str, horizon: int) -> np.ndarray:
    """Sum ``future_known(column, k)`` for ``k = 1..horizon`` (propagates NaN at masked boundaries)."""

    acc = np.zeros(origins.size, dtype=np.float64)
    for k in range(1, horizon + 1):
        acc = acc + _safe_future(origins, column, k)
    return acc


def _recency_future_sum(origins: Origins, column: str, horizon: int) -> np.ndarray:
    acc = np.zeros(origins.size, dtype=np.float64)
    inv_h = 1.0 / float(horizon)
    for k in range(1, horizon + 1):
        acc = acc + (float(k) * inv_h) * _safe_future(origins, column, k)
    return acc


def _mean_future(origins: Origins, column: str, horizon: int) -> np.ndarray:
    return _cum_future_sum(origins, column, horizon) / float(horizon)


def _past_rolling_sum(origins: Origins, ctx: SolverContext, column: str, window: int) -> np.ndarray:
    acc = np.zeros(origins.size, dtype=np.float64)
    count = np.zeros(origins.size, dtype=np.float64)
    for k in range(window):
        v = _safe_past(origins, ctx, column, k)
        ok = np.isfinite(v)
        acc = acc + np.where(ok, v, 0.0)
        count = count + ok.astype(np.float64)
    return np.where(count > 0.0, acc * (float(window) / np.maximum(count, 1.0)), np.nan)


def _past_rolling_mean(origins: Origins, ctx: SolverContext, column: str, window: int) -> np.ndarray:
    acc = np.zeros(origins.size, dtype=np.float64)
    count = np.zeros(origins.size, dtype=np.float64)
    for k in range(window):
        v = _safe_past(origins, ctx, column, k)
        ok = np.isfinite(v)
        acc = acc + np.where(ok, v, 0.0)
        count = count + ok.astype(np.float64)
    return np.where(count > 0.0, acc / np.maximum(count, 1.0), np.nan)


def _integrate_inflow_volume_mcm(
    q0: np.ndarray,
    inflow_preds: Mapping[str, np.ndarray],
    inflow_target: str,
    horizons: tuple[int, ...],
    horizon: int,
) -> np.ndarray:
    """Integrate predicted cumulative inflow volume (MCM) over days ``1..horizon``.

    Linearly interpolates daily discharge ``Q_in(t + k)`` between ``q0 = Q_in(t)`` and the
    available predicted horizons ``Q_in_hat(t + h')`` (guaranteed independent of ``outflow_m3s``).
    """

    knots_h: list[int] = [0]
    knots_q: list[np.ndarray] = [np.where(np.isfinite(q0), np.maximum(0.0, q0), np.nan)]
    for h_k in sorted(horizons):
        key = f"{inflow_target}@{h_k}"
        if key in inflow_preds:
            knots_h.append(h_k)
            knots_q.append(np.maximum(0.0, np.asarray(inflow_preds[key], dtype=np.float64)))

    if len(knots_h) == 1:
        return SEC_PER_DAY_TO_MCM * float(horizon) * knots_q[0]

    total_q = np.zeros(q0.shape[0], dtype=np.float64)
    for day in range(1, horizon + 1):
        # Find enclosing knots
        if day >= knots_h[-1]:
            q_day = knots_q[-1]
        else:
            q_day = knots_q[0]
            for idx in range(len(knots_h) - 1):
                h_lo, h_hi = knots_h[idx], knots_h[idx + 1]
                if h_lo <= day <= h_hi:
                    w = float(day - h_lo) / float(h_hi - h_lo)
                    q_day = (1.0 - w) * knots_q[idx] + w * knots_q[idx + 1]
                    break
        total_q = total_q + q_day
    return SEC_PER_DAY_TO_MCM * total_q


@dataclass(frozen=True, slots=True)
class _ReservoirCellModel:
    status: str
    scale: float
    lo: float | None
    hi: float | None
    non_negative_clip: bool
    names: tuple[str, ...] = ()
    builders: tuple[FeatureBuilder, ...] = ()
    medians: tuple[float, ...] = ()
    standardizer: Standardizer | None = None
    intercept: float = 0.0
    coefficients: np.ndarray | None = None
    rows: int = 0
    audit: dict[str, Any] | None = None

    def _design(
        self,
        origins: Origins,
        ctx: SolverContext,
        stage_preds: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        if not self.builders:
            return np.zeros((origins.size, 0), dtype=np.float64)
        cols = [
            _fill_median(build(origins, ctx, stage_preds), med)
            for build, med in zip(self.builders, self.medians, strict=True)
        ]
        return np.column_stack(cols)

    def predict(
        self,
        origins: Origins,
        ctx: SolverContext,
        cell: Cell,
        stage_preds: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        anchor = baseline_values(origins, ctx.task, ctx.baselines)[cell.key]
        out = anchor.copy()
        if (
            self.status == "fitted"
            and self.standardizer is not None
            and self.coefficients is not None
            and self.scale != 0.0
        ):
            design = self._design(origins, ctx, stage_preds)
            ok = np.all(np.isfinite(design), axis=1) & np.isfinite(anchor)
            if ok.any():
                z = np.clip(self.standardizer.transform(design[ok]), -6.0, 6.0)
                out[ok] = anchor[ok] + self.scale * (self.intercept + z @ self.coefficients)
        if self.non_negative_clip:
            lo = 0.0 if self.lo is None else max(0.0, float(self.lo))
            hi = np.inf if self.hi is None else float(self.hi)
            out = np.where(np.isfinite(out), np.clip(out, lo, hi), out)
        return out

    def describe(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "status": self.status,
            "rows": self.rows,
            "scale": self.scale,
            "features": list(self.names),
        }
        if self.status == "fitted" and self.coefficients is not None:
            body["intercept"] = self.intercept
            body["coefficients"] = dict(zip(self.names, self.coefficients.tolist(), strict=True))
        if self.audit:
            body["audit"] = self.audit
        return body


def _validate_str(value: Any, _task: TaskSpec, *, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SolverError(f"{field} must be a string")
    return value.strip()


def _validate_col_list(value: Any, _task: TaskSpec, *, field: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        raise SolverError(f"{field} must be a list of non-empty column names")
    return list(dict.fromkeys(value))


def _fit_inflow_cell(
    sub: Origins,
    ctx: SolverContext,
    cell: Cell,
    params: Mapping[str, Any],
) -> _ReservoirCellModel:
    target = cell.target
    horizon = cell.horizon
    scale = float(params["scale"][cell.key])
    tgt_spec = ctx.task.target(target)
    non_neg = params["non_negative_clip"] == "on"
    if scale == 0.0:
        return _ReservoirCellModel("baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg)

    use_future = params["use_known_future"] == "on"
    min_cov = ctx.task.min_coverage
    alpha = float(params["alpha"])
    precip_col = str(params["nwp_precip_column"])
    temp_col = str(params["nwp_temp_column"])
    pet_col = str(params["nwp_pet_column"])
    precip_prior_min = float(params["precip_prior_min"])
    past_drivers: tuple[str, ...] = tuple(params["inflow_past_drivers"])

    obs = sub.label(target, horizon)
    anchor = baseline_values(sub, ctx.task, ctx.baselines)[cell.key]
    y0 = sub.past(target, 0)
    base_ok = np.isfinite(obs) & np.isfinite(anchor) & np.isfinite(y0)
    if int(base_ok.sum()) < 10:
        return _ReservoirCellModel(
            "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg, rows=int(base_ok.sum())
        )

    fit_sub = sub.take(base_ok)
    names: list[str] = []
    builders: list[FeatureBuilder] = []
    medians: list[float] = []
    sign_specs: list[tuple[int, float]] = []
    skipped: list[dict[str, Any]] = []

    def try_add(name: str, builder: FeatureBuilder, sign: int = 0, prior_min: float = 0.0) -> None:
        vals = builder(fit_sub, ctx, {})
        cov, std = _coverage_and_std(vals)
        if cov < min_cov or std <= 1e-6:
            skipped.append({"feature": name, "reason": f"cov={cov:.3f},std={std:.3e}"})
            return
        names.append(name)
        builders.append(builder)
        medians.append(float(np.nanmedian(vals)))
        sign_specs.append((sign, prior_min))

    # Recession / hydrograph memory features (strictly inflow-only, NEVER outflow)
    try_add("inflow_lag0", lambda o, _c, _p, t=target: o.past(t, 0))
    try_add("inflow_diff1", lambda o, _c, _p, t=target: o.past(t, 0) - o.past(t, 1))
    try_add("inflow_excess7", lambda o, c, _p, t=target: o.past(t, 0) - _past_rolling_mean(o, c, t, 7))
    try_add("precip_ant3", lambda o, c, _p: _past_rolling_sum(o, c, "precipitation_mm", 3))

    # Physical degree-day snowmelt proxy: melt occurs ONLY when SWE > 0 and T > 0 degC
    def _past_snowmelt(o: Origins, c: SolverContext, _p: Mapping[str, np.ndarray]) -> np.ndarray:
        swe = _safe_past(o, c, "snow_water_eq_mm", 0)
        temp = _safe_past(o, c, "air_temperature_c", 0)
        ok = np.isfinite(swe) & np.isfinite(temp)
        return np.where(ok, np.minimum(np.maximum(0.0, swe), 4.0 * np.maximum(0.0, temp)), np.nan)

    try_add("past_degree_day_melt", _past_snowmelt, sign=1, prior_min=0.0)

    for col in past_drivers:
        if col in (str(params["outflow_column"]), "snow_water_eq_mm"):
            continue  # hard causal guard & avoid raw frozen-SWE winter extrapolation
        try_add(f"past:{col}", lambda o, c, _p, col_name=col: _safe_past(o, c, col_name, 0))

    # Known-future 3D NWP meteorological forcings (with physical runoff sign guards)
    if use_future:
        if precip_col:
            try_add(
                f"cum_nwp:{precip_col}",
                lambda o, _c, _p, col_name=precip_col, h=horizon: _cum_future_sum(o, col_name, h),
                sign=1,
                prior_min=precip_prior_min,
            )
            if horizon > 1:
                try_add(
                    f"rec_nwp:{precip_col}",
                    lambda o, _c, _p, col_name=precip_col, h=horizon: _recency_future_sum(o, col_name, h),
                    sign=1,
                    prior_min=0.0,
                )
        if temp_col:
            def _future_snowmelt(
                o: Origins,
                c: SolverContext,
                _p: Mapping[str, np.ndarray],
                tc: str = temp_col,
                h: int = horizon,
            ) -> np.ndarray:
                swe = _safe_past(o, c, "snow_water_eq_mm", 0)
                pos_dd = np.zeros(o.size, dtype=np.float64)
                for k in range(1, h + 1):
                    tk = _safe_future(o, tc, k)
                    pos_dd = pos_dd + np.maximum(0.0, tk)
                ok = np.isfinite(swe) & np.isfinite(pos_dd)
                return np.where(ok, np.minimum(np.maximum(0.0, swe), 4.0 * pos_dd), np.nan)

            try_add("future_degree_day_melt", _future_snowmelt, sign=1, prior_min=0.0)
            try_add(
                f"mean_nwp:{temp_col}",
                lambda o, _c, _p, col_name=temp_col, h=horizon: _mean_future(o, col_name, h),
                sign=0,
            )
        if pet_col:
            try_add(
                f"mean_nwp:{pet_col}",
                lambda o, _c, _p, col_name=pet_col, h=horizon: _mean_future(o, col_name, h),
                sign=-1,
                prior_min=0.0,
            )

    return _finalize_cell_fit(
        fit_sub, ctx, cell, scale, tgt_spec.lo, tgt_spec.hi, non_neg, alpha,
        names, builders, medians, sign_specs, skipped, stage_preds={},
        extra_audit={"role": "inflow", "use_known_future": use_future},
    )


def _fit_storage_cell(
    sub: Origins,
    ctx: SolverContext,
    cell: Cell,
    params: Mapping[str, Any],
    inflow_fit_preds: Mapping[str, np.ndarray],
) -> _ReservoirCellModel:
    target = cell.target
    horizon = cell.horizon
    scale = float(params["scale"][cell.key])
    tgt_spec = ctx.task.target(target)
    non_neg = params["non_negative_clip"] == "on"
    if scale == 0.0:
        return _ReservoirCellModel("baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg)

    use_future = params["use_known_future"] == "on"
    min_cov = ctx.task.min_coverage
    alpha = float(params["alpha"])
    inflow_target = str(params["inflow_target"])
    outflow_col = str(params["outflow_column"])
    evap_col = str(params["evap_column"])
    pet_col = str(params["nwp_pet_column"])
    outflow_prior_min = float(params["outflow_prior_min"])
    past_drivers: tuple[str, ...] = tuple(params["storage_past_drivers"])
    horizons = ctx.task.horizons

    obs = sub.label(target, horizon)
    anchor = baseline_values(sub, ctx.task, ctx.baselines)[cell.key]
    y0 = sub.past(target, 0)
    base_ok = np.isfinite(obs) & np.isfinite(anchor) & np.isfinite(y0)
    if int(base_ok.sum()) < 10:
        return _ReservoirCellModel(
            "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg, rows=int(base_ok.sum())
        )

    fit_sub = sub.take(base_ok)
    fit_inflow_preds = {k: np.asarray(v, dtype=np.float64)[base_ok] for k, v in inflow_fit_preds.items()}

    names: list[str] = []
    builders: list[FeatureBuilder] = []
    medians: list[float] = []
    sign_specs: list[tuple[int, float]] = []
    skipped: list[dict[str, Any]] = []

    def try_add(name: str, builder: FeatureBuilder, sign: int = 0, prior_min: float = 0.0) -> None:
        vals = builder(fit_sub, ctx, fit_inflow_preds)
        cov, std = _coverage_and_std(vals)
        if cov < min_cov or std <= 1e-6:
            skipped.append({"feature": name, "reason": f"cov={cov:.3f},std={std:.3e}"})
            return
        names.append(name)
        builders.append(builder)
        medians.append(float(np.nanmedian(vals)))
        sign_specs.append((sign, prior_min))

    # Shift-invariant storage flux features (never regress ΔS on raw non-stationary storage/elevation levels)
    try_add("storage_diff1", lambda o, _c, _p, t=target: o.past(t, 0) - o.past(t, 1))
    if inflow_target in ctx.task.target_names:
        try_add(
            "pred_cum_inflow_mcm",
            lambda o, _c, p, it=inflow_target, hs=horizons, h=horizon: _integrate_inflow_volume_mcm(
                o.past(it, 0), p, it, hs, h
            ),
            sign=1,
            prior_min=0.0,
        )

    # Known-future cumulative human release volume (strict negative sign guard!)
    if use_future and outflow_col:
        def _v_out_builder(o: Origins, _c: SolverContext, _p: Mapping[str, np.ndarray], oc: str = outflow_col,
                           h: int = horizon) -> np.ndarray:
            return SEC_PER_DAY_TO_MCM * _cum_future_sum(o, oc, h)

        try_add("cum_future_outflow_mcm", _v_out_builder, sign=-1, prior_min=outflow_prior_min)

        if inflow_target in ctx.task.target_names:
            def _net_bal_builder(
                o: Origins,
                c: SolverContext,
                p: Mapping[str, np.ndarray],
                it: str = inflow_target,
                oc: str = outflow_col,
                ec: str = evap_col,
                hs: tuple[int, ...] = horizons,
                h: int = horizon,
            ) -> np.ndarray:
                v_in = _integrate_inflow_volume_mcm(o.past(it, 0), p, it, hs, h)
                v_out = SEC_PER_DAY_TO_MCM * _cum_future_sum(o, oc, h)
                ev = _safe_past(o, c, ec, 0) if ec else np.zeros(o.size, dtype=np.float64)
                v_ev = float(h) * np.where(np.isfinite(ev), np.maximum(0.0, ev), 0.0)
                return v_in - v_out - v_ev

            # Increasing outflow strictly lowers net_balance_mcm, so sign=+1 reinforces ∂S/∂Q_out < 0!
            try_add("mech_net_balance_mcm", _net_bal_builder, sign=1, prior_min=0.0)

        if pet_col:
            try_add(
                f"mean_nwp:{pet_col}",
                lambda o, _c, _p, pc=pet_col, h=horizon: _mean_future(o, pc, h),
                sign=-1,
                prior_min=0.0,
            )

    for col in past_drivers:
        if col in (target, "elevation_m"):
            continue  # shift-invariant mass balance: avoid multi-year storage/elevation level drift
        try_add(f"past:{col}", lambda o, c, _p, col_name=col: _safe_past(o, c, col_name, 0))

    return _finalize_cell_fit(
        fit_sub, ctx, cell, scale, tgt_spec.lo, tgt_spec.hi, non_neg, alpha,
        names, builders, medians, sign_specs, skipped, stage_preds=fit_inflow_preds,
        extra_audit={"role": "storage", "use_known_future": use_future},
    )


def _finalize_cell_fit(
    fit_sub: Origins,
    ctx: SolverContext,
    cell: Cell,
    scale: float,
    lo: float | None,
    hi: float | None,
    non_neg: bool,
    alpha: float,
    names: list[str],
    builders: list[FeatureBuilder],
    medians: list[float],
    sign_specs: list[tuple[int, float]],
    skipped: list[dict[str, Any]],
    *,
    stage_preds: Mapping[str, np.ndarray],
    extra_audit: Mapping[str, Any],
) -> _ReservoirCellModel:
    template = _ReservoirCellModel(
        "baseline_only", scale, lo, hi, non_neg,
        names=tuple(names), builders=tuple(builders), medians=tuple(medians),
    )
    design = template._design(fit_sub, ctx, stage_preds)
    obs = fit_sub.label(cell.target, cell.horizon)
    anchor = baseline_values(fit_sub, ctx.task, ctx.baselines)[cell.key]
    ok = np.all(np.isfinite(design), axis=1) & np.isfinite(obs) & np.isfinite(anchor)
    count = int(ok.sum())
    if count < 10 or not names:
        return _ReservoirCellModel(
            "baseline_only", scale, lo, hi, non_neg,
            names=tuple(names), builders=tuple(builders), medians=tuple(medians),
            rows=count, audit={**extra_audit, "skipped_terms": skipped, "reason": "insufficient_rows"},
        )

    try:
        std_fit = Standardizer.fit(design[ok])
        z = std_fit.transform(design[ok])
        lower = np.full(len(names), -np.inf, dtype=np.float64)
        upper = np.full(len(names), np.inf, dtype=np.float64)
        eff_scale = max(abs(scale), 1e-6)
        for j, (sgn, pmin) in enumerate(sign_specs):
            std_floor = pmin * float(std_fit.scale[j]) / eff_scale if pmin > 0.0 else 0.0
            if sgn > 0:
                lower[j] = std_floor
            elif sgn < 0:
                upper[j] = -std_floor
        intercept, coef = _projected_ridge(z, obs[ok] - anchor[ok], alpha, lower, upper)
    except ArithmeticError:
        return _ReservoirCellModel(
            "baseline_only", scale, lo, hi, non_neg,
            names=tuple(names), builders=tuple(builders), medians=tuple(medians),
            rows=count, audit={**extra_audit, "skipped_terms": skipped, "reason": "fit_error"},
        )

    audit = {
        **extra_audit,
        "skipped_terms": skipped,
        "active_sign_constraints": {
            names[j]: {"sign": sgn, "prior_min": pmin}
            for j, (sgn, pmin) in enumerate(sign_specs)
            if sgn != 0
        },
    }
    return _ReservoirCellModel(
        status="fitted",
        scale=scale,
        lo=lo,
        hi=hi,
        non_negative_clip=non_neg,
        names=tuple(names),
        builders=tuple(builders),
        medians=tuple(medians),
        standardizer=std_fit,
        intercept=intercept,
        coefficients=coef,
        rows=count,
        audit=audit,
    )


def _fit(data: Origins, ctx: SolverContext, params: Mapping[str, Any]) -> dict[str, Any]:
    elig_data = data.take(eligible(data, ctx.task))
    inflow_target = str(params["inflow_target"])
    storage_target = str(params["storage_target"])

    models: dict[str, _ReservoirCellModel] = {}
    inflow_fit_preds: dict[str, np.ndarray] = {}

    # Stage 1: fit inflow (and any non-storage) cells first so storage can integrate predicted inflow
    for cell in ctx.task.cells:
        if cell.target != storage_target:
            model = _fit_inflow_cell(elig_data, ctx, cell, params)
            models[cell.key] = model
            if cell.target == inflow_target:
                inflow_fit_preds[cell.key] = model.predict(elig_data, ctx, cell, {})

    # Stage 2: fit storage cells coupled to predicted inflow volume + known-future outflow
    for cell in ctx.task.cells:
        if cell.target == storage_target:
            models[cell.key] = _fit_storage_cell(elig_data, ctx, cell, params, inflow_fit_preds)

    return {"cells": models, "inflow_target": inflow_target, "storage_target": storage_target}


def _predict(state: dict[str, Any], origins: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
    models: dict[str, _ReservoirCellModel] = state["cells"]
    storage_target = str(state["storage_target"])
    preds: dict[str, np.ndarray] = {}

    for cell in ctx.task.cells:
        if cell.target != storage_target:
            preds[cell.key] = models[cell.key].predict(origins, ctx, cell, {})

    for cell in ctx.task.cells:
        if cell.target == storage_target:
            preds[cell.key] = models[cell.key].predict(origins, ctx, cell, preds)

    return preds


def _describe(state: dict[str, Any]) -> dict[str, Any]:
    return {key: model.describe() for key, model in state["cells"].items()}


RESERVOIR_BALANCE = register_solver(
    SolverSpec(
        id="hydrology.reservoir_balance",
        version=1,
        title="Coupled catchment runoff + sign-constrained reservoir mass-balance world model",
        doc=__doc__.strip(),
        params=(
            Param("alpha", "float", 25.0, lo=1e-3, hi=1000.0, doc="ridge penalty on standardized hydrology features"),
            Param("scale", "cells", 1.0, lo=0.0, hi=1.0, doc="per-cell residual shrinkage (0 = baseline)"),
            Param("inflow_target", "json", "inflow_m3s", doc="catchment inflow target column",
                  validate=lambda v, t: _validate_str(v, t, field="inflow_target")),
            Param("storage_target", "json", "storage_mcm", doc="reservoir storage target column",
                  validate=lambda v, t: _validate_str(v, t, field="storage_target")),
            Param("outflow_column", "json", "outflow_m3s", doc="known-future reservoir release action column",
                  validate=lambda v, t: _validate_str(v, t, field="outflow_column")),
            Param("evap_column", "json", "evaporation_mcm", doc="historical reservoir evaporation column",
                  validate=lambda v, t: _validate_str(v, t, field="evap_column")),
            Param("nwp_precip_column", "json", "nwp_precipitation_mm", doc="3D NWP precipitation vintage column",
                  validate=lambda v, t: _validate_str(v, t, field="nwp_precip_column")),
            Param("nwp_temp_column", "json", "nwp_air_temperature_c", doc="3D NWP air temperature vintage column",
                  validate=lambda v, t: _validate_str(v, t, field="nwp_temp_column")),
            Param("nwp_pet_column", "json", "nwp_pet_mm", doc="3D NWP PET vintage column",
                  validate=lambda v, t: _validate_str(v, t, field="nwp_pet_column")),
            Param(
                "outflow_prior_min",
                "float",
                0.25,
                lo=0.0,
                hi=2.0,
                doc="minimum physical release-to-storage negative slope magnitude (MCM per MCM released)",
            ),
            Param(
                "precip_prior_min",
                "float",
                0.02,
                lo=0.0,
                hi=10.0,
                doc="minimum physical NWP precipitation-to-inflow positive slope (m^3/s per mm cumulative rain)",
            ),
            Param(
                "inflow_past_drivers",
                "json",
                ["precipitation_mm", "air_temperature_c", "pet_mm", "snow_water_eq_mm",
                 "soil_moisture_frac", "doy_sin", "doy_cos"],
                doc="historical catchment meteorology & calendar columns for inflow forecasting",
                validate=lambda v, t: _validate_col_list(v, t, field="inflow_past_drivers"),
            ),
            Param(
                "storage_past_drivers",
                "json",
                ["inflow_m3s", "outflow_m3s", "evaporation_mcm", "doy_sin", "doy_cos"],
                doc="historical reservoir operational columns for storage forecasting",
                validate=lambda v, t: _validate_col_list(v, t, field="storage_past_drivers"),
            ),
            Param(
                "use_known_future",
                "choice",
                "on",
                choices=("on", "off"),
                doc="condition on known_future outflow_m3s and 3D NWP vintages ('off' = past-only reference)",
            ),
            Param(
                "non_negative_clip",
                "choice",
                "on",
                choices=("on", "off"),
                doc="enforce pre-clip non-negativity and upper bounds on raw predictions",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Hydrology Water-Balance Diagnostic -------------------------


def _cum_label_sum(origins: Origins, column: str, horizon: int) -> np.ndarray | None:
    if not origins.has_labels or column not in origins._frame.columns:
        return None
    acc = np.zeros(origins.size, dtype=np.float64)
    for k in range(1, horizon + 1):
        acc = acc + origins.label(column, k)
    return acc


def _water_balance_metrics(residual: np.ndarray, obs_delta_s: np.ndarray) -> dict[str, Any]:
    res = np.asarray(residual, dtype=np.float64)
    ds = np.asarray(obs_delta_s, dtype=np.float64)
    ok = np.isfinite(res)
    n = int(np.count_nonzero(ok))
    if n == 0:
        nan = float("nan")
        return {
            "n": 0,
            "rmse_mcm": nan,
            "mae_mcm": nan,
            "bias_mcm": nan,
            "nrmse_of_delta_s": nan,
        }
    r = res[ok]
    rmse = float(np.sqrt(np.mean(r * r)))
    ds_fin = ds[ok & np.isfinite(ds)]
    ds_std = float(np.std(ds_fin)) if ds_fin.size >= 2 else float("nan")
    nrmse = rmse / ds_std if (math.isfinite(ds_std) and ds_std > 1e-9) else float("nan")
    return {
        "n": n,
        "rmse_mcm": rmse,
        "mae_mcm": float(np.mean(np.abs(r))),
        "bias_mcm": float(np.mean(r)),
        "nrmse_of_delta_s": float(nrmse),
    }


def _compute_water_balance_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Check pre-clip negative inflow/storage violations and mass-balance consistency."""

    inflow_target = str(params.get("inflow_target", "inflow_m3s"))
    storage_target = str(params.get("storage_target", "storage_mcm"))
    outflow_col = str(params.get("outflow_column", "outflow_m3s"))
    evap_col = str(params.get("evap_column", "evaporation_mcm"))
    inflow_hi = params.get("inflow_hi", 100000.0)
    storage_hi = params.get("storage_hi", 100000.0)

    stage = evaluation.stage
    horizons = tuple(sorted({cell.horizon for cell in stage.cells}))
    cell_index = {cell.key: pos for pos, cell in enumerate(stage.cells)}
    slices = evaluation_horizon_slices(evaluation, extra_columns=(outflow_col, evap_col), subset=subset)

    s0_all = stage.origins.past(storage_target, 0) if storage_target in stage.origins.columns else None
    q0_all = stage.origins.past(inflow_target, 0) if inflow_target in stage.origins.columns else None

    # Full predicted inflow dictionary for multi-horizon trapezoidal integration
    pred_inflow_full = {
        f"{inflow_target}@{h}": evaluation.predicted[cell_index[f"{inflow_target}@{h}"]]
        for h in horizons
        if f"{inflow_target}@{h}" in cell_index
    }

    raw_in_all: list[np.ndarray] = []
    raw_st_all: list[np.ndarray] = []
    clip_all: list[np.ndarray] = []
    wb_res_all: list[np.ndarray] = []
    obs_ds_all: list[np.ndarray] = []
    pred_ds_all: list[np.ndarray] = []
    base_ds_all: list[np.ndarray] = []
    by_horizon: dict[int, dict[str, Any]] = {}

    for h, data in sorted(slices.items()):
        pred = data["predicted"]
        raw = data["raw_predicted"]
        obs = data["observed"]
        base = data["baseline"]

        if subset is None:
            sel: slice | np.ndarray = slice(None)
        elif subset.ndim == 1:
            sel = subset
        else:
            first_t = storage_target if f"{storage_target}@{h}" in cell_index else inflow_target
            sel = subset[cell_index[f"{first_t}@{h}"]]

        h_entry: dict[str, Any] = {}
        if inflow_target in raw:
            raw_in_all.append(raw[inflow_target])
            clip_all.append(pred[inflow_target])
            h_entry["pre_clip_inflow_bounds"] = check_bounds(raw[inflow_target], lo=0.0, hi=inflow_hi)
        if storage_target in raw:
            raw_st_all.append(raw[storage_target])
            clip_all.append(pred[storage_target])
            h_entry["pre_clip_storage_bounds"] = check_bounds(raw[storage_target], lo=0.0, hi=storage_hi)

        # Water-balance consistency: ΔS_hat ≈ V_in_hat - V_out_obs - V_evap_obs
        if storage_target in pred and s0_all is not None and q0_all is not None:
            s0 = s0_all[sel]
            s_hat = pred[storage_target]
            s_obs = obs[storage_target]
            s_base = base[storage_target]
            pred_ds = s_hat - s0
            obs_ds = s_obs - s0
            base_ds = s_base - s0

            v_in_full = _integrate_inflow_volume_mcm(q0_all, pred_inflow_full, inflow_target, horizons, h)
            v_in_hat = v_in_full[sel]
            cum_out = _cum_label_sum(stage.origins, outflow_col, h)
            cum_evap = _cum_label_sum(stage.origins, evap_col, h)
            if cum_out is not None:
                v_out = SEC_PER_DAY_TO_MCM * cum_out[sel]
                v_ev = np.where(np.isfinite(cum_evap[sel]), cum_evap[sel], 0.0) if cum_evap is not None else 0.0
                implied_ds = v_in_hat - v_out - v_ev
                wb_res = pred_ds - implied_ds
                h_entry["water_balance_consistency"] = _water_balance_metrics(wb_res, obs_ds)
                wb_res_all.append(wb_res)
                obs_ds_all.append(obs_ds)
                pred_ds_all.append(pred_ds)
                base_ds_all.append(base_ds)
                h_entry["delta_storage"] = score_derived_series(pred_ds, obs_ds, baseline=base_ds)

        by_horizon[h] = h_entry

    inflow_bounds = check_bounds(np.concatenate(raw_in_all) if raw_in_all else np.empty(0), lo=0.0, hi=inflow_hi)
    storage_bounds = check_bounds(np.concatenate(raw_st_all) if raw_st_all else np.empty(0), lo=0.0, hi=storage_hi)
    total_n = int(inflow_bounds["n"]) + int(storage_bounds["n"])
    total_viol = int(inflow_bounds["violation_count"]) + int(storage_bounds["violation_count"])
    combined_rate = float(total_viol) / float(total_n) if total_n > 0 else float("nan")
    pre_clip_combined = {
        "n": total_n,
        "negative_inflow_count": int(inflow_bounds["below_lo_count"]),
        "negative_storage_count": int(storage_bounds["below_lo_count"]),
        "violation_count": total_viol,
        "violation_rate": combined_rate,
        "passed": total_viol == 0,
    }
    post_clip_bounds = check_bounds(np.concatenate(clip_all) if clip_all else np.empty(0), lo=0.0, hi=max(
        float(inflow_hi or 1e9), float(storage_hi or 1e9)
    ))
    agg_wb = (
        _water_balance_metrics(np.concatenate(wb_res_all), np.concatenate(obs_ds_all))
        if wb_res_all
        else _water_balance_metrics(np.empty(0), np.empty(0))
    )
    agg_ds = (
        score_derived_series(
            np.concatenate(pred_ds_all),
            np.concatenate(obs_ds_all),
            baseline=np.concatenate(base_ds_all),
        )
        if pred_ds_all
        else None
    )

    return {
        "pre_clip_bounds": pre_clip_combined,
        "pre_clip_inflow_bounds": inflow_bounds,
        "pre_clip_storage_bounds": storage_bounds,
        "post_clip_bounds": post_clip_bounds,
        "water_balance_consistency": agg_wb,
        "delta_storage": agg_ds,
        "horizons": by_horizon,
        "violation_count": total_viol,
        "violation_rate": combined_rate,
        "passed": bool(pre_clip_combined["passed"]),
    }


WATER_BALANCE_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="hydrology.water_balance@1",
        title="Reservoir mass-balance consistency & pre-clip non-negativity diagnostic",
        doc=(
            "Checks pre-clipping negative inflow and storage violations and evaluates "
            "multi-horizon reservoir water-balance residual consistency "
            "(Delta_S_hat vs 0.0864 * (Inflow_hat - Outflow_obs) - Evap_obs)."
        ),
        compute=_compute_water_balance_diagnostic,
    )
)

__all__ = [
    "RESERVOIR_BALANCE",
    "WATER_BALANCE_DIAGNOSTIC",
]
