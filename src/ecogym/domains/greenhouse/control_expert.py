"""Conditioned diurnal-profile control expert solver and psychrometric diagnostic.

Implements ``greenhouse.control_profile@1``, the Greenhouse v2 Control World Model
expert baseline solver, plus registers the declarative ``greenhouse.psychrometrics@1``
post-prediction diagnostic transform.

Key design properties of ``greenhouse.control_profile@1``:
* Preserves the proven diurnal-profile + level-preserving constrained anomaly ensemble
  of ``greenhouse.diurnal_profile@1`` (two-day same-clock profile + previous-day level).
* Integrates conditioned ``known_future`` action steps/overrides (``a(t+h) - a(t)`` and
  ``a(t+h) - a(t+h-S)``) and 3D NWP weather deltas/overrides (``nwp(t, h) - obs(t)``
  and ``nwp(t, h) - obs(t+h-S)``) strictly via ``Origins.future_known()``.
* Enforces physical sign constraints via strictly convex box-constrained ridge regression
  (cyclic coordinate descent in pure numpy) so closed-loop setpoint confounding can never
  produce wrong-signed counterfactual responses.
* Safely handles sparse or missing future actions (e.g. ``Automatoes`` 92% missing
  ``ventilation_setpoint`` in calibration_fit -> 0% in model_selection): candidate
  columns below ``task.min_coverage`` or near-zero variance in fit are dropped cleanly
  (recorded in ``describe_fit``), delta features are clamped and zero-filled on NaN,
  and stage-end masked future reads never propagate NaN into predictions.
* Optionally clips joint ``(air_temperature, vpd_kpa)`` predictions to the thermodynamic
  feasible envelope ``0 <= VPD <= e_s(T)``.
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
from ...protocol.views import LeakageError, Origins
from ...solvers.base import Param, SolverContext, SolverError, SolverSpec, register_solver
from ...solvers.features import finite
from ...solvers.ridge import Standardizer
from ...task.spec import Cell, TaskSpec
from .expert import _constrained, validate_profile_days
from .loader import (
    reconstruct_ah_from_t_vpd,
    reconstruct_rh_from_t_vpd,
    saturation_vapor_pressure_kpa,
)

CONTROL_MECHANISMS: dict[str, tuple[str, ...]] = {
    # Historical-only ops (parity with diurnal_profile@1)
    "trend": (),
    "schedule_step": ("col",),
    "exchange": ("col", "reference"),
    "now": ("col",),
    "gap": ("col",),
    # Conditioned known_future ops
    "future_action_step": ("col",),
    "future_action_override": ("col",),
    "future_nwp_step": ("col", "past_col"),
    "future_nwp_override": ("col", "past_col"),
}

_OPTIONAL_TERM_FIELDS = frozenset({"sign", "clamp", "prior_min"})

FeatureBuilder = Callable[[Origins, SolverContext], np.ndarray]


def validate_control_terms(value: Any, task: TaskSpec) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(value, Mapping):
        raise SolverError("terms maps target names to lists of control mechanism terms")
    unknown = sorted(set(value) - set(task.target_names))
    if unknown:
        raise SolverError(f"terms names unknown targets {unknown}")
    result: dict[str, list[dict[str, Any]]] = {}
    for target in task.target_names:
        items = value.get(target, [])
        if not isinstance(items, (list, tuple)):
            raise SolverError(f"terms.{target} must be a list")
        normalized: list[dict[str, Any]] = []
        seen: set[tuple[str, str | None, str | None]] = set()
        for index, raw in enumerate(items):
            where = f"terms.{target}[{index}]"
            if not isinstance(raw, Mapping) or raw.get("op") not in CONTROL_MECHANISMS:
                raise SolverError(f"{where}.op must be one of {sorted(CONTROL_MECHANISMS)}")
            req_fields = CONTROL_MECHANISMS[raw["op"]]
            allowed_keys = {"op", *req_fields, *_OPTIONAL_TERM_FIELDS}
            missing = [f for f in req_fields if f not in raw]
            extra = sorted(set(raw) - allowed_keys)
            if missing or extra:
                raise SolverError(f"{where} ({raw['op']}): missing={missing}, unexpected={extra}")
            term: dict[str, Any] = {"op": str(raw["op"])}
            for col_field in ("col", "past_col"):
                if col_field in req_fields:
                    if not isinstance(raw[col_field], str) or not raw[col_field]:
                        raise SolverError(f"{where}.{col_field} must be a non-empty column name")
                    term[col_field] = raw[col_field]
            if "reference" in req_fields:
                ref = raw["reference"]
                if isinstance(ref, bool) or not isinstance(ref, (int, float)) or not math.isfinite(float(ref)):
                    raise SolverError(f"{where}.reference must be a finite number")
                term["reference"] = float(ref)
            if "sign" in raw and raw["sign"] is not None:
                sgn = raw["sign"]
                if isinstance(sgn, bool) or sgn not in (-1, 0, 1):
                    raise SolverError(f"{where}.sign must be -1, 0, or 1")
                term["sign"] = int(sgn)
            if "clamp" in raw and raw["clamp"] is not None:
                cl = raw["clamp"]
                if isinstance(cl, bool) or not isinstance(cl, (int, float)) or not math.isfinite(float(cl)) or cl <= 0:
                    raise SolverError(f"{where}.clamp must be a positive finite number")
                term["clamp"] = float(cl)
            if "prior_min" in raw and raw["prior_min"] is not None:
                pm = raw["prior_min"]
                if isinstance(pm, bool) or not isinstance(pm, (int, float)) or not math.isfinite(float(pm)) or pm < 0:
                    raise SolverError(f"{where}.prior_min must be a non-negative finite number")
                term["prior_min"] = float(pm)
            key = (term["op"], term.get("col"), term.get("past_col"))
            if key in seen:
                raise SolverError(f"{where}: duplicate control term {key}")
            seen.add(key)
            normalized.append(term)
        result[target] = normalized
    return result


def _projected_ridge(
    standardized: np.ndarray,
    response: np.ndarray,
    alpha: float,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> tuple[float, np.ndarray]:
    """Solve min ||r - b0 - Z b||^2 + alpha ||b||^2 s.t. lower <= b <= upper via coordinate descent.

    Since ``standardized`` has zero mean per column on the fit rows, ``b0 = mean(r)``
    decouples exactly from ``b`` and the objective over ``b`` is strictly convex (``alpha > 0``).
    """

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

    # Warm-start from unconstrained ridge projected onto [lower, upper]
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
    """Read admissible past exogenous column or target lag; NaN if unavailable."""

    if column in ctx.task.target_names:
        return origins.past(column, k)
    if column not in origins.columns:
        return np.full(origins.size, np.nan, dtype=np.float64)
    try:
        return ctx.exogenous(origins, column, k)
    except (KeyError, SolverError, LeakageError):
        return np.full(origins.size, np.nan, dtype=np.float64)


def _safe_future(origins: Origins, column: str, h: int) -> np.ndarray:
    """Read known-future column at horizon h >= 1; NaN if unavailable or masked."""

    try:
        return origins.future_known(column, h)
    except (KeyError, LeakageError):
        return np.full(origins.size, np.nan, dtype=np.float64)


def _clamp_delta(delta: np.ndarray, clamp: float | None) -> np.ndarray:
    if clamp is not None:
        delta = np.clip(delta, -clamp, clamp)
    return np.where(np.isfinite(delta), delta, 0.0)


def _make_past_read(column: str, k: int, median: float) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        vals = _safe_past(origins, ctx, column, k)
        return np.where(np.isfinite(vals), vals, median)

    return build


def _make_future_action_step(column: str, horizon: int, clamp: float | None) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        cur = _safe_past(origins, ctx, column, 0)
        return _clamp_delta(fut - cur, clamp)

    return build


def _make_future_action_override(column: str, horizon: int, season: int, clamp: float | None) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        if horizon <= season:
            ref = _safe_past(origins, ctx, column, season - horizon)
            cur = _safe_past(origins, ctx, column, 0)
            anchor = np.where(np.isfinite(ref), ref, cur)
        else:
            anchor = _safe_past(origins, ctx, column, 0)
        return _clamp_delta(fut - anchor, clamp)

    return build


def _make_future_nwp_step(column: str, past_col: str, horizon: int, clamp: float | None) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        cur = _safe_past(origins, ctx, past_col, 0)
        return _clamp_delta(fut - cur, clamp)

    return build


def _make_future_nwp_override(
    column: str, past_col: str, horizon: int, season: int, clamp: float | None
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        if horizon <= season:
            ref = _safe_past(origins, ctx, past_col, season - horizon)
            cur = _safe_past(origins, ctx, past_col, 0)
            anchor = np.where(np.isfinite(ref), ref, cur)
        else:
            anchor = _safe_past(origins, ctx, past_col, 0)
        return _clamp_delta(fut - anchor, clamp)

    return build


def _coverage_and_std(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    fin = values[np.isfinite(values)]
    cov = float(fin.size) / float(values.size)
    if fin.size < 2:
        return cov, 0.0
    return cov, float(np.std(fin))


@dataclass(frozen=True, slots=True)
class ControlCellModel:
    status: str
    scale: float
    names: tuple[str, ...] = ()
    builders: tuple[FeatureBuilder, ...] = ()
    standardizer: Standardizer | None = None
    intercept: float = 0.0
    coefficients: np.ndarray | None = None
    rows: int = 0
    audit: dict[str, Any] | None = None

    def features(self, origins: Origins, ctx: SolverContext) -> np.ndarray:
        if not self.builders:
            return np.zeros((origins.size, 0), dtype=np.float64)
        return np.column_stack([build(origins, ctx) for build in self.builders])

    def predict(self, origins: Origins, ctx: SolverContext, cell: Cell) -> np.ndarray:
        anchor = ctx.baseline(origins, cell.key)
        if self.status != "fitted":
            return anchor
        assert self.standardizer is not None and self.coefficients is not None
        feats = self.features(origins, ctx)
        residual = self.intercept + self.standardizer.transform(feats) @ self.coefficients
        residual = np.where(np.isfinite(residual), residual, 0.0)
        forecast = anchor + self.scale * residual
        return np.where(np.all(np.isfinite(feats), axis=1), forecast, anchor)

    def describe(self) -> dict[str, Any]:
        body: dict[str, Any] = {"status": self.status, "scale": self.scale, "rows": self.rows}
        if self.status == "fitted" and self.coefficients is not None:
            body["intercept"] = self.intercept
            body["coefficients"] = dict(zip(self.names, self.coefficients.tolist(), strict=True))
        if self.audit:
            body["audit"] = self.audit
        return body


def _fit_cell(data: Origins, ctx: SolverContext, cell: Cell, params: Mapping[str, Any]) -> ControlCellModel:
    scale = float(params["scale"][cell.key])
    if scale == 0.0:
        return ControlCellModel("baseline", scale, audit={"skipped_terms": []})

    season = ctx.task.season_steps
    target, horizon = cell.target, cell.horizon
    min_cov = ctx.task.min_coverage
    weight = float(params["ensemble_weight"])

    names: list[str] = ["lag_0", f"lag_{season}"]
    builders: list[FeatureBuilder] = [
        lambda o, _c, t=target: o.past(t, 0),
        lambda o, _c, t=target, s=season: o.past(t, s),
    ]
    sign_specs: list[tuple[int, float]] = [(0, 0.0), (0, 0.0)]
    target_reads: set[int] = {0, season}
    profiles: list[int] = []

    for day in params["profile_days"]:
        k = season * day - horizon
        if k > 0 and k not in target_reads:
            names.append(f"profile_{day}")
            builders.append(lambda o, _c, t=target, lag=k: o.past(t, lag))
            sign_specs.append((0, 0.0))
            target_reads.add(k)
            profiles.append(k)

    # First check trend terms so target_reads is finalized before row eligibility mask
    raw_terms = params["terms"].get(target, [])
    for term in raw_terms:
        if term["op"] == "trend":
            names.append("lag_1")
            builders.append(lambda o, _c, t=target: o.past(t, 1))
            sign_specs.append((0, 0.0))
            target_reads.add(1)

    labels = data.label(target, horizon)
    reads = [data.past(target, k) for k in sorted(target_reads | {0})]
    rows = finite(labels, *reads)
    if not rows.any():
        return ControlCellModel("fallback", scale, audit={"skipped_terms": [], "reason": "no_fit_rows"})

    subset = data.take(rows)
    skipped_terms: list[dict[str, Any]] = []

    for term in raw_terms:
        op = term["op"]
        if op == "trend":
            continue
        sign = int(term.get("sign", 0))
        clamp = term.get("clamp")
        prior_min = float(term.get("prior_min", 0.0))

        if op in ("schedule_step", "exchange", "now", "gap"):
            col = term["col"]
            past0 = _safe_past(subset, ctx, col, 0)
            cov, std = _coverage_and_std(past0)
            if cov < min_cov or std <= 1e-6:
                skipped_terms.append({"op": op, "col": col, "reason": f"past_cov={cov:.3f},std={std:.3e}"})
                continue
            med = float(np.nanmedian(past0))
            if op == "schedule_step":
                if horizon > season:
                    continue
                later, earlier = season - horizon, season
                names.append(f"{col}:step")
                b_later = _make_past_read(col, later, med)
                b_earlier = _make_past_read(col, earlier, med)
                builders.append(lambda o, c, bl=b_later, be=b_earlier: bl(o, c) - be(o, c))
            elif op == "exchange":
                ref = float(term["reference"])
                names.append(f"{col}:exchange")
                b_now = _make_past_read(col, 0, med)
                builders.append(lambda o, c, bn=b_now, t=target, r=ref: bn(o, c) * (o.past(t, 0) - r))
            elif op == "now":
                names.append(f"{col}@0")
                builders.append(_make_past_read(col, 0, med))
            else:  # gap
                names.append(f"{col}:gap")
                b_now = _make_past_read(col, 0, med)
                builders.append(lambda o, c, bn=b_now, t=target: bn(o, c) - o.past(t, 0))
            sign_specs.append((sign, prior_min))
            continue

        if op in ("future_action_step", "future_action_override"):
            col = term["col"]
            if op == "future_action_override" and horizon == season and f"{col}:future_action_step" in names:
                continue
            fut_vals = _safe_future(subset, col, horizon)
            past_vals = _safe_past(subset, ctx, col, 0)
            f_cov, f_std = _coverage_and_std(fut_vals)
            p_cov, _ = _coverage_and_std(past_vals)
            if f_cov < min_cov or p_cov < min_cov or f_std <= 1e-6:
                skipped_terms.append(
                    {"op": op, "col": col, "reason": f"fut_cov={f_cov:.3f},past_cov={p_cov:.3f},std={f_std:.3e}"}
                )
                continue
            builder = (
                _make_future_action_step(col, horizon, clamp)
                if op == "future_action_step"
                else _make_future_action_override(col, horizon, season, clamp)
            )
            feat_fit = builder(subset, ctx)
            if float(np.std(feat_fit)) <= 1e-6:
                skipped_terms.append({"op": op, "col": col, "reason": "zero_delta_variance"})
                continue
            names.append(f"{col}:{op}")
            builders.append(builder)
            sign_specs.append((sign, prior_min))
            continue

        if op in ("future_nwp_step", "future_nwp_override"):
            col = term["col"]
            past_col = term["past_col"]
            if op == "future_nwp_override" and horizon == season and f"{col}:future_nwp_step" in names:
                continue
            fut_vals = _safe_future(subset, col, horizon)
            past_vals = _safe_past(subset, ctx, past_col, 0)
            f_cov, f_std = _coverage_and_std(fut_vals)
            p_cov, _ = _coverage_and_std(past_vals)
            if f_cov < min_cov or p_cov < min_cov or f_std <= 1e-6:
                skipped_terms.append(
                    {"op": op, "col": col, "reason": f"fut_cov={f_cov:.3f},past_cov={p_cov:.3f},std={f_std:.3e}"}
                )
                continue
            builder = (
                _make_future_nwp_step(col, past_col, horizon, clamp)
                if op == "future_nwp_step"
                else _make_future_nwp_override(col, past_col, horizon, season, clamp)
            )
            feat_fit = builder(subset, ctx)
            if float(np.std(feat_fit)) <= 1e-6:
                skipped_terms.append({"op": op, "col": col, "reason": "zero_nwp_delta_variance"})
                continue
            names.append(f"{col}:{op}")
            builders.append(builder)
            sign_specs.append((sign, prior_min))

    temp_model = ControlCellModel("fitted", scale, tuple(names), tuple(builders))
    features = temp_model.features(subset, ctx)
    observed = labels[rows]
    anchor_vals = ctx.baseline(subset, cell.key)
    residual = observed - anchor_vals

    try:
        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(residual)):
            raise ArithmeticError("non-finite training features")
        standardizer = Standardizer.fit(features)
        z = standardizer.transform(features)
        lower = np.full(len(names), -np.inf, dtype=np.float64)
        upper = np.full(len(names), np.inf, dtype=np.float64)
        eff_w = max(weight, 1e-3)
        for j, (sgn, pmin) in enumerate(sign_specs):
            # Convert physical-unit slope floor pmin into standardized free-member coordinate
            std_floor = pmin * float(standardizer.scale[j]) / eff_w if pmin > 0.0 else 0.0
            if sgn > 0:
                lower[j] = std_floor
            elif sgn < 0:
                upper[j] = -std_floor
        intercept, free_coef = _projected_ridge(z, residual, float(params["alpha"]), lower, upper)
    except ArithmeticError:
        return ControlCellModel(
            "fallback", scale, rows=int(rows.sum()), audit={"skipped_terms": skipped_terms, "reason": "fit_error"}
        )

    # Blend sign-constrained free member with sum-to-one level-preserving diurnal anomaly member
    if ctx.baselines.kind(cell.key) == "seasonal" and horizon < season:
        if season - horizon not in profiles:
            raise SolverError(f"{cell.key}: a seasonal anchor needs profile day 1")
        anchor_idx = names.index("profile_1")
    else:
        anchor_idx = names.index("lag_0")

    beta_c, constrained_audit = _constrained(names, features, observed, season)
    beta_c[anchor_idx] -= 1.0
    constrained_vec = np.concatenate(([math.fsum(beta_c * standardizer.mean)], beta_c * standardizer.scale))
    free_vec = np.concatenate(([intercept], free_coef))
    blended = weight * free_vec + (1.0 - weight) * constrained_vec
    if not np.all(np.isfinite(blended)):
        raise SolverError(f"{cell.key}: blended control coefficients are not finite")

    audit = {
        "anchor": names[anchor_idx],
        "constrained": constrained_audit,
        "skipped_terms": skipped_terms,
        "active_sign_constraints": {
            names[j]: {"sign": sgn, "prior_min": pmin}
            for j, (sgn, pmin) in enumerate(sign_specs)
            if sgn != 0
        },
    }
    return ControlCellModel(
        status="fitted",
        scale=scale,
        names=tuple(names),
        builders=tuple(builders),
        standardizer=standardizer,
        intercept=float(blended[0]),
        coefficients=blended[1:],
        rows=int(rows.sum()),
        audit=audit,
    )


def _fit(data: Origins, ctx: SolverContext, params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "cells": {cell.key: _fit_cell(data, ctx, cell, params) for cell in ctx.task.cells},
        "thermodynamic_clip": params["thermodynamic_clip"],
    }


def _predict(state: dict[str, Any], origins: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
    models: dict[str, ControlCellModel] = state["cells"]
    preds = {cell.key: models[cell.key].predict(origins, ctx, cell) for cell in ctx.task.cells}
    if state.get("thermodynamic_clip") == "on":
        targets = set(ctx.task.target_names)
        if "air_temperature" in targets and "vpd_kpa" in targets:
            for h in ctx.task.horizons:
                t_key = f"air_temperature@{h}"
                v_key = f"vpd_kpa@{h}"
                if t_key in preds and v_key in preds and models[v_key].status == "fitted":
                    t_hat = preds[t_key]
                    v_hat = preds[v_key]
                    es = saturation_vapor_pressure_kpa(np.where(np.isfinite(t_hat), t_hat, 20.0))
                    preds[v_key] = np.where(np.isfinite(t_hat) & np.isfinite(v_hat), np.clip(v_hat, 0.0, es), v_hat)
    return preds


def _describe(state: dict[str, Any]) -> dict[str, Any]:
    return {key: model.describe() for key, model in state["cells"].items()}


CONTROL_PROFILE = register_solver(
    SolverSpec(
        id="greenhouse.control_profile",
        version=1,
        title="Conditioned diurnal-profile control ensemble with physical sign guards",
        doc=__doc__.strip(),
        params=(
            Param("alpha", "float", 1.0, lo=1e-4, hi=100.0, doc="ridge penalty of the sign-constrained free member"),
            Param("ensemble_weight", "float", 0.65, lo=0.0, hi=1.0, doc="share of the conditioned free member"),
            Param("scale", "cells", 1.0, lo=0.0, hi=1.0, doc="per-cell residual shrinkage (0 = exact naive baseline)"),
            Param(
                "profile_days",
                "json",
                [1, 2],
                doc="past days read at the label's clock time",
                validate=validate_profile_days,
            ),
            Param(
                "terms",
                "json",
                {},
                doc="per-target past & known-future control/NWP terms with optional sign/clamp/prior_min guards",
                validate=validate_control_terms,
            ),
            Param(
                "thermodynamic_clip",
                "choice",
                "on",
                choices=("on", "off"),
                doc="enforce 0 <= VPD_hat <= e_s(T_hat) jointly across air_temperature and vpd_kpa",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Greenhouse Psychrometrics Diagnostic -----------------------


def _thermodynamic_rates(temp_c: np.ndarray, vpd_kpa: np.ndarray) -> dict[str, Any]:
    t = np.asarray(temp_c, dtype=np.float64)
    v = np.asarray(vpd_kpa, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(v)
    n = int(np.count_nonzero(ok))
    if n == 0:
        nan = float("nan")
        return {
            "n": 0,
            "vpd_below_zero_count": 0,
            "vpd_below_zero_rate": nan,
            "vpd_above_es_count": 0,
            "vpd_above_es_rate": nan,
            "rh_out_of_bounds_count": 0,
            "rh_out_of_bounds_rate": nan,
            "violation_count": 0,
            "violation_rate": nan,
            "valid_rate": nan,
            "passed": True,
        }
    t_ok = t[ok]
    v_ok = v[ok]
    es = saturation_vapor_pressure_kpa(t_ok)
    below_zero = v_ok < -1e-9
    above_es = v_ok > (es + 1e-9)
    rh_imp = reconstruct_rh_from_t_vpd(t_ok, v_ok)
    rh_oob = (rh_imp < -1e-6) | (rh_imp > 100.0 + 1e-6)
    viol = below_zero | above_es
    n_viol = int(np.count_nonzero(viol))
    return {
        "n": n,
        "vpd_below_zero_count": int(np.count_nonzero(below_zero)),
        "vpd_below_zero_rate": float(np.mean(below_zero)),
        "vpd_above_es_count": int(np.count_nonzero(above_es)),
        "vpd_above_es_rate": float(np.mean(above_es)),
        "rh_out_of_bounds_count": int(np.count_nonzero(rh_oob)),
        "rh_out_of_bounds_rate": float(np.mean(rh_oob)),
        "violation_count": n_viol,
        "violation_rate": float(n_viol) / float(n),
        "valid_rate": 1.0 - float(n_viol) / float(n),
        "passed": n_viol == 0,
    }


def _compute_psychrometrics_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Reconstruct non-collinear RH and conserved AH from (T, VPD) & check pre-clip physics."""

    temp_target = str(params.get("temp_target", "air_temperature"))
    vpd_target = str(params.get("vpd_target", "vpd_kpa"))
    rh_col = str(params.get("rh_column", "relative_humidity"))
    ah_col = str(params.get("ah_column", "absolute_humidity"))

    slices = evaluation_horizon_slices(evaluation, extra_columns=(rh_col, ah_col), subset=subset)

    raw_t_all, raw_v_all = [], []
    clip_t_all, clip_v_all = [], []
    rh_pred_all, rh_obs_all, rh_base_all = [], [], []
    ah_pred_all, ah_obs_all, ah_base_all = [], [], []
    by_horizon: dict[int, dict[str, Any]] = {}

    for h, data in sorted(slices.items()):
        pred = data["predicted"]
        raw = data["raw_predicted"]
        obs = data["observed"]
        base = data["baseline"]
        if temp_target not in pred or vpd_target not in pred:
            continue

        t_raw, v_raw = raw[temp_target], raw[vpd_target]
        t_clip, v_clip = pred[temp_target], pred[vpd_target]
        t_base, v_base = base[temp_target], base[vpd_target]

        raw_t_all.append(t_raw)
        raw_v_all.append(v_raw)
        clip_t_all.append(t_clip)
        clip_v_all.append(v_clip)

        raw_thermo = _thermodynamic_rates(t_raw, v_raw)
        post_thermo = _thermodynamic_rates(t_clip, v_clip)

        rh_pred = np.clip(reconstruct_rh_from_t_vpd(t_clip, v_clip), 0.0, 100.0)
        rh_base = np.clip(reconstruct_rh_from_t_vpd(t_base, v_base), 0.0, 100.0)
        rh_obs = obs.get(rh_col)
        if rh_obs is None and temp_target in obs and vpd_target in obs:
            rh_obs = np.clip(reconstruct_rh_from_t_vpd(obs[temp_target], obs[vpd_target]), 0.0, 100.0)

        ah_pred = np.maximum(0.0, reconstruct_ah_from_t_vpd(t_clip, v_clip))
        ah_base = np.maximum(0.0, reconstruct_ah_from_t_vpd(t_base, v_base))
        ah_obs = obs.get(ah_col)
        if ah_obs is None and temp_target in obs and vpd_target in obs:
            ah_obs = np.maximum(0.0, reconstruct_ah_from_t_vpd(obs[temp_target], obs[vpd_target]))

        h_entry: dict[str, Any] = {
            "pre_clip_thermodynamics": raw_thermo,
            "post_clip_thermodynamics": post_thermo,
            "implied_rh_raw_bounds": check_bounds(reconstruct_rh_from_t_vpd(t_raw, v_raw), lo=0.0, hi=100.0),
        }
        if rh_obs is not None:
            h_entry["relative_humidity"] = score_derived_series(rh_pred, rh_obs, baseline=rh_base)
            rh_pred_all.append(rh_pred)
            rh_obs_all.append(rh_obs)
            rh_base_all.append(rh_base)
        if ah_obs is not None:
            h_entry["absolute_humidity"] = score_derived_series(ah_pred, ah_obs, baseline=ah_base)
            ah_pred_all.append(ah_pred)
            ah_obs_all.append(ah_obs)
            ah_base_all.append(ah_base)
        by_horizon[h] = h_entry

    agg_raw = _thermodynamic_rates(
        np.concatenate(raw_t_all) if raw_t_all else np.empty(0),
        np.concatenate(raw_v_all) if raw_v_all else np.empty(0),
    )
    agg_post = _thermodynamic_rates(
        np.concatenate(clip_t_all) if clip_t_all else np.empty(0),
        np.concatenate(clip_v_all) if clip_v_all else np.empty(0),
    )
    agg_rh = (
        score_derived_series(
            np.concatenate(rh_pred_all),
            np.concatenate(rh_obs_all),
            baseline=np.concatenate(rh_base_all),
        )
        if rh_obs_all
        else None
    )
    agg_ah = (
        score_derived_series(
            np.concatenate(ah_pred_all),
            np.concatenate(ah_obs_all),
            baseline=np.concatenate(ah_base_all),
        )
        if ah_obs_all
        else None
    )

    return {
        "pre_clip_thermodynamics": agg_raw,
        "post_clip_thermodynamics": agg_post,
        "relative_humidity": agg_rh,
        "absolute_humidity": agg_ah,
        "horizons": by_horizon,
        "passed": bool(agg_raw["passed"]),
    }


PSYCHROMETRICS_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="greenhouse.psychrometrics@1",
        title="Greenhouse psychrometric reconstruction (RH, conserved AH) & pre-clip thermodynamic consistency",
        doc=(
            "Reconstructs non-collinear relative_humidity and conserved absolute_humidity from joint "
            "(air_temperature, vpd_kpa) forecasts and reports pre-clipping thermodynamic violation rates "
            "(VPD < 0, VPD > e_s(T), implied RH outside [0, 100])."
        ),
        compute=_compute_psychrometrics_diagnostic,
    )
)

__all__ = [
    "CONTROL_MECHANISMS",
    "CONTROL_PROFILE",
    "PSYCHROMETRICS_DIAGNOSTIC",
    "ControlCellModel",
    "validate_control_terms",
]
