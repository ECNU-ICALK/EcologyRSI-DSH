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
from ...protocol.views import Origins
from ...solvers.base import Param, SolverContext, SolverError, SolverSpec, register_solver
from ...solvers.features import finite
from ...solvers.ridge import Standardizer
from ...task.spec import Cell, TaskSpec
from .._control_utils import (
    clamp_delta as _clamp_delta,
)
from .._control_utils import (
    coverage_and_std as _coverage_and_std,
)
from .._control_utils import (
    projected_ridge as _projected_ridge,
)
from .._control_utils import (
    safe_future as _safe_future,
)
from .._control_utils import (
    safe_past as _safe_past,
)
from .._control_utils import (
    validate_term_specs,
)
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
    return validate_term_specs(
        value,
        task,
        ops=CONTROL_MECHANISMS,
        optional_fields=_OPTIONAL_TERM_FIELDS,
        string_fields=("col", "past_col"),
        dedup_fields=("col", "past_col"),
        allow_reference=True,
        desc="control mechanism terms",
    )


def _make_past_read(column: str, k: int, median: float) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        vals = _safe_past(origins, ctx, column, k)
        return np.where(np.isfinite(vals), vals, median)

    return build


def _make_future_action_step(
    column: str,
    horizon: int,
    clamp: float | None,
    fit_median: float,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        cur = _safe_past(origins, ctx, column, 0)
        # Fall back to fit-time median when past(t) has been missing > max_fill_age (6h)
        # while future(t+h) is finite, returning 0.0 only when future(t+h) itself is NaN.
        anchor = np.where(np.isfinite(cur), cur, fit_median)
        delta = np.where(np.isfinite(fut), fut - anchor, np.nan)
        return _clamp_delta(delta, clamp)

    return build


def _make_future_action_override(
    column: str,
    horizon: int,
    season: int,
    clamp: float | None,
    fit_median: float,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        cur = _safe_past(origins, ctx, column, 0)
        if horizon <= season:
            ref = _safe_past(origins, ctx, column, season - horizon)
            anchor = np.where(np.isfinite(ref), ref, np.where(np.isfinite(cur), cur, fit_median))
        else:
            anchor = np.where(np.isfinite(cur), cur, fit_median)
        delta = np.where(np.isfinite(fut), fut - anchor, np.nan)
        return _clamp_delta(delta, clamp)

    return build


def _make_future_nwp_step(
    column: str,
    past_col: str,
    horizon: int,
    clamp: float | None,
    fit_median: float,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        cur = _safe_past(origins, ctx, past_col, 0)
        anchor = np.where(np.isfinite(cur), cur, fit_median)
        delta = np.where(np.isfinite(fut), fut - anchor, np.nan)
        return _clamp_delta(delta, clamp)

    return build


def _make_future_nwp_override(
    column: str,
    past_col: str,
    horizon: int,
    season: int,
    clamp: float | None,
    fit_median: float,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, column, horizon)
        cur = _safe_past(origins, ctx, past_col, 0)
        if horizon <= season:
            ref = _safe_past(origins, ctx, past_col, season - horizon)
            anchor = np.where(np.isfinite(ref), ref, np.where(np.isfinite(cur), cur, fit_median))
        else:
            anchor = np.where(np.isfinite(cur), cur, fit_median)
        delta = np.where(np.isfinite(fut), fut - anchor, np.nan)
        return _clamp_delta(delta, clamp)

    return build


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
    z_clip: float | None = 6.0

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
        z = self.standardizer.transform(feats)
        if self.z_clip is not None and self.z_clip > 0.0:
            z = np.clip(z, -self.z_clip, self.z_clip)
        residual = self.intercept + z @ self.coefficients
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
            fit_med = float(np.nanmedian(past_vals))
            builder = (
                _make_future_action_step(col, horizon, clamp, fit_med)
                if op == "future_action_step"
                else _make_future_action_override(col, horizon, season, clamp, fit_med)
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
            fit_med = float(np.nanmedian(past_vals))
            builder = (
                _make_future_nwp_step(col, past_col, horizon, clamp, fit_med)
                if op == "future_nwp_step"
                else _make_future_nwp_override(col, past_col, horizon, season, clamp, fit_med)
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
    raw_z_clip = float(params.get("z_clip", 6.0))
    eff_z_clip = raw_z_clip if raw_z_clip > 0.0 else None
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
        z_clip=eff_z_clip,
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
            Param(
                "z_clip",
                "float",
                6.0,
                lo=0.0,
                hi=100.0,
                doc="symmetric z-score clip at inference (0 disables clipping; guards against regime-shift blowup)",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Greenhouse Psychrometrics Diagnostic -----------------------


_THERMO_TEMP_MIN_C = -50.0
_THERMO_TEMP_MAX_C = 100.0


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
            "temp_out_of_bounds_count": 0,
            "temp_out_of_bounds_rate": nan,
            "violation_count": 0,
            "violation_rate": nan,
            "valid_rate": nan,
            "passed": True,
        }
    t_ok = t[ok]
    v_ok = v[ok]
    temp_oob = (t_ok < _THERMO_TEMP_MIN_C) | (t_ok > _THERMO_TEMP_MAX_C)
    es = saturation_vapor_pressure_kpa(t_ok)
    below_zero = v_ok < -1e-9
    above_es = v_ok > (es + 1e-9)
    rh_imp = reconstruct_rh_from_t_vpd(t_ok, v_ok)
    rh_oob = (rh_imp < -1e-6) | (rh_imp > 100.0 + 1e-6)
    viol = below_zero | above_es | temp_oob
    n_viol = int(np.count_nonzero(viol))
    return {
        "n": n,
        "vpd_below_zero_count": int(np.count_nonzero(below_zero)),
        "vpd_below_zero_rate": float(np.mean(below_zero)),
        "vpd_above_es_count": int(np.count_nonzero(above_es)),
        "vpd_above_es_rate": float(np.mean(above_es)),
        "rh_out_of_bounds_count": int(np.count_nonzero(rh_oob)),
        "rh_out_of_bounds_rate": float(np.mean(rh_oob)),
        "temp_out_of_bounds_count": int(np.count_nonzero(temp_oob)),
        "temp_out_of_bounds_rate": float(np.mean(temp_oob)),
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

    if subset is None:
        stage_origins = int(evaluation.stage.size)
    else:
        sub_arr = np.asarray(subset)
        if sub_arr.ndim == 2 and sub_arr.dtype == bool:
            stage_origins = int(np.count_nonzero(np.any(sub_arr, axis=0)))
        elif sub_arr.dtype == bool:
            stage_origins = int(np.count_nonzero(sub_arr))
        else:
            stage_origins = int(sub_arr.size)
    n_checked = int(agg_raw["n"])
    if stage_origins == 0:
        diag_status = "skipped_empty"
        diag_passed = True
    elif n_checked == 0:
        diag_status = "missing"
        diag_passed = False
    else:
        diag_status = "ok"
        diag_passed = bool(agg_raw["passed"])

    return {
        "pre_clip_thermodynamics": agg_raw,
        "post_clip_thermodynamics": agg_post,
        "relative_humidity": agg_rh,
        "absolute_humidity": agg_ah,
        "stage_origins": stage_origins,
        "n_checked": n_checked,
        "diagnostic_status": diag_status,
        "violation_count": int(agg_raw["violation_count"]),
        "violation_rate": agg_raw["violation_rate"],
        "horizons": by_horizon,
        "passed": diag_passed,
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
