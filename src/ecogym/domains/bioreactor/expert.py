"""Conditioned Activated Sludge Aeration World Model solver and nitrification diagnostic.

Implements ``bioreactor.aeration_control@1``, a diurnal-aware coupled nitrification/aeration
control world model solver with physical stoichiometry sign guards, and registers the
declarative ``bioreactor.nitrification@1`` post-prediction diagnostic.

Key biochemical & causal properties of ``bioreactor.aeration_control@1``:
1. **Aerobic nitrification stoichiometry sign guards**:
   In municipal WWTPs, closed-loop PID controllers raise ``aeration_airflow`` whenever
   influent ammonium spikes, creating strong observational confounding. Unconstrained
   regression can learn spurious positive ``airflow -> NH4`` slopes. Using strictly convex
   box-constrained ridge regression (pure numpy coordinate descent), this solver enforces:
   - ``aeration_airflow -> dissolved_oxygen`` (`sign = +1`): aeration transfers oxygen into liquid.
   - ``aeration_airflow -> ammonium_n`` (`sign = -1`): aerobic nitrification oxidizes NH4-N.
   - ``aeration_airflow -> nitrate_n`` (`sign = +1`): nitrification produces NO3-N.
2. **Diurnal municipal load structure**:
   Anchors on the task's fit-selected baseline (persistence or 24h seasonal), adding target
   memory (`lag_0`, `lag_1`, `lag_24`, same-clock `lag_{24-h}`), diurnal harmonics, cross-species
   biochemical state (`DO`, `NH4-N`, `NO3-N`, `total_inorganic_n`), and historical-only
   hydraulic/thermal/blower context (`influent_flow`, `water_temperature`, `return_sludge_flow`).
3. **Physical concentration validity**:
   Enforces pre-clip concentration bounds (`DO in [0, 15]`, `NH4-N in [0, 100]`,
   `NO3-N in [0, 100]` mg/L) when ``non_negative_clip == "on"``.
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

FeatureBuilder = Callable[[Origins, SolverContext], np.ndarray]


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


def _clamp_delta(delta: np.ndarray, clamp: float | None) -> np.ndarray:
    if clamp is not None:
        delta = np.clip(delta, -clamp, clamp)
    return np.where(np.isfinite(delta), delta, 0.0)


def _mean_future(origins: Origins, column: str, horizon: int) -> np.ndarray:
    acc = np.zeros(origins.size, dtype=np.float64)
    for k in range(1, horizon + 1):
        acc = acc + _safe_future(origins, column, k)
    return acc / float(horizon)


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


def _validate_airflow_signs(value: Any, task: TaskSpec) -> dict[str, dict[str, float | int]]:
    if not isinstance(value, Mapping):
        raise SolverError("airflow_signs must map target names to {sign, prior_min}")
    unknown = sorted(set(value) - set(task.target_names))
    if unknown:
        raise SolverError(f"airflow_signs names unknown targets {unknown}")
    out: dict[str, dict[str, float | int]] = {}
    for target, raw in value.items():
        if isinstance(raw, Mapping):
            sgn = raw.get("sign", 0)
            pmin = raw.get("prior_min", 0.0)
            extra = sorted(set(raw) - {"sign", "prior_min"})
            if extra:
                raise SolverError(f"airflow_signs.{target} unexpected fields {extra}")
        else:
            sgn = raw
            pmin = 0.0
        if isinstance(sgn, bool) or sgn not in (-1, 0, 1):
            raise SolverError(f"airflow_signs.{target}.sign must be -1, 0, or 1")
        if isinstance(pmin, bool) or not isinstance(pmin, (int, float)) or not math.isfinite(float(pmin)) or pmin < 0:
            raise SolverError(f"airflow_signs.{target}.prior_min must be a non-negative finite number")
        out[str(target)] = {"sign": int(sgn), "prior_min": float(pmin)}
    return out


@dataclass(frozen=True, slots=True)
class _BioreactorCellModel:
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

    def _design(self, origins: Origins, ctx: SolverContext) -> np.ndarray:
        if not self.builders:
            return np.zeros((origins.size, 0), dtype=np.float64)
        cols = [
            np.where(np.isfinite(vals := build(origins, ctx)), vals, med)
            for build, med in zip(self.builders, self.medians, strict=True)
        ]
        return np.column_stack(cols)

    def predict(self, origins: Origins, ctx: SolverContext, cell: Cell) -> np.ndarray:
        anchor = baseline_values(origins, ctx.task, ctx.baselines)[cell.key]
        out = anchor.copy()
        if (
            self.status == "fitted"
            and self.standardizer is not None
            and self.coefficients is not None
            and self.scale != 0.0
        ):
            design = self._design(origins, ctx)
            ok = np.all(np.isfinite(design), axis=1) & np.isfinite(anchor)
            if ok.any():
                z = self.standardizer.transform(design[ok])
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


def _fit_cell(sub: Origins, ctx: SolverContext, cell: Cell, params: Mapping[str, Any]) -> _BioreactorCellModel:
    target = cell.target
    horizon = cell.horizon
    scale = float(params["scale"][cell.key])
    tgt_spec = ctx.task.target(target)
    non_neg = params["non_negative_clip"] == "on"
    if scale == 0.0:
        return _BioreactorCellModel("baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg)

    use_future = params["use_known_future"] == "on"
    airflow_col = str(params["airflow_column"])
    airflow_clamp = float(params["airflow_clamp"])
    min_cov = ctx.task.min_coverage
    alpha = float(params["alpha"])
    season = ctx.task.season_steps
    past_drivers: tuple[str, ...] = tuple(params["past_drivers"])
    sign_cfg = params["airflow_signs"].get(target, {"sign": 0, "prior_min": 0.0})
    air_sign = int(sign_cfg["sign"])
    air_prior_min = float(sign_cfg["prior_min"])

    obs = sub.label(target, horizon)
    anchor = baseline_values(sub, ctx.task, ctx.baselines)[cell.key]
    y0 = sub.past(target, 0)
    base_ok = np.isfinite(obs) & np.isfinite(anchor) & np.isfinite(y0)
    if int(base_ok.sum()) < 10:
        return _BioreactorCellModel(
            "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg, rows=int(base_ok.sum())
        )

    fit_sub = sub.take(base_ok)
    names: list[str] = []
    builders: list[FeatureBuilder] = []
    medians: list[float] = []
    sign_specs: list[tuple[int, float]] = []
    skipped: list[dict[str, Any]] = []

    def try_add(name: str, builder: FeatureBuilder, sign: int = 0, prior_min: float = 0.0) -> None:
        vals = builder(fit_sub, ctx)
        cov, std = _coverage_and_std(vals)
        if cov < min_cov or std <= 1e-6:
            skipped.append({"feature": name, "reason": f"cov={cov:.3f},std={std:.3e}"})
            return
        names.append(name)
        builders.append(builder)
        medians.append(float(np.nanmedian(vals)))
        sign_specs.append((sign, prior_min))

    # Diurnal & autoregressive state memory
    try_add("lag_0", lambda o, _c, t=target: o.past(t, 0))
    try_add("diff_1", lambda o, _c, t=target: o.past(t, 0) - o.past(t, 1))
    if season > 1 and season <= ctx.task.history_steps:
        try_add(f"lag_{season}", lambda o, _c, t=target, s=season: o.past(t, s))
        if horizon < season:
            k_prof = season - horizon
            try_add(f"profile_{k_prof}", lambda o, _c, t=target, k=k_prof: o.past(t, k))

    # Cross-species biochemical coupling at origin t (DO <-> NH4-N <-> NO3-N)
    for other in ctx.task.target_names:
        if other == target:
            continue
        try_add(f"state:{other}", lambda o, _c, ot=other: o.past(ot, 0))

    # Historical hydraulic, thermal, mechanical, and calendar drivers
    for col in past_drivers:
        try_add(f"past:{col}", lambda o, c, col_name=col: _safe_past(o, c, col_name, 0))

    # Known-future atomic aeration trajectory (with nitrification stoichiometry sign guards)
    if use_future and airflow_col:
        def _mean_step(
            o: Origins,
            c: SolverContext,
            ac: str = airflow_col,
            h: int = horizon,
            cl: float = airflow_clamp,
        ) -> np.ndarray:
            return _clamp_delta(_mean_future(o, ac, h) - _safe_past(o, c, ac, 0), cl)

        try_add(f"{airflow_col}:future_mean_step", _mean_step, sign=air_sign, prior_min=air_prior_min)

        if horizon > 1:
            def _end_step(
                o: Origins,
                c: SolverContext,
                ac: str = airflow_col,
                h: int = horizon,
                cl: float = airflow_clamp,
            ) -> np.ndarray:
                return _clamp_delta(_safe_future(o, ac, h) - _safe_past(o, c, ac, 0), cl)

            try_add(f"{airflow_col}:future_end_step", _end_step, sign=air_sign, prior_min=0.0)

        if season > 1 and horizon < season:
            def _override_step(
                o: Origins,
                c: SolverContext,
                ac: str = airflow_col,
                h: int = horizon,
                s: int = season,
                cl: float = airflow_clamp,
            ) -> np.ndarray:
                fut = _safe_future(o, ac, h)
                ref = _safe_past(o, c, ac, s - h)
                cur = _safe_past(o, c, ac, 0)
                anchor_air = np.where(np.isfinite(ref), ref, cur)
                return _clamp_delta(fut - anchor_air, cl)

            try_add(f"{airflow_col}:future_override", _override_step, sign=air_sign, prior_min=0.0)

    template = _BioreactorCellModel(
        "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg,
        names=tuple(names), builders=tuple(builders), medians=tuple(medians),
    )
    design = template._design(fit_sub, ctx)
    obs_sub = fit_sub.label(target, horizon)
    anc_sub = baseline_values(fit_sub, ctx.task, ctx.baselines)[cell.key]
    ok = np.all(np.isfinite(design), axis=1) & np.isfinite(obs_sub) & np.isfinite(anc_sub)
    count = int(ok.sum())
    if count < 10 or not names:
        return _BioreactorCellModel(
            "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg,
            names=tuple(names), builders=tuple(builders), medians=tuple(medians),
            rows=count, audit={"use_known_future": use_future, "skipped_terms": skipped, "reason": "insufficient_rows"},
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
        intercept, coef = _projected_ridge(z, obs_sub[ok] - anc_sub[ok], alpha, lower, upper)
    except ArithmeticError:
        return _BioreactorCellModel(
            "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg,
            names=tuple(names), builders=tuple(builders), medians=tuple(medians),
            rows=count, audit={"use_known_future": use_future, "skipped_terms": skipped, "reason": "fit_error"},
        )

    audit = {
        "use_known_future": use_future,
        "skipped_terms": skipped,
        "active_sign_constraints": {
            names[j]: {"sign": sgn, "prior_min": pmin}
            for j, (sgn, pmin) in enumerate(sign_specs)
            if sgn != 0
        },
    }
    return _BioreactorCellModel(
        status="fitted",
        scale=scale,
        lo=tgt_spec.lo,
        hi=tgt_spec.hi,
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


def _fit(data: Origins, ctx: SolverContext, params: Mapping[str, Any]) -> dict[str, _BioreactorCellModel]:
    elig_data = data.take(eligible(data, ctx.task))
    return {cell.key: _fit_cell(elig_data, ctx, cell, params) for cell in ctx.task.cells}


def _predict(
    models: dict[str, _BioreactorCellModel],
    origins: Origins,
    ctx: SolverContext,
) -> dict[str, np.ndarray]:
    return {cell.key: models[cell.key].predict(origins, ctx, cell) for cell in ctx.task.cells}


def _describe(models: dict[str, _BioreactorCellModel]) -> dict[str, Any]:
    return {key: model.describe() for key, model in models.items()}


AERATION_CONTROL = register_solver(
    SolverSpec(
        id="bioreactor.aeration_control",
        version=1,
        title="Conditioned WWTP activated-sludge aeration world model with nitrification sign guards",
        doc=__doc__.strip(),
        params=(
            Param("alpha", "float", 10.0, lo=1e-3, hi=1000.0, doc="ridge penalty on standardized bioreactor features"),
            Param("scale", "cells", 1.0, lo=0.0, hi=1.0, doc="per-cell residual shrinkage (0 = baseline)"),
            Param("airflow_column", "json", "aeration_airflow", doc="known-future atomic aeration airflow column",
                  validate=lambda v, t: _validate_str(v, t, field="airflow_column")),
            Param(
                "airflow_clamp",
                "float",
                25000.0,
                lo=100.0,
                hi=200000.0,
                doc="symmetric clamp on future airflow step deltas (m^3/h)",
            ),
            Param(
                "airflow_signs",
                "json",
                {
                    "dissolved_oxygen": {"sign": 1, "prior_min": 0.0001},
                    "ammonium_n": {"sign": -1, "prior_min": 0.0001},
                    "nitrate_n": {"sign": 1, "prior_min": 0.0001},
                },
                doc="per-target nitrification sign constraints on known-future aeration airflow",
                validate=_validate_airflow_signs,
            ),
            Param(
                "past_drivers",
                "json",
                [
                    "aeration_airflow",
                    "influent_flow",
                    "water_temperature",
                    "return_sludge_flow",
                    "blower_power_kw",
                    "valve_opening_pct",
                    "aeration_duty_cycle",
                    "total_inorganic_n",
                    "hour_sin",
                    "hour_cos",
                ],
                doc="historical-only hydraulic, thermal, mechanical, and calendar drivers",
                validate=lambda v, t: _validate_col_list(v, t, field="past_drivers"),
            ),
            Param(
                "use_known_future",
                "choice",
                "on",
                choices=("on", "off"),
                doc="condition on known_future aeration_airflow ('off' = past-only reference)",
            ),
            Param(
                "non_negative_clip",
                "choice",
                "on",
                choices=("on", "off"),
                doc="enforce pre-clip physical concentration bounds [0, target.hi]",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Bioreactor Nitrification Diagnostic ------------------------


def _compute_nitrification_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Check pre-clip DO/NH4/NO3 bounds, DO physical ceiling, and DIN (NH4 + NO3) sum skill."""

    do_target = str(params.get("do_target", "dissolved_oxygen"))
    nh4_target = str(params.get("nh4_target", "ammonium_n"))
    no3_target = str(params.get("no3_target", "nitrate_n"))
    din_col = str(params.get("din_column", "total_inorganic_n"))
    do_hi = float(params.get("do_hi", 15.0))
    n_hi = float(params.get("nitrogen_hi", 100.0))

    slices = evaluation_horizon_slices(evaluation, extra_columns=(din_col,), subset=subset)

    raw_do_all: list[np.ndarray] = []
    raw_nh4_all: list[np.ndarray] = []
    raw_no3_all: list[np.ndarray] = []
    clip_do_all: list[np.ndarray] = []
    clip_nh4_all: list[np.ndarray] = []
    clip_no3_all: list[np.ndarray] = []
    din_pred_all: list[np.ndarray] = []
    din_obs_all: list[np.ndarray] = []
    din_base_all: list[np.ndarray] = []
    by_horizon: dict[int, dict[str, Any]] = {}

    for h, data in sorted(slices.items()):
        pred = data["predicted"]
        raw = data["raw_predicted"]
        obs = data["observed"]
        base = data["baseline"]

        h_entry: dict[str, Any] = {}
        if do_target in raw:
            raw_do_all.append(raw[do_target])
            clip_do_all.append(pred[do_target])
            h_entry["pre_clip_do_bounds"] = check_bounds(raw[do_target], lo=0.0, hi=do_hi)
        if nh4_target in raw:
            raw_nh4_all.append(raw[nh4_target])
            clip_nh4_all.append(pred[nh4_target])
            h_entry["pre_clip_nh4_bounds"] = check_bounds(raw[nh4_target], lo=0.0, hi=n_hi)
        if no3_target in raw:
            raw_no3_all.append(raw[no3_target])
            clip_no3_all.append(pred[no3_target])
            h_entry["pre_clip_no3_bounds"] = check_bounds(raw[no3_target], lo=0.0, hi=n_hi)

        if nh4_target in pred and no3_target in pred:
            din_pred = np.maximum(0.0, pred[nh4_target]) + np.maximum(0.0, pred[no3_target])
            din_base = np.maximum(0.0, base[nh4_target]) + np.maximum(0.0, base[no3_target])
            din_obs = obs.get(din_col)
            if din_obs is None and nh4_target in obs and no3_target in obs:
                din_obs = obs[nh4_target] + obs[no3_target]
            if din_obs is not None:
                h_entry["dissolved_inorganic_nitrogen"] = score_derived_series(
                    din_pred, din_obs, baseline=din_base
                )
                din_pred_all.append(din_pred)
                din_obs_all.append(din_obs)
                din_base_all.append(din_base)

        by_horizon[h] = h_entry

    do_bounds = check_bounds(np.concatenate(raw_do_all) if raw_do_all else np.empty(0), lo=0.0, hi=do_hi)
    nh4_bounds = check_bounds(np.concatenate(raw_nh4_all) if raw_nh4_all else np.empty(0), lo=0.0, hi=n_hi)
    no3_bounds = check_bounds(np.concatenate(raw_no3_all) if raw_no3_all else np.empty(0), lo=0.0, hi=n_hi)

    total_n = int(do_bounds["n"]) + int(nh4_bounds["n"]) + int(no3_bounds["n"])
    total_viol = (
        int(do_bounds["violation_count"])
        + int(nh4_bounds["violation_count"])
        + int(no3_bounds["violation_count"])
    )
    combined_rate = float(total_viol) / float(total_n) if total_n > 0 else float("nan")
    pre_clip_combined = {
        "n": total_n,
        "negative_do_count": int(do_bounds["below_lo_count"]),
        "do_above_ceiling_count": int(do_bounds["above_hi_count"]),
        "negative_nh4_count": int(nh4_bounds["below_lo_count"]),
        "negative_no3_count": int(no3_bounds["below_lo_count"]),
        "violation_count": total_viol,
        "violation_rate": combined_rate,
        "passed": total_viol == 0,
    }

    post_do = check_bounds(np.concatenate(clip_do_all) if clip_do_all else np.empty(0), lo=0.0, hi=do_hi)
    post_nh4 = check_bounds(np.concatenate(clip_nh4_all) if clip_nh4_all else np.empty(0), lo=0.0, hi=n_hi)
    post_no3 = check_bounds(np.concatenate(clip_no3_all) if clip_no3_all else np.empty(0), lo=0.0, hi=n_hi)
    post_n = int(post_do["n"]) + int(post_nh4["n"]) + int(post_no3["n"])
    post_viol = int(post_do["violation_count"]) + int(post_nh4["violation_count"]) + int(post_no3["violation_count"])
    post_clip_combined = {
        "n": post_n,
        "violation_count": post_viol,
        "violation_rate": float(post_viol) / float(post_n) if post_n > 0 else float("nan"),
        "passed": post_viol == 0,
    }

    agg_din = (
        score_derived_series(
            np.concatenate(din_pred_all),
            np.concatenate(din_obs_all),
            baseline=np.concatenate(din_base_all),
        )
        if din_obs_all
        else None
    )

    return {
        "pre_clip_bounds": pre_clip_combined,
        "pre_clip_do_bounds": do_bounds,
        "pre_clip_nh4_bounds": nh4_bounds,
        "pre_clip_no3_bounds": no3_bounds,
        "post_clip_bounds": post_clip_combined,
        "dissolved_inorganic_nitrogen": agg_din,
        "horizons": by_horizon,
        "violation_count": total_viol,
        "violation_rate": combined_rate,
        "passed": bool(pre_clip_combined["passed"]),
    }


NITRIFICATION_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="bioreactor.nitrification@1",
        title="Bioreactor nitrification bounds (DO, NH4-N, NO3-N) & DIN sum skill diagnostic",
        doc=(
            "Checks pre-clipping negative concentration violations (DO < 0, NH4-N < 0, NO3-N < 0), "
            "DO physical ceiling (> 15 mg/L), and scores reconstructed dissolved inorganic nitrogen "
            "(DIN = NH4-N + NO3-N) against observed total inorganic nitrogen."
        ),
        compute=_compute_nitrification_diagnostic,
    )
)

__all__ = [
    "AERATION_CONTROL",
    "NITRIFICATION_DIAGNOSTIC",
]
