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
from ...protocol.views import Origins
from ...solvers.base import Param, SolverContext, SolverError, SolverSpec, register_solver
from ...solvers.ridge import Standardizer
from ...task.spec import Cell, TaskSpec
from .._control_utils import (
    clamp_delta as _clamp_delta,
)
from .._control_utils import (
    coverage_and_std as _coverage_and_std,
)
from .._control_utils import (
    describe_residual_cell,
    predict_residual_cell,
    projected_ridge,
)
from .._control_utils import (
    mean_future as _mean_future,
)
from .._control_utils import (
    safe_future as _safe_future,
)
from .._control_utils import (
    safe_past as _safe_past,
)
from .._control_utils import (
    validate_col_list as _validate_col_list,
)
from .._control_utils import (
    validate_str as _validate_str,
)
from .loader import do_saturation_mg_l

FeatureBuilder = Callable[[Origins, SolverContext], np.ndarray]

DEFAULT_Z_CLIP = 6.0
DEFAULT_MAX_SUPERSAT_RATIO = 1.25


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
    z_clip: float | None = DEFAULT_Z_CLIP
    max_supersat_ratio: float | None = DEFAULT_MAX_SUPERSAT_RATIO
    temp_column: str = "water_temperature"

    def _design(self, origins: Origins, ctx: SolverContext) -> np.ndarray:
        if not self.builders:
            return np.zeros((origins.size, 0), dtype=np.float64)
        cols = [
            np.where(np.isfinite(vals := build(origins, ctx)), vals, med)
            for build, med in zip(self.builders, self.medians, strict=True)
        ]
        return np.column_stack(cols)

    def predict(self, origins: Origins, ctx: SolverContext, cell: Cell) -> np.ndarray:
        out = predict_residual_cell(
            origins,
            ctx,
            cell,
            status=self.status,
            scale=self.scale,
            design_fn=lambda: self._design(origins, ctx),
            standardizer=self.standardizer,
            intercept=self.intercept,
            coefficients=self.coefficients,
            lo=self.lo,
            hi=self.hi,
            non_negative_clip=self.non_negative_clip,
            z_clip=self.z_clip,
        )
        if (
            self.non_negative_clip
            and cell.target == "dissolved_oxygen"
            and self.max_supersat_ratio is not None
            and self.max_supersat_ratio > 0.0
        ):
            t_water = _safe_past(origins, ctx, self.temp_column, 0)
            sat = do_saturation_mg_l(t_water)
            henry_cap = self.max_supersat_ratio * sat
            eff_hi = float(self.hi) if self.hi is not None else float("inf")
            cap = np.where(np.isfinite(henry_cap), np.minimum(eff_hi, henry_cap), eff_hi)
            out = np.where(np.isfinite(out), np.minimum(out, cap), out)
        return out

    def describe(self) -> dict[str, Any]:
        return describe_residual_cell(
            status=self.status,
            rows=self.rows,
            scale=self.scale,
            names=self.names,
            intercept=self.intercept,
            coefficients=self.coefficients,
            audit=self.audit,
        )


def _fit_cell(sub: Origins, ctx: SolverContext, cell: Cell, params: Mapping[str, Any]) -> _BioreactorCellModel:
    target = cell.target
    horizon = cell.horizon
    scale = float(params["scale"][cell.key])
    tgt_spec = ctx.task.target(target)
    non_neg = params["non_negative_clip"] == "on"
    raw_z_clip = float(params.get("z_clip", DEFAULT_Z_CLIP))
    eff_z_clip = raw_z_clip if raw_z_clip > 0.0 else None
    raw_max_sup = float(params.get("max_supersat_ratio", DEFAULT_MAX_SUPERSAT_RATIO))
    eff_max_sup = raw_max_sup if raw_max_sup > 0.0 else None
    if scale == 0.0:
        return _BioreactorCellModel(
            "baseline_only",
            scale,
            tgt_spec.lo,
            tgt_spec.hi,
            non_neg,
            z_clip=eff_z_clip,
            max_supersat_ratio=eff_max_sup,
        )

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
            "baseline_only",
            scale,
            tgt_spec.lo,
            tgt_spec.hi,
            non_neg,
            rows=int(base_ok.sum()),
            z_clip=eff_z_clip,
            max_supersat_ratio=eff_max_sup,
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
        past_air = _safe_past(fit_sub, ctx, airflow_col, 0)
        past_cov, _ = _coverage_and_std(past_air)
        air_med = float(np.nanmedian(past_air)) if np.any(np.isfinite(past_air)) else 0.0

        raw_mean_fut = _mean_future(fit_sub, airflow_col, horizon)
        mean_fut_cov, _ = _coverage_and_std(raw_mean_fut)
        raw_mean_cov, raw_mean_std = _coverage_and_std(raw_mean_fut - past_air)
        if mean_fut_cov >= min_cov and past_cov >= min_cov and raw_mean_cov >= min_cov and raw_mean_std > 1e-6:
            def _mean_step(
                o: Origins,
                c: SolverContext,
                ac: str = airflow_col,
                h: int = horizon,
                cl: float = airflow_clamp,
                med: float = air_med,
            ) -> np.ndarray:
                fut = _mean_future(o, ac, h)
                cur = _safe_past(o, c, ac, 0)
                anchor_air = np.where(np.isfinite(cur), cur, med)
                return _clamp_delta(np.where(np.isfinite(fut), fut - anchor_air, np.nan), cl)

            try_add(f"{airflow_col}:future_mean_step", _mean_step, sign=air_sign, prior_min=air_prior_min)
        else:
            skipped.append({
                "feature": f"{airflow_col}:future_mean_step",
                "reason": (
                    f"fut_cov={mean_fut_cov:.3f},past_cov={past_cov:.3f},"
                    f"diff_cov={raw_mean_cov:.3f},std={raw_mean_std:.3e}"
                ),
            })

        if horizon > 1:
            raw_end_fut = _safe_future(fit_sub, airflow_col, horizon)
            end_fut_cov, _ = _coverage_and_std(raw_end_fut)
            raw_end_cov, raw_end_std = _coverage_and_std(raw_end_fut - past_air)
            if end_fut_cov >= min_cov and past_cov >= min_cov and raw_end_cov >= min_cov and raw_end_std > 1e-6:
                def _end_step(
                    o: Origins,
                    c: SolverContext,
                    ac: str = airflow_col,
                    h: int = horizon,
                    cl: float = airflow_clamp,
                    med: float = air_med,
                ) -> np.ndarray:
                    fut = _safe_future(o, ac, h)
                    cur = _safe_past(o, c, ac, 0)
                    anchor_air = np.where(np.isfinite(cur), cur, med)
                    return _clamp_delta(np.where(np.isfinite(fut), fut - anchor_air, np.nan), cl)

                try_add(f"{airflow_col}:future_end_step", _end_step, sign=air_sign, prior_min=0.0)
            else:
                skipped.append({
                    "feature": f"{airflow_col}:future_end_step",
                    "reason": (
                        f"fut_cov={end_fut_cov:.3f},past_cov={past_cov:.3f},"
                        f"diff_cov={raw_end_cov:.3f},std={raw_end_std:.3e}"
                    ),
                })

        if season > 1 and horizon < season:
            raw_ov_fut = _safe_future(fit_sub, airflow_col, horizon)
            raw_ov_ref = _safe_past(fit_sub, ctx, airflow_col, season - horizon)
            raw_ov_anchor = np.where(np.isfinite(raw_ov_ref), raw_ov_ref, past_air)
            ov_fut_cov, _ = _coverage_and_std(raw_ov_fut)
            ov_anc_cov, _ = _coverage_and_std(raw_ov_anchor)
            raw_ov_cov, raw_ov_std = _coverage_and_std(raw_ov_fut - raw_ov_anchor)
            if ov_fut_cov >= min_cov and ov_anc_cov >= min_cov and raw_ov_cov >= min_cov and raw_ov_std > 1e-6:
                def _override_step(
                    o: Origins,
                    c: SolverContext,
                    ac: str = airflow_col,
                    h: int = horizon,
                    s: int = season,
                    cl: float = airflow_clamp,
                    med: float = air_med,
                ) -> np.ndarray:
                    fut = _safe_future(o, ac, h)
                    ref = _safe_past(o, c, ac, s - h)
                    cur = _safe_past(o, c, ac, 0)
                    anchor_air = np.where(np.isfinite(ref), ref, np.where(np.isfinite(cur), cur, med))
                    return _clamp_delta(np.where(np.isfinite(fut), fut - anchor_air, np.nan), cl)

                try_add(f"{airflow_col}:future_override", _override_step, sign=air_sign, prior_min=0.0)
            else:
                skipped.append({
                    "feature": f"{airflow_col}:future_override",
                    "reason": (
                        f"fut_cov={ov_fut_cov:.3f},anchor_cov={ov_anc_cov:.3f},"
                        f"diff_cov={raw_ov_cov:.3f},std={raw_ov_std:.3e}"
                    ),
                })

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
            z_clip=eff_z_clip, max_supersat_ratio=eff_max_sup,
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
        intercept, coef = projected_ridge(z, obs_sub[ok] - anc_sub[ok], alpha, lower, upper, max_iter=250)
    except ArithmeticError:
        return _BioreactorCellModel(
            "baseline_only", scale, tgt_spec.lo, tgt_spec.hi, non_neg,
            names=tuple(names), builders=tuple(builders), medians=tuple(medians),
            rows=count, audit={"use_known_future": use_future, "skipped_terms": skipped, "reason": "fit_error"},
            z_clip=eff_z_clip, max_supersat_ratio=eff_max_sup,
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
        z_clip=eff_z_clip,
        max_supersat_ratio=eff_max_sup,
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
                doc="enforce pre-clip physical concentration bounds [0, min(target.hi, Henry DO cap)]",
            ),
            Param(
                "z_clip",
                "float",
                DEFAULT_Z_CLIP,
                lo=0.0,
                hi=100.0,
                doc="symmetric z-score clip at inference (0 disables clipping; guards against regime-shift blowup)",
            ),
            Param(
                "max_supersat_ratio",
                "float",
                DEFAULT_MAX_SUPERSAT_RATIO,
                lo=1.0,
                hi=2.5,
                doc="Henry's law DO upper ceiling multiplier on C_sat(T) for diffused-air activated sludge basins",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Bioreactor Nitrification Diagnostic ------------------------


def _check_do_bounds_with_henry(
    values: np.ndarray,
    temp_c: np.ndarray | None,
    *,
    do_hi: float = 15.0,
    max_supersat_ratio: float = DEFAULT_MAX_SUPERSAT_RATIO,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Check dissolved oxygen against ``[0, min(do_hi, max_supersat_ratio * DO_sat(T))]``."""

    arr = np.asarray(values, dtype=np.float64)
    fin = np.isfinite(arr)
    n = int(np.count_nonzero(fin))
    if n == 0:
        nan = float("nan")
        return {
            "n": 0,
            "below_lo_count": 0,
            "above_hi_count": 0,
            "above_henry_count": 0,
            "violation_count": 0,
            "violation_rate": nan,
            "min": nan,
            "max": nan,
            "passed": True,
        }
    vals = arr[fin]
    below = int(np.count_nonzero(vals < 0.0))
    hi_limit = np.full(arr.shape, float(do_hi), dtype=np.float64)
    above_henry = 0
    if temp_c is not None and max_supersat_ratio > 0.0:
        t_arr = np.asarray(temp_c, dtype=np.float64)
        if t_arr.shape == arr.shape:
            sat = do_saturation_mg_l(t_arr)
            henry_cap = float(max_supersat_ratio) * sat
            has_henry = fin & np.isfinite(henry_cap)
            above_henry = int(np.count_nonzero(has_henry & (arr > henry_cap + eps)))
            hi_limit = np.where(np.isfinite(henry_cap), np.minimum(hi_limit, henry_cap), hi_limit)
    above = int(np.count_nonzero(fin & (arr > hi_limit + eps)))
    viol = int(np.count_nonzero(fin & ((arr < 0.0) | (arr > hi_limit + eps))))
    return {
        "n": n,
        "below_lo_count": below,
        "above_hi_count": above,
        "above_henry_count": above_henry,
        "violation_count": viol,
        "violation_rate": float(viol) / float(n),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "passed": viol == 0,
    }


def _compute_nitrification_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Check pre-clip DO/NH4/NO3 bounds, Henry's law DO ceiling, and DIN (NH4 + NO3) sum skill."""

    do_target = str(params.get("do_target", "dissolved_oxygen"))
    nh4_target = str(params.get("nh4_target", "ammonium_n"))
    no3_target = str(params.get("no3_target", "nitrate_n"))
    din_col = str(params.get("din_column", "total_inorganic_n"))
    temp_col = str(params.get("temp_column", "water_temperature"))
    do_hi = float(params.get("do_hi", 15.0))
    n_hi = float(params.get("nitrogen_hi", 100.0))
    max_supersat_ratio = float(params.get("max_supersat_ratio", DEFAULT_MAX_SUPERSAT_RATIO))

    slices = evaluation_horizon_slices(evaluation, extra_columns=(din_col, temp_col), subset=subset)

    raw_do_all: list[np.ndarray] = []
    raw_temp_all: list[np.ndarray] = []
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
        temp_obs = obs.get(temp_col)

        h_entry: dict[str, Any] = {}
        if do_target in raw:
            raw_do_all.append(raw[do_target])
            clip_do_all.append(pred[do_target])
            if temp_obs is not None and temp_obs.shape == raw[do_target].shape:
                raw_temp_all.append(temp_obs)
            else:
                raw_temp_all.append(np.full(raw[do_target].shape, np.nan, dtype=np.float64))
            h_entry["pre_clip_do_bounds"] = _check_do_bounds_with_henry(
                raw[do_target],
                temp_obs,
                do_hi=do_hi,
                max_supersat_ratio=max_supersat_ratio,
            )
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

    temp_concat = np.concatenate(raw_temp_all) if raw_temp_all else None
    do_bounds = _check_do_bounds_with_henry(
        np.concatenate(raw_do_all) if raw_do_all else np.empty(0),
        temp_concat,
        do_hi=do_hi,
        max_supersat_ratio=max_supersat_ratio,
    )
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
        "do_above_henry_ceiling_count": int(do_bounds["above_henry_count"]),
        "negative_nh4_count": int(nh4_bounds["below_lo_count"]),
        "negative_no3_count": int(no3_bounds["below_lo_count"]),
        "violation_count": total_viol,
        "violation_rate": combined_rate,
        "passed": total_viol == 0,
    }

    post_do = _check_do_bounds_with_henry(
        np.concatenate(clip_do_all) if clip_do_all else np.empty(0),
        temp_concat,
        do_hi=do_hi,
        max_supersat_ratio=max_supersat_ratio,
    )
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
    if stage_origins == 0:
        diag_status = "skipped_empty"
        diag_passed = True
    elif total_n == 0:
        diag_status = "missing"
        diag_passed = False
    else:
        diag_status = "ok"
        diag_passed = bool(pre_clip_combined["passed"])

    return {
        "pre_clip_bounds": pre_clip_combined,
        "pre_clip_do_bounds": do_bounds,
        "pre_clip_nh4_bounds": nh4_bounds,
        "pre_clip_no3_bounds": no3_bounds,
        "post_clip_bounds": post_clip_combined,
        "dissolved_inorganic_nitrogen": agg_din,
        "max_supersat_ratio": max_supersat_ratio,
        "stage_origins": stage_origins,
        "n_checked": total_n,
        "diagnostic_status": diag_status,
        "horizons": by_horizon,
        "violation_count": total_viol,
        "violation_rate": combined_rate,
        "passed": diag_passed,
    }


NITRIFICATION_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="bioreactor.nitrification@1",
        title="Bioreactor nitrification bounds (DO Henry ceiling, NH4-N, NO3-N) & DIN sum skill diagnostic",
        doc=(
            "Checks pre-clipping negative concentration violations (DO < 0, NH4-N < 0, NO3-N < 0), "
            "temperature-dependent Henry's law DO ceiling (min(do_hi, max_supersat_ratio * DO_sat(T))), "
            "and scores reconstructed dissolved inorganic nitrogen (DIN = NH4-N + NO3-N) against observed "
            "total inorganic nitrogen."
        ),
        compute=_compute_nitrification_diagnostic,
    )
)

__all__ = [
    "AERATION_CONTROL",
    "DEFAULT_MAX_SUPERSAT_RATIO",
    "DEFAULT_Z_CLIP",
    "NITRIFICATION_DIAGNOSTIC",
]
