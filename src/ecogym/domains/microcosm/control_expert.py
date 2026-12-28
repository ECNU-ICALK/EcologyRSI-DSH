"""Conditioned Microcosm Control World Model solver and ecological diagnostic.

Implements ``microcosm.control_growth@1``, the Microcosm v2 Control World Model expert
baseline solver, and registers the declarative ``microcosm.ecology@1`` post-prediction
diagnostic transform.

Key mechanistic & causal properties of ``microcosm.control_growth@1``:
1. **Strict structural zero-inoculation gating**: uninoculated species
   (``inoc_<species>_frac <= 0``) are gated identically to ``0.0`` pre-clipping, guaranteeing
   zero inoculation violations and exact ``|delta| == 0`` counterfactual invariance.
2. **Unified ``known_future`` daily control trajectories**: reads atomic daily dilution events
   strictly via ``Origins.future_known(dilution_column, k)`` for ``k = 1..h`` (never using
   ``culture_day == 6`` as a hidden proxy and never zero-filling across 3-day ``NaN`` well
   barriers), summarizing:
   - cumulative dilution count ``cum_dil = sum_{k=1..h} d_k``;
   - exact mechanistic post-dilution log-drop
     ``log10(1 + (10^max(y0, 0) - 1) / F^cum_dil) - max(y0, 0) <= 0`` (automatically
     capturing density-dependent saturation near ``y0 = 0``);
   - timing-weighted dilution recency ``sum_{k=1..h} (k / h) * d_k`` for ``h > 1`` (distinguishing
     immediate dilution with zero regrowth from earlier dilution followed by regrowth).
3. **Future environmental control trajectories**: averages planned future treatment drivers
   ``mean_{k=1..h} Origins.future_known(col, k)`` across ``k = 1..h`` (with automatic coverage
   and variance gating that cleanly skips block-constant columns such as ``temperature_c`` in
   Block 2 or ``nitrogen_wc_pct`` / ``light_*`` in Block 1).
4. **Physical & empirically verified ecological sign guards**: uses strictly convex
   box-constrained ridge regression (pure numpy coordinate descent) enforcing negative dilution
   response on all inoculated species (plus optional per-target sign constraints on empirically
   verified treatment-response pairs), while keeping ``use_known_future="off"`` available as an
   exact past-only reference baseline.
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
    coverage_and_std as _coverage_and_std,
)
from .._control_utils import (
    cum_future_sum as _cum_future_sum,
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
    safe_past as _safe_past,
)
from .._control_utils import (
    validate_col_list as _validate_columns,
)
from .._control_utils import (
    validate_target_map as _validate_target_map,
)
from .._control_utils import (
    weighted_future_recency as _weighted_future_recency,
)

FeatureBuilder = Callable[[Origins, SolverContext], np.ndarray]


def _validate_optional_column(value: Any, _task: TaskSpec) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SolverError("dilution_column must be a string (empty disables future dilution)")
    return value.strip()


def _validate_env_signs(value: Any, task: TaskSpec) -> dict[str, dict[str, dict[str, float | int]]]:
    if not isinstance(value, Mapping):
        raise SolverError("env_signs must map target names to {column: sign | {sign, prior_min}}")
    unknown = sorted(set(value) - set(task.target_names))
    if unknown:
        raise SolverError(f"env_signs names unknown targets {unknown}")
    out: dict[str, dict[str, dict[str, float | int]]] = {}
    for target, raw_map in value.items():
        if not isinstance(raw_map, Mapping):
            raise SolverError(f"env_signs.{target} must be a mapping")
        cleaned: dict[str, dict[str, float | int]] = {}
        for col, spec in raw_map.items():
            if not isinstance(col, str) or not col:
                raise SolverError(f"env_signs.{target} column keys must be non-empty strings")
            if isinstance(spec, Mapping):
                sgn = spec.get("sign", 0)
                pmin = spec.get("prior_min", 0.0)
                extra = sorted(set(spec) - {"sign", "prior_min"})
                if extra:
                    raise SolverError(f"env_signs.{target}.{col} unexpected fields {extra}")
            else:
                sgn = spec
                pmin = 0.0
            if isinstance(sgn, bool) or sgn not in (-1, 0, 1):
                raise SolverError(f"env_signs.{target}.{col}.sign must be -1, 0, or 1")
            if (
                isinstance(pmin, bool)
                or not isinstance(pmin, (int, float))
                or not math.isfinite(float(pmin))
                or pmin < 0
            ):
                raise SolverError(f"env_signs.{target}.{col}.prior_min must be a non-negative finite number")
            cleaned[col] = {"sign": int(sgn), "prior_min": float(pmin)}
        out[str(target)] = cleaned
    return out


def _make_past_builder(column: str) -> FeatureBuilder:
    def _build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        return _safe_past(origins, ctx, column, 0)

    return _build


def _make_future_env_builder(column: str, horizon: int) -> FeatureBuilder:
    def _build(origins: Origins, _ctx: SolverContext) -> np.ndarray:
        return _mean_future(origins, column, horizon)

    return _build


def _mech_dilution_drop(y0: np.ndarray, cum_dil: np.ndarray, factor: float) -> np.ndarray:
    """Exact pre-regrowth log10(1 + density) drop under ``cum_dil`` serial transfers of fold ``factor``."""

    y_pos = np.where(np.isfinite(y0), np.clip(y0, 0.0, 12.0), np.nan)
    c_pos = np.where(np.isfinite(cum_dil), np.clip(cum_dil, 0.0, 10.0), np.nan)
    density = np.power(10.0, y_pos) - 1.0
    diluted = density / np.power(float(factor), c_pos)
    return np.log10(1.0 + np.maximum(0.0, diluted)) - y_pos


@dataclass(frozen=True, slots=True)
class _ControlCellGrowthModel:
    status: str
    scale: float
    inoc_column: str
    non_negative_clip: bool
    upper_bound: float | None
    names: tuple[str, ...] = ()
    builders: tuple[FeatureBuilder, ...] = ()
    standardizer: Standardizer | None = None
    intercept: float = 0.0
    coefficients: np.ndarray | None = None
    rows: int = 0
    audit: dict[str, Any] | None = None

    def _design(self, origins: Origins, ctx: SolverContext) -> np.ndarray:
        if not self.builders:
            return np.zeros((origins.size, 0), dtype=np.float64)
        return np.column_stack([build(origins, ctx) for build in self.builders])

    def predict(self, origins: Origins, ctx: SolverContext, cell: Cell) -> np.ndarray:
        inoc = _safe_past(origins, ctx, self.inoc_column, 0)
        absent = np.isfinite(inoc) & (inoc <= 0.0)
        return predict_residual_cell(
            origins,
            ctx,
            cell,
            status=self.status,
            scale=self.scale,
            design_fn=lambda: self._design(origins, ctx),
            standardizer=self.standardizer,
            intercept=self.intercept,
            coefficients=self.coefficients,
            lo=0.0,
            hi=self.upper_bound,
            non_negative_clip=self.non_negative_clip,
            absent_mask=absent,
        )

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


def _fit_cell(data: Origins, ctx: SolverContext, cell: Cell, params: Mapping[str, Any]) -> _ControlCellGrowthModel:
    target = cell.target
    horizon = cell.horizon
    cell_scale = float(params["scale"][cell.key])
    inoc_col = params["inoculation_columns"][target]
    non_neg = params["non_negative_clip"] == "on"
    upper_bound = ctx.task.target(target).hi
    if cell_scale == 0.0:
        return _ControlCellGrowthModel("baseline_only", cell_scale, inoc_col, non_neg, upper_bound)

    use_future = params["use_known_future"] == "on"
    dil_col = str(params["dilution_column"] or "")
    dil_factor = float(params["dilution_factor"])
    dil_prior_min = float(params["dilution_prior_min"])
    past_drivers: tuple[str, ...] = tuple(params["past_drivers"])
    env_drivers: tuple[str, ...] = tuple(params["future_env_drivers"])
    target_env_signs: Mapping[str, Mapping[str, float | int]] = params["env_signs"].get(target, {})
    min_cov = ctx.task.min_coverage
    alpha = float(params["alpha"])

    inoc_all = _safe_past(data, ctx, inoc_col, 0)
    active = np.isfinite(inoc_all) & (inoc_all > 0.0)
    observed_all = data.label(target, horizon)
    anchor_all = baseline_values(data, ctx.task, ctx.baselines)[cell.key]
    y0_all = data.past(target, 0)
    y1_all = data.past(target, 1)
    base_ok = active & np.isfinite(observed_all) & np.isfinite(anchor_all) & np.isfinite(y0_all) & np.isfinite(y1_all)
    if int(base_ok.sum()) < 5:
        return _ControlCellGrowthModel(
            "baseline_only",
            cell_scale,
            inoc_col,
            non_neg,
            upper_bound,
            rows=int(base_ok.sum()),
            audit={"skipped_terms": [], "reason": "insufficient_active_rows"},
        )

    sub = data.take(base_ok)
    names: list[str] = ["y0", "dy1", inoc_col]
    builders: list[FeatureBuilder] = [
        lambda o, _c, t=target: o.past(t, 0),
        lambda o, _c, t=target: o.past(t, 0) - o.past(t, 1),
        lambda o, c, ic=inoc_col: _safe_past(o, c, ic, 0),
    ]
    sign_specs: list[tuple[int, float]] = [(0, 0.0), (0, 0.0), (0, 0.0)]
    skipped: list[dict[str, Any]] = []

    # 1. Known-future atomic daily dilution trajectory (k = 1..h)
    if use_future and dil_col:
        cum_vals = _cum_future_sum(sub, dil_col, horizon)
        cov, std = _coverage_and_std(cum_vals)
        if cov >= min_cov and std > 1e-6:
            names.append(f"cum_future:{dil_col}")
            builders.append(lambda o, _c, dc=dil_col, h=horizon: _cum_future_sum(o, dc, h))
            sign_specs.append((-1, dil_prior_min))

            mech_vals = _mech_dilution_drop(sub.past(target, 0), cum_vals, dil_factor)
            _, m_std = _coverage_and_std(mech_vals)
            if m_std > 1e-6:
                names.append(f"mech_dil_drop:{dil_col}")
                builders.append(
                    lambda o, _c, t=target, dc=dil_col, h=horizon, f=dil_factor: _mech_dilution_drop(
                        o.past(t, 0), _cum_future_sum(o, dc, h), f
                    )
                )
                # mech_dil_drop <= 0 and decreases in cum_dil, so weight >= 0 preserves negative dilution slope.
                sign_specs.append((1, 0.0))

            if horizon > 1:
                rec_vals = _weighted_future_recency(sub, dil_col, horizon)
                _, r_std = _coverage_and_std(rec_vals)
                if r_std > 1e-6:
                    names.append(f"dil_recency:{dil_col}")
                    builders.append(lambda o, _c, dc=dil_col, h=horizon: _weighted_future_recency(o, dc, h))
                    sign_specs.append((-1, 0.0))
        else:
            skipped.append({"feature": f"cum_future:{dil_col}", "reason": f"cov={cov:.3f},std={std:.3e}"})

    # 2. Historical-only community state drivers
    for col in past_drivers:
        vals = _safe_past(sub, ctx, col, 0)
        cov, std = _coverage_and_std(vals)
        if cov < min_cov or std <= 1e-6:
            skipped.append({"feature": f"past:{col}", "reason": f"cov={cov:.3f},std={std:.3e}"})
            continue
        names.append(f"past:{col}")
        builders.append(lambda o, c, col_name=col: _safe_past(o, c, col_name, 0))
        sign_specs.append((0, 0.0))

    # 3. Environmental treatment controls (future_known mean over 1..h when conditioned; past lag 0 when past-only)
    for col in env_drivers:
        if use_future:
            vals = _mean_future(sub, col, horizon)
            feat_name = f"future_env:{col}"
            builder = _make_future_env_builder(col, horizon)
        else:
            vals = _safe_past(sub, ctx, col, 0)
            feat_name = f"past_env:{col}"
            builder = _make_past_builder(col)
        cov, std = _coverage_and_std(vals)
        if cov < min_cov or std <= 1e-6:
            skipped.append({"feature": feat_name, "reason": f"cov={cov:.3f},std={std:.3e}"})
            continue
        names.append(feat_name)
        builders.append(builder)
        s_cfg = target_env_signs.get(col)
        if s_cfg is not None:
            sign_specs.append((int(s_cfg["sign"]), float(s_cfg["prior_min"])))
        else:
            sign_specs.append((0, 0.0))

    # 4. Co-occurring competitor densities at origin (discrete Lotka-Volterra terms)
    for other in ctx.task.target_names:
        if other == target:
            continue
        vals = sub.past(other, 0)
        cov, std = _coverage_and_std(vals)
        if cov < min_cov or std <= 1e-6:
            skipped.append({"feature": f"comp:{other}", "reason": f"cov={cov:.3f},std={std:.3e}"})
            continue
        names.append(f"comp:{other}")
        builders.append(lambda o, _c, ot=other: o.past(ot, 0))
        sign_specs.append((0, 0.0))

    template = _ControlCellGrowthModel(
        status="baseline_only",
        scale=cell_scale,
        inoc_column=inoc_col,
        non_negative_clip=non_neg,
        upper_bound=upper_bound,
        names=tuple(names),
        builders=tuple(builders),
    )
    design = template._design(sub, ctx)
    obs_sub = sub.label(target, horizon)
    anc_sub = baseline_values(sub, ctx.task, ctx.baselines)[cell.key]
    ok = np.all(np.isfinite(design), axis=1) & np.isfinite(obs_sub) & np.isfinite(anc_sub)
    count = int(ok.sum())
    if count < 5:
        return _ControlCellGrowthModel(
            "baseline_only",
            cell_scale,
            inoc_col,
            non_neg,
            upper_bound,
            names=tuple(names),
            builders=tuple(builders),
            rows=count,
            audit={"skipped_terms": skipped, "reason": "insufficient_finite_rows"},
        )

    try:
        std_fit = Standardizer.fit(design[ok])
        z = std_fit.transform(design[ok])
        lower = np.full(len(names), -np.inf, dtype=np.float64)
        upper = np.full(len(names), np.inf, dtype=np.float64)
        eff_scale = max(abs(cell_scale), 1e-6)
        for j, (sgn, pmin) in enumerate(sign_specs):
            std_floor = pmin * float(std_fit.scale[j]) / eff_scale if pmin > 0.0 else 0.0
            if sgn > 0:
                lower[j] = std_floor
            elif sgn < 0:
                upper[j] = -std_floor
        intercept, coef = projected_ridge(z, obs_sub[ok] - anc_sub[ok], alpha, lower, upper, max_iter=250)
    except ArithmeticError:
        return _ControlCellGrowthModel(
            "baseline_only",
            cell_scale,
            inoc_col,
            non_neg,
            upper_bound,
            names=tuple(names),
            builders=tuple(builders),
            rows=count,
            audit={"skipped_terms": skipped, "reason": "fit_error"},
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
    return _ControlCellGrowthModel(
        status="fitted",
        scale=cell_scale,
        inoc_column=inoc_col,
        non_negative_clip=non_neg,
        upper_bound=upper_bound,
        names=tuple(names),
        builders=tuple(builders),
        standardizer=std_fit,
        intercept=intercept,
        coefficients=coef,
        rows=count,
        audit=audit,
    )


def _fit(data: Origins, ctx: SolverContext, params: Mapping[str, Any]) -> dict[str, _ControlCellGrowthModel]:
    elig_data = data.take(eligible(data, ctx.task))
    return {cell.key: _fit_cell(elig_data, ctx, cell, params) for cell in ctx.task.cells}


def _predict(
    models: dict[str, _ControlCellGrowthModel],
    origins: Origins,
    ctx: SolverContext,
) -> dict[str, np.ndarray]:
    return {cell.key: models[cell.key].predict(origins, ctx, cell) for cell in ctx.task.cells}


def _describe(models: dict[str, _ControlCellGrowthModel]) -> dict[str, Any]:
    return {key: model.describe() for key, model in models.items()}


CONTROL_GROWTH = register_solver(
    SolverSpec(
        id="microcosm.control_growth",
        version=1,
        title="Conditioned presence-gated microcosm control world model with sign guards",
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
                "dilution_column",
                "json",
                "dilution_event",
                doc="known-future atomic daily dilution indicator column (empty disables future dilution)",
                validate=_validate_optional_column,
            ),
            Param(
                "dilution_factor",
                "float",
                25.0,
                lo=1.0,
                hi=1000.0,
                doc="physical serial-transfer dilution fold for mechanistic log-drop feature",
            ),
            Param(
                "dilution_prior_min",
                "float",
                0.02,
                lo=0.0,
                hi=2.0,
                doc="minimum strictly negative physical slope magnitude on cumulative future dilution",
            ),
            Param(
                "past_drivers",
                "json",
                [],
                doc="historical-only exogenous columns read at origin lag 0",
                validate=lambda v, t: _validate_columns(v, t, field="past_drivers"),
            ),
            Param(
                "future_env_drivers",
                "json",
                [],
                doc="environmental control columns averaged over future_known 1..h (or lag 0 if past-only)",
                validate=lambda v, t: _validate_columns(v, t, field="future_env_drivers"),
            ),
            Param(
                "env_signs",
                "json",
                {},
                doc="optional target -> {env_col: sign | {sign, prior_min}} verified ecological sign guards",
                validate=_validate_env_signs,
            ),
            Param(
                "use_known_future",
                "choice",
                "on",
                choices=("on", "off"),
                doc="use Origins.future_known for daily dilution & env controls ('off' = past-only reference)",
            ),
            Param(
                "non_negative_clip",
                "choice",
                "on",
                choices=("on", "off"),
                doc="clip inoculated species predictions to [0, target.hi] so raw outputs stay physically valid",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Microcosm Ecological Invariants Diagnostic -----------------


def _reconstruct_log_total_density(species_logs: Mapping[str, np.ndarray], targets: tuple[str, ...]) -> np.ndarray:
    """Reconstruct ``log10(1 + sum_s max(0, 10^y_s - 1))`` across focal species at one horizon."""

    arrays = [np.asarray(species_logs[t], dtype=np.float64) for t in targets if t in species_logs]
    if not arrays:
        return np.empty(0, dtype=np.float64)
    n = arrays[0].shape[0]
    total_density = np.zeros(n, dtype=np.float64)
    all_finite = np.ones(n, dtype=bool)
    for arr in arrays:
        fin = np.isfinite(arr)
        all_finite &= fin
        safe = np.where(fin, np.clip(arr, 0.0, 12.0), 0.0)
        total_density += np.maximum(0.0, np.power(10.0, safe) - 1.0)
    return np.where(all_finite, np.log10(1.0 + total_density), np.nan)


def _zero_inoc_stats(
    values: np.ndarray,
    inoc: np.ndarray,
    zero_tol: float,
) -> dict[str, Any]:
    vals = np.asarray(values, dtype=np.float64)
    inc = np.asarray(inoc, dtype=np.float64)
    absent = np.isfinite(inc) & (inc <= 0.0) & np.isfinite(vals)
    n_abs = int(np.count_nonzero(absent))
    if n_abs == 0:
        return {
            "n_uninoculated": 0,
            "violation_count": 0,
            "violation_rate": float("nan"),
            "max_abs_error": float("nan"),
            "passed": True,
        }
    err = np.abs(vals[absent])
    viol = int(np.count_nonzero(err > zero_tol))
    return {
        "n_uninoculated": n_abs,
        "violation_count": viol,
        "violation_rate": float(viol) / float(n_abs),
        "max_abs_error": float(np.max(err)),
        "passed": viol == 0,
    }


def _resolve_inoc_columns(evaluation: Evaluation, params: Mapping[str, Any]) -> dict[str, str]:
    targets = tuple(dict.fromkeys(cell.target for cell in evaluation.stage.cells))
    explicit = params.get("inoculation_columns")
    if isinstance(explicit, Mapping) and explicit:
        return {str(k): str(v) for k, v in explicit.items()}
    inferred: dict[str, str] = {}
    avail = set(evaluation.stage.origins._frame.columns)
    for target in targets:
        if target.startswith("log_"):
            cand = f"inoc_{target.removeprefix('log_')}_frac"
            if cand in avail:
                inferred[target] = cand
    return inferred


def _compute_ecology_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Check pre-clip bounds, structural zero-inoculation invariance, and total-density conservation."""

    total_col = str(params.get("total_density_column", "log_total_density"))
    lo = float(params.get("lo", 0.0))
    hi = float(params.get("hi", 8.0))
    zero_tol = float(params.get("zero_tol", 1e-6))

    stage = evaluation.stage
    targets = tuple(dict.fromkeys(cell.target for cell in stage.cells))
    cell_index = {cell.key: pos for pos, cell in enumerate(stage.cells)}
    inoc_map = _resolve_inoc_columns(evaluation, params)
    inoc_arrays = {
        t: stage.origins.past(col, 0)
        for t, col in inoc_map.items()
        if col in stage.origins.columns
    }

    slices = evaluation_horizon_slices(evaluation, extra_columns=(total_col,), subset=subset)

    raw_all: list[np.ndarray] = []
    clip_all: list[np.ndarray] = []
    zi_raw_vals: list[np.ndarray] = []
    zi_clip_vals: list[np.ndarray] = []
    zi_inoc_vals: list[np.ndarray] = []
    tot_pred_all: list[np.ndarray] = []
    tot_obs_all: list[np.ndarray] = []
    tot_base_all: list[np.ndarray] = []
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
            sel = subset[cell_index[f"{targets[0]}@{h}"]]

        h_raw_list = [raw[t] for t in targets if t in raw]
        h_clip_list = [pred[t] for t in targets if t in pred]
        raw_all.extend(h_raw_list)
        clip_all.extend(h_clip_list)

        h_zi_raw_v: list[np.ndarray] = []
        h_zi_clip_v: list[np.ndarray] = []
        h_zi_inc: list[np.ndarray] = []
        for t in targets:
            if t in inoc_arrays and t in raw:
                inc_h = inoc_arrays[t][sel]
                h_zi_raw_v.append(raw[t])
                h_zi_clip_v.append(pred[t])
                h_zi_inc.append(inc_h)
                zi_raw_vals.append(raw[t])
                zi_clip_vals.append(pred[t])
                zi_inoc_vals.append(inc_h)

        pred_tot = _reconstruct_log_total_density(pred, targets)
        base_tot = _reconstruct_log_total_density(base, targets)
        obs_tot = obs.get(total_col)
        if obs_tot is None:
            obs_tot = _reconstruct_log_total_density(obs, targets)

        h_entry: dict[str, Any] = {
            "pre_clip_bounds": check_bounds(np.concatenate(h_raw_list) if h_raw_list else np.empty(0), lo=lo, hi=hi),
            "post_clip_bounds": check_bounds(np.concatenate(h_clip_list) if h_clip_list else np.empty(0), lo=lo, hi=hi),
            "pre_clip_zero_inoculation": _zero_inoc_stats(
                np.concatenate(h_zi_raw_v) if h_zi_raw_v else np.empty(0),
                np.concatenate(h_zi_inc) if h_zi_inc else np.empty(0),
                zero_tol,
            ),
            "post_clip_zero_inoculation": _zero_inoc_stats(
                np.concatenate(h_zi_clip_v) if h_zi_clip_v else np.empty(0),
                np.concatenate(h_zi_inc) if h_zi_inc else np.empty(0),
                zero_tol,
            ),
        }
        if obs_tot.size > 0 and pred_tot.size == obs_tot.size:
            h_entry["log_total_density"] = score_derived_series(pred_tot, obs_tot, baseline=base_tot)
            tot_pred_all.append(pred_tot)
            tot_obs_all.append(obs_tot)
            tot_base_all.append(base_tot)
        by_horizon[h] = h_entry

    agg_raw_bounds = check_bounds(np.concatenate(raw_all) if raw_all else np.empty(0), lo=lo, hi=hi)
    agg_clip_bounds = check_bounds(np.concatenate(clip_all) if clip_all else np.empty(0), lo=lo, hi=hi)
    agg_zi_raw = _zero_inoc_stats(
        np.concatenate(zi_raw_vals) if zi_raw_vals else np.empty(0),
        np.concatenate(zi_inoc_vals) if zi_inoc_vals else np.empty(0),
        zero_tol,
    )
    agg_zi_clip = _zero_inoc_stats(
        np.concatenate(zi_clip_vals) if zi_clip_vals else np.empty(0),
        np.concatenate(zi_inoc_vals) if zi_inoc_vals else np.empty(0),
        zero_tol,
    )
    agg_tot = (
        score_derived_series(
            np.concatenate(tot_pred_all),
            np.concatenate(tot_obs_all),
            baseline=np.concatenate(tot_base_all),
        )
        if tot_obs_all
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
    n_checked = int(agg_raw_bounds["n"])
    finite_rates = [
        float(r)
        for r in (agg_raw_bounds["violation_rate"], agg_zi_raw["violation_rate"])
        if math.isfinite(float(r))
    ]
    top_vr = max(finite_rates) if finite_rates else float("nan")
    total_viol = int(agg_raw_bounds["violation_count"]) + int(agg_zi_raw["violation_count"])
    if stage_origins == 0:
        diag_status = "skipped_empty"
        diag_passed = True
    elif n_checked == 0:
        diag_status = "missing"
        diag_passed = False
    else:
        diag_status = "ok"
        diag_passed = bool(agg_raw_bounds["passed"] and agg_zi_raw["passed"])

    return {
        "pre_clip_bounds": agg_raw_bounds,
        "post_clip_bounds": agg_clip_bounds,
        "pre_clip_zero_inoculation": agg_zi_raw,
        "post_clip_zero_inoculation": agg_zi_clip,
        "log_total_density": agg_tot,
        "stage_origins": stage_origins,
        "n_checked": n_checked,
        "diagnostic_status": diag_status,
        "violation_count": total_viol,
        "violation_rate": top_vr,
        "horizons": by_horizon,
        "passed": diag_passed,
    }


ECOLOGY_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="microcosm.ecology@1",
        title=(
            "Microcosm ecological invariants "
            "(pre-clip bounds, zero-inoculation gating, total-density reconstruction)"
        ),
        doc=(
            "Checks pre-clipping negative/upper-bound violations and structural zero-inoculation "
            "violations (inoc == 0 -> |raw_pred| <= tol), and scores reconstructed community "
            "log_total_density = log10(1 + sum_s max(0, 10^y_s - 1)) against observed total density."
        ),
        compute=_compute_ecology_diagnostic,
    )
)

__all__ = [
    "CONTROL_GROWTH",
    "ECOLOGY_DIAGNOSTIC",
]
