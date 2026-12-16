"""Aquatics hydro-thermal control/forecast solver and water-physics diagnostic.

Registers:
* ``aquatics.hydro_thermal@1``: physically grounded anomaly / diurnal-profile / persistence
  solver conditioned on known-future NWP weather forecasts (3D ``vintages``) and optional
  upstream dam releases (``action``), with coverage & variance gating, strictly convex
  box-constrained projected ridge enforcing verified aquatic physical signs, past-only mode
  (``use_known_future="off"``), and physical water-chemistry projection (non-negative DO,
  chlorophyll_a, log1p_discharge, and Henry's law supersaturation ceiling).
* ``aquatics.water_physics@1``: declarative post-prediction diagnostic checking pre-clipping
  negative DO, negative chlorophyll_a, negative log1p_discharge, Henry's law extreme
  supersaturation (``DO > 1.8 * DO_sat(T)``), and reconstructed DO percent-saturation RMSE/skill.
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
    evaluation_horizon_slices,
    register_diagnostic,
    score_derived_series,
)
from ...protocol.views import LeakageError, Origins
from ...solvers.base import Param, SolverContext, SolverError, SolverSpec, register_solver
from ...solvers.ridge import Standardizer
from ...task.spec import Cell, TaskSpec
from .loader import do_percent_saturation, do_saturation_mg_l

HYDRO_THERMAL_OPS: dict[str, tuple[str, ...]] = {
    # Historical-only operators
    "trend": (),
    "target_level": (),
    "calendar": (),
    "now": ("col",),
    "do_sat_gap": ("temp_col",),
    # Known-future operators (disabled when use_known_future == "off")
    "future_mean": ("col",),
    "future_step": ("col",),
    "future_sum": ("col",),
    "future_override": ("col",),
}

_FUTURE_OPS = frozenset({"future_mean", "future_step", "future_sum", "future_override"})
_OPTIONAL_FIELDS = frozenset({"past_col", "sign", "clamp", "prior_min", "lag"})

FeatureBuilder = Callable[[Origins, SolverContext], np.ndarray]


def validate_aquatics_terms(value: Any, task: TaskSpec) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(value, Mapping):
        raise SolverError("terms must map target names to lists of aquatics mechanism terms")
    unknown = sorted(set(value) - set(task.target_names))
    if unknown:
        raise SolverError(f"terms names unknown targets {unknown}")
    result: dict[str, list[dict[str, Any]]] = {}
    for target in task.target_names:
        items = value.get(target, [])
        if not isinstance(items, (list, tuple)):
            raise SolverError(f"terms.{target} must be a list")
        normalized: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for idx, raw in enumerate(items):
            where = f"terms.{target}[{idx}]"
            if not isinstance(raw, Mapping) or raw.get("op") not in HYDRO_THERMAL_OPS:
                raise SolverError(f"{where}.op must be one of {sorted(HYDRO_THERMAL_OPS)}")
            op = str(raw["op"])
            req = HYDRO_THERMAL_OPS[op]
            allowed = {"op", *req, *_OPTIONAL_FIELDS}
            missing = [f for f in req if f not in raw]
            extra = sorted(set(raw) - allowed)
            if missing or extra:
                raise SolverError(f"{where} ({op}): missing={missing}, unexpected={extra}")
            term: dict[str, Any] = {"op": op}
            for sfield in ("col", "past_col", "temp_col"):
                if sfield in raw and raw[sfield] is not None:
                    if not isinstance(raw[sfield], str) or not raw[sfield].strip():
                        raise SolverError(f"{where}.{sfield} must be a non-empty string")
                    term[sfield] = raw[sfield].strip()
            if "lag" in raw and raw["lag"] is not None:
                lag = raw["lag"]
                if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
                    raise SolverError(f"{where}.lag must be a positive integer")
                term["lag"] = int(lag)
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
            key = (op, term.get("col"), term.get("past_col"), term.get("temp_col"), term.get("lag"))
            if key in seen:
                raise SolverError(f"{where}: duplicate term {key}")
            seen.add(key)
            normalized.append(term)
        result[target] = normalized
    return result


def validate_profile_days(value: Any, task: TaskSpec) -> list[int]:
    if not isinstance(value, (list, tuple)) or any(
        isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in value
    ):
        raise SolverError("profile_days must be a list of positive integers")
    if len(set(value)) != len(value):
        raise SolverError("profile_days entries must be distinct")
    return sorted(int(d) for d in value)


def validate_diurnal_targets(value: Any, task: TaskSpec) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise SolverError("diurnal_targets must be a list of target names")
    return list(dict.fromkeys(str(item) for item in value))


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
    """Solve ``min ||r - b0 - Z b||^2 + alpha ||b||^2`` s.t. ``lower <= b <= upper``."""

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


def _constrained_diurnal_anomaly(
    names: list[str],
    features: np.ndarray,
    observed: np.ndarray,
    season: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Level-preserving sum-to-one diurnal-profile + previous-day anomaly member."""

    width = len(names)
    base = features[:, names.index("lag_0")]
    profile_indices = [idx for idx, name in enumerate(names) if name.startswith("profile_")]
    if not profile_indices:
        beta = np.zeros(width, dtype=np.float64)
        beta[names.index("lag_0")] = 1.0
        return beta, {"status": "persistence"}
    profile = features[:, profile_indices].mean(axis=1)
    season_name = f"lag_{season}"
    if season_name in names:
        season_idx = names.index(season_name)
        basis = np.column_stack([profile - base, features[:, season_idx] - base])
        weights, *_ = np.linalg.lstsq(basis, observed - base, rcond=None)
        if not np.all(np.isfinite(weights)):
            raise ArithmeticError("constrained diurnal member is not finite")
        c_profile, c_season = float(weights[0]), float(weights[1])
        beta = np.zeros(width, dtype=np.float64)
        beta[names.index("lag_0")] = 1.0 - c_profile - c_season
        beta[season_idx] = c_season
        for idx in profile_indices:
            beta[idx] = c_profile / len(profile_indices)
        return beta, {"status": "fitted", "profile_weight": c_profile, "season_weight": c_season}
    basis = (profile - base)[:, None]
    weights, *_ = np.linalg.lstsq(basis, observed - base, rcond=None)
    c_profile = float(weights[0]) if weights.size and math.isfinite(float(weights[0])) else 0.0
    beta = np.zeros(width, dtype=np.float64)
    beta[names.index("lag_0")] = 1.0 - c_profile
    for idx in profile_indices:
        beta[idx] = c_profile / len(profile_indices)
    return beta, {"status": "fitted", "profile_weight": c_profile}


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


def _clamp_with_default(arr: np.ndarray, clamp: float | None, default: float) -> np.ndarray:
    out = np.where(np.isfinite(arr), arr, default)
    if clamp is not None:
        out = np.clip(out, -clamp, clamp)
    return out


def _future_mean_raw(origins: Origins, column: str, horizon: int) -> np.ndarray:
    total = np.zeros(origins.size, dtype=np.float64)
    count = np.zeros(origins.size, dtype=np.float64)
    for k in range(1, horizon + 1):
        vals = _safe_future(origins, column, k)
        ok = np.isfinite(vals)
        total = np.where(ok, total + vals, total)
        count = np.where(ok, count + 1.0, count)
    return np.where(count > 0.0, total / np.where(count > 0.0, count, 1.0), np.nan)


def _future_sum_raw(origins: Origins, column: str, horizon: int) -> np.ndarray:
    total = np.zeros(origins.size, dtype=np.float64)
    any_ok = np.zeros(origins.size, dtype=bool)
    for k in range(1, horizon + 1):
        vals = _safe_future(origins, column, k)
        ok = np.isfinite(vals)
        total = np.where(ok, total + vals, total)
        any_ok |= ok
    return np.where(any_ok, total, np.nan)


def _make_past_read(column: str, k: int, default: float) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        vals = _safe_past(origins, ctx, column, k)
        return np.where(np.isfinite(vals), vals, default)

    return build


def _make_trend_builder(target: str, lag: int, clamp: float | None) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        diff = origins.past(target, 0) - origins.past(target, lag)
        return _clamp_with_default(diff, clamp, 0.0)

    return build


def _make_do_sat_gap_builder(target: str, temp_col: str, default: float, clamp: float | None) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        t = _safe_past(origins, ctx, temp_col, 0)
        do = origins.past(target, 0)
        gap = do_saturation_mg_l(t) - do
        return _clamp_with_default(gap, clamp, default)

    return build


def _make_calendar_builders() -> list[tuple[str, FeatureBuilder]]:
    """Deterministic annual-cycle features derived strictly from ``past(doy_sin/cos, 0)``."""

    def b_sin(origins: Origins, ctx: SolverContext) -> np.ndarray:
        s = _safe_past(origins, ctx, "doy_sin", 0)
        return np.where(np.isfinite(s), s, 0.0)

    def b_cos(origins: Origins, ctx: SolverContext) -> np.ndarray:
        c = _safe_past(origins, ctx, "doy_cos", 0)
        return np.where(np.isfinite(c), c, 1.0)

    return [
        ("doy_sin@0", b_sin),
        ("doy_cos@0", b_cos),
    ]


def _make_future_mean_builder(
    col: str,
    past_col: str | None,
    horizon: int,
    fit_default: float,
    clamp: float | None,
    use_past: bool,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fmean_vals = _future_mean_raw(origins, col, horizon)
        if use_past and past_col is not None:
            p0 = _safe_past(origins, ctx, past_col, 0)
            # When both future and past are finite, take delta; if future is finite but past is missing,
            # center by fit_default; if future itself is missing (stage end), return fit_default -> 0 residual.
            raw = np.where(
                np.isfinite(fmean_vals) & np.isfinite(p0),
                fmean_vals - p0,
                np.where(np.isfinite(fmean_vals), fmean_vals - fit_default, 0.0),
            )
            return _clamp_with_default(raw, clamp, 0.0)
        raw = np.where(np.isfinite(fmean_vals), fmean_vals - fit_default, 0.0)
        return _clamp_with_default(raw, clamp, 0.0)

    return build


def _make_future_step_builder(
    col: str,
    past_col: str | None,
    horizon: int,
    fit_default: float,
    clamp: float | None,
    use_past: bool,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, col, horizon)
        if use_past and past_col is not None:
            p0 = _safe_past(origins, ctx, past_col, 0)
            raw = np.where(
                np.isfinite(fut) & np.isfinite(p0),
                fut - p0,
                np.where(np.isfinite(fut), fut - fit_default, 0.0),
            )
            return _clamp_with_default(raw, clamp, 0.0)
        raw = np.where(np.isfinite(fut), fut - fit_default, 0.0)
        return _clamp_with_default(raw, clamp, 0.0)

    return build


def _make_future_override_builder(
    col: str,
    past_col: str | None,
    horizon: int,
    season: int,
    fit_default: float,
    clamp: float | None,
    use_past: bool,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fut = _safe_future(origins, col, horizon)
        if use_past and past_col is not None:
            if season > 1 and horizon <= season:
                ref = _safe_past(origins, ctx, past_col, season - horizon)
                p0 = _safe_past(origins, ctx, past_col, 0)
                anchor = np.where(np.isfinite(ref), ref, p0)
            else:
                anchor = _safe_past(origins, ctx, past_col, 0)
            raw = np.where(
                np.isfinite(fut) & np.isfinite(anchor),
                fut - anchor,
                np.where(np.isfinite(fut), fut - fit_default, 0.0),
            )
            return _clamp_with_default(raw, clamp, 0.0)
        raw = np.where(np.isfinite(fut), fut - fit_default, 0.0)
        return _clamp_with_default(raw, clamp, 0.0)

    return build


def _make_future_sum_builder(
    col: str,
    horizon: int,
    fit_default: float,
    clamp: float | None,
) -> FeatureBuilder:
    def build(origins: Origins, ctx: SolverContext) -> np.ndarray:
        fsum = _future_sum_raw(origins, col, horizon)
        raw = np.where(np.isfinite(fsum), fsum, fit_default)
        if clamp is not None:
            raw = np.clip(raw, -clamp, clamp)
        return raw

    return build


@dataclass(frozen=True, slots=True)
class HydroThermalCellModel:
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
        return np.column_stack([builder(origins, ctx) for builder in self.builders])

    def predict(self, origins: Origins, ctx: SolverContext, cell: Cell) -> np.ndarray:
        anchor = ctx.baseline(origins, cell.key)
        if self.status != "fitted" or self.standardizer is None or self.coefficients is None:
            return anchor
        if not self.builders:
            return anchor + self.scale * self.intercept
        matrix = self.features(origins, ctx)
        ok = np.all(np.isfinite(matrix), axis=1)
        delta = np.zeros(origins.size, dtype=np.float64)
        if ok.any():
            z = self.standardizer.transform(matrix[ok])
            delta[ok] = self.intercept + z @ self.coefficients
        return anchor + self.scale * delta


def _fit_cell(data: Origins, ctx: SolverContext, cell: Cell, params: Mapping[str, Any]) -> HydroThermalCellModel:
    target = cell.target
    horizon = cell.horizon
    season = ctx.task.season_steps
    reach = ctx.task.history_steps - 1
    scale = float(params["scale"])
    use_future = str(params["use_known_future"]) == "on"
    min_cov = float(ctx.task.min_coverage)
    diurnal_targets = set(params["diurnal_targets"])
    use_diurnal = (season > 1) and (target in diurnal_targets) and (season <= reach)

    # Infer steps_per_day cleanly from frame step
    steps_per_day = 24 if ctx.task.season_steps >= 24 else 1
    if hasattr(data, "_frame") and getattr(data._frame, "step", None) == "1h":
        steps_per_day = 24
    elif hasattr(data, "_frame") and getattr(data._frame, "step", None) == "1d":
        steps_per_day = 1

    names: list[str] = []
    builders: list[FeatureBuilder] = []
    sign_specs: list[tuple[int, float]] = []
    profiles: dict[int, str] = {}

    if use_diurnal:
        names.append("lag_0")
        builders.append(lambda o, c, t=target: o.past(t, 0))
        sign_specs.append((0, 0.0))

        names.append(f"lag_{season}")
        builders.append(lambda o, c, t=target, s=season: o.past(t, s))
        sign_specs.append((0, 0.0))

        for day in params["profile_days"]:
            lag = season * int(day) - horizon
            if 0 <= lag <= reach:
                pname = f"profile_{day}"
                names.append(pname)
                builders.append(lambda o, c, t=target, k=lag: o.past(t, k))
                sign_specs.append((0, 0.0))
                profiles[lag] = pname

    raw_terms = params["terms"].get(target, [])
    labels = data.label(target, horizon)
    anchor_all = ctx.baseline(data, cell.key)
    rows = np.isfinite(labels) & np.isfinite(anchor_all) & np.isfinite(data.past(target, 0))
    if use_diurnal:
        core_mat = np.column_stack([b(data, ctx) for b in builders])
        rows &= np.all(np.isfinite(core_mat), axis=1)

    if not rows.any():
        return HydroThermalCellModel("fallback", scale, audit={"skipped_terms": [], "reason": "no_fit_rows"})

    subset = data.take(rows)
    skipped_terms: list[dict[str, Any]] = []

    for term in raw_terms:
        op = term["op"]
        if op in _FUTURE_OPS and not use_future:
            skipped_terms.append({"op": op, "col": term.get("col"), "reason": "known_future_disabled"})
            continue

        sign = int(term.get("sign", 0))
        clamp = term.get("clamp")
        prior_min = float(term.get("prior_min", 0.0))

        if op == "trend":
            lag = int(term.get("lag", 1))
            if lag > reach:
                skipped_terms.append({"op": op, "lag": lag, "reason": "lag_exceeds_history"})
                continue
            b = _make_trend_builder(target, lag, clamp)
            fit_vals = b(subset, ctx)
            if float(np.std(fit_vals)) <= 1e-8:
                skipped_terms.append({"op": op, "lag": lag, "reason": "zero_variance"})
                continue
            names.append(f"trend_{lag}")
            builders.append(b)
            sign_specs.append((sign, prior_min))
            continue

        if op == "target_level":
            if "lag_0" in names:
                continue

            def _build_level(o: Origins, _c: SolverContext, t: str = target) -> np.ndarray:
                return o.past(t, 0)

            fit_vals = _build_level(subset, ctx)
            if float(np.std(fit_vals)) <= 1e-8:
                skipped_terms.append({"op": op, "reason": "zero_variance"})
                continue
            names.append("lag_0")
            builders.append(_build_level)
            sign_specs.append((sign, prior_min))
            continue

        if op == "calendar":
            # Gate annual calendar terms on >= 180 days of fit coverage to prevent winter-to-summer extrapolation
            fit_times = subset.time
            fit_span_days = (
                float(int(np.max(fit_times)) - int(np.min(fit_times))) / float(steps_per_day)
                if fit_times.size >= 2
                else 0.0
            )
            if fit_span_days < 180.0:
                skipped_terms.append({"op": op, "reason": f"fit_span_days={fit_span_days:.1f}<180"})
                continue
            sin_fit = _safe_past(subset, ctx, "doy_sin", 0)
            cos_fit = _safe_past(subset, ctx, "doy_cos", 0)
            scov, _ = _coverage_and_std(sin_fit)
            ccov, _ = _coverage_and_std(cos_fit)
            if scov < min_cov or ccov < min_cov:
                skipped_terms.append({"op": op, "reason": f"calendar_cov=({scov:.3f},{ccov:.3f})"})
                continue
            for cname, cb in _make_calendar_builders():
                if float(np.std(cb(subset, ctx))) <= 1e-8:
                    continue
                names.append(cname)
                builders.append(cb)
                sign_specs.append((0, 0.0))
            continue

        if op == "now":
            col = term["col"]
            p0 = _safe_past(subset, ctx, col, 0)
            cov, std = _coverage_and_std(p0)
            if cov < min_cov or std <= 1e-8:
                skipped_terms.append({"op": op, "col": col, "reason": f"past_cov={cov:.3f},std={std:.3e}"})
                continue
            med = float(np.nanmedian(p0))
            names.append(f"{col}@0")
            builders.append(_make_past_read(col, 0, med))
            sign_specs.append((sign, prior_min))
            continue

        if op == "do_sat_gap":
            tcol = term["temp_col"]
            t0 = _safe_past(subset, ctx, tcol, 0)
            cov, _ = _coverage_and_std(t0)
            if cov < min_cov:
                skipped_terms.append({"op": op, "temp_col": tcol, "reason": f"temp_cov={cov:.3f}"})
                continue
            raw_gap = do_saturation_mg_l(t0) - subset.past(target, 0)
            gcov, gstd = _coverage_and_std(raw_gap)
            if gcov < min_cov or gstd <= 1e-8:
                skipped_terms.append({"op": op, "temp_col": tcol, "reason": f"gap_cov={gcov:.3f},std={gstd:.3e}"})
                continue
            med = float(np.nanmedian(raw_gap))
            names.append("do_sat_gap")
            builders.append(_make_do_sat_gap_builder(target, tcol, med, clamp))
            sign_specs.append((sign, prior_min))
            continue

        if op in _FUTURE_OPS:
            col = term["col"]
            past_col = term.get("past_col")
            if op == "future_step" and horizon == 1 and f"{col}:future_mean" in names:
                continue
            if op == "future_override" and horizon == season and f"{col}:future_step" in names:
                continue
            if op == "future_mean":
                raw_fut = _future_mean_raw(subset, col, horizon)
            elif op == "future_sum":
                raw_fut = _future_sum_raw(subset, col, horizon)
            else:
                raw_fut = _safe_future(subset, col, horizon)
            f_cov, f_std = _coverage_and_std(raw_fut)
            if f_cov < min_cov or f_std <= 1e-8:
                skipped_terms.append({"op": op, "col": col, "reason": f"fut_cov={f_cov:.3f},std={f_std:.3e}"})
                continue

            fit_default = float(np.nanmedian(raw_fut))
            use_past = False
            if past_col is not None and op != "future_sum":
                p0 = _safe_past(subset, ctx, past_col, 0)
                p_cov, _ = _coverage_and_std(p0)
                use_past = p_cov >= min_cov

            if op == "future_mean":
                builder = _make_future_mean_builder(col, past_col, horizon, fit_default, clamp, use_past)
            elif op == "future_sum":
                builder = _make_future_sum_builder(col, horizon, fit_default, clamp)
            elif op == "future_override":
                builder = _make_future_override_builder(col, past_col, horizon, season, fit_default, clamp, use_past)
            else:
                builder = _make_future_step_builder(col, past_col, horizon, fit_default, clamp, use_past)

            feat_fit = builder(subset, ctx)
            if float(np.std(feat_fit)) <= 1e-8:
                skipped_terms.append({"op": op, "col": col, "reason": "zero_feature_variance"})
                continue
            names.append(f"{col}:{op}")
            builders.append(builder)
            sign_specs.append((sign, prior_min))

    observed = labels[rows]
    anchor_vals = ctx.baseline(subset, cell.key)
    residual = observed - anchor_vals

    if not builders:
        return HydroThermalCellModel(
            status="fitted",
            scale=scale,
            names=(),
            builders=(),
            standardizer=Standardizer(np.zeros(0), np.ones(0)),
            intercept=float(np.mean(residual)),
            coefficients=np.zeros(0, dtype=np.float64),
            rows=int(rows.sum()),
            audit={"skipped_terms": skipped_terms, "diurnal": False},
        )

    temp = HydroThermalCellModel("fitted", scale, tuple(names), tuple(builders))
    features = temp.features(subset, ctx)

    can_blend_diurnal = use_diurnal and ("lag_0" in names) and any(n.startswith("profile_") for n in names)
    weight = float(params["ensemble_weight"]) if can_blend_diurnal else 1.0
    eff_w = max(weight, 1e-3)

    try:
        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(residual)):
            raise ArithmeticError("non-finite training features")
        standardizer = Standardizer.fit(features)
        z = standardizer.transform(features)
        lower = np.full(len(names), -np.inf, dtype=np.float64)
        upper = np.full(len(names), np.inf, dtype=np.float64)
        for j, (sgn, pmin) in enumerate(sign_specs):
            std_floor = pmin * float(standardizer.scale[j]) / eff_w if pmin > 0.0 else 0.0
            if sgn > 0:
                lower[j] = std_floor
            elif sgn < 0:
                upper[j] = -std_floor
        intercept, free_coef = _projected_ridge(z, residual, float(params["alpha"]), lower, upper)
    except ArithmeticError:
        return HydroThermalCellModel(
            "fallback", scale, rows=int(rows.sum()), audit={"skipped_terms": skipped_terms, "reason": "fit_error"}
        )

    if can_blend_diurnal:
        if ctx.baselines.kind(cell.key) == "seasonal" and horizon < season and (season - horizon) in profiles:
            anchor_idx = names.index(profiles[season - horizon])
        else:
            anchor_idx = names.index("lag_0")
        beta_c, constrained_audit = _constrained_diurnal_anomaly(names, features, observed, season)
        beta_c[anchor_idx] -= 1.0
        constrained_vec = np.concatenate(([math.fsum(beta_c * standardizer.mean)], beta_c * standardizer.scale))
        free_vec = np.concatenate(([intercept], free_coef))
        blended = weight * free_vec + (1.0 - weight) * constrained_vec
        if not np.all(np.isfinite(blended)):
            raise SolverError(f"{cell.key}: blended hydro-thermal coefficients are not finite")
        final_intercept = float(blended[0])
        final_coef = np.asarray(blended[1:], dtype=np.float64)
    else:
        constrained_audit = {"status": "disabled"}
        final_intercept = float(intercept)
        final_coef = np.asarray(free_coef, dtype=np.float64)

    audit = {
        "diurnal": can_blend_diurnal,
        "ensemble_weight": weight,
        "constrained": constrained_audit,
        "skipped_terms": skipped_terms,
        "active_sign_constraints": {
            names[j]: {"sign": sgn, "prior_min": pmin}
            for j, (sgn, pmin) in enumerate(sign_specs)
            if sgn != 0
        },
    }
    return HydroThermalCellModel(
        status="fitted",
        scale=scale,
        names=tuple(names),
        builders=tuple(builders),
        standardizer=standardizer,
        intercept=final_intercept,
        coefficients=final_coef,
        rows=int(rows.sum()),
        audit=audit,
    )


def _fit(data: Origins, ctx: SolverContext, params: Mapping[str, Any]) -> dict[str, Any]:
    cells = {cell.key: _fit_cell(data, ctx, cell, params) for cell in ctx.task.cells}
    return {
        "cells": cells,
        "water_physics_clip": str(params["water_physics_clip"]),
        "max_supersat_ratio": float(params["max_supersat_ratio"]),
    }


def _apply_water_physics_projection(
    predictions: dict[str, np.ndarray],
    ctx: SolverContext,
    max_supersat_ratio: float,
) -> dict[str, np.ndarray]:
    """Project predictions onto physically admissible water-chemistry envelopes."""

    out = {k: np.array(v, dtype=np.float64, copy=True) for k, v in predictions.items()}
    targets = {t.name: t for t in ctx.task.targets}

    for h in ctx.task.horizons:
        t_key = f"water_temperature@{h}"
        do_key = f"dissolved_oxygen@{h}"
        q_key = f"log1p_discharge@{h}"
        chla_key = f"chlorophyll_a@{h}"

        if t_key in out:
            tgt = targets["water_temperature"]
            lo = -2.0 if tgt.lo is None else float(tgt.lo)
            hi = 45.0 if tgt.hi is None else float(tgt.hi)
            vals = out[t_key]
            out[t_key] = np.where(np.isfinite(vals), np.clip(vals, lo, hi), vals)

        if do_key in out:
            tgt = targets["dissolved_oxygen"]
            hi_bound = 25.0 if tgt.hi is None else float(tgt.hi)
            do_vals = out[do_key]
            if t_key in out:
                t_vals = out[t_key]
                sat = do_saturation_mg_l(t_vals)
                hi_phys = np.where(np.isfinite(sat), np.minimum(hi_bound, max_supersat_ratio * sat), hi_bound)
            else:
                hi_phys = np.full_like(do_vals, hi_bound)
            out[do_key] = np.where(np.isfinite(do_vals), np.clip(do_vals, 0.0, hi_phys), do_vals)

        if q_key in out:
            tgt = targets["log1p_discharge"]
            hi = 14.0 if tgt.hi is None else float(tgt.hi)
            vals = out[q_key]
            out[q_key] = np.where(np.isfinite(vals), np.clip(vals, 0.0, hi), vals)

        if chla_key in out:
            tgt = targets["chlorophyll_a"]
            hi = 500.0 if tgt.hi is None else float(tgt.hi)
            vals = out[chla_key]
            out[chla_key] = np.where(np.isfinite(vals), np.clip(vals, 0.0, hi), vals)

    return out


def _predict(state: dict[str, Any], origins: Origins, ctx: SolverContext) -> dict[str, np.ndarray]:
    cells: Mapping[str, HydroThermalCellModel] = state["cells"]
    raw = {cell.key: cells[cell.key].predict(origins, ctx, cell) for cell in ctx.task.cells}
    if state.get("water_physics_clip", "on") == "on":
        return _apply_water_physics_projection(raw, ctx, float(state.get("max_supersat_ratio", 1.8)))
    return raw


def _describe(state: dict[str, Any]) -> dict[str, Any]:
    cells: Mapping[str, HydroThermalCellModel] = state["cells"]
    return {
        "water_physics_clip": state.get("water_physics_clip", "on"),
        "max_supersat_ratio": state.get("max_supersat_ratio", 1.8),
        "cells": {
            key: {
                "status": model.status,
                "rows": model.rows,
                "features": list(model.names),
                "intercept": round(model.intercept, 6),
                "coefficients": {
                    name: round(float(val), 6)
                    for name, val in zip(model.names, model.coefficients, strict=True)
                }
                if model.coefficients is not None
                else {},
                "audit": model.audit or {},
            }
            for key, model in cells.items()
        },
    }


HYDRO_THERMAL_SOLVER = register_solver(
    SolverSpec(
        id="aquatics.hydro_thermal",
        version=1,
        title="Aquatics hydro-thermal conditioned solver",
        doc=(
            "Physically grounded aquatics hydro-thermal anomaly/diurnal/persistence + "
            "sign-constrained known-future NWP/release regression with water-physics projection."
        ),
        params=(
            Param("alpha", "float", 2.0, lo=1e-4, hi=1e4, doc="ridge regularization strength"),
            Param(
                "ensemble_weight",
                "float",
                0.65,
                lo=0.0,
                hi=1.0,
                doc="weight of conditioned projected-ridge member vs level-preserving diurnal anomaly member",
            ),
            Param("scale", "float", 1.0, lo=0.0, hi=2.0, doc="residual damping scale"),
            Param(
                "profile_days",
                "json",
                [1, 2],
                doc="past diurnal cycles averaged for hourly diel-profile targets (when season_steps > 1)",
                validate=validate_profile_days,
            ),
            Param(
                "diurnal_targets",
                "json",
                ["water_temperature", "dissolved_oxygen"],
                doc="targets eligible for diurnal-profile ensemble when season_steps > 1",
                validate=validate_diurnal_targets,
            ),
            Param(
                "terms",
                "json",
                {},
                doc="target -> list of aquatics mechanism terms (historical and known-future NWP/release)",
                validate=validate_aquatics_terms,
            ),
            Param(
                "use_known_future",
                "choice",
                "on",
                choices=("on", "off"),
                doc="enable Origins.future_known NWP/release conditioning ('off' = past-only reference)",
            ),
            Param(
                "water_physics_clip",
                "choice",
                "on",
                choices=("on", "off"),
                doc="project predictions onto non-negative DO/chla/discharge and Henry's law DO ceiling",
            ),
            Param(
                "max_supersat_ratio",
                "float",
                1.8,
                lo=1.0,
                hi=3.0,
                doc="Henry's law supersaturation ceiling multiplier DO <= ratio * DO_sat(T)",
            ),
        ),
        fit=_fit,
        predict=_predict,
        describe_fit=_describe,
    )
)


# ---- Declarative Aquatics Water-Physics Diagnostic ---------------------------


def _water_physics_rates(
    *,
    temp_c: np.ndarray | None,
    do_mg_l: np.ndarray | None,
    chla: np.ndarray | None,
    log1p_q: np.ndarray | None,
    max_supersat_ratio: float,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Check pre-clip water-chemistry invariants across joint aquatic forecasts."""

    arrays = [a for a in (temp_c, do_mg_l, chla, log1p_q) if a is not None]
    if not arrays:
        nan = float("nan")
        return {
            "n": 0,
            "do_negative_count": 0,
            "do_negative_rate": nan,
            "do_supersat_count": 0,
            "do_supersat_rate": nan,
            "chla_negative_count": 0,
            "chla_negative_rate": nan,
            "discharge_negative_count": 0,
            "discharge_negative_rate": nan,
            "violation_count": 0,
            "violation_rate": nan,
            "valid_rate": nan,
            "passed": True,
        }

    length = int(arrays[0].shape[0])
    checked_mask = np.zeros(length, dtype=bool)
    any_viol = np.zeros(length, dtype=bool)

    do_neg_count = 0
    do_n = 0
    if do_mg_l is not None:
        do_arr = np.asarray(do_mg_l, dtype=np.float64)
        ok_do = np.isfinite(do_arr)
        do_n = int(np.count_nonzero(ok_do))
        bad_do = ok_do & (do_arr < -eps)
        do_neg_count = int(np.count_nonzero(bad_do))
        checked_mask |= ok_do
        any_viol |= bad_do

    supersat_count = 0
    supersat_n = 0
    if temp_c is not None and do_mg_l is not None:
        t_arr = np.asarray(temp_c, dtype=np.float64)
        do_arr = np.asarray(do_mg_l, dtype=np.float64)
        ok_pair = np.isfinite(t_arr) & np.isfinite(do_arr)
        supersat_n = int(np.count_nonzero(ok_pair))
        sat = do_saturation_mg_l(t_arr)
        bad_sup = ok_pair & np.isfinite(sat) & (do_arr > max_supersat_ratio * sat + eps)
        supersat_count = int(np.count_nonzero(bad_sup))
        checked_mask |= ok_pair
        any_viol |= bad_sup

    chla_neg_count = 0
    chla_n = 0
    if chla is not None:
        c_arr = np.asarray(chla, dtype=np.float64)
        ok_c = np.isfinite(c_arr)
        chla_n = int(np.count_nonzero(ok_c))
        bad_c = ok_c & (c_arr < -eps)
        chla_neg_count = int(np.count_nonzero(bad_c))
        checked_mask |= ok_c
        any_viol |= bad_c

    q_neg_count = 0
    q_n = 0
    if log1p_q is not None:
        q_arr = np.asarray(log1p_q, dtype=np.float64)
        ok_q = np.isfinite(q_arr)
        q_n = int(np.count_nonzero(ok_q))
        bad_q = ok_q & (q_arr < -eps)
        q_neg_count = int(np.count_nonzero(bad_q))
        checked_mask |= ok_q
        any_viol |= bad_q

    n_total = int(np.count_nonzero(checked_mask))
    n_viol = int(np.count_nonzero(any_viol & checked_mask))
    nan = float("nan")
    return {
        "n": n_total,
        "do_negative_count": do_neg_count,
        "do_negative_rate": float(do_neg_count) / float(do_n) if do_n > 0 else nan,
        "do_supersat_count": supersat_count,
        "do_supersat_rate": float(supersat_count) / float(supersat_n) if supersat_n > 0 else nan,
        "chla_negative_count": chla_neg_count,
        "chla_negative_rate": float(chla_neg_count) / float(chla_n) if chla_n > 0 else nan,
        "discharge_negative_count": q_neg_count,
        "discharge_negative_rate": float(q_neg_count) / float(q_n) if q_n > 0 else nan,
        "violation_count": n_viol,
        "violation_rate": float(n_viol) / float(n_total) if n_total > 0 else nan,
        "valid_rate": 1.0 - float(n_viol) / float(n_total) if n_total > 0 else nan,
        "passed": n_viol == 0,
    }


def _compute_water_physics_diagnostic(
    evaluation: Evaluation,
    params: Mapping[str, Any],
    subset: np.ndarray | None,
) -> dict[str, Any]:
    """Check pre-clip negative DO/chla/discharge, Henry's law DO supersaturation, and DO %sat skill."""

    temp_target = str(params.get("temp_target", "water_temperature"))
    do_target = str(params.get("do_target", "dissolved_oxygen"))
    chla_target = str(params.get("chla_target", "chlorophyll_a"))
    q_target = str(params.get("discharge_target", "log1p_discharge"))
    max_supersat_ratio = float(params.get("max_supersat_ratio", 1.8))

    slices = evaluation_horizon_slices(evaluation, subset=subset)

    raw_t_all, raw_do_all, raw_c_all, raw_q_all = [], [], [], []
    clip_t_all, clip_do_all, clip_c_all, clip_q_all = [], [], [], []
    pct_pred_all, pct_obs_all, pct_base_all = [], [], []
    by_horizon: dict[int, dict[str, Any]] = {}

    for h, data in sorted(slices.items()):
        pred = data["predicted"]
        raw = data["raw_predicted"]
        obs = data["observed"]
        base = data["baseline"]

        t_raw = raw.get(temp_target)
        do_raw = raw.get(do_target)
        c_raw = raw.get(chla_target)
        q_raw = raw.get(q_target)

        t_clip = pred.get(temp_target)
        do_clip = pred.get(do_target)
        c_clip = pred.get(chla_target)
        q_clip = pred.get(q_target)

        if t_raw is not None:
            raw_t_all.append(t_raw)
        if do_raw is not None:
            raw_do_all.append(do_raw)
        if c_raw is not None:
            raw_c_all.append(c_raw)
        if q_raw is not None:
            raw_q_all.append(q_raw)

        if t_clip is not None:
            clip_t_all.append(t_clip)
        if do_clip is not None:
            clip_do_all.append(do_clip)
        if c_clip is not None:
            clip_c_all.append(c_clip)
        if q_clip is not None:
            clip_q_all.append(q_clip)

        h_entry: dict[str, Any] = {
            "pre_clip_water_physics": _water_physics_rates(
                temp_c=t_raw,
                do_mg_l=do_raw,
                chla=c_raw,
                log1p_q=q_raw,
                max_supersat_ratio=max_supersat_ratio,
            ),
            "post_clip_water_physics": _water_physics_rates(
                temp_c=t_clip,
                do_mg_l=do_clip,
                chla=c_clip,
                log1p_q=q_clip,
                max_supersat_ratio=max_supersat_ratio,
            ),
        }

        if t_clip is not None and do_clip is not None and temp_target in obs and do_target in obs:
            pct_pred = do_percent_saturation(do_clip, t_clip)
            pct_obs = do_percent_saturation(obs[do_target], obs[temp_target])
            pct_base = do_percent_saturation(base[do_target], base[temp_target])
            h_entry["do_percent_saturation"] = score_derived_series(pct_pred, pct_obs, baseline=pct_base)
            pct_pred_all.append(pct_pred)
            pct_obs_all.append(pct_obs)
            pct_base_all.append(pct_base)

        by_horizon[h] = h_entry

    agg_raw = _water_physics_rates(
        temp_c=np.concatenate(raw_t_all) if raw_t_all else None,
        do_mg_l=np.concatenate(raw_do_all) if raw_do_all else None,
        chla=np.concatenate(raw_c_all) if raw_c_all else None,
        log1p_q=np.concatenate(raw_q_all) if raw_q_all else None,
        max_supersat_ratio=max_supersat_ratio,
    )
    agg_post = _water_physics_rates(
        temp_c=np.concatenate(clip_t_all) if clip_t_all else None,
        do_mg_l=np.concatenate(clip_do_all) if clip_do_all else None,
        chla=np.concatenate(clip_c_all) if clip_c_all else None,
        log1p_q=np.concatenate(clip_q_all) if clip_q_all else None,
        max_supersat_ratio=max_supersat_ratio,
    )
    agg_pct = (
        score_derived_series(
            np.concatenate(pct_pred_all),
            np.concatenate(pct_obs_all),
            baseline=np.concatenate(pct_base_all),
        )
        if pct_obs_all
        else None
    )

    return {
        "pre_clip_water_physics": agg_raw,
        "post_clip_water_physics": agg_post,
        "do_percent_saturation": agg_pct,
        "violation_rate": agg_raw["violation_rate"],
        "violation_count": agg_raw["violation_count"],
        "horizons": by_horizon,
        "passed": bool(agg_raw["passed"]),
    }


WATER_PHYSICS_DIAGNOSTIC = register_diagnostic(
    DiagnosticSpec(
        id="aquatics.water_physics@1",
        title="Aquatics water-chemistry invariants (pre-clip DO/chla/discharge, Henry's law supersaturation, DO %sat)",
        doc=(
            "Checks pre-clipping negative dissolved_oxygen, negative chlorophyll_a, negative "
            "log1p_discharge, and Henry's law extreme supersaturation (DO > 1.8 * DO_sat(T)), "
            "and scores reconstructed DO percent-saturation (100 * DO / DO_sat(T)) RMSE and skill."
        ),
        compute=_compute_water_physics_diagnostic,
    )
)

__all__ = [
    "HYDRO_THERMAL_OPS",
    "HYDRO_THERMAL_SOLVER",
    "WATER_PHYSICS_DIAGNOSTIC",
    "HydroThermalCellModel",
    "validate_aquatics_terms",
    "validate_diurnal_targets",
    "validate_profile_days",
]
