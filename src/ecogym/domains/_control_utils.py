"""Shared projected-ridge, safe view readers, validators, and residual cell helpers for domain control experts."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..protocol.baselines import baseline_values
from ..protocol.views import LeakageError, Origins
from ..solvers.base import SolverContext, SolverError
from ..solvers.ridge import Standardizer
from ..task.spec import Cell, TaskSpec


def projected_ridge(
    standardized: np.ndarray,
    response: np.ndarray,
    alpha: float,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> tuple[float, np.ndarray]:
    """Solve ``min ||r - b0 - Z b||^2 + alpha ||b||^2`` s.t. ``lower <= b <= upper`` via coordinate descent."""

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


def safe_past(origins: Origins, ctx: SolverContext, column: str, k: int) -> np.ndarray:
    """Read admissible past exogenous column or target lag; NaN if unavailable."""

    if column in ctx.task.target_names:
        return origins.past(column, k)
    if column not in origins.columns:
        return np.full(origins.size, np.nan, dtype=np.float64)
    try:
        return ctx.exogenous(origins, column, k)
    except (KeyError, SolverError, LeakageError):
        return np.full(origins.size, np.nan, dtype=np.float64)


def safe_future(origins: Origins, column: str, h: int) -> np.ndarray:
    """Read known-future column at horizon ``h >= 1``; NaN if unavailable or masked."""

    try:
        return origins.future_known(column, h)
    except (KeyError, LeakageError):
        return np.full(origins.size, np.nan, dtype=np.float64)


def coverage_and_std(values: np.ndarray) -> tuple[float, float]:
    if values.size == 0:
        return 0.0, 0.0
    fin = values[np.isfinite(values)]
    cov = float(fin.size) / float(values.size)
    if fin.size < 2:
        return cov, 0.0
    return cov, float(np.std(fin))


def clamp_delta(delta: np.ndarray, clamp: float | None) -> np.ndarray:
    if clamp is not None:
        delta = np.clip(delta, -clamp, clamp)
    return np.where(np.isfinite(delta), delta, 0.0)


def cum_future_sum(
    origins: Origins,
    column: str,
    horizon: int,
    *,
    min_finite_frac: float = 0.5,
) -> np.ndarray:
    """Finite-normalized cumulative sum of ``future_known(column, k)`` for ``k = 1..horizon``.

    Resilient to isolated single-step NaNs inside multi-step windows by rescaling the finite
    mean across ``horizon`` steps whenever at least ``ceil(min_finite_frac * horizon)`` steps
    are finite; returns NaN across stage barriers or when coverage falls below threshold.
    """

    acc = np.zeros(origins.size, dtype=np.float64)
    count = np.zeros(origins.size, dtype=np.int64)
    for k in range(1, horizon + 1):
        vals = safe_future(origins, column, k)
        fin = np.isfinite(vals)
        acc = np.where(fin, acc + vals, acc)
        count += fin
    min_count = max(1, math.ceil(float(min_finite_frac) * float(horizon)))
    ok = count >= min_count
    safe_cnt = np.where(ok, count, 1).astype(np.float64)
    return np.where(ok, (acc / safe_cnt) * float(horizon), np.nan)


def weighted_future_recency(
    origins: Origins,
    column: str,
    horizon: int,
    *,
    min_finite_frac: float = 0.5,
) -> np.ndarray:
    """Timing-weighted ``sum_{k=1..h} (k / h) * future_known(column, k)`` with finite normalization."""

    acc = np.zeros(origins.size, dtype=np.float64)
    w_fin = np.zeros(origins.size, dtype=np.float64)
    count = np.zeros(origins.size, dtype=np.int64)
    inv_h = 1.0 / float(horizon)
    total_w = 0.0
    for k in range(1, horizon + 1):
        w = float(k) * inv_h
        total_w += w
        vals = safe_future(origins, column, k)
        fin = np.isfinite(vals)
        acc = np.where(fin, acc + w * vals, acc)
        w_fin = np.where(fin, w_fin + w, w_fin)
        count += fin
    min_count = max(1, math.ceil(float(min_finite_frac) * float(horizon)))
    ok = (count >= min_count) & (w_fin > 0.0)
    safe_w = np.where(ok, w_fin, 1.0)
    return np.where(ok, acc * (total_w / safe_w), np.nan)


def mean_future(
    origins: Origins,
    column: str,
    horizon: int,
    *,
    min_finite_frac: float = 0.5,
) -> np.ndarray:
    """Finite-step mean of ``future_known(column, k)`` over ``k = 1..horizon``."""

    acc = np.zeros(origins.size, dtype=np.float64)
    count = np.zeros(origins.size, dtype=np.int64)
    for k in range(1, horizon + 1):
        vals = safe_future(origins, column, k)
        fin = np.isfinite(vals)
        acc = np.where(fin, acc + vals, acc)
        count += fin
    min_count = max(1, math.ceil(float(min_finite_frac) * float(horizon)))
    ok = count >= min_count
    safe_cnt = np.where(ok, count, 1).astype(np.float64)
    return np.where(ok, acc / safe_cnt, np.nan)


def validate_str(value: Any, _task: TaskSpec, *, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SolverError(f"{field} must be a string")
    return value.strip()


def validate_col_list(value: Any, _task: TaskSpec, *, field: str) -> list[str]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        raise SolverError(f"{field} must be a list of non-empty column names")
    return list(dict.fromkeys(value))


def validate_target_map(value: Any, task: TaskSpec, *, field: str) -> dict[str, str]:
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


def validate_term_specs(
    value: Any,
    task: TaskSpec,
    *,
    ops: Mapping[str, tuple[str, ...]],
    optional_fields: frozenset[str],
    string_fields: tuple[str, ...],
    dedup_fields: tuple[str, ...],
    allow_lag: bool = False,
    allow_reference: bool = False,
    strip_strings: bool = False,
    desc: str = "mechanism terms",
) -> dict[str, list[dict[str, Any]]]:
    """Validate per-target declarative control mechanism term lists."""

    if not isinstance(value, Mapping):
        raise SolverError(f"terms must map target names to lists of {desc}")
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
            if not isinstance(raw, Mapping) or raw.get("op") not in ops:
                raise SolverError(f"{where}.op must be one of {sorted(ops)}")
            op = str(raw["op"])
            req = ops[op]
            allowed = {"op", *req, *optional_fields}
            missing = [f for f in req if f not in raw]
            extra = sorted(set(raw) - allowed)
            if missing or extra:
                raise SolverError(f"{where} ({op}): missing={missing}, unexpected={extra}")
            term: dict[str, Any] = {"op": op}
            for sfield in string_fields:
                if sfield in req or (sfield in raw and raw[sfield] is not None):
                    val = raw.get(sfield)
                    if not isinstance(val, str) or not (val.strip() if strip_strings else val):
                        raise SolverError(f"{where}.{sfield} must be a non-empty string")
                    term[sfield] = val.strip() if strip_strings else val
            if allow_reference and "reference" in req:
                ref = raw["reference"]
                if isinstance(ref, bool) or not isinstance(ref, (int, float)) or not math.isfinite(float(ref)):
                    raise SolverError(f"{where}.reference must be a finite number")
                term["reference"] = float(ref)
            if allow_lag and "lag" in raw and raw["lag"] is not None:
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
            key = (op, *(term.get(f) for f in dedup_fields))
            if key in seen:
                raise SolverError(f"{where}: duplicate term {key}")
            seen.add(key)
            normalized.append(term)
        result[target] = normalized
    return result


def predict_residual_cell(
    origins: Origins,
    ctx: SolverContext,
    cell: Cell,
    *,
    status: str,
    scale: float,
    design_fn: Callable[[], np.ndarray],
    standardizer: Standardizer | None,
    intercept: float,
    coefficients: np.ndarray | None,
    lo: float | None = None,
    hi: float | None = None,
    non_negative_clip: bool = False,
    z_clip: float | None = None,
    absent_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Shared baseline + scaled standardized linear residual prediction with optional zero-gating and clipping."""

    anchor = baseline_values(origins, ctx.task, ctx.baselines)[cell.key]
    out = np.where(absent_mask, 0.0, anchor) if absent_mask is not None else anchor.copy()
    if status == "fitted" and standardizer is not None and coefficients is not None and scale != 0.0:
        design = design_fn()
        ok = np.all(np.isfinite(design), axis=1) & np.isfinite(anchor)
        if absent_mask is not None:
            ok = ok & (~absent_mask)
        if ok.any():
            z = standardizer.transform(design[ok])
            if z_clip is not None and z_clip > 0.0:
                z = np.clip(z, -z_clip, z_clip)
            out[ok] = anchor[ok] + scale * (intercept + z @ coefficients)
    if non_negative_clip:
        eff_lo = 0.0 if lo is None else max(0.0, float(lo))
        eff_hi = np.inf if hi is None else float(hi)
        clipped = np.where(np.isfinite(out), np.clip(out, eff_lo, eff_hi), out)
        out = np.where(absent_mask, 0.0, clipped) if absent_mask is not None else clipped
    return out


def describe_residual_cell(
    *,
    status: str,
    rows: int,
    scale: float,
    names: tuple[str, ...],
    intercept: float,
    coefficients: np.ndarray | None,
    audit: dict[str, Any] | None,
) -> dict[str, Any]:
    """Shared cell-model ``describe()`` dictionary builder."""

    body: dict[str, Any] = {
        "status": status,
        "rows": rows,
        "scale": scale,
        "features": list(names),
    }
    if status == "fitted" and coefficients is not None:
        body["intercept"] = intercept
        body["coefficients"] = dict(zip(names, coefficients.tolist(), strict=True))
    if audit:
        body["audit"] = audit
    return body
