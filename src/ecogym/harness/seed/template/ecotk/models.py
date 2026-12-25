"""Pure-NumPy forecasting, skill-aligned blending, and probe-safe residual calibration helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

_SKILL_EPS = 1e-12


class Ridge:
    """Ridge on standardized features; the intercept is not penalized.

    Constant or near-constant columns (std <= 1e-12) receive zero weight instead of amplifying floating-point
    rounding noise, and missing feature entries are imputed with the fit-time column median so sparse exogenous
    columns do not wipe out training rows or emit NaN forecasts.
    """

    CONSTANT_EPS = 1e-12

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.mean = self.scale = self.coef = self.fill = self.active = None
        self.intercept = 0.0

    def _to_2d(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    def fit(self, X, y):
        X = self._to_2d(X)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(y)
        X, y = X[ok], y[ok]
        if len(y) < 2 or (self.alpha <= 0.0 and len(y) < X.shape[1] + 2):
            raise ValueError(f"only {len(y)} finite target rows for {X.shape[1]} features")
        cols = X.shape[1]
        self.fill = np.zeros(cols, dtype=float)
        X_clean = X.copy()
        for j in range(cols):
            finite = np.isfinite(X_clean[:, j])
            if np.any(finite):
                self.fill[j] = float(np.median(X_clean[finite, j]))
            X_clean[~finite, j] = self.fill[j]
        self.mean = X_clean.mean(axis=0)
        raw_scale = X_clean.std(axis=0)
        self.active = raw_scale > self.CONSTANT_EPS
        self.scale = np.where(self.active, raw_scale, 1.0)
        Z = np.where(self.active, (X_clean - self.mean) / self.scale, 0.0)
        self.intercept = float(y.mean())
        gram = Z.T @ Z + max(self.alpha, 1e-12) * np.eye(cols)
        self.coef = np.linalg.solve(gram, Z.T @ (y - self.intercept))
        self.coef = np.where(self.active, self.coef, 0.0)
        return self

    def predict(self, X):
        X = self._to_2d(X).copy()
        for j in range(X.shape[1]):
            bad = ~np.isfinite(X[:, j])
            if np.any(bad):
                X[bad, j] = self.fill[j]
        Z = np.where(self.active, (X - self.mean) / self.scale, 0.0)
        return self.intercept + Z @ self.coef


def _flatten_cell_map(raw: Mapping) -> dict[tuple[str, int], np.ndarray]:
    """Normalize ``{(target, horizon): 1D array}`` or ``{target: {horizon: 1D array}}``."""

    if not isinstance(raw, Mapping):
        raise TypeError(f"expected mapping of (target, horizon) -> array, got {type(raw).__name__}")
    out: dict[tuple[str, int], np.ndarray] = {}
    for key, val in raw.items():
        if isinstance(key, tuple) and len(key) == 2:
            out[(str(key[0]), int(key[1]))] = np.asarray(val, dtype=np.float64).reshape(-1)
        elif isinstance(val, Mapping):
            t_name = str(key)
            for h_key, arr in val.items():
                out[(t_name, int(h_key))] = np.asarray(arr, dtype=np.float64).reshape(-1)
        else:
            raise ValueError(
                f"expected (target, horizon) tuple key or nested target->{{horizon: array}} mapping, got {key!r}"
            )
    return out


def _ecogym_skill(method_rmse: float, base_rmse: float) -> float:
    """Exact EcoGym per-cell skill: ``(rmse_base - rmse) / max(rmse, rmse_base)``."""

    if not math.isfinite(base_rmse):
        return 0.0
    if not math.isfinite(method_rmse):
        return -1.0
    denom = max(method_rmse, base_rmse)
    if denom <= _SKILL_EPS:
        return 0.0
    val = (base_rmse - method_rmse) / denom
    return float(max(-1.0, min(1.0, val)))


def select_skill_blend_weights(
    y_true: Mapping,
    base_pred: Mapping,
    art_pred: Mapping,
    baseline_pred: Mapping,
    *,
    grid: Sequence[float] = (0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5),
    l2_penalty: float = 0.02,
    min_gain: float = 0.002,
) -> dict[tuple[str, int], float]:
    """Select per-``(target, horizon)`` convex blend weights aligned to EcoGym's exact skill metric.

    For each cell ``(target, horizon)``, masks strictly to jointly finite entries across
    ``(y_true, base_pred, art_pred, baseline_pred)`` and picks ``w in grid`` maximizing::

        skill((1 - w) * base_pred + w * art_pred, baseline_pred) - l2_penalty * (w ** 2)

    where ``skill(rmse, rmse_base) = (rmse_base - rmse) / max(rmse, rmse_base)`` is strictly
    scale-invariant across heterogeneous target units. Returns ``0.0`` when the best penalized
    skill gain over ``w = 0.0`` is smaller than ``min_gain`` or fewer than 2 finite samples exist.
    """

    l2_val = float(l2_penalty)
    if not math.isfinite(l2_val) or l2_val < 0.0:
        raise ValueError(f"l2_penalty must be a finite non-negative float, got {l2_penalty!r}")
    min_g = float(min_gain)
    if not math.isfinite(min_g):
        raise ValueError(f"min_gain must be finite, got {min_gain!r}")

    y_map = _flatten_cell_map(y_true)
    b_map = _flatten_cell_map(base_pred)
    a_map = _flatten_cell_map(art_pred)
    bl_map = _flatten_cell_map(baseline_pred)

    clean_grid = [float(w) for w in grid if math.isfinite(float(w)) and 0.0 <= float(w) <= 1.0]
    weights: dict[tuple[str, int], float] = {}
    for cell in sorted(y_map):
        if cell not in b_map or cell not in a_map or cell not in bl_map:
            weights[cell] = 0.0
            continue
        y = y_map[cell]
        b = b_map[cell]
        a = a_map[cell]
        bl = bl_map[cell]
        if not (y.size == b.size == a.size == bl.size):
            raise ValueError(
                f"array length mismatch for cell {cell!r}: "
                f"y={y.size}, base={b.size}, art={a.size}, baseline={bl.size}"
            )
        fin = np.isfinite(y) & np.isfinite(b) & np.isfinite(a) & np.isfinite(bl)
        if int(np.sum(fin)) < 2:
            weights[cell] = 0.0
            continue
        yv = y[fin]
        bv = b[fin]
        av = a[fin]
        blv = bl[fin]

        rmse_bl = float(np.sqrt(np.mean((yv - blv) ** 2)))
        if not math.isfinite(rmse_bl) or rmse_bl <= _SKILL_EPS:
            weights[cell] = 0.0
            continue
        rmse_0 = float(np.sqrt(np.mean((yv - bv) ** 2)))
        skill_0 = _ecogym_skill(rmse_0, rmse_bl)

        best_w = 0.0
        best_obj = skill_0
        for w in clean_grid:
            if w == 0.0:
                continue
            pred_w = (1.0 - w) * bv + w * av
            rmse_w = float(np.sqrt(np.mean((yv - pred_w) ** 2)))
            obj_w = _ecogym_skill(rmse_w, rmse_bl) - l2_val * (w * w)
            if obj_w > best_obj + 1e-12:
                best_obj = obj_w
                best_w = w
        if best_w > 0.0 and (best_obj - skill_0) < min_g - 1e-12:
            best_w = 0.0
        weights[cell] = float(best_w)
    return weights


def calibrate_artifact_residuals(
    y_true: Mapping,
    art_pred: Mapping,
    baseline_pred: Mapping,
    *,
    alpha: float = 10.0,
    scale_min: float = 0.25,
    scale_max: float = 1.50,
) -> dict[tuple[str, int], tuple[float, float]]:
    """Causal per-``(target, horizon)`` residual recalibration with guaranteed probe-sign invariance.

    Fits an affine residual map ``r_cal = scale * r_art + shift`` where ``r_art = art_pred - baseline_pred``
    and ``r_y = y_true - baseline_pred`` over jointly finite entries, shrinking ``(scale, shift)`` toward
    identity ``(1.0, 0.0)`` with prior pseudo-count ``alpha``. Clamps ``scale`` strictly to
    ``[scale_min, scale_max]`` with ``scale_min > 0`` (so counterfactual action-probe signs of
    ``baseline_pred + scale * (art_pred - baseline_pred) + shift`` are mathematically invariant) and
    refits ``shift = sum(r_y - scale * r_art) / (n + alpha)`` at the clamped scale.
    """

    alpha_val = float(alpha)
    s_min = float(scale_min)
    s_max = float(scale_max)
    if not math.isfinite(alpha_val) or alpha_val < 0.0:
        raise ValueError(f"alpha must be a finite non-negative float, got {alpha!r}")
    if not math.isfinite(s_min) or s_min <= 0.0:
        raise ValueError(f"scale_min must be strictly positive (> 0), got {scale_min!r}")
    if not math.isfinite(s_max) or s_max < s_min:
        raise ValueError(f"scale_max ({scale_max!r}) must be finite and >= scale_min ({scale_min!r})")

    y_map = _flatten_cell_map(y_true)
    a_map = _flatten_cell_map(art_pred)
    bl_map = _flatten_cell_map(baseline_pred)

    identity_scale = float(min(s_max, max(s_min, 1.0)))
    calibrated: dict[tuple[str, int], tuple[float, float]] = {}
    for cell in sorted(y_map):
        if cell not in a_map or cell not in bl_map:
            calibrated[cell] = (identity_scale, 0.0)
            continue
        y = y_map[cell]
        a = a_map[cell]
        bl = bl_map[cell]
        if not (y.size == a.size == bl.size):
            raise ValueError(
                f"array length mismatch for cell {cell!r}: y={y.size}, art={a.size}, baseline={bl.size}"
            )
        fin = np.isfinite(y) & np.isfinite(a) & np.isfinite(bl)
        n = int(np.sum(fin))
        if n == 0:
            calibrated[cell] = (identity_scale, 0.0)
            continue
        r_y = y[fin] - bl[fin]
        r_art = a[fin] - bl[fin]
        s2 = float(np.mean(r_art * r_art))
        if not math.isfinite(s2) or s2 <= 1e-24:
            raw_scale = 1.0
        else:
            # Normalize by RMS(r_art) so alpha acts as an exact unit-free pseudo-sample count
            # (reduces identically to sum((a*r_art + b - r_y)^2) + alpha*((a-1)^2 + b^2) at RMS=1).
            rms = math.sqrt(s2)
            x_n = r_art / rms
            z_n = r_y / rms
            sum_x = float(np.sum(x_n))
            sum_z = float(np.sum(z_n))
            sum_xz = float(np.sum(x_n * z_n))
            diag = float(n) + alpha_val
            det = diag * diag - sum_x * sum_x
            raw_scale = (diag * (sum_xz + alpha_val) - sum_x * sum_z) / det if det > 1e-18 else 1.0
            if not math.isfinite(raw_scale):
                raw_scale = 1.0
        scale = float(min(s_max, max(s_min, raw_scale)))
        denom = float(n) + alpha_val
        shift = float(np.sum(r_y - scale * r_art) / denom) if denom > 0.0 else 0.0
        if not math.isfinite(shift):
            shift = 0.0
        calibrated[cell] = (scale, shift)
    return calibrated


__all__ = ["Ridge", "calibrate_artifact_residuals", "select_skill_blend_weights"]
