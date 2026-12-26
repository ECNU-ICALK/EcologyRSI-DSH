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


def solve_projected_ridge(
    Z: np.ndarray,
    y: np.ndarray,
    alpha: float = 1.0,
    *,
    lower: np.ndarray | Sequence[float] | None = None,
    upper: np.ndarray | Sequence[float] | None = None,
    sample_weight: np.ndarray | Sequence[float] | None = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> tuple[float, np.ndarray]:
    """Solve box-constrained ridge ``min sum_i w_i (y_i - b0 - Z_i b)^2 + alpha ||b||^2`` s.t. ``lower <= b <= upper``.

    Precomputes the ``(p, p)`` Gram matrix once in vectorized NumPy and runs cyclic coordinate descent in
    ``O(p^2)`` per sweep (independent of sample count ``N``), with an instant 0-iteration fast path when
    the unconstrained ridge solution already satisfies all box bounds.
    """

    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr.reshape(-1, 1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    rows, width = Z_arr.shape
    if rows == 0 or y_arr.size != rows:
        raise ValueError(f"invalid projected ridge shapes: Z={Z_arr.shape}, y={y_arr.shape}")

    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if w.size != rows:
            raise ValueError(f"sample_weight length {w.size} != rows {rows}")
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("sample_weight has no positive finite weights")
        y_bar = float(np.sum(w * y_arr) / w_sum)
    else:
        w = None
        w_sum = float(rows)
        y_bar = float(np.mean(y_arr))

    if width == 0:
        return y_bar, np.zeros(0, dtype=np.float64)

    lo = (
        np.full(width, -np.inf, dtype=np.float64)
        if lower is None
        else np.asarray(lower, dtype=np.float64).reshape(width)
    )
    hi = (
        np.full(width, np.inf, dtype=np.float64)
        if upper is None
        else np.asarray(upper, dtype=np.float64).reshape(width)
    )
    if np.any(lo > hi):
        raise ValueError("projected ridge lower bound exceeds upper bound")

    # Profile out the unpenalized intercept exactly: b0*(beta) = y_bar - z_bar @ beta
    # so weighted (or unweighted) residual bias is zero even when Z is uncentered or w is non-uniform.
    if w is not None:
        z_bar = (w @ Z_arr) / w_sum
        Zc = Z_arr - z_bar[None, :]
        centered_y = y_arr - y_bar
        Zw = Zc * w[:, None]
        gram = Zw.T @ Zc
        rhs = Zw.T @ centered_y
    else:
        z_bar = np.mean(Z_arr, axis=0)
        Zc = Z_arr - z_bar[None, :]
        centered_y = y_arr - y_bar
        gram = Zc.T @ Zc
        rhs = Zc.T @ centered_y

    reg = max(float(alpha), 1e-12) if math.isfinite(float(alpha)) else 1.0
    diag_idx = np.arange(width)
    gram[diag_idx, diag_idx] += reg

    try:
        unconstrained = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        unconstrained = np.zeros(width, dtype=np.float64)
    beta = np.clip(unconstrained, lo, hi)

    if np.all(np.isfinite(beta)) and np.all((unconstrained >= lo) & (unconstrained <= hi)):
        b0 = float(y_bar - float(np.dot(z_bar, beta)))
        return b0, beta

    diag = np.diag(gram)
    n_iter = max(1, int(max_iter))
    tol_f = max(0.0, float(tol))
    for _ in range(n_iter):
        max_change = 0.0
        for j in range(width):
            denom = float(diag[j])
            if denom <= 0.0:
                continue
            old = float(beta[j])
            residual_j = float(rhs[j] - float(np.dot(gram[j], beta)) + denom * old)
            new = residual_j / denom
            if new < lo[j]:
                new = float(lo[j])
            elif new > hi[j]:
                new = float(hi[j])
            beta[j] = new
            diff = abs(new - old)
            if diff > max_change:
                max_change = diff
        if max_change <= tol_f:
            break

    beta = np.where(np.isfinite(beta), beta, 0.0)
    b0 = float(y_bar - float(np.dot(z_bar, beta)))
    return b0, beta


class ProjectedRidge:
    """Standardized box- and sign-constrained Ridge regression with O(p) streaming inference.

    Enforces physical monotonicity via ``signs`` (``+1`` => ``coef >= prior_min[j]``,
    ``-1`` => ``coef <= -prior_min[j]``, ``0`` => unconstrained) and/or explicit ``lower`` / ``upper``
    bounds in standardized feature space. Constant columns receive zero weight and missing features
    are causally imputed with fit-time column medians.
    """

    CONSTANT_EPS = 1e-12

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        signs: Sequence[int] | None = None,
        lower: Sequence[float] | None = None,
        upper: Sequence[float] | None = None,
        prior_min: Sequence[float] | None = None,
        max_iter: int = 200,
        tol: float = 1e-10,
    ):
        self.alpha = float(alpha)
        self.signs = tuple(int(s) for s in signs) if signs is not None else None
        self.lower = tuple(float(v) for v in lower) if lower is not None else None
        self.upper = tuple(float(v) for v in upper) if upper is not None else None
        self.prior_min = tuple(float(v) for v in prior_min) if prior_min is not None else None
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.coef: np.ndarray | None = None
        self.fill: np.ndarray | None = None
        self.active: np.ndarray | None = None
        self.intercept: float = 0.0

    def _to_2d(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    def _resolve_bounds(
        self,
        cols: int,
        *,
        signs: Sequence[int] | None,
        lower: Sequence[float] | None,
        upper: Sequence[float] | None,
        prior_min: Sequence[float] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(cols, -np.inf, dtype=np.float64)
        hi = np.full(cols, np.inf, dtype=np.float64)
        eff_lo = lower if lower is not None else self.lower
        eff_hi = upper if upper is not None else self.upper
        if eff_lo is not None:
            lo = np.maximum(lo, np.asarray(eff_lo, dtype=np.float64).reshape(cols))
        if eff_hi is not None:
            hi = np.minimum(hi, np.asarray(eff_hi, dtype=np.float64).reshape(cols))
        eff_signs = signs if signs is not None else self.signs
        eff_pm = prior_min if prior_min is not None else self.prior_min
        pm_arr = (
            np.maximum(0.0, np.asarray(eff_pm, dtype=np.float64).reshape(cols))
            if eff_pm is not None
            else np.zeros(cols, dtype=np.float64)
        )
        if eff_signs is not None:
            s_arr = np.asarray(eff_signs, dtype=np.int64).reshape(cols)
            for j in range(cols):
                if s_arr[j] > 0:
                    lo[j] = max(lo[j], float(pm_arr[j]))
                elif s_arr[j] < 0:
                    hi[j] = min(hi[j], -float(pm_arr[j]))
        return lo, hi

    def fit(
        self,
        X,
        y,
        *,
        signs: Sequence[int] | None = None,
        lower: Sequence[float] | None = None,
        upper: Sequence[float] | None = None,
        prior_min: Sequence[float] | None = None,
        sample_weight: Sequence[float] | np.ndarray | None = None,
    ) -> ProjectedRidge:
        X_arr = self._to_2d(X)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        ok = np.isfinite(y_arr)
        w_arr: np.ndarray | None = None
        if sample_weight is not None:
            w_raw = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            ok = ok & np.isfinite(w_raw) & (w_raw > 0.0)
            w_arr = w_raw[ok]
        X_arr, y_arr = X_arr[ok], y_arr[ok]
        if len(y_arr) < 2 or (self.alpha <= 0.0 and len(y_arr) < X_arr.shape[1] + 2):
            raise ValueError(f"only {len(y_arr)} finite target rows for {X_arr.shape[1]} features")
        cols = int(X_arr.shape[1])
        self.fill = np.zeros(cols, dtype=np.float64)
        X_clean = X_arr.copy()
        for j in range(cols):
            finite = np.isfinite(X_clean[:, j])
            if np.any(finite):
                self.fill[j] = float(np.median(X_clean[finite, j]))
            X_clean[~finite, j] = self.fill[j]
        if w_arr is not None:
            w_sum = float(np.sum(w_arr))
            if w_sum <= 0.0:
                raise ValueError("sample_weight has no positive finite weights")
            self.mean = (w_arr @ X_clean) / w_sum
            diff = X_clean - self.mean[None, :]
            raw_scale = np.sqrt(np.maximum((w_arr @ (diff * diff)) / w_sum, 0.0))
        else:
            self.mean = X_clean.mean(axis=0)
            raw_scale = X_clean.std(axis=0)
        self.active = raw_scale > self.CONSTANT_EPS
        self.scale = np.where(self.active, raw_scale, 1.0)
        Z = np.where(self.active, (X_clean - self.mean) / self.scale, 0.0)
        lo, hi = self._resolve_bounds(cols, signs=signs, lower=lower, upper=upper, prior_min=prior_min)
        lo = np.where(self.active, lo, 0.0)
        hi = np.where(self.active, hi, 0.0)
        b0, beta = solve_projected_ridge(
            Z,
            y_arr,
            alpha=self.alpha,
            lower=lo,
            upper=hi,
            sample_weight=w_arr,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.intercept = float(b0)
        self.coef = np.where(self.active, beta, 0.0)
        return self

    def predict(self, X) -> np.ndarray:
        if self.coef is None or self.mean is None or self.scale is None or self.fill is None or self.active is None:
            raise RuntimeError("ProjectedRidge must be fitted before predict()")
        X_arr = self._to_2d(X).copy()
        for j in range(X_arr.shape[1]):
            bad = ~np.isfinite(X_arr[:, j])
            if np.any(bad):
                X_arr[bad, j] = self.fill[j]
        Z = np.where(self.active, (X_arr - self.mean) / self.scale, 0.0)
        return self.intercept + Z @ self.coef

    def predict_one(self, x: Sequence[float] | np.ndarray) -> float:
        """O(p) single-origin scalar prediction without 2D matrix copies."""

        if self.coef is None or self.mean is None or self.scale is None or self.fill is None or self.active is None:
            raise RuntimeError("ProjectedRidge must be fitted before predict_one()")
        vec = np.asarray(x, dtype=np.float64).reshape(-1)
        clean = np.where(np.isfinite(vec), vec, self.fill)
        z = np.where(self.active, (clean - self.mean) / self.scale, 0.0)
        return float(self.intercept + float(np.dot(z, self.coef)))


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


def apply_sign_preserving_blend(
    base_pred: np.ndarray,
    aux_pred: np.ndarray,
    weight: float | np.ndarray,
    *,
    expected_sign: np.ndarray | float | None = None,
    active_mask: np.ndarray | None = None,
    reference_pred: np.ndarray | None = None,
    min_response_ratio: float = 0.5,
) -> np.ndarray:
    """Convex blend of ``base_pred`` and ``aux_pred`` with one-sided directional & response-ratio protection.

    Computes the NaN-safe convex combination::

        raw = where(isfinite(aux), (1 - w) * base + w * aux, base)

    with ``w = clip(weight, 0, 1)`` (non-finite weights default to ``0.0``). When ``expected_sign`` is
    omitted, returns ``raw`` directly.

    When ``expected_sign`` is supplied (broadcastable ``+1`` / ``-1`` / ``0`` / ``NaN`` per element),
    elements where ``isfinite(expected_sign) & (sign(expected_sign) != 0) & isfinite(base)`` (intersected
    with ``active_mask`` if provided) are guarded against directional dilution or sign inversion:

    - **Case A (``reference_pred is None`` or per-element ``~isfinite(reference_pred)``):**
      Whenever ``s * (raw - base) < 0``, clamps back to ``base`` so ``aux_pred`` can reinforce the
      expected direction but never pull against it.
    - **Case B (``reference_pred is not None`` and ``isfinite(reference_pred)``):**
      Let ``base_resp = s * (base - ref)`` and ``blend_resp = s * (raw - ref)``. Wherever
      ``base_resp >= 0`` and ``blend_resp < ratio * base_resp`` (with finite ``min_response_ratio``
      clamped to ``[0.0, 1.0]``, defaulting to ``0.5`` when non-finite), clamps to
      ``ref + s * (ratio * base_resp)`` (continuous at ``base_resp == 0.0``, where wrong-sign pulls
      clamp cleanly back to ``ref == base``). Non-finite entries of ``reference_pred`` fall back cleanly
      to Case A and never emit ``NaN``.

    Neutral-invariance precondition:
        On neutral elements (``expected_sign == 0``, non-finite ``expected_sign``, or ``active_mask == False``),
        this helper passes ``raw`` through untouched. Exact counterfactual neutrality therefore holds whenever
        ``aux_pred`` itself is control-blind or neutral-invariant on neutral elements, while active elements
        (``s != 0``) are mathematically guaranteed directional non-inversion and minimum response preservation.
    """

    base = np.asarray(base_pred, dtype=np.float64)
    aux = np.asarray(aux_pred, dtype=np.float64)
    w_in = np.asarray(weight, dtype=np.float64)
    w_fin = np.isfinite(w_in)
    w = np.where(w_fin, np.clip(np.where(w_fin, w_in, 0.0), 0.0, 1.0), 0.0)

    aux_fin = np.isfinite(aux)
    aux_safe = np.where(aux_fin, aux, 0.0)
    with np.errstate(invalid="ignore", over="ignore"):
        raw = np.where(aux_fin, (1.0 - w) * base + w * aux_safe, base)

    try:
        ratio_raw = float(min_response_ratio)
    except (TypeError, ValueError):
        ratio_raw = 0.5
    ratio = float(min(1.0, max(0.0, ratio_raw))) if math.isfinite(ratio_raw) else 0.5

    if expected_sign is None:
        return np.asarray(raw, dtype=np.float64)

    sign_in = np.asarray(expected_sign, dtype=np.float64)
    sign_fin = np.isfinite(sign_in)
    s = np.where(sign_fin, np.sign(np.where(sign_fin, sign_in, 0.0)), 0.0)
    mask = sign_fin & (s != 0.0) & np.isfinite(base)
    if active_mask is not None:
        mask = mask & np.asarray(active_mask, dtype=bool)

    if reference_pred is None:
        base_b, raw_b, s_b, mask_b = np.broadcast_arrays(base, raw, s, mask)
        base_safe = np.where(mask_b, base_b, 0.0)
        raw_safe = np.where(mask_b & np.isfinite(raw_b), raw_b, base_safe)
        case_a_clamp = mask_b & (s_b * (raw_safe - base_safe) < 0.0)
        return np.asarray(np.where(case_a_clamp, base_b, raw_b), dtype=np.float64)

    ref = np.asarray(reference_pred, dtype=np.float64)
    base_b, raw_b, s_b, mask_b, ref_b = np.broadcast_arrays(base, raw, s, mask, ref)
    ref_fin = np.isfinite(ref_b)
    ref_safe = np.where(ref_fin, ref_b, 0.0)
    base_safe = np.where(mask_b, base_b, 0.0)
    raw_safe = np.where(mask_b & np.isfinite(raw_b), raw_b, base_safe)

    base_resp = s_b * (base_safe - ref_safe)
    blend_resp = s_b * (raw_safe - ref_safe)
    floor = ref_safe + s_b * (ratio * base_resp)

    case_b_clamp = mask_b & ref_fin & (base_resp >= 0.0) & (blend_resp < ratio * base_resp)
    case_a_clamp = mask_b & (~ref_fin) & (s_b * (raw_safe - base_safe) < 0.0)
    out = np.where(case_b_clamp, floor, np.where(case_a_clamp, base_b, raw_b))
    return np.asarray(out, dtype=np.float64)


__all__ = [
    "ProjectedRidge",
    "Ridge",
    "apply_sign_preserving_blend",
    "calibrate_artifact_residuals",
    "select_skill_blend_weights",
    "solve_projected_ridge",
]
