#!/usr/bin/env python3
"""CPU external baseline suite for EcologyRSI-DSH greenhouse datasets.

Covers both built-in greenhouse datasets strictly on ``stage == "model_selection"``:
- ``agc_cucumber_2018`` (4 train + 1 holdout ``Sonoma``)
- ``agc_tomato_2019`` (4 train + 1 holdout ``IUACAAS``)

Strict zero-leakage and greenhouse domain safeguards:
1. Evaluation goes exclusively through ``benchmarks.external_baselines.core``
   (hard-enforces ``stage == "model_selection"``; never touches ``validation`` or
   ``final_test``).
2. All lag lookups use exact integer-hour timestamp arithmetic (immune to 2019
   European DST hour jumps), never blind row-offset slicing.
3. Dead-column filtering (>50% NaN or near-constant in ``fit_df``), median
   imputation, 1–99% Winsorization, and standardization are fitted STRICTLY on
   ``t < stage_start``.
4. ``humidity_deficit_setpoint`` (+19.7 sigma drift on ``IUACAAS``) and
   monotonic ``cumulative_*`` columns are hard-excluded from exogenous features.
5. Resumable CLI: writes each method's JSON atomically right after completion
   and skips already-complete ``status == "ok"`` results unless ``--force``.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

# Ensure repo root and src/ are importable whether invoked as script or module.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _candidate in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from benchmarks.external_baselines.core import (  # noqa: E402
    DEFAULT_RESULTS_DIR,
    GREENHOUSE_DATASETS,
    CausalBatch,
    evaluate_dataset,
    record_skipped_method,
)

# ---------------------------------------------------------------------------
# Greenhouse domain constants & zero-leakage preprocessing helpers
# ---------------------------------------------------------------------------

SAFE_SETPOINTS: tuple[str, ...] = (
    "heating_setpoint",
    "ventilation_setpoint",
    "ventilation_temperature_setpoint",
    "co2_setpoint",
    "lighting_setpoint",
)

# Hard-excluded exogenous columns:
# - humidity_deficit_setpoint exhibits +19.73 sigma shift on holdout IUACAAS.
EXCLUDED_EXOG: frozenset[str] = frozenset({"humidity_deficit_setpoint"})

def _index_to_hour_steps(index: pd.DatetimeIndex) -> np.ndarray:
    """Convert any pandas DatetimeIndex (pandas 2.x ns or 3.x s/us/h) into exact integer hours."""
    return index.to_numpy(dtype="datetime64[h]").astype(np.int64)


def _timestamp_to_hour_step(ts: pd.Timestamp) -> int:
    """Convert a pandas Timestamp into exact integer hours since Unix epoch (pandas 2.x & 3.x safe)."""
    return int(np.datetime64(ts.to_datetime64(), "h").astype(np.int64))


def _lookup_steps_exact(
    all_steps: np.ndarray,
    values: np.ndarray,
    query_steps: np.ndarray,
    max_allowed_steps: np.ndarray,
) -> np.ndarray:
    """Vectorized strictly causal exact-timestamp lookup on sorted ``all_steps``.

    Every element of ``query_steps`` MUST satisfy ``query_steps <= max_allowed_steps``.
    """
    if np.any(query_steps > max_allowed_steps):
        raise ValueError("Causal violation: attempted exact lookup after origin timestamp.")
    n = int(all_steps.size)
    out = np.full(query_steps.shape, np.nan, dtype=np.float64)
    if n == 0 or query_steps.size == 0:
        return out
    idx = np.searchsorted(all_steps, query_steps)
    clipped = np.clip(idx, 0, n - 1)
    valid = (idx < n) & (all_steps[clipped] == query_steps)
    out[valid] = values[clipped[valid]]
    return out


def _lookup_future_fit_labels(
    fit_steps: np.ndarray,
    fit_values: np.ndarray,
    origin_steps: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Exact-timestamp label lookup ``t + horizon`` strictly within ``fit_steps``."""
    n = int(fit_steps.size)
    out = np.full(origin_steps.shape, np.nan, dtype=np.float64)
    if n == 0 or origin_steps.size == 0:
        return out
    target_steps = origin_steps + int(horizon)
    idx = np.searchsorted(fit_steps, target_steps)
    clipped = np.clip(idx, 0, n - 1)
    valid = (idx < n) & (fit_steps[clipped] == target_steps)
    out[valid] = fit_values[clipped[valid]]
    return out


def filter_live_exog_columns(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    *,
    max_nan_frac: float = 0.5,
    min_std: float = 1e-8,
) -> list[str]:
    """Fit-window-only dead-column & safety filter for greenhouse exogenous columns.

    Drops:
    - target columns (handled explicitly),
    - ``humidity_deficit_setpoint`` (+19.7 sigma drift trap on IUACAAS),
    - ``cumulative_*`` columns (monotonic seasonal drift traps),
    - columns with >50% NaN in ``fit_df``,
    - constant / near-constant columns (std < 1e-8) in ``fit_df``.
    """
    target_set = set(targets)
    live: list[str] = []
    for col in fit_df.columns:
        if col in target_set or col in EXCLUDED_EXOG or col.startswith("cumulative_"):
            continue
        arr = fit_df[col].to_numpy(dtype=np.float64, copy=False)
        if arr.size == 0:
            continue
        if float(np.isnan(arr).mean()) > max_nan_frac:
            continue
        finite = arr[np.isfinite(arr)]
        if finite.size < 10 or float(np.std(finite)) < min_std:
            continue
        live.append(str(col))
    return live


def _causal_impute_1d_window(seq: np.ndarray, fallback: float) -> np.ndarray:
    """Impute NaNs strictly inside a single past lookback window ``[t-L+1 .. t]``."""
    out = np.asarray(seq, dtype=np.float64).copy()
    if np.all(np.isfinite(out)):
        return out
    fin = np.flatnonzero(np.isfinite(out))
    if fin.size == 0:
        out[:] = fallback
        return out
    first_val = float(out[fin[0]])
    for i in range(out.size):
        if not np.isfinite(out[i]):
            out[i] = out[i - 1] if i > 0 and np.isfinite(out[i - 1]) else first_val
    return out


def _causal_impute_2d_windows(windows: np.ndarray, fallback: float) -> np.ndarray:
    """Vectorized causal imputation across shape ``(N, L)`` strictly within each row."""
    out = np.asarray(windows, dtype=np.float64).copy()
    if out.size == 0 or np.all(np.isfinite(out)):
        return out
    n, length = out.shape
    for i in range(n):
        if not np.all(np.isfinite(out[i])):
            out[i] = _causal_impute_1d_window(out[i], fallback)
    return out


class FitOnlyPreprocessor:
    """Median imputation + 1–99% Winsorization + optional standardization fitted strictly on fit data."""

    def __init__(self, *, standardize: bool = True, winsorize: bool = True) -> None:
        self.standardize = standardize
        self.winsorize = winsorize
        self.medians_: np.ndarray | None = None
        self.lo_: np.ndarray | None = None
        self.hi_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(x, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        self.medians_ = med
        imp = np.where(np.isfinite(x), x, med)
        if self.winsorize:
            self.lo_ = np.percentile(imp, 1.0, axis=0)
            self.hi_ = np.percentile(imp, 99.0, axis=0)
            win = np.clip(imp, self.lo_, self.hi_)
        else:
            win = imp
        if self.standardize:
            self.mean_ = win.mean(axis=0)
            sd = win.std(axis=0)
            self.std_ = np.where(sd > 1e-8, sd, 1.0)
            return (win - self.mean_) / self.std_
        return win

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None
        x = np.asarray(x, dtype=np.float64)
        imp = np.where(np.isfinite(x), x, self.medians_)
        if self.winsorize:
            assert self.lo_ is not None and self.hi_ is not None
            imp = np.clip(imp, self.lo_, self.hi_)
        if self.standardize:
            assert self.mean_ is not None and self.std_ is not None
            return (imp - self.mean_) / self.std_
        return imp


class _FitCausalSource:
    """Thin exact-timestamp causal view over ``fit_df`` matching ``CausalBatch`` methods."""

    def __init__(self, fit_df: pd.DataFrame, origin_indices: np.ndarray) -> None:
        self._steps = _index_to_hour_steps(fit_df.index)
        self._origin_pos = np.asarray(origin_indices, dtype=np.int64)
        self.origin_steps = self._steps[self._origin_pos]
        self._values = {
            col: fit_df[col].to_numpy(dtype=np.float64, copy=False)
            for col in fit_df.columns
        }
        self.n_origins = int(self._origin_pos.size)

    def lag(self, column: str, k: int) -> np.ndarray:
        if k < 0:
            raise ValueError(f"Causal violation: lag k={k} < 0")
        return _lookup_steps_exact(
            self._steps,
            self._values[column],
            self.origin_steps - int(k),
            self.origin_steps,
        )

    def current(self, column: str) -> np.ndarray:
        return self.lag(column, 0)

    def window_matrix(self, columns: Sequence[str], lookback: int) -> np.ndarray:
        lb = int(lookback)
        out = np.full((self.n_origins, lb, len(columns)), np.nan, dtype=np.float64)
        offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        query = self.origin_steps[:, None] - offsets[None, :]
        n_total = int(self._steps.size)
        if n_total == 0 or self.n_origins == 0:
            return out
        idx = np.searchsorted(self._steps, query)
        clipped = np.clip(idx, 0, n_total - 1)
        valid = (idx < n_total) & (self._steps[clipped] == query) & (clipped <= self._origin_pos[:, None])
        rows, wpos = np.nonzero(valid)
        for ci, col in enumerate(columns):
            arr = self._values[col]
            out[rows, wpos, ci] = arr[clipped[rows, wpos]]
        return out


def _diurnal_anchor_vec(
    src: CausalBatch | _FitCausalSource,
    target: str,
    horizon: int,
    fallback_median: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 2-day diurnal profile anchor using exact timestamps ``t+h-24`` and ``t+h-48``.

    For greenhouse horizons ``h in {1, 6, 24}``, ``24 - h >= 0`` and ``48 - h >= 24``,
    so every read is strictly ``<= t``.
    """
    if horizon > 24:
        raise ValueError(f"Diurnal anchor requires horizon <= 24, got {horizon}")
    y0 = src.lag(target, 0)
    v1 = src.lag(target, 24 - horizon)
    v2 = src.lag(target, 48 - horizon)
    both = np.isfinite(v1) & np.isfinite(v2)
    only1 = np.isfinite(v1) & ~np.isfinite(v2)
    only2 = ~np.isfinite(v1) & np.isfinite(v2)
    anchor = np.where(
        both,
        0.5 * (v1 + v2),
        np.where(only1, v1, np.where(only2, v2, np.where(np.isfinite(y0), y0, fallback_median))),
    )
    return anchor, v1, v2, y0


def _rolling_stats_vec(
    src: CausalBatch | _FitCausalSource,
    col: str,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling mean and std over ``[t - window + 1 .. t]``."""
    mat = src.window_matrix([col], lookback=window)[:, :, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(mat, axis=1)
        std = np.nanstd(mat, axis=1)
    return mean, std


# ---------------------------------------------------------------------------
# 1. Online_EW4d_Diurnal (R3_online — strictly causal streaming)
# ---------------------------------------------------------------------------


class OnlineEW4dDiurnalPredictor:
    """20-line exponentially weighted 4-day diurnal profile + no-intercept AR anomaly (R3_online).

    Strictly causal:
    - During ``fit(fit_df)``: scans ``fit_df`` sequentially updating a 24-hour EWMA
      profile ``P[hod]`` with ``alpha = 0.25`` (4-day time constant), recording
      pre-update innovation anomalies ``a(t) = y(t) - P_pre[hod]`` and fitting a
      no-intercept ridge AR(2-diff) model ``[a(t), a(t) - a(t-1)] -> y(t+h) - P_t[hod(t+h)]``
      strictly on ``t + h < stage_start``.
    - During ``model_selection``: ``forecast_step(ts, row)`` updates ``P[hod(t)]``
      using ONLY ``y(t)`` (never future values) and forecasts ``P[hod(t+h)] + phi @ feat``.
    """

    def __init__(self, spec: dict[str, Any], *, alpha: float = 0.25, ridge_lambda: float = 1.0) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)
        self.profiles_: dict[str, np.ndarray] = {}
        self.phis_: dict[str, list[np.ndarray]] = {}
        self.prev_anom_: dict[str, float] = {}
        self.last_valid_: dict[str, float] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(steps.size)
        step_to_i = {int(t): i for i, t in enumerate(steps)}

        for tname in self.targets:
            y_arr = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            prof = np.full(24, np.nan, dtype=np.float64)
            prof_at_h = np.full((n_fit, len(self.horizons)), np.nan, dtype=np.float64)
            anom = np.full(n_fit, np.nan, dtype=np.float64)
            anom_prev = np.full(n_fit, np.nan, dtype=np.float64)

            prev_a = float("nan")
            last_y = float(np.nanmedian(y_arr)) if np.any(np.isfinite(y_arr)) else 0.0
            for i in range(n_fit):
                t = int(steps[i])
                hod = t % 24
                y = float(y_arr[i])
                if math.isfinite(y):
                    if math.isfinite(prof[hod]):
                        a = y - prof[hod]
                        prof[hod] = (1.0 - self.alpha) * prof[hod] + self.alpha * y
                    else:
                        a = 0.0
                        prof[hod] = y
                    last_y = y
                else:
                    a = float("nan")
                anom[i] = a
                anom_prev[i] = prev_a
                for hi, h in enumerate(self.horizons):
                    prof_at_h[i, hi] = prof[(t + h) % 24]
                prev_a = a

            phis: list[np.ndarray] = []
            for hi, h in enumerate(self.horizons):
                x_rows: list[list[float]] = []
                y_rows: list[float] = []
                for i in range(48, n_fit):
                    j = step_to_i.get(int(steps[i]) + h)
                    if j is None:
                        continue
                    y_fut = float(y_arr[j])
                    p_fut = float(prof_at_h[i, hi])
                    a0 = float(anom[i])
                    if math.isfinite(y_fut) and math.isfinite(p_fut) and math.isfinite(a0):
                        a1 = float(anom_prev[i]) if math.isfinite(anom_prev[i]) else a0
                        x_rows.append([a0, a0 - a1])
                        y_rows.append(y_fut - p_fut)
                if len(x_rows) >= 10:
                    xm = np.asarray(x_rows, dtype=np.float64)
                    yv = np.asarray(y_rows, dtype=np.float64)
                    gram = xm.T @ xm + self.ridge_lambda * np.eye(xm.shape[1])
                    w = np.linalg.solve(gram, xm.T @ yv)
                else:
                    w = np.zeros(2, dtype=np.float64)
                phis.append(w)

            self.profiles_[tname] = prof
            self.phis_[tname] = phis
            self.prev_anom_[tname] = prev_a if math.isfinite(prev_a) else 0.0
            self.last_valid_[tname] = last_y

    def forecast_step(self, ts: pd.Timestamp, row: Mapping[str, float]) -> dict[str, list[float]]:
        t_hour = _timestamp_to_hour_step(ts)
        hod = t_hour % 24
        out: dict[str, list[float]] = {}
        for tname in self.targets:
            prof = self.profiles_[tname]
            y = float(row.get(tname, float("nan")))
            if math.isfinite(y):
                if math.isfinite(prof[hod]):
                    a = y - prof[hod]
                    prof[hod] = (1.0 - self.alpha) * prof[hod] + self.alpha * y
                else:
                    a = 0.0
                    prof[hod] = y
                self.last_valid_[tname] = y
            else:
                a = 0.0
            prev_a = self.prev_anom_[tname]
            feat = np.array([a, a - prev_a], dtype=np.float64)
            preds: list[float] = []
            for hi, h in enumerate(self.horizons):
                p_fut = float(prof[(t_hour + h) % 24])
                if not math.isfinite(p_fut):
                    p_fut = self.last_valid_[tname]
                preds.append(p_fut + float(self.phis_[tname][hi] @ feat))
            self.prev_anom_[tname] = a
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 2. Safe Drift-Robust Linear & Decomposition Baselines (R2_static)
# ---------------------------------------------------------------------------


def _build_anomaly_ridge_features(
    src: CausalBatch | _FitCausalSource,
    target: str,
    horizon: int,
    safe_setpoints: Sequence[str],
    fallback_median: float,
) -> tuple[np.ndarray, np.ndarray]:
    anchor, v1, v2, y0 = _diurnal_anchor_vec(src, target, horizon, fallback_median)
    y1 = src.lag(target, 1)
    y2 = src.lag(target, 2)
    y24 = src.lag(target, 24)
    m6, _ = _rolling_stats_vec(src, target, 6)
    hod_fut = (src.origin_steps + int(horizon)) % 24
    ang1 = 2.0 * np.pi * hod_fut / 24.0
    ang2 = 4.0 * np.pi * hod_fut / 24.0

    cols = [
        y0 - anchor,
        y0 - y1,
        y1 - y2,
        y0 - y24,
        v1 - v2,
        y0 - m6,
        np.sin(ang1),
        np.cos(ang1),
        np.sin(ang2),
        np.cos(ang2),
    ]
    for sp in safe_setpoints:
        sp_fut_yest = src.lag(sp, 24 - horizon)
        sp_yest = src.lag(sp, 24)
        cols.append(sp_fut_yest - sp_yest)
        if (target == "air_temperature" and sp == "heating_setpoint") or (
            target == "co2_concentration" and sp == "co2_setpoint"
        ):
            cols.append(src.lag(sp, 0) - y0)
    return anchor, np.column_stack(cols)


def _build_dhr_features(
    src: CausalBatch | _FitCausalSource,
    target: str,
    horizon: int,
    fallback_median: float,
) -> tuple[np.ndarray, np.ndarray]:
    anchor, v1, v2, y0 = _diurnal_anchor_vec(src, target, horizon, fallback_median)
    cols = [y0 - anchor]
    for k in (1, 2, 3, 6, 12, 24, 48):
        cols.append(y0 - src.lag(target, k))
    cols.append(v1 - v2)
    hod_fut = (src.origin_steps + int(horizon)) % 24
    for k in (1, 2, 3, 4):
        ang = 2.0 * np.pi * k * hod_fut / 24.0
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    return anchor, np.column_stack(cols)


def _build_dlinear_proxy_features(
    src: CausalBatch | _FitCausalSource,
    target: str,
    fallback_median: float,
    lookback: int = 48,
    kernel: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    win = src.window_matrix([target], lookback=lookback)[:, :, 0]
    win = _causal_impute_2d_windows(win, fallback_median)
    base = win[:, -1].copy()
    seq_rel = win - base[:, None]
    pad = kernel // 2
    padded = np.pad(seq_rel, ((0, 0), (pad, pad)), mode="edge")
    cs = np.concatenate([np.zeros((seq_rel.shape[0], 1)), np.cumsum(padded, axis=1)], axis=1)
    trend = (cs[:, kernel:] - cs[:, :-kernel]) / float(kernel)
    seasonal = seq_rel - trend
    return base, np.hstack([trend, seasonal])


class AnomalyLinearPredictor:
    """Unified R2_static wrapper for ``Anomaly-Ridge``, ``DHR_TargetOnly``, and ``DLinear_Proxy``."""

    def __init__(self, spec: dict[str, Any], *, variant: str, alpha: float = 10.0) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.variant = variant
        self.alpha = float(alpha)
        self.safe_setpoints_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor] = {}
        self.models_: dict[tuple[str, int], Ridge] = {}

    def _extract(
        self,
        src: CausalBatch | _FitCausalSource,
        target: str,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        med = self.target_medians_[target]
        if self.variant == "Anomaly-Ridge":
            return _build_anomaly_ridge_features(src, target, horizon, self.safe_setpoints_, med)
        if self.variant == "DHR_TargetOnly":
            return _build_dhr_features(src, target, horizon, med)
        if self.variant == "DLinear_Proxy":
            return _build_dlinear_proxy_features(src, target, med, lookback=48, kernel=25)
        raise ValueError(f"Unknown linear variant {self.variant!r}")

    def fit(self, fit_df: pd.DataFrame) -> None:
        live_exog = set(filter_live_exog_columns(fit_df, self.targets))
        self.safe_setpoints_ = [c for c in SAFE_SETPOINTS if c in live_exog]
        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        origin_idx = np.arange(min(48, n_fit), n_fit, dtype=np.int64)
        src = _FitCausalSource(fit_df, origin_idx)

        for tname in self.targets:
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(fit_steps, y_full, src.origin_steps, h)
                anchor, x_raw = self._extract(src, tname, h)
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
                x_tr = prep.fit_transform(x_raw[ok])
                r_tr = y_fut[ok] - anchor[ok]
                model = Ridge(alpha=self.alpha)
                model.fit(x_tr, r_tr)
                self.preprocessors_[(tname, h)] = prep
                self.models_[(tname, h)] = model

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = self._extract(batch, tname, h)
                x_te = self.preprocessors_[(tname, h)].transform(x_raw)
                r_hat = self.models_[(tname, h)].predict(x_te)
                preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 3. GBDTs & Tree Ensembles on Diurnal-Anomaly Residuals (R2_static)
# ---------------------------------------------------------------------------


def build_anomaly_tree_features(
    src: CausalBatch | _FitCausalSource,
    target: str,
    horizon: int,
    targets: Sequence[str],
    live_exog: Sequence[str],
    fallback_median: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared strictly causal diurnal-anomaly feature matrix for GBDTs, ExtraTrees, and TabM."""
    anchor, v1, v2, y0 = _diurnal_anchor_vec(src, target, horizon, fallback_median)
    cols: list[np.ndarray] = [y0 - anchor, v1 - v2]
    for k in (1, 2, 3, 6, 12, 24):
        cols.append(y0 - src.lag(target, k))
    m6, _ = _rolling_stats_vec(src, target, 6)
    m24, s24 = _rolling_stats_vec(src, target, 24)
    cols.extend([y0 - m6, y0 - m24, s24])

    # Cross-target short/daily deltas (level-preserving)
    for ot in targets:
        if ot == target:
            continue
        o0 = src.lag(ot, 0)
        cols.append(o0 - src.lag(ot, 1))
        cols.append(o0 - src.lag(ot, 24))

    # Target clock-hour harmonics
    hod_fut = (src.origin_steps + int(horizon)) % 24
    for k in (1, 2):
        ang = 2.0 * np.pi * k * hod_fut / 24.0
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))

    # Live safe exogenous columns (dead-column filtered + humidity_deficit_setpoint excluded).
    # Keep strictly stationary / level-preserving exogenous features (deltas, safe setpoint steps,
    # and same-unit setpoint gaps) — drop raw drifting exogenous levels e0 that shift across seasons!
    for col in live_exog:
        e0 = src.lag(col, 0)
        e1 = src.lag(col, 1)
        e24 = src.lag(col, 24)
        cols.append(e0 - e1)
        cols.append(e0 - e24)
        if col in SAFE_SETPOINTS:
            cols.append(src.lag(col, 24 - horizon) - e24)
            if (target == "air_temperature" and col == "heating_setpoint") or (
                target == "co2_concentration" and col == "co2_setpoint"
            ):
                cols.append(e0 - y0)

    return anchor, np.column_stack(cols)


def temporal_train_val_split(
    origin_steps: np.ndarray,
    *,
    val_fraction: float = 0.18,
    embargo_hours: int = 24,
    min_val: int = 24,
    min_train: int = 32,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Strict temporal train/val split inside ``fit_df`` separated by ``embargo_hours``.

    Returns ``(train_idx, val_idx)`` (positions into ``origin_steps``), or ``None`` if
    the fit window is too short to carve out an embargoed validation block.
    """
    n = int(origin_steps.size)
    if n < min_train + min_val + 8:
        return None
    val_start = max(min_train, n - max(min_val, int(round(val_fraction * n))))
    val_first_step = int(origin_steps[val_start])
    tr_mask = origin_steps <= (val_first_step - int(embargo_hours))
    tr_idx = np.flatnonzero(tr_mask)
    va_idx = np.arange(val_start, n, dtype=np.int64)
    if tr_idx.size < min_train or va_idx.size < min_val:
        return None
    return tr_idx, va_idx


class AnomalyTreePredictor:
    """R2_static diurnal-anomaly residual predictor for LightGBM, CatBoost, XGBoost, and ExtraTrees."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        kind: str,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.kind = kind
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.native_nan = kind in ("LightGBM_Anomaly", "CatBoost_Anomaly", "XGBoost_Anomaly")
        self.live_exog_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor] = {}
        self.models_: dict[tuple[str, int], Any] = {}

    def _make_estimator(self, *, use_early_stopping: bool = False) -> Any:
        if self.kind == "ExtraTrees_Anomaly":
            return ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=8,
                max_features=0.7,
                random_state=self.seed,
                n_jobs=self.n_jobs,
            )
        if self.kind == "LightGBM_Anomaly":
            import lightgbm as lgb  # type: ignore[import-not-found]

            return lgb.LGBMRegressor(
                n_estimators=400 if use_early_stopping else 120,
                learning_rate=0.03,
                max_depth=3,
                num_leaves=7,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=10.0,
                random_state=self.seed,
                n_jobs=self.n_jobs,
                verbosity=-1,
            )
        if self.kind == "CatBoost_Anomaly":
            from catboost import CatBoostRegressor  # type: ignore[import-not-found]

            return CatBoostRegressor(
                iterations=500 if use_early_stopping else 180,
                depth=4,
                learning_rate=0.03,
                l2_leaf_reg=10.0,
                nan_mode="Min",
                random_seed=self.seed,
                thread_count=max(1, self.n_jobs) if self.n_jobs > 0 else -1,
                verbose=False,
                allow_writing_files=False,
            )
        if self.kind == "XGBoost_Anomaly":
            import xgboost as xgb  # type: ignore[import-not-found]

            kw: dict[str, Any] = {}
            if use_early_stopping:
                kw["early_stopping_rounds"] = 25
            return xgb.XGBRegressor(
                n_estimators=400 if use_early_stopping else 120,
                max_depth=3,
                learning_rate=0.03,
                min_child_weight=20,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=10.0,
                tree_method="hist",
                random_state=self.seed,
                n_jobs=self.n_jobs,
                verbosity=0,
                **kw,
            )
        raise ValueError(f"Unknown tree kind {self.kind!r}")

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        origin_idx = np.arange(min(48, n_fit), n_fit, dtype=np.int64)
        src = _FitCausalSource(fit_df, origin_idx)

        for tname in self.targets:
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(fit_steps, y_full, src.origin_steps, h)
                anchor, x_raw = build_anomaly_tree_features(
                    src, tname, h, self.targets, self.live_exog_, self.target_medians_[tname]
                )
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                ok_steps = src.origin_steps[ok]
                r_all = y_fut[ok] - anchor[ok]
                if self.native_nan:
                    x_all = x_raw[ok]
                else:
                    prep = FitOnlyPreprocessor(standardize=False, winsorize=True)
                    x_all = prep.fit_transform(x_raw[ok])
                    self.preprocessors_[(tname, h)] = prep

                # For GBDTs, use a strict 24h-embargo temporal validation split inside fit_df
                # for early stopping so boosting does not overfit noisy 6h/24h residuals.
                split = (
                    temporal_train_val_split(ok_steps, val_fraction=0.18, embargo_hours=24)
                    if self.native_nan
                    else None
                )
                est = self._make_estimator(use_early_stopping=(split is not None))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if split is not None:
                        tr_idx, va_idx = split
                        x_tr, r_tr = x_all[tr_idx], r_all[tr_idx]
                        x_va, r_va = x_all[va_idx], r_all[va_idx]
                        if self.kind == "LightGBM_Anomaly":
                            import lightgbm as lgb  # type: ignore[import-not-found]

                            est.fit(
                                x_tr,
                                r_tr,
                                eval_set=[(x_va, r_va)],
                                callbacks=[lgb.early_stopping(25, verbose=False)],
                            )
                        elif self.kind == "CatBoost_Anomaly":
                            est.fit(
                                x_tr,
                                r_tr,
                                eval_set=(x_va, r_va),
                                early_stopping_rounds=25,
                                use_best_model=True,
                            )
                        elif self.kind == "XGBoost_Anomaly":
                            est.fit(x_tr, r_tr, eval_set=[(x_va, r_va)], verbose=False)
                        else:
                            est.fit(x_all, r_all)
                    else:
                        est.fit(x_all, r_all)
                self.models_[(tname, h)] = est

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = build_anomaly_tree_features(
                    batch, tname, h, self.targets, self.live_exog_, self.target_medians_[tname]
                )
                x_te = x_raw if self.native_nan else self.preprocessors_[(tname, h)].transform(x_raw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r_hat = np.asarray(self.models_[(tname, h)].predict(x_te), dtype=np.float64)
                preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 4. Statistical Forecasting: StatsForecast MSTL + AutoETS (R2_static)
# ---------------------------------------------------------------------------


class StatsForecastMSTLETSPredictor:
    """Nixtla StatsForecast ``MSTL(24) + AutoETS`` over strictly causal sliding windows.

    At every eligible ``model_selection`` origin ``t``, passes ONLY the exact
    causal past window ``[t - lookback + 1 .. t]`` (default 168h = 7 diurnal cycles)
    as an independent series ID to ``StatsForecast.forecast(h=max_horizon)``.
    Zero future rows are ever exposed.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        lookback: int = 168,
        n_jobs: int = -1,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.lookback = int(lookback)
        self.n_jobs = int(n_jobs)
        self.target_medians_: dict[str, float] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        from statsforecast import StatsForecast  # type: ignore[import-not-found]
        from statsforecast.models import AutoETS, MSTL, SeasonalNaive  # type: ignore[import-not-found]

        n_origins = batch.n_origins
        lb = self.lookback
        # Synthetic hourly grid ending at uniform anchor per origin (each origin is independent).
        base_ds = pd.date_range("2000-01-01", periods=lb, freq="h")
        out: dict[str, np.ndarray] = {}

        for tname in self.targets:
            med = self.target_medians_[tname]
            win = batch.window_matrix([tname], lookback=lb)[:, :, 0]
            win = _causal_impute_2d_windows(win, med)

            # Build long DataFrame with one unique_id per causal origin window.
            uid = np.repeat(np.arange(n_origins, dtype=np.int64), lb)
            ds = np.tile(base_ds.to_numpy(), n_origins)
            y = win.reshape(-1)
            df_long = pd.DataFrame({"unique_id": uid, "ds": ds, "y": y})

            model = MSTL(
                season_length=24,
                trend_forecaster=AutoETS(season_length=1, model="ZZN"),
                alias="MSTL_ETS",
            )
            sf = StatsForecast(
                models=[model],
                freq="h",
                n_jobs=self.n_jobs,
                fallback_model=SeasonalNaive(season_length=24, alias="SeasonalNaive_fb"),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = sf.forecast(df=df_long, h=self.max_h)
            if "unique_id" not in fc.columns:
                fc = fc.reset_index()
            fc = fc.sort_values(["unique_id", "ds"], kind="mergesort")
            vals = fc["MSTL_ETS"].to_numpy(dtype=np.float64).reshape(n_origins, self.max_h)

            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = vals[:, h - 1]
                fb = win[:, -(24 - h) - 1] if (h < 24 and lb >= 24) else win[:, -1]
                preds[:, hi] = np.where(np.isfinite(col), col, fb)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 5. Optional AutoML: AutoGluon_TimeSeries (R2_static, gated by --include-automl)
# ---------------------------------------------------------------------------


class AutoGluonTimeSeriesPredictor:
    """Zero-leakage R2_static wrapper around ``autogluon.timeseries.TimeSeriesPredictor``.

    Fits ONCE strictly on ``fit_df`` (``t < stage_start``) and predicts all
    ``model_selection`` origins in a single batched ``TimeSeriesDataFrame``
    containing ONLY strictly causal ``[t - lookback + 1 .. t]`` windows.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        lookback: int = 168,
        time_limit_per_target: int = 40,
        presets: str = "fast_training",
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.lookback = int(lookback)
        self.time_limit = int(time_limit_per_target)
        self.presets = presets
        self.target_medians_: dict[str, float] = {}
        self.predictors_: dict[str, Any] = {}
        self._tmpdirs: list[tempfile.TemporaryDirectory[str]] = []

    def fit(self, fit_df: pd.DataFrame) -> None:
        from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor  # type: ignore[import-not-found]

        fit_steps = _index_to_hour_steps(fit_df.index)
        # Reindex onto a dense exact-hour grid strictly inside [fit_steps[0], fit_steps[-1]] (DST-safe).
        n_dense = int(fit_steps[-1] - fit_steps[0]) + 1
        offsets = (fit_steps - fit_steps[0]).astype(np.int64)
        reg_ds = pd.date_range("2000-01-01", periods=n_dense, freq="h")

        for tname in self.targets:
            raw = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = raw[np.isfinite(raw)]
            med = float(np.median(fin)) if fin.size else 0.0
            self.target_medians_[tname] = med
            dense_y = np.full(n_dense, np.nan, dtype=np.float64)
            dense_y[offsets] = raw
            y = _causal_impute_1d_window(dense_y, med)

            train_pdf = pd.DataFrame({"item_id": "train_series", "timestamp": reg_ds, "target": y})
            train_tsdf = TimeSeriesDataFrame.from_data_frame(
                train_pdf, id_column="item_id", timestamp_column="timestamp"
            )
            tmp = tempfile.TemporaryDirectory(prefix=f"ag_ts_{tname}_")
            self._tmpdirs.append(tmp)
            predictor = TimeSeriesPredictor(
                prediction_length=self.max_h,
                freq="h",
                target="target",
                eval_metric="RMSE",
                path=tmp.name,
                verbosity=0,
            )
            predictor.fit(
                train_data=train_tsdf,
                presets=self.presets,
                time_limit=self.time_limit,
                enable_ensemble=True,
            )
            self.predictors_[tname] = predictor

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        from autogluon.timeseries import TimeSeriesDataFrame  # type: ignore[import-not-found]

        n_origins = batch.n_origins
        lb = self.lookback
        base_ds = pd.date_range("2000-01-01", periods=lb, freq="h")
        out: dict[str, np.ndarray] = {}

        try:
            for tname in self.targets:
                med = self.target_medians_[tname]
                win = batch.window_matrix([tname], lookback=lb)[:, :, 0]
                win = _causal_impute_2d_windows(win, med)

                uid = np.repeat(np.arange(n_origins, dtype=np.int64), lb)
                ds = np.tile(base_ds.to_numpy(), n_origins)
                pdf = pd.DataFrame({"item_id": uid, "timestamp": ds, "target": win.reshape(-1)})
                tsdf = TimeSeriesDataFrame.from_data_frame(
                    pdf, id_column="item_id", timestamp_column="timestamp"
                )
                fc = self.predictors_[tname].predict(tsdf)
                fc_df = fc.reset_index().sort_values(["item_id", "timestamp"], kind="mergesort")
                mean_col = "mean" if "mean" in fc_df.columns else "0.5"
                vals = fc_df[mean_col].to_numpy(dtype=np.float64).reshape(n_origins, self.max_h)

                preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
                fallback = win[:, -1]
                for hi, h in enumerate(self.horizons):
                    col = vals[:, h - 1]
                    preds[:, hi] = np.where(np.isfinite(col), col, fallback)
                out[tname] = preds
        finally:
            for tmp in self._tmpdirs:
                tmp.cleanup()
            self._tmpdirs.clear()
        return out


# ---------------------------------------------------------------------------
# Method registry & dependency probes
# ---------------------------------------------------------------------------


def _pkg_available(module_name: str) -> tuple[bool, str]:
    try:
        __import__(module_name)
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


DEFAULT_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "recipe_seed_eq",
    "expert_equal_history",
    "Online_EW4d_Diurnal",
    "Anomaly-Ridge",
    "DHR_TargetOnly",
    "DLinear_Proxy",
    "ExtraTrees_Anomaly",
    "LightGBM_Anomaly",
    "CatBoost_Anomaly",
    "XGBoost_Anomaly",
    "StatsForecast_MSTL_ETS",
)

ALL_CPU_METHODS: tuple[str, ...] = DEFAULT_CPU_METHODS + ("AutoGluon_TimeSeries",)


def _method_spec(
    method: str,
    *,
    seed: int,
    n_jobs: int,
    automl_time_limit: int,
) -> tuple[str, Callable[[dict[str, Any]], Any] | str, str | None, dict[str, Any]]:
    """Return ``(regime, make_predictor_or_builtin, optional_pkg_name, extra_meta)``."""
    if method == "naive":
        return "R1_cal_fit", "naive", None, {"family": "builtin"}
    if method == "recipe_seed_eq":
        return "R2_static", "recipe_seed_eq", None, {"family": "builtin"}
    if method == "expert_equal_history":
        return "R2_static", "expert_equal_history", None, {"family": "builtin"}
    if method == "Online_EW4d_Diurnal":
        return (
            "R3_online",
            lambda spec: OnlineEW4dDiurnalPredictor(spec, alpha=0.25, ridge_lambda=1.0),
            None,
            {"family": "online_statistical", "alpha": 0.25, "ridge_lambda": 1.0},
        )
    if method == "Anomaly-Ridge":
        return (
            "R2_static",
            lambda spec: AnomalyLinearPredictor(spec, variant="Anomaly-Ridge", alpha=10.0),
            None,
            {"family": "linear_anomaly", "alpha": 10.0, "excluded_exog": sorted(EXCLUDED_EXOG)},
        )
    if method == "DHR_TargetOnly":
        return (
            "R2_static",
            lambda spec: AnomalyLinearPredictor(spec, variant="DHR_TargetOnly", alpha=10.0),
            None,
            {"family": "statistical_linear", "alpha": 10.0},
        )
    if method == "DLinear_Proxy":
        return (
            "R2_static",
            lambda spec: AnomalyLinearPredictor(spec, variant="DLinear_Proxy", alpha=50.0),
            None,
            {"family": "decomposition_linear", "alpha": 50.0, "lookback": 48, "kernel": 25},
        )
    if method == "ExtraTrees_Anomaly":
        return (
            "R2_static",
            lambda spec: AnomalyTreePredictor(spec, kind="ExtraTrees_Anomaly", seed=seed, n_jobs=n_jobs),
            None,
            {"family": "tree_ensemble", "native_nan": False, "winsorize": "1-99%", "stationary_exog_only": True},
        )
    if method == "LightGBM_Anomaly":
        return (
            "R2_static",
            lambda spec: AnomalyTreePredictor(spec, kind="LightGBM_Anomaly", seed=seed, n_jobs=n_jobs),
            "lightgbm",
            {"family": "gbdt", "native_nan": True, "temporal_early_stopping": True, "stationary_exog_only": True},
        )
    if method == "CatBoost_Anomaly":
        return (
            "R2_static",
            lambda spec: AnomalyTreePredictor(spec, kind="CatBoost_Anomaly", seed=seed, n_jobs=n_jobs),
            "catboost",
            {"family": "gbdt", "native_nan": True, "temporal_early_stopping": True, "stationary_exog_only": True},
        )
    if method == "XGBoost_Anomaly":
        return (
            "R2_static",
            lambda spec: AnomalyTreePredictor(spec, kind="XGBoost_Anomaly", seed=seed, n_jobs=n_jobs),
            "xgboost",
            {"family": "gbdt", "native_nan": True, "temporal_early_stopping": True, "stationary_exog_only": True},
        )
    if method == "StatsForecast_MSTL_ETS":
        sf_jobs = n_jobs if n_jobs > 0 else max(1, min(os.cpu_count() or 1, 4))
        return (
            "R2_static",
            lambda spec: StatsForecastMSTLETSPredictor(spec, lookback=168, n_jobs=sf_jobs),
            "statsforecast",
            {"family": "statistical_forecasting", "lookback": 168, "model": "MSTL(24)+AutoETS(ZZN)"},
        )
    if method == "AutoGluon_TimeSeries":
        return (
            "R2_static",
            lambda spec: AutoGluonTimeSeriesPredictor(
                spec, lookback=168, time_limit_per_target=automl_time_limit, presets="fast_training"
            ),
            "autogluon.timeseries",
            {"family": "automl", "lookback": 168, "time_limit_per_target": automl_time_limit},
        )
    raise ValueError(f"Unknown greenhouse CPU method {method!r}; choices: {', '.join(ALL_CPU_METHODS)}")


def _parse_csv_or_list(items: Sequence[str] | None) -> list[str]:
    if not items:
        return []
    out: list[str] = []
    for item in items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _fmt_score(val: float | None) -> str:
    return f"{val:+.4f}" if isinstance(val, (int, float)) and math.isfinite(val) else "   N/A"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-leakage CPU external baselines on EcologyRSI-DSH greenhouse datasets (model_selection)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(GREENHOUSE_DATASETS),
        help=f"Greenhouse datasets to run (comma or space separated). Default: {','.join(GREENHOUSE_DATASETS)}",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of methods to run (comma or space separated). Default: all standard CPU methods.",
    )
    parser.add_argument(
        "--include-automl",
        action="store_true",
        help="Include optional AutoGluon_TimeSeries (gracefully skipped if not installed).",
    )
    parser.add_argument(
        "--automl-time-limit",
        type=int,
        default=40,
        help="Per-target AutoGluon fit time limit in seconds (default: 40).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Output directory for result JSONs (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to ECOGYM_DATA_ROOT containing greenhouse/agc_* folders.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute methods even if complete JSON exists.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="CPU threads for tree/statistical models (default: 1; use 2 or -1 on Colab).",
    )
    parser.add_argument("--list-methods", action="store_true", help="List available CPU methods and exit.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        for m in ALL_CPU_METHODS:
            print(m)
        return 0

    datasets = _parse_csv_or_list(args.datasets)
    for ds in datasets:
        if ds not in GREENHOUSE_DATASETS:
            parser.error(f"Unknown greenhouse dataset {ds!r}; expected subset of {GREENHOUSE_DATASETS}")

    if args.methods:
        methods = _parse_csv_or_list(args.methods)
        for m in methods:
            if m not in ALL_CPU_METHODS:
                parser.error(f"Unknown method {m!r}; available: {', '.join(ALL_CPU_METHODS)}")
    else:
        methods = list(DEFAULT_CPU_METHODS)
        if args.include_automl and "AutoGluon_TimeSeries" not in methods:
            methods.append("AutoGluon_TimeSeries")

    print(
        f"[greenhouse-cpu] datasets={datasets} | methods={len(methods)} | "
        f"results_dir={args.results_dir} | data_root={args.data_root or 'auto'} | n_jobs={args.n_jobs}",
        flush=True,
    )

    had_error = False
    for ds in datasets:
        print(f"\n=== Dataset: {ds} (stage=model_selection) ===", flush=True)
        for method in methods:
            regime, make_pred, opt_pkg, extra_meta = _method_spec(
                method,
                seed=args.seed,
                n_jobs=args.n_jobs,
                automl_time_limit=args.automl_time_limit,
            )
            if opt_pkg is not None:
                ok_pkg, err_pkg = _pkg_available(opt_pkg)
                if not ok_pkg:
                    reason = f"Optional package {opt_pkg!r} unavailable ({err_pkg})"
                    print(f"  [SKIP] {method:24s} ({regime}) -> {reason}", flush=True)
                    record_skipped_method(
                        ds,
                        method=method,
                        regime=regime,
                        reason=reason,
                        hardware="cpu",
                        results_dir=args.results_dir,
                        extra_meta=extra_meta,
                    )
                    continue

            payload = evaluate_dataset(
                ds,
                make_pred,
                method=method,
                regime=regime,
                hardware="cpu",
                results_dir=args.results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=args.seed,
                catch_errors=True,
                extra_meta=extra_meta,
            )
            status = payload.get("status", "unknown")
            if status != "ok":
                had_error = True
            h_all = (payload.get("horizon_means") or {}).get("all") or {}
            h_str = "/".join(_fmt_score(h_all.get(str(h))).strip() for h in (1, 6, 24))
            print(
                f"  [{status.upper():7s}] {method:24s} ({regime:9s}) | "
                f"train={_fmt_score(payload.get('train_mean'))} "
                f"holdout={_fmt_score(payload.get('holdout_mean'))} "
                f"all={_fmt_score(payload.get('all_mean'))} | "
                f"1/6/24h={h_str} | cov={payload.get('coverage_min', 0.0):.3f} | "
                f"{payload.get('wall_seconds', 0.0):.2f}s",
                flush=True,
            )
            if payload.get("error"):
                print(f"           error: {payload['error'][:300]}", flush=True)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
