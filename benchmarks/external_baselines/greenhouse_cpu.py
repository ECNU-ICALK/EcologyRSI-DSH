#!/usr/bin/env python3
"""CPU external baseline suite for EcologyRSI-DSH greenhouse datasets (v2.1-Final).

Covers both built-in greenhouse datasets strictly on ``stage == "model_selection"``:
- ``agc_cucumber_2018`` (4 train + 1 holdout ``Sonoma``)
- ``agc_tomato_2019`` (4 train + 1 holdout ``IUACAAS``)

Four-Track taxonomy implemented here:
- ``builtin``: ``naive``, ``recipe_seed``, ``recipe_seed_eq``, ``expert``, ``expert_equal_history``
- ``track2_r2_scratch`` (``R2_static``, fit once strictly on ``t < stage_start``):
  ``EWMA_Diurnal_StaticAR`` (frozen-weight AR + deterministic causal 4d EWMA filter),
  ``Anomaly-Ridge``, ``DHR_TargetOnly``, ``DLinear_Proxy``,
  ``StatsForecast_MSTL_ARIMA``, ``ExtraTrees_Anomaly``,
  ``LightGBM_Anomaly``, ``XGBoost_Anomaly``, ``CatBoost_Anomaly``,
  and optional ``AutoGluon_TimeSeries``.
- ``track3_r3_online`` (``R3_online``, strictly causal ``causal_stream/2`` online refit):
  ``Online_EW4d_AdaptiveAR`` (72h exp-weighted AR refit),
  ``Online_EWMA_Anomaly_Ridge`` (24h exp-weighted Ridge refit),
  and ``Online_ExtraTrees_Refit`` (168h weekly refit, ``--mode full``).

Strict zero-leakage and greenhouse domain safeguards:
1. Evaluation goes exclusively through ``benchmarks.external_baselines.core``
   (hard-enforces ``stage == "model_selection"``; never touches ``validation`` or
   ``final_test``).
2. All lag lookups use exact integer-hour Unix timestamp arithmetic (immune to
   2019 European DST hour jumps and consistent across ``fit_df`` and ``CausalBatch``).
3. Exogenous filtering uses ``core.select_safe_exog_columns`` strictly on
   ``fit_df`` (drops sparse, near-constant, monotonic, and daily-resetting sawtooth
   cumulative columns automatically without hardcoding any holdout column names).
4. Shared causal 4-day EWMA diurnal anchor + same-hour innovation anomaly
   ``a(t) = y(t) - P_pre[hod(t)]`` + exact ``t - 1`` diff ``da(t)`` is purely a
   deterministic causal filter (zero future reads, zero parameter updates during test).
5. GBDT early stopping enforces strict ``horizon + 24h`` temporal embargo inside
   ``fit_df`` and refits on 100% of ``fit_df`` at the scaled optimal tree count.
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
    DEFAULT_PROBE_SAMPLE_SIZE,
    DEFAULT_RESULTS_DIR,
    GREENHOUSE_DATASETS,
    GREENHOUSE_DATASETS_V2,
    TRACK_BUILTIN,
    TRACK_R2_SCRATCH,
    TRACK_R3_ONLINE,
    VALID_PROTOCOLS,
    CausalBatch,
    compute_causal_ewma_diurnal,
    dataset_tasks,
    datasets_for_protocol,
    default_results_dir,
    evaluate_dataset,
    index_to_unix_steps,
    is_v2_protocol,
    record_skipped_method,
    select_safe_exog_columns,
    task_episode,
)

# ---------------------------------------------------------------------------
# Greenhouse domain constants & zero-leakage preprocessing helpers
# ---------------------------------------------------------------------------

# Standard greenhouse control setpoints (domain-generic physical actuators).
SAFE_SETPOINTS: tuple[str, ...] = (
    "heating_setpoint",
    "ventilation_setpoint",
    "ventilation_temperature_setpoint",
    "co2_setpoint",
    "co2_setpoint_effective",
    "lighting_setpoint",
)

EWMA_DIURNAL_ALPHA: float = 0.25


def _index_to_hour_steps(index: pd.DatetimeIndex) -> np.ndarray:
    """Convert any pandas DatetimeIndex (pandas 2.x or 3.x) into exact Unix integer hours."""
    return index_to_unix_steps(index, step="1h")


def _timestamp_to_hour_step(ts: pd.Timestamp) -> int:
    """Convert a pandas Timestamp into exact integer hours since Unix epoch."""
    return int(np.datetime64(ts.to_datetime64(), "h").astype(np.int64))


def _lookup_steps_exact(
    all_steps: np.ndarray,
    values: np.ndarray,
    query_steps: np.ndarray,
    max_allowed_steps: np.ndarray,
) -> np.ndarray:
    """Vectorized strictly causal exact-timestamp lookup on sorted ``all_steps``."""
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
    """Strictly ``fit_df``-only domain-general exogenous column filter.

    Delegates to ``core.select_safe_exog_columns`` to drop sparse (>50% NaN),
    near-constant, monotonic, and daily-resetting sawtooth cumulative columns
    without hardcoding any holdout column names.
    """
    target_set = set(targets)
    candidates = [str(col) for col in fit_df.columns if col not in target_set]
    kept, _dropped = select_safe_exog_columns(
        fit_df,
        candidates,
        min_finite_frac=max(0.05, 1.0 - float(max_nan_frac)),
        min_std=float(min_std),
    )
    return kept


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
    n, _length = out.shape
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


class _SharedScalePreprocessor:
    """Fit-only pooled Winsorization + single shared scalar standardization (for DLinear)."""

    def __init__(self, scale: float) -> None:
        self.scale = max(float(scale), 1e-6)
        self.lo_: float = -np.inf
        self.hi_: float = np.inf

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        if fin.size >= 20:
            self.lo_ = float(np.percentile(fin, 0.5))
            self.hi_ = float(np.percentile(fin, 99.5))
        else:
            self.lo_, self.hi_ = -1e6, 1e6
        imp = np.where(np.isfinite(arr), arr, 0.0)
        return np.clip(imp, self.lo_, self.hi_) / self.scale

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        imp = np.where(np.isfinite(arr), arr, 0.0)
        return np.clip(imp, self.lo_, self.hi_) / self.scale


class _BufferCausalSource:
    """Fast array-backed exact-timestamp causal view matching ``CausalBatch`` methods."""

    def __init__(
        self,
        steps: np.ndarray,
        values: np.ndarray,
        col_index: Mapping[str, int],
        origin_indices: np.ndarray,
        *,
        ewma_store: Mapping[str, tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]] | None = None,
        future_tensor: np.ndarray | None = None,
        future_columns: Sequence[str] = (),
        future_pairings: Mapping[str, str] | None = None,
    ) -> None:
        self._steps = np.asarray(steps, dtype=np.int64)
        self._values = np.asarray(values, dtype=np.float64)
        self._col_index = col_index
        self._origin_pos = np.asarray(origin_indices, dtype=np.int64)
        self.origin_steps = self._steps[self._origin_pos]
        self.origin_unix_steps = self.origin_steps
        self.n_origins = int(self._origin_pos.size)
        self._ewma_store = ewma_store
        self._ewma_cache: dict[
            tuple[str, float, tuple[int, ...], float], tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]
        ] = {}
        self.future_columns: tuple[str, ...] = tuple(str(c) for c in future_columns)
        self._fut_col_index: dict[str, int] = {c: i for i, c in enumerate(self.future_columns)}
        self.future_pairings: dict[str, str] = dict(future_pairings or {})
        self._future_tensor: np.ndarray | None = (
            np.asarray(future_tensor, dtype=np.float64)
            if (future_tensor is not None and self.future_columns)
            else None
        )
        self.has_known_future: bool = bool(self._future_tensor is not None and self.future_columns)
        self.max_horizon: int = int(self._future_tensor.shape[1]) if self._future_tensor is not None else 0

    def has_column(self, column: str) -> bool:
        return column in self._col_index

    def future_known(self, column: str, h: int) -> np.ndarray:
        if self._future_tensor is None or column not in self._fut_col_index:
            raise KeyError(f"Unknown known-future column {column!r}")
        if int(h) < 1 or int(h) > self.max_horizon:
            raise ValueError(f"Horizon {h} out of range [1, {self.max_horizon}]")
        ci = self._fut_col_index[column]
        return self._future_tensor[self._origin_pos, int(h) - 1, ci].copy()

    def future_trajectory(
        self,
        columns: Sequence[str] | None = None,
        max_h: int | None = None,
    ) -> np.ndarray:
        cols = self.future_columns if columns is None else tuple(columns)
        h_eff = self.max_horizon if max_h is None else int(max_h)
        if self._future_tensor is None or not cols:
            return np.full((self.n_origins, max(h_eff, 0), len(cols)), np.nan, dtype=np.float64)
        idx = [self._fut_col_index[c] for c in cols]
        return self._future_tensor[self._origin_pos, :h_eff, :][:, :, idx].copy()

    def lag(self, column: str, k: int) -> np.ndarray:
        if k < 0:
            raise ValueError(f"Causal violation: lag k={k} < 0")
        ci = self._col_index[column]
        return _lookup_steps_exact(
            self._steps,
            self._values[:, ci],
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
            arr = self._values[:, self._col_index[col]]
            out[rows, wpos, ci] = arr[clipped[rows, wpos]]
        return out

    def causal_ewma_diurnal(
        self,
        column: str,
        horizons: Sequence[int],
        *,
        alpha: float = EWMA_DIURNAL_ALPHA,
        fallback_median: float = 0.0,
    ) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
        """Strictly causal 24-hour EWMA diurnal anchor + same-hour innovation ``(a, da)``."""
        h_tuple = tuple(sorted({int(h) for h in horizons}))
        if self._ewma_store is not None and column in self._ewma_store and abs(float(alpha) - EWMA_DIURNAL_ALPHA) < 1e-9:
            anc_map, a_arr, da_arr = self._ewma_store[column]
            if all(h in anc_map for h in h_tuple):
                pos = self._origin_pos
                return (
                    {h: anc_map[h][pos].copy() for h in h_tuple},
                    a_arr[pos].copy(),
                    da_arr[pos].copy(),
                )

        key = (column, round(float(alpha), 8), h_tuple, round(float(fallback_median), 8))
        cached = self._ewma_cache.get(key)
        if cached is None:
            ci = self._col_index[column]
            anc_all, anom_all, da_all = compute_causal_ewma_diurnal(
                self._steps,
                self._values[:, ci],
                h_tuple,
                alpha=alpha,
                fallback_median=fallback_median,
            )
            pos = self._origin_pos
            cached = (
                {h: anc_all[h][pos].copy() for h in h_tuple},
                anom_all[pos].copy(),
                da_all[pos].copy(),
            )
            self._ewma_cache[key] = cached
        return (
            {h: cached[0][h].copy() for h in h_tuple},
            cached[1].copy(),
            cached[2].copy(),
        )


class _FitCausalSource(_BufferCausalSource):
    """Thin exact-timestamp causal view over ``fit_df`` (and optional ``fit_future``) matching ``CausalBatch``."""

    def __init__(
        self,
        fit_df: pd.DataFrame,
        origin_indices: np.ndarray,
        *,
        future_dict: Mapping[str, np.ndarray] | None = None,
        future_pairings: Mapping[str, str] | None = None,
    ) -> None:
        steps = _index_to_hour_steps(fit_df.index)
        col_index = {str(col): i for i, col in enumerate(fit_df.columns)}
        values = fit_df.to_numpy(dtype=np.float64, copy=False)
        fcols: tuple[str, ...] = ()
        ftensor: np.ndarray | None = None
        if future_dict:
            fcols = tuple(sorted(str(k) for k in future_dict))
            arrays = [np.asarray(future_dict[c], dtype=np.float64) for c in fcols]
            if arrays and arrays[0].ndim == 2 and arrays[0].shape[0] == len(fit_df):
                ftensor = np.stack(arrays, axis=-1)
        super().__init__(
            steps,
            values,
            col_index,
            origin_indices,
            future_tensor=ftensor,
            future_columns=fcols,
            future_pairings=future_pairings,
        )


def _src_unix_steps(src: CausalBatch | _BufferCausalSource) -> np.ndarray:
    """Return consistent Unix hour steps across ``CausalBatch`` and ``_FitCausalSource``."""
    unix = getattr(src, "origin_unix_steps", None)
    return unix if unix is not None else src.origin_steps


def _ewma_anchor_and_innovation(
    src: CausalBatch | _BufferCausalSource,
    target: str,
    horizon: int,
    fallback_median: float,
    *,
    all_horizons: Sequence[int] | None = None,
    alpha: float = EWMA_DIURNAL_ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ewma_anchor, a0, da, v1, v2, y0)`` using strictly causal 4-day EWMA diurnal filter."""
    hs = tuple(all_horizons) if all_horizons is not None else (int(horizon),)
    anc_map, a0, da = src.causal_ewma_diurnal(
        target, hs, alpha=alpha, fallback_median=fallback_median
    )
    anchor = anc_map[int(horizon)]
    y0 = src.lag(target, 0)
    v1 = src.lag(target, 24 - int(horizon)) if int(horizon) <= 24 else y0
    v2 = src.lag(target, 48 - int(horizon)) if int(horizon) <= 48 else y0
    return anchor, a0, da, v1, v2, y0


def _rolling_stats_vec(
    src: CausalBatch | _BufferCausalSource,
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
# 1. EWMA_Diurnal_StaticAR (Track II / R2_static — frozen-AR + causal EWMA)
# ---------------------------------------------------------------------------


class EWMADiurnalStaticARPredictor:
    """Frozen-weight 2-param no-intercept AR anomaly + deterministic 4d EWMA diurnal profile (``R2_static``).

    Reclassified honestly into Track II (``R2_static``): the 24-hour EWMA profile
    ``P[hod]`` is a purely deterministic causal recursive filter over ``<= t`` with
    fixed decay ``alpha = 0.25``, while all learned AR coefficients ``phi`` are
    fitted ONCE on ``fit_df`` (``t < stage_start``) and remain 100% frozen during
    ``model_selection``.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        alpha: float = EWMA_DIURNAL_ALPHA,
        ridge_lambda: float = 1.0,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)
        self.target_medians_: dict[str, float] = {}
        self.phis_: dict[str, list[np.ndarray]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(steps.size)
        for tname in self.targets:
            y_arr = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = y_arr[np.isfinite(y_arr)]
            med = float(np.median(fin)) if fin.size else 0.0
            self.target_medians_[tname] = med
            anc_map, a_arr, da_arr = compute_causal_ewma_diurnal(
                steps, y_arr, self.horizons, alpha=self.alpha, fallback_median=med
            )
            phis: list[np.ndarray] = []
            start = min(48, n_fit)
            orig_steps = steps[start:]
            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(steps, y_arr, orig_steps, h)
                p_fut = anc_map[h][start:]
                a0 = a_arr[start:]
                da = da_arr[start:]
                y_now = y_arr[start:]
                ok = np.isfinite(y_fut) & np.isfinite(p_fut) & np.isfinite(y_now) & np.isfinite(a0) & np.isfinite(da)
                if int(np.sum(ok)) >= 10:
                    xm = np.column_stack([a0[ok], da[ok]])
                    yv = y_fut[ok] - p_fut[ok]
                    gram = xm.T @ xm + self.ridge_lambda * np.eye(2)
                    w = np.linalg.solve(gram, xm.T @ yv)
                else:
                    w = np.zeros(2, dtype=np.float64)
                phis.append(w)
            self.phis_[tname] = phis
        self.runtime_meta = {"alpha": self.alpha, "ridge_lambda": self.ridge_lambda, "frozen_ar": True}

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            med = self.target_medians_[tname]
            anc_map, a0, da = batch.causal_ewma_diurnal(
                tname, self.horizons, alpha=self.alpha, fallback_median=med
            )
            feat = np.column_stack([a0, da])
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                p_fut = anc_map[h]
                r_hat = feat @ self.phis_[tname][hi]
                preds[:, hi] = np.where(np.isfinite(r_hat), p_fut + r_hat, p_fut)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 2. Shared EWMA + Same-Hour Innovation Feature Builders (Track II & GPU)
# ---------------------------------------------------------------------------


def _src_has_column(src: CausalBatch | _BufferCausalSource, col: str) -> bool:
    if hasattr(src, "has_column"):
        return bool(src.has_column(col))
    return col in getattr(src, "columns", ())


def select_live_future_columns(
    spec: Mapping[str, Any],
    future_dict: Mapping[str, np.ndarray] | None,
    *,
    min_finite_frac: float = 0.02,
) -> list[str]:
    """Select known-future control & NWP columns with non-trivial finite coverage strictly on fit."""
    if not future_dict:
        return []
    declared = [str(c) for c in (spec.get("known_future_columns") or sorted(future_dict.keys()))]
    kept: list[str] = []
    for col in declared:
        arr = future_dict.get(col)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if a.size == 0:
            continue
        fin = a[np.isfinite(a)]
        if fin.size >= 10 and (float(fin.size) / float(a.size)) >= float(min_finite_frac):
            kept.append(col)
    return kept


def build_known_future_control_features(
    src: CausalBatch | _BufferCausalSource,
    target: str,
    horizon: int,
    known_future_cols: Sequence[str],
    future_pairings: Mapping[str, str],
) -> list[np.ndarray]:
    """Build strictly causal, level-preserving known-future control & NWP features for horizon ``h``."""
    if not known_future_cols or not getattr(src, "has_known_future", False):
        return []
    h = int(horizon)
    y0 = src.lag(target, 0)
    avail = set(getattr(src, "future_columns", ()))
    cols: list[np.ndarray] = []

    for fcol in known_future_cols:
        if fcol not in avail:
            continue
        f_h = src.future_known(fcol, h)
        f_traj = src.future_trajectory([fcol], max_h=h)[:, :, 0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f_mean = np.nanmean(f_traj, axis=1)

        past_col = str(future_pairings.get(fcol, fcol))
        if _src_has_column(src, past_col):
            p0 = src.lag(past_col, 0)
            p_yest = src.lag(past_col, 24 - h) if h <= 24 else p0
            cols.append(f_h - p0)
            cols.append(f_h - p_yest)
            cols.append(f_mean - p0)
        else:
            cols.append(f_h)
            cols.append(f_mean)

        if (target == "air_temperature" and fcol in ("heating_setpoint", "ventilation_setpoint")) or (
            target == "co2_concentration" and fcol in ("co2_setpoint", "co2_setpoint_effective")
        ):
            cols.append(f_h - y0)
    return cols


def build_ewma_anomaly_ridge_features(
    src: CausalBatch | _BufferCausalSource,
    target: str,
    horizon: int,
    safe_setpoints: Sequence[str],
    fallback_median: float,
    *,
    all_horizons: Sequence[int] | None = None,
    use_known_future: bool = False,
    known_future_cols: Sequence[str] = (),
    future_pairings: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared strictly causal EWMA diurnal anchor + same-hour innovation (+ optional known-future) features."""
    anchor, a0, da, v1, v2, y0 = _ewma_anchor_and_innovation(
        src, target, horizon, fallback_median, all_horizons=all_horizons
    )
    y1 = src.lag(target, 1)
    y2 = src.lag(target, 2)
    y24 = src.lag(target, 24)
    m6, _ = _rolling_stats_vec(src, target, 6)
    hod_fut = (_src_unix_steps(src) + int(horizon)) % 24
    ang1 = 2.0 * np.pi * hod_fut / 24.0
    ang2 = 4.0 * np.pi * hod_fut / 24.0

    cols = [
        a0,
        da,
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
            target == "co2_concentration" and sp in ("co2_setpoint", "co2_setpoint_effective")
        ):
            cols.append(src.lag(sp, 0) - y0)
    if use_known_future and known_future_cols:
        cols.extend(
            build_known_future_control_features(
                src,
                target,
                horizon,
                known_future_cols,
                future_pairings or {},
            )
        )
    return anchor, np.column_stack(cols)


def _build_dhr_features(
    src: CausalBatch | _BufferCausalSource,
    target: str,
    horizon: int,
    fallback_median: float,
    *,
    all_horizons: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    anchor, a0, da, v1, v2, y0 = _ewma_anchor_and_innovation(
        src, target, horizon, fallback_median, all_horizons=all_horizons
    )
    cols = [a0, da, y0 - anchor]
    for k in (1, 2, 3, 6, 12, 24, 48):
        cols.append(y0 - src.lag(target, k))
    cols.append(v1 - v2)
    hod_fut = (_src_unix_steps(src) + int(horizon)) % 24
    for k in (1, 2, 3, 4):
        ang = 2.0 * np.pi * k * hod_fut / 24.0
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    return anchor, np.column_stack(cols)


def _build_dlinear_proxy_features(
    src: CausalBatch | _BufferCausalSource,
    target: str,
    fallback_median: float,
    lookback: int = 48,
    kernel: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Decomposition features matching canonical DLinear (Zeng et al., 2023)."""
    win = src.window_matrix([target], lookback=lookback)[:, :, 0]
    win = _causal_impute_2d_windows(win, fallback_median)
    base = win[:, -1].copy()
    seq_rel = win - base[:, None]
    pad = kernel // 2
    padded = np.pad(seq_rel, ((0, 0), (pad, pad)), mode="edge")
    cs = np.concatenate([np.zeros((seq_rel.shape[0], 1)), np.cumsum(padded, axis=1)], axis=1)
    trend = (cs[:, kernel:] - cs[:, :-kernel]) / float(kernel)
    seasonal = seq_rel - trend
    return base, np.hstack([trend, seasonal[:, :-1]])


class AnomalyLinearPredictor:
    """Unified R2_static wrapper for ``Anomaly-Ridge``, ``Control_Ridge``, ``DHR_TargetOnly``, and ``DLinear_Proxy``."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        variant: str,
        alpha: float = 50.0,
        use_known_future: bool = False,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.variant = variant
        self.alpha = float(alpha)
        self.use_known_future = bool(use_known_future or variant == "Control_Ridge")
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.safe_setpoints_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.target_scales_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor | _SharedScalePreprocessor] = {}
        self.models_: dict[tuple[str, int], Ridge] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _extract(
        self,
        src: CausalBatch | _BufferCausalSource,
        target: str,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        med = self.target_medians_[target]
        if self.variant in ("Anomaly-Ridge", "Control_Ridge"):
            return build_ewma_anomaly_ridge_features(
                src,
                target,
                horizon,
                self.safe_setpoints_,
                med,
                all_horizons=self.horizons,
                use_known_future=self.use_known_future,
                known_future_cols=self.known_future_cols_,
                future_pairings=self.future_pairings,
            )
        if self.variant == "DHR_TargetOnly":
            return _build_dhr_features(src, target, horizon, med, all_horizons=self.horizons)
        if self.variant == "DLinear_Proxy":
            return _build_dlinear_proxy_features(src, target, med, lookback=48, kernel=25)
        raise ValueError(f"Unknown linear variant {self.variant!r}")

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        live_exog = set(filter_live_exog_columns(fit_df, self.targets))
        self.safe_setpoints_ = [c for c in SAFE_SETPOINTS if c in live_exog]
        self.known_future_cols_ = (
            select_live_future_columns(self.spec, future) if (self.use_known_future and future) else []
        )
        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        origin_idx = np.arange(min(48, n_fit), n_fit, dtype=np.int64)
        src = _FitCausalSource(
            fit_df,
            origin_idx,
            future_dict=future if self.known_future_cols_ else None,
            future_pairings=self.future_pairings,
        )

        for tname in self.targets:
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
            self.target_scales_[tname] = max(float(np.std(fin)), 1e-6) if fin.size >= 2 else 1.0
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(fit_steps, y_full, src.origin_steps, h)
                anchor, x_raw = self._extract(src, tname, h)
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                if self.variant == "DLinear_Proxy":
                    prep: FitOnlyPreprocessor | _SharedScalePreprocessor = _SharedScalePreprocessor(
                        scale=self.target_scales_[tname]
                    )
                else:
                    prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
                x_tr = prep.fit_transform(x_raw[ok])
                r_tr = y_fut[ok] - anchor[ok]
                model = Ridge(alpha=self.alpha)
                model.fit(x_tr, r_tr)
                self.preprocessors_[(tname, h)] = prep
                self.models_[(tname, h)] = model

        self.runtime_meta = {
            "n_safe_setpoints": len(self.safe_setpoints_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "ewma_anchor": self.variant != "DLinear_Proxy",
            "shared_scale": self.variant == "DLinear_Proxy",
            "alpha": self.alpha,
        }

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
# 3. GBDTs & Tree Ensembles on Causal EWMA Diurnal-Anomaly Residuals (Track II)
# ---------------------------------------------------------------------------


def build_anomaly_tree_features(
    src: CausalBatch | _BufferCausalSource,
    target: str,
    horizon: int,
    targets: Sequence[str],
    live_exog: Sequence[str],
    fallback_median: float,
    *,
    all_horizons: Sequence[int] | None = None,
    target_medians: Mapping[str, float] | None = None,
    use_known_future: bool = False,
    known_future_cols: Sequence[str] = (),
    future_pairings: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared strictly causal EWMA diurnal-anomaly (+ optional known-future) feature matrix."""
    anchor, a0, da, v1, v2, y0 = _ewma_anchor_and_innovation(
        src, target, horizon, fallback_median, all_horizons=all_horizons
    )
    cols: list[np.ndarray] = [a0, da, y0 - anchor, v1 - v2]
    for k in (1, 2, 3, 6, 12, 24):
        cols.append(y0 - src.lag(target, k))
    m6, _ = _rolling_stats_vec(src, target, 6)
    m24, s24 = _rolling_stats_vec(src, target, 24)
    cols.extend([y0 - m6, y0 - m24, s24])

    # Cross-target same-hour innovation + short/daily deltas (level-preserving)
    hs = tuple(all_horizons) if all_horizons is not None else (int(horizon),)
    for ot in targets:
        if ot == target:
            continue
        o0 = src.lag(ot, 0)
        ot_med = float((target_medians or {}).get(ot, 0.0))
        _, ot_a0, _ = src.causal_ewma_diurnal(ot, hs, alpha=EWMA_DIURNAL_ALPHA, fallback_median=ot_med)
        cols.append(ot_a0)
        cols.append(o0 - src.lag(ot, 1))
        cols.append(o0 - src.lag(ot, 24))

    # Target clock-hour harmonics (consistent Unix epoch)
    hod_fut = (_src_unix_steps(src) + int(horizon)) % 24
    for k in (1, 2):
        ang = 2.0 * np.pi * k * hod_fut / 24.0
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))

    # Strictly stationary / level-preserving exogenous deltas (automatically invariant to
    # seasonal level shifts without hardcoding any excluded holdout column names).
    for col in live_exog:
        e0 = src.lag(col, 0)
        e1 = src.lag(col, 1)
        e24 = src.lag(col, 24)
        cols.append(e0 - e1)
        cols.append(e0 - e24)
        if col in SAFE_SETPOINTS:
            cols.append(src.lag(col, 24 - horizon) - e24)
            if (target == "air_temperature" and col == "heating_setpoint") or (
                target == "co2_concentration" and col in ("co2_setpoint", "co2_setpoint_effective")
            ):
                cols.append(e0 - y0)

    if use_known_future and known_future_cols:
        cols.extend(
            build_known_future_control_features(
                src,
                target,
                horizon,
                known_future_cols,
                future_pairings or {},
            )
        )

    return anchor, np.column_stack(cols)


def temporal_train_val_split(
    origin_steps: np.ndarray,
    *,
    horizon: int = 24,
    val_fraction: float = 0.18,
    embargo_hours: int = 24,
    min_val: int = 24,
    min_train: int = 32,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Strict non-overlapping temporal train/val split inside ``fit_df``.

    Enforces ``last_tr_origin + horizon <= val_first_step - embargo_hours``, i.e.
    ``origin_steps <= val_first_step - (horizon + embargo_hours)``.
    """
    n = int(origin_steps.size)
    if n < min_train + min_val + 8:
        return None
    val_start = max(min_train, n - max(min_val, int(round(val_fraction * n))))
    val_first_step = int(origin_steps[val_start])
    gap = max(0, int(horizon)) + max(0, int(embargo_hours))
    tr_mask = origin_steps <= (val_first_step - gap)
    tr_idx = np.flatnonzero(tr_mask)
    va_idx = np.arange(val_start, n, dtype=np.int64)
    if tr_idx.size < min_train or va_idx.size < min_val:
        return None
    return tr_idx, va_idx


class AnomalyTreePredictor:
    """R2_static EWMA diurnal-anomaly (+ optional known-future control) residual predictor for GBDTs & ExtraTrees."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        kind: str,
        seed: int = 0,
        n_jobs: int = 1,
        use_known_future: bool = False,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.kind = kind
        self.base_kind = kind.replace("_Control", "_Anomaly")
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.use_known_future = bool(use_known_future or kind.endswith("_Control"))
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.native_nan = self.base_kind in ("LightGBM_Anomaly", "CatBoost_Anomaly", "XGBoost_Anomaly")
        self.live_exog_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor] = {}
        self.models_: dict[tuple[str, int], Any] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _make_estimator(
        self,
        *,
        use_early_stopping: bool = False,
        n_estimators_override: int | None = None,
    ) -> Any:
        if self.base_kind == "ExtraTrees_Anomaly":
            return ExtraTreesRegressor(
                n_estimators=int(n_estimators_override or 200),
                min_samples_leaf=8,
                max_features=0.7,
                random_state=self.seed,
                n_jobs=self.n_jobs,
            )
        if self.base_kind == "LightGBM_Anomaly":
            import lightgbm as lgb  # type: ignore[import-not-found]

            n_est = int(n_estimators_override) if n_estimators_override is not None else (
                400 if use_early_stopping else 120
            )
            return lgb.LGBMRegressor(
                n_estimators=n_est,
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
        if self.base_kind == "CatBoost_Anomaly":
            from catboost import CatBoostRegressor  # type: ignore[import-not-found]

            n_est = int(n_estimators_override) if n_estimators_override is not None else (
                500 if use_early_stopping else 180
            )
            return CatBoostRegressor(
                iterations=n_est,
                depth=4,
                learning_rate=0.03,
                l2_leaf_reg=10.0,
                nan_mode="Min",
                random_seed=self.seed,
                thread_count=max(1, self.n_jobs) if self.n_jobs > 0 else -1,
                verbose=False,
                allow_writing_files=False,
            )
        if self.base_kind == "XGBoost_Anomaly":
            import xgboost as xgb  # type: ignore[import-not-found]

            n_est = int(n_estimators_override) if n_estimators_override is not None else (
                400 if use_early_stopping else 120
            )
            kw: dict[str, Any] = {}
            if use_early_stopping:
                kw["early_stopping_rounds"] = 25
            return xgb.XGBRegressor(
                n_estimators=n_est,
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

    def _extract_best_iteration(self, est: Any, default_trees: int = 120) -> int:
        if self.base_kind == "LightGBM_Anomaly":
            bi = getattr(est, "best_iteration_", None)
            if isinstance(bi, (int, np.integer)) and int(bi) > 0:
                return int(bi)
        elif self.base_kind == "CatBoost_Anomaly":
            get_bi = getattr(est, "get_best_iteration", None)
            if callable(get_bi):
                bi = get_bi()
                if isinstance(bi, (int, np.integer)) and int(bi) >= 0:
                    return int(bi) + 1
        elif self.base_kind == "XGBoost_Anomaly":
            bi = getattr(est, "best_iteration", None)
            if isinstance(bi, (int, np.integer)) and int(bi) >= 0:
                return int(bi) + 1
        return int(default_trees)

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
        self.known_future_cols_ = (
            select_live_future_columns(self.spec, future) if (self.use_known_future and future) else []
        )
        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        origin_idx = np.arange(min(48, n_fit), n_fit, dtype=np.int64)
        src = _FitCausalSource(
            fit_df,
            origin_idx,
            future_dict=future if self.known_future_cols_ else None,
            future_pairings=self.future_pairings,
        )
        refit_counts: list[int] = []

        for tname in self.targets:
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

        for tname in self.targets:
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(fit_steps, y_full, src.origin_steps, h)
                anchor, x_raw = build_anomaly_tree_features(
                    src,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    self.target_medians_[tname],
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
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

                split = (
                    temporal_train_val_split(ok_steps, horizon=h, val_fraction=0.18, embargo_hours=24)
                    if self.native_nan
                    else None
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if split is not None:
                        tr_idx, va_idx = split
                        x_tr, r_tr = x_all[tr_idx], r_all[tr_idx]
                        x_va, r_va = x_all[va_idx], r_all[va_idx]
                        est_es = self._make_estimator(use_early_stopping=True)
                        if self.base_kind == "LightGBM_Anomaly":
                            import lightgbm as lgb  # type: ignore[import-not-found]

                            est_es.fit(
                                x_tr,
                                r_tr,
                                eval_set=[(x_va, r_va)],
                                callbacks=[lgb.early_stopping(25, verbose=False)],
                            )
                        elif self.base_kind == "CatBoost_Anomaly":
                            est_es.fit(
                                x_tr,
                                r_tr,
                                eval_set=(x_va, r_va),
                                early_stopping_rounds=25,
                                use_best_model=True,
                            )
                        elif self.base_kind == "XGBoost_Anomaly":
                            est_es.fit(x_tr, r_tr, eval_set=[(x_va, r_va)], verbose=False)
                        else:
                            est_es.fit(x_all, r_all)

                        best_iter = self._extract_best_iteration(est_es, default_trees=120)
                        scale_ratio = float(r_all.size) / max(1.0, float(r_tr.size))
                        max_cap = 500 if self.base_kind == "CatBoost_Anomaly" else 400
                        n_refit = max(20, min(max_cap, int(round(best_iter * scale_ratio))))
                        refit_counts.append(n_refit)
                        est = self._make_estimator(use_early_stopping=False, n_estimators_override=n_refit)
                        est.fit(x_all, r_all)
                    else:
                        est = self._make_estimator(use_early_stopping=False)
                        est.fit(x_all, r_all)
                self.models_[(tname, h)] = est

        self.runtime_meta = {
            "n_live_exog": len(self.live_exog_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "ewma_anchor": True,
            "full_fit_refit": bool(self.native_nan),
            "mean_refit_trees": round(float(np.mean(refit_counts)), 2) if refit_counts else None,
        }

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = build_anomaly_tree_features(
                    batch,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    self.target_medians_[tname],
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                x_te = x_raw if self.native_nan else self.preprocessors_[(tname, h)].transform(x_raw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r_hat = np.asarray(self.models_[(tname, h)].predict(x_te), dtype=np.float64)
                preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 4. Track III Online Refit Baselines (R3_online — strictly causal streaming)
# ---------------------------------------------------------------------------


class _OnlineCausalHistoryBuffer:
    """Growable strictly causal numpy buffer with O(1) incremental EWMA diurnal state and optional known-future tensor."""

    def __init__(
        self,
        fit_df: pd.DataFrame,
        *,
        ewma_targets: Sequence[str] = (),
        ewma_horizons: Sequence[int] = (),
        alpha: float = EWMA_DIURNAL_ALPHA,
        future_dict: Mapping[str, np.ndarray] | None = None,
        future_pairings: Mapping[str, str] | None = None,
        max_h: int = 24,
        initial_extra: int = 2048,
    ) -> None:
        self.columns: tuple[str, ...] = tuple(str(c) for c in fit_df.columns)
        self.col_index: dict[str, int] = {c: i for i, c in enumerate(self.columns)}
        init_steps = _index_to_hour_steps(fit_df.index)
        init_vals = fit_df.to_numpy(dtype=np.float64, copy=True)
        n0 = int(init_steps.size)
        cap = max(n0 + int(initial_extra), 256)
        self._steps = np.empty(cap, dtype=np.int64)
        self._vals = np.full((cap, len(self.columns)), np.nan, dtype=np.float64)
        self._steps[:n0] = init_steps
        self._vals[:n0, :] = init_vals
        self.size = n0

        self.future_pairings: dict[str, str] = dict(future_pairings or {})
        self.future_columns: tuple[str, ...] = ()
        self._future_col_index: dict[str, int] = {}
        self._future: np.ndarray | None = None
        self._max_h = max(1, int(max_h))
        if future_dict:
            fcols = tuple(str(c) for c in future_dict.keys())
            first_arr = np.asarray(next(iter(future_dict.values())), dtype=np.float64)
            if first_arr.ndim == 2:
                self._max_h = max(self._max_h, int(first_arr.shape[1]))
            self.future_columns = fcols
            self._future_col_index = {c: i for i, c in enumerate(fcols)}
            self._future = np.full((cap, self._max_h, len(fcols)), np.nan, dtype=np.float64)
            for ci, fcol in enumerate(fcols):
                arr = np.asarray(future_dict[fcol], dtype=np.float64)
                if arr.ndim == 2:
                    r = min(n0, int(arr.shape[0]))
                    w = min(self._max_h, int(arr.shape[1]))
                    self._future[:r, :w, ci] = arr[:r, :w]

        self._alpha = float(alpha)
        self._ewma_targets: tuple[str, ...] = tuple(ewma_targets)
        self._ewma_horizons: tuple[int, ...] = tuple(sorted({int(h) for h in ewma_horizons}))
        self._ewma_state: dict[str, dict[str, Any]] = {}
        self._ewma_anc: dict[str, dict[int, np.ndarray]] = {}
        self._ewma_a: dict[str, np.ndarray] = {}
        self._ewma_da: dict[str, np.ndarray] = {}

        for tname in self._ewma_targets:
            ci = self.col_index[tname]
            y0 = init_vals[:, ci]
            fin = y0[np.isfinite(y0)]
            med = float(np.median(fin)) if fin.size else 0.0
            self._ewma_anc[tname] = {h: np.empty(cap, dtype=np.float64) for h in self._ewma_horizons}
            self._ewma_a[tname] = np.empty(cap, dtype=np.float64)
            self._ewma_da[tname] = np.empty(cap, dtype=np.float64)
            self._ewma_state[tname] = {
                "prof": np.full(24, np.nan, dtype=np.float64),
                "last_y": med,
                "prev_a": float("nan"),
                "prev_t": None,
            }
            for i in range(n0):
                self._step_ewma(tname, i, int(init_steps[i]), float(y0[i]))

    def _step_ewma(self, tname: str, pos: int, t: int, y: float) -> None:
        st = self._ewma_state[tname]
        prof: np.ndarray = st["prof"]
        prev_a: float = st["prev_a"]
        prev_t: int | None = st["prev_t"]
        is_adj = prev_t is not None and (t - prev_t) == 1
        hod = t % 24
        if math.isfinite(y):
            p_cur = float(prof[hod])
            if math.isfinite(p_cur):
                a = y - p_cur
                prof[hod] = (1.0 - self._alpha) * p_cur + self._alpha * y
            else:
                a = 0.0
                prof[hod] = y
            st["last_y"] = y
            da = (a - prev_a) if (is_adj and math.isfinite(prev_a)) else 0.0
            a_feat = a
            next_prev_a = a
        else:
            a_feat = (0.5 * prev_a) if (is_adj and math.isfinite(prev_a)) else 0.0
            da = 0.0
            next_prev_a = float("nan")

        self._ewma_a[tname][pos] = a_feat
        self._ewma_da[tname][pos] = da
        last_y = float(st["last_y"])
        for h in self._ewma_horizons:
            p_fut = float(prof[(t + h) % 24])
            self._ewma_anc[tname][h][pos] = p_fut if math.isfinite(p_fut) else last_y
        st["prev_a"] = next_prev_a
        st["prev_t"] = t

    def _grow(self) -> None:
        new_cap = max(self._steps.size * 2, self.size + 1024)
        new_steps = np.empty(new_cap, dtype=np.int64)
        new_vals = np.full((new_cap, len(self.columns)), np.nan, dtype=np.float64)
        new_steps[: self.size] = self._steps[: self.size]
        new_vals[: self.size, :] = self._vals[: self.size, :]
        self._steps = new_steps
        self._vals = new_vals

        if self._future is not None:
            new_fut = np.full((new_cap, self._max_h, len(self.future_columns)), np.nan, dtype=np.float64)
            new_fut[: self.size, :, :] = self._future[: self.size, :, :]
            self._future = new_fut

        for tname in self._ewma_targets:
            na = np.empty(new_cap, dtype=np.float64)
            nda = np.empty(new_cap, dtype=np.float64)
            na[: self.size] = self._ewma_a[tname][: self.size]
            nda[: self.size] = self._ewma_da[tname][: self.size]
            self._ewma_a[tname] = na
            self._ewma_da[tname] = nda
            for h in self._ewma_horizons:
                nanc = np.empty(new_cap, dtype=np.float64)
                nanc[: self.size] = self._ewma_anc[tname][h][: self.size]
                self._ewma_anc[tname][h] = nanc

    def _store_future_row(self, pos: int, future: pd.DataFrame | Mapping[str, Any] | None) -> None:
        if self._future is None or future is None:
            return
        self._future[pos, :, :] = np.nan
        if isinstance(future, pd.DataFrame):
            for ci, fcol in enumerate(self.future_columns):
                if fcol in future.columns:
                    arr = future[fcol].to_numpy(dtype=np.float64, copy=False)
                    w = min(self._max_h, int(arr.size))
                    if w > 0:
                        self._future[pos, :w, ci] = arr[:w]
        elif isinstance(future, Mapping):
            for ci, fcol in enumerate(self.future_columns):
                if fcol in future:
                    arr = np.asarray(future[fcol], dtype=np.float64).reshape(-1)
                    w = min(self._max_h, int(arr.size))
                    if w > 0:
                        self._future[pos, :w, ci] = arr[:w]

    def append(
        self,
        step: int,
        row: Mapping[str, float],
        future: pd.DataFrame | Mapping[str, Any] | None = None,
    ) -> None:
        row_arr = np.array([float(row.get(c, float("nan"))) for c in self.columns], dtype=np.float64)
        if self.size > 0 and step == int(self._steps[self.size - 1]):
            self._vals[self.size - 1, :] = row_arr
            self._store_future_row(self.size - 1, future)
            return
        if self.size >= self._steps.size:
            self._grow()
        pos = self.size
        self._steps[pos] = int(step)
        self._vals[pos, :] = row_arr
        self._store_future_row(pos, future)
        self.size += 1
        for tname in self._ewma_targets:
            self._step_ewma(tname, pos, int(step), float(row_arr[self.col_index[tname]]))

    @property
    def steps(self) -> np.ndarray:
        return self._steps[: self.size]

    @property
    def values(self) -> np.ndarray:
        return self._vals[: self.size, :]

    def ewma_arrays(self, tname: str) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
        n = self.size
        return (
            {h: self._ewma_anc[tname][h][:n] for h in self._ewma_horizons},
            self._ewma_a[tname][:n],
            self._ewma_da[tname][:n],
        )

    def source(self, origin_indices: np.ndarray) -> _BufferCausalSource:
        ewma_store = {tname: self.ewma_arrays(tname) for tname in self._ewma_targets} if self._ewma_targets else None
        fut_view = self._future[: self.size, :, :] if self._future is not None else None
        return _BufferCausalSource(
            self.steps,
            self.values,
            self.col_index,
            origin_indices,
            ewma_store=ewma_store,
            future_tensor=fut_view,
            future_columns=self.future_columns,
            future_pairings=self.future_pairings,
        )


def _fast_extratrees_predict_one(est: ExtraTreesRegressor, x_row: np.ndarray) -> float:
    """Exact single-row ExtraTrees prediction without sklearn/joblib dispatch overhead."""
    x32 = np.ascontiguousarray(x_row, dtype=np.float32)
    if x32.ndim == 1:
        x32 = x32.reshape(1, -1)
    estimators = getattr(est, "estimators_", None)
    if not estimators:
        return float(est.predict(x32)[0])
    total = 0.0
    for tree in estimators:
        node_id = int(tree.tree_.apply(x32)[0])
        total += float(tree.tree_.value[node_id, 0, 0])
    return total / float(len(estimators))


class OnlineEW4dAdaptiveARPredictor:
    """Strictly causal ``R3_online`` 4-day EWMA diurnal profile + 72h exp-weighted 2-param AR refit (Track III).

    Unlike static ``EWMA_Diurnal_StaticAR``, periodically refits the 2-parameter
    no-intercept Ridge AR weights ``phi`` every ``refit_every=72`` hours strictly on
    observed streaming pairs ``t_origin + h <= t_now`` with exponential recency decay
    (``half_life_hours=336`` = 14 days). Ultra-fast (~0.2s per dataset).
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        alpha: float = EWMA_DIURNAL_ALPHA,
        ridge_lambda: float = 1.0,
        refit_every: int = 72,
        half_life_hours: float = 336.0,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)
        self.refit_every = max(1, int(refit_every))
        self.half_life_hours = float(half_life_hours)
        self.buffer_: _OnlineCausalHistoryBuffer | None = None
        self.target_medians_: dict[str, float] = {}
        self.phis_: dict[tuple[str, int], np.ndarray] = {}
        self._steps_since_refit: int = 0
        self._n_refits: int = 0
        self.runtime_meta: dict[str, Any] = {}

    def _refit_ar_weights(self) -> None:
        assert self.buffer_ is not None
        steps = self.buffer_.steps
        vals = self.buffer_.values
        n = int(steps.size)
        if n <= 48:
            return
        start = min(48, n)
        orig_steps = steps[start:]
        t_now = int(steps[-1])

        for tname in self.targets:
            y_full = vals[:, self.buffer_.col_index[tname]]
            y_now = y_full[start:]
            anc_map, a_full, da_full = self.buffer_.ewma_arrays(tname)
            a0 = a_full[start:]
            da = da_full[start:]
            for h in self.horizons:
                # Strictly causal: returns NaN for any t_origin + h > t_now
                y_fut = _lookup_future_fit_labels(steps, y_full, orig_steps, h)
                p_fut = anc_map[h][start:]
                ok = np.isfinite(y_fut) & np.isfinite(p_fut) & np.isfinite(y_now) & np.isfinite(a0) & np.isfinite(da)
                if int(np.sum(ok)) >= 12:
                    xm = np.column_stack([a0[ok], da[ok]])
                    yv = y_fut[ok] - p_fut[ok]
                    age = np.maximum(0.0, (t_now - (orig_steps[ok] + h)).astype(np.float64))
                    sw = np.exp(-math.log(2.0) * age / max(self.half_life_hours, 1.0))
                    sw = sw * (float(sw.size) / max(float(np.sum(sw)), 1e-12))
                    xmw = xm * sw[:, None]
                    gram = xmw.T @ xm + self.ridge_lambda * np.eye(2)
                    w = np.linalg.solve(gram, xmw.T @ yv)
                else:
                    w = self.phis_.get((tname, h), np.zeros(2, dtype=np.float64))
                self.phis_[(tname, h)] = w
        self._n_refits += 1
        self.runtime_meta["n_refits"] = self._n_refits

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.target_medians_ = {}
        for tname in self.targets:
            y0 = fit_df[tname].to_numpy(dtype=np.float64)
            fin = y0[np.isfinite(y0)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
        self.buffer_ = _OnlineCausalHistoryBuffer(
            fit_df, ewma_targets=self.targets, ewma_horizons=self.horizons, alpha=self.alpha
        )
        self._steps_since_refit = 0
        self._n_refits = 0
        self.phis_ = {(t, h): np.zeros(2, dtype=np.float64) for t in self.targets for h in self.horizons}
        self.runtime_meta = {
            "alpha": self.alpha,
            "ridge_lambda": self.ridge_lambda,
            "refit_every": self.refit_every,
            "half_life_hours": self.half_life_hours,
            "n_refits": 0,
        }
        self._refit_ar_weights()

    def forecast_step(self, ts: pd.Timestamp, row: Mapping[str, float]) -> dict[str, list[float]]:
        assert self.buffer_ is not None
        t_hour = _timestamp_to_hour_step(ts)
        self.buffer_.append(t_hour, row)
        self._steps_since_refit += 1
        if self._steps_since_refit >= self.refit_every:
            self._refit_ar_weights()
            self._steps_since_refit = 0

        pos = self.buffer_.size - 1
        out: dict[str, list[float]] = {}
        for tname in self.targets:
            anc_map, a_arr, da_arr = self.buffer_.ewma_arrays(tname)
            feat = np.array([a_arr[pos], da_arr[pos]], dtype=np.float64)
            preds: list[float] = []
            for h in self.horizons:
                p_fut = float(anc_map[h][pos])
                r_hat = float(self.phis_[(tname, h)] @ feat)
                preds.append(p_fut + r_hat if math.isfinite(r_hat) else p_fut)
            out[tname] = preds
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            anc_map, a0, da = batch.causal_ewma_diurnal(tname, self.horizons, alpha=self.alpha, fallback_median=med)
            feat = np.column_stack([a0, da])
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                p_fut = anc_map[h]
                r_hat = feat @ self.phis_[(tname, h)]
                preds[:, hi] = np.where(np.isfinite(r_hat), p_fut + r_hat, p_fut)
            out[tname] = preds
        return out


class OnlineEWMAAnomalyRidgePredictor:
    """Strictly causal ``R3_online`` periodically refitted EWMA ``Anomaly-Ridge`` / ``Online_Control_Ridge`` (Track III).

    Uses causal 4-day EWMA diurnal anchor + same-hour innovation ``(a, da)`` + safe
    setpoint features (+ optional known-future control & NWP trajectories on v2),
    refitting every ``refit_every=24`` hours strictly on observed pairs ``t_origin + h <= t_now``
    with 14-day exponential recency decay.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        alpha: float = 50.0,
        refit_every: int = 24,
        half_life_hours: float = 336.0,
        use_known_future: bool = False,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.alpha = float(alpha)
        self.refit_every = max(1, int(refit_every))
        self.half_life_hours = float(half_life_hours)
        self.use_known_future = bool(use_known_future)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.safe_setpoints_: list[str] = []
        self.buffer_: _OnlineCausalHistoryBuffer | None = None
        self.target_medians_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor] = {}
        self.weights_: dict[tuple[str, int], tuple[np.ndarray, float]] = {}
        self._steps_since_refit: int = 0
        self._n_refits: int = 0
        self.runtime_meta: dict[str, Any] = {}

    def _refit_from_buffer(self) -> None:
        assert self.buffer_ is not None
        steps = self.buffer_.steps
        vals = self.buffer_.values
        n = int(steps.size)
        if n <= 48:
            return
        origin_idx = np.arange(min(48, n), n, dtype=np.int64)
        src = self.buffer_.source(origin_idx)
        t_now = int(steps[-1])

        for tname in self.targets:
            ci = self.buffer_.col_index[tname]
            y_full = vals[:, ci]
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(steps, y_full, src.origin_steps, h)
                anchor, x_raw = build_ewma_anomaly_ridge_features(
                    src,
                    tname,
                    h,
                    self.safe_setpoints_,
                    self.target_medians_[tname],
                    all_horizons=self.horizons,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                if int(np.sum(ok)) < 16:
                    continue
                prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
                x_tr = prep.fit_transform(x_raw[ok])
                r_tr = y_fut[ok] - anchor[ok]
                age = np.maximum(0.0, (t_now - (src.origin_steps[ok] + h)).astype(np.float64))
                sw = np.exp(-math.log(2.0) * age / max(self.half_life_hours, 1.0))
                sw = sw * (float(sw.size) / max(float(np.sum(sw)), 1e-12))
                model = Ridge(alpha=self.alpha)
                model.fit(x_tr, r_tr, sample_weight=sw)
                self.preprocessors_[(tname, h)] = prep
                self.weights_[(tname, h)] = (
                    np.asarray(model.coef_, dtype=np.float64),
                    float(model.intercept_),
                )
        self._n_refits += 1
        self.runtime_meta["n_refits"] = self._n_refits

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        live_exog = set(filter_live_exog_columns(fit_df, self.targets))
        self.safe_setpoints_ = [c for c in SAFE_SETPOINTS if c in live_exog]
        self.known_future_cols_ = (
            select_live_future_columns(self.spec, future) if (self.use_known_future and future) else []
        )
        self.buffer_ = _OnlineCausalHistoryBuffer(
            fit_df,
            ewma_targets=self.targets,
            ewma_horizons=self.horizons,
            alpha=EWMA_DIURNAL_ALPHA,
            future_dict=future if self.known_future_cols_ else None,
            future_pairings=self.future_pairings,
            max_h=max(self.horizons),
        )
        self._steps_since_refit = 0
        self._n_refits = 0
        self.runtime_meta = {
            "alpha": self.alpha,
            "refit_every": self.refit_every,
            "half_life_hours": self.half_life_hours,
            "n_safe_setpoints": len(self.safe_setpoints_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "ewma_anchor": True,
            "n_refits": 0,
        }
        self._refit_from_buffer()

    def forecast_step(
        self,
        ts: pd.Timestamp,
        row: Mapping[str, float],
        future: pd.DataFrame | None = None,
    ) -> dict[str, list[float]]:
        assert self.buffer_ is not None
        t_hour = _timestamp_to_hour_step(ts)
        self.buffer_.append(t_hour, row, future=future if self.known_future_cols_ else None)
        self._steps_since_refit += 1
        if self._steps_since_refit >= self.refit_every:
            self._refit_from_buffer()
            self._steps_since_refit = 0

        cur_src = self.buffer_.source(np.array([self.buffer_.size - 1], dtype=np.int64))
        out: dict[str, list[float]] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            preds: list[float] = []
            for h in self.horizons:
                anchor, x_raw = build_ewma_anomaly_ridge_features(
                    cur_src,
                    tname,
                    h,
                    self.safe_setpoints_,
                    med,
                    all_horizons=self.horizons,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                key = (tname, h)
                if key in self.weights_:
                    x_te = self.preprocessors_[key].transform(x_raw)
                    coef, intercept = self.weights_[key]
                    r_hat = float(x_te[0] @ coef + intercept)
                    val = float(anchor[0] + r_hat) if math.isfinite(r_hat) else float(anchor[0])
                else:
                    val = float(anchor[0])
                preds.append(val)
            out[tname] = preds
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        """Evaluate current online weights on a counterfactual probe batch without mutating state."""
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = build_ewma_anomaly_ridge_features(
                    batch,
                    tname,
                    h,
                    self.safe_setpoints_,
                    med,
                    all_horizons=self.horizons,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                key = (tname, h)
                if key in self.weights_:
                    x_te = self.preprocessors_[key].transform(x_raw)
                    coef, intercept = self.weights_[key]
                    r_hat = x_te @ coef + intercept
                    preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
                else:
                    preds[:, hi] = anchor
            out[tname] = preds
        return out


class OnlineExtraTreesRefitPredictor:
    """Strictly causal ``R3_online`` weekly-refitted EWMA ``ExtraTrees`` (+ known-future control on v2)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        seed: int = 0,
        n_jobs: int = 1,
        n_estimators: int = 100,
        refit_every: int = 168,
        half_life_hours: float = 504.0,
        use_known_future: bool = True,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.n_estimators = int(n_estimators)
        self.refit_every = max(1, int(refit_every))
        self.half_life_hours = float(half_life_hours)
        self.use_known_future = bool(use_known_future)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.live_exog_: list[str] = []
        self.buffer_: _OnlineCausalHistoryBuffer | None = None
        self.target_medians_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor] = {}
        self.models_: dict[tuple[str, int], ExtraTreesRegressor] = {}
        self._steps_since_refit: int = 0
        self._n_refits: int = 0
        self.runtime_meta: dict[str, Any] = {}

    def _refit_from_buffer(self) -> None:
        assert self.buffer_ is not None
        steps = self.buffer_.steps
        vals = self.buffer_.values
        n = int(steps.size)
        if n <= 48:
            return
        origin_idx = np.arange(min(48, n), n, dtype=np.int64)
        src = self.buffer_.source(origin_idx)
        t_now = int(steps[-1])

        for tname in self.targets:
            ci = self.buffer_.col_index[tname]
            y_full = vals[:, ci]
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

        for tname in self.targets:
            ci = self.buffer_.col_index[tname]
            y_full = vals[:, ci]
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(steps, y_full, src.origin_steps, h)
                anchor, x_raw = build_anomaly_tree_features(
                    src,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    self.target_medians_[tname],
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                if int(np.sum(ok)) < 24:
                    continue
                prep = FitOnlyPreprocessor(standardize=False, winsorize=True)
                x_tr = prep.fit_transform(x_raw[ok])
                r_tr = y_fut[ok] - anchor[ok]
                age = np.maximum(0.0, (t_now - (src.origin_steps[ok] + h)).astype(np.float64))
                sw = np.exp(-math.log(2.0) * age / max(self.half_life_hours, 1.0))
                sw = sw * (float(sw.size) / max(float(np.sum(sw)), 1e-12))
                est = ExtraTreesRegressor(
                    n_estimators=self.n_estimators,
                    min_samples_leaf=8,
                    max_features=0.7,
                    random_state=self.seed + self._n_refits,
                    n_jobs=self.n_jobs,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(x_tr, r_tr, sample_weight=sw)
                self.preprocessors_[(tname, h)] = prep
                self.models_[(tname, h)] = est
        self._n_refits += 1
        self.runtime_meta["n_refits"] = self._n_refits

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
        self.known_future_cols_ = (
            select_live_future_columns(self.spec, future) if (self.use_known_future and future) else []
        )
        self.buffer_ = _OnlineCausalHistoryBuffer(
            fit_df,
            ewma_targets=self.targets,
            ewma_horizons=self.horizons,
            alpha=EWMA_DIURNAL_ALPHA,
            future_dict=future if self.known_future_cols_ else None,
            future_pairings=self.future_pairings,
            max_h=max(self.horizons),
        )
        self._steps_since_refit = 0
        self._n_refits = 0
        self.runtime_meta = {
            "refit_every": self.refit_every,
            "half_life_hours": self.half_life_hours,
            "n_estimators": self.n_estimators,
            "n_live_exog": len(self.live_exog_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "ewma_anchor": True,
            "n_refits": 0,
        }
        self._refit_from_buffer()

    def forecast_step(
        self,
        ts: pd.Timestamp,
        row: Mapping[str, float],
        future: pd.DataFrame | None = None,
    ) -> dict[str, list[float]]:
        assert self.buffer_ is not None
        t_hour = _timestamp_to_hour_step(ts)
        self.buffer_.append(t_hour, row, future=future if self.known_future_cols_ else None)
        self._steps_since_refit += 1
        if self._steps_since_refit >= self.refit_every:
            self._refit_from_buffer()
            self._steps_since_refit = 0

        cur_src = self.buffer_.source(np.array([self.buffer_.size - 1], dtype=np.int64))
        out: dict[str, list[float]] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            preds: list[float] = []
            for h in self.horizons:
                anchor, x_raw = build_anomaly_tree_features(
                    cur_src,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    med,
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                key = (tname, h)
                if key in self.models_:
                    x_te = self.preprocessors_[key].transform(x_raw)
                    r_hat = _fast_extratrees_predict_one(self.models_[key], x_te)
                    val = float(anchor[0] + r_hat) if math.isfinite(r_hat) else float(anchor[0])
                else:
                    val = float(anchor[0])
                preds.append(val)
            out[tname] = preds
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = build_anomaly_tree_features(
                    batch,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    med,
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                key = (tname, h)
                if key in self.models_:
                    x_te = self.preprocessors_[key].transform(x_raw)
                    if x_te.shape[0] == 1:
                        r_hat = np.array([_fast_extratrees_predict_one(self.models_[key], x_te)], dtype=np.float64)
                    else:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            r_hat = np.asarray(self.models_[key].predict(x_te), dtype=np.float64)
                    preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
                else:
                    preds[:, hi] = anchor
            out[tname] = preds
        return out


class OnlineCatBoostRefitPredictor:
    """Strictly causal ``R3_online`` weekly-refitted EWMA ``CatBoost`` (+ known-future control on v2)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        seed: int = 0,
        n_jobs: int = 1,
        iterations: int = 220,
        refit_every: int = 168,
        half_life_hours: float = 504.0,
        use_known_future: bool = True,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.iterations = int(iterations)
        self.refit_every = max(1, int(refit_every))
        self.half_life_hours = float(half_life_hours)
        self.use_known_future = bool(use_known_future)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.live_exog_: list[str] = []
        self.buffer_: _OnlineCausalHistoryBuffer | None = None
        self.target_medians_: dict[str, float] = {}
        self.models_: dict[tuple[str, int], Any] = {}
        self._steps_since_refit: int = 0
        self._n_refits: int = 0
        self.runtime_meta: dict[str, Any] = {}

    def _refit_from_buffer(self) -> None:
        from catboost import CatBoostRegressor  # type: ignore[import-not-found]

        assert self.buffer_ is not None
        steps = self.buffer_.steps
        vals = self.buffer_.values
        n = int(steps.size)
        if n <= 48:
            return
        origin_idx = np.arange(min(48, n), n, dtype=np.int64)
        src = self.buffer_.source(origin_idx)
        t_now = int(steps[-1])

        for tname in self.targets:
            ci = self.buffer_.col_index[tname]
            y_full = vals[:, ci]
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

        for tname in self.targets:
            ci = self.buffer_.col_index[tname]
            y_full = vals[:, ci]
            y_now = src.current(tname)

            for h in self.horizons:
                y_fut = _lookup_future_fit_labels(steps, y_full, src.origin_steps, h)
                anchor, x_raw = build_anomaly_tree_features(
                    src,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    self.target_medians_[tname],
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                if int(np.sum(ok)) < 24:
                    continue
                x_tr = x_raw[ok]
                r_tr = y_fut[ok] - anchor[ok]
                age = np.maximum(0.0, (t_now - (src.origin_steps[ok] + h)).astype(np.float64))
                sw = np.exp(-math.log(2.0) * age / max(self.half_life_hours, 1.0))
                sw = sw * (float(sw.size) / max(float(np.sum(sw)), 1e-12))
                est = CatBoostRegressor(
                    iterations=self.iterations,
                    depth=4,
                    learning_rate=0.04,
                    l2_leaf_reg=10.0,
                    nan_mode="Min",
                    random_seed=self.seed + self._n_refits,
                    thread_count=max(1, self.n_jobs) if self.n_jobs > 0 else -1,
                    verbose=False,
                    allow_writing_files=False,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est.fit(x_tr, r_tr, sample_weight=sw)
                self.models_[(tname, h)] = est
        self._n_refits += 1
        self.runtime_meta["n_refits"] = self._n_refits

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
        self.known_future_cols_ = (
            select_live_future_columns(self.spec, future) if (self.use_known_future and future) else []
        )
        self.buffer_ = _OnlineCausalHistoryBuffer(
            fit_df,
            ewma_targets=self.targets,
            ewma_horizons=self.horizons,
            alpha=EWMA_DIURNAL_ALPHA,
            future_dict=future if self.known_future_cols_ else None,
            future_pairings=self.future_pairings,
            max_h=max(self.horizons),
        )
        self._steps_since_refit = 0
        self._n_refits = 0
        self.runtime_meta = {
            "refit_every": self.refit_every,
            "half_life_hours": self.half_life_hours,
            "iterations": self.iterations,
            "n_live_exog": len(self.live_exog_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "ewma_anchor": True,
            "n_refits": 0,
        }
        self._refit_from_buffer()

    def forecast_step(
        self,
        ts: pd.Timestamp,
        row: Mapping[str, float],
        future: pd.DataFrame | None = None,
    ) -> dict[str, list[float]]:
        assert self.buffer_ is not None
        t_hour = _timestamp_to_hour_step(ts)
        self.buffer_.append(t_hour, row, future=future if self.known_future_cols_ else None)
        self._steps_since_refit += 1
        if self._steps_since_refit >= self.refit_every:
            self._refit_from_buffer()
            self._steps_since_refit = 0

        cur_src = self.buffer_.source(np.array([self.buffer_.size - 1], dtype=np.int64))
        out: dict[str, list[float]] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            preds: list[float] = []
            for h in self.horizons:
                anchor, x_raw = build_anomaly_tree_features(
                    cur_src,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    med,
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                key = (tname, h)
                if key in self.models_:
                    est = self.models_[key]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            r_hat = float(est.predict(x_raw, thread_count=1)[0])
                        except TypeError:
                            r_hat = float(est.predict(x_raw)[0])
                    val = float(anchor[0] + r_hat) if math.isfinite(r_hat) else float(anchor[0])
                else:
                    val = float(anchor[0])
                preds.append(val)
            out[tname] = preds
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            med = self.target_medians_.get(tname, 0.0)
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = build_anomaly_tree_features(
                    batch,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    med,
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=self.use_known_future,
                    known_future_cols=self.known_future_cols_,
                    future_pairings=self.future_pairings,
                )
                key = (tname, h)
                if key in self.models_:
                    est = self.models_[key]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if x_raw.shape[0] <= 8:
                            try:
                                r_hat = np.asarray(est.predict(x_raw, thread_count=1), dtype=np.float64)
                            except TypeError:
                                r_hat = np.asarray(est.predict(x_raw), dtype=np.float64)
                        else:
                            r_hat = np.asarray(est.predict(x_raw), dtype=np.float64)
                    preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
                else:
                    preds[:, hi] = anchor
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 5. Statistical Forecasting: StatsForecast MSTL + Stationary ARIMA (Track II)
# ---------------------------------------------------------------------------


class StatsForecastMSTLARIMAPredictor:
    """Nixtla StatsForecast ``MSTL(24) + ARIMA(2,0,0)`` over strictly causal 336h windows.

    Using a stationary AR(2) trend forecaster (with ``AutoARIMA(max_d=0, max_p=3, max_q=1)``
    and ``SeasonalNaive(24)`` fallbacks) prevents the 24h linear trend blowup of ETS trend
    extrapolation and improves all 10 greenhouse compartments decisively over DampedETS.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        lookback: int = 336,
        n_jobs: int = -1,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.lookback = int(lookback)
        self.n_jobs = int(n_jobs)
        self.target_medians_: dict[str, float] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

    def _run_mstl(self, df_long: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        from statsforecast import StatsForecast  # type: ignore[import-not-found]
        from statsforecast.models import ARIMA, AutoARIMA, MSTL, SeasonalNaive  # type: ignore[import-not-found]

        candidates = (
            ("ARIMA(2,0,0)", lambda: ARIMA(order=(2, 0, 0), season_length=1)),
            (
                "AutoARIMA(max_d=0,max_p=3,max_q=1)",
                lambda: AutoARIMA(season_length=1, max_d=0, max_p=3, max_q=1),
            ),
        )
        last_exc: Exception | None = None
        for label, mk_trend in candidates:
            try:
                model = MSTL(
                    season_length=24,
                    trend_forecaster=mk_trend(),
                    alias="MSTL_ARIMA",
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
                return fc, label
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"StatsForecast MSTL ARIMA failed: {last_exc}") from last_exc

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        n_origins = batch.n_origins
        lb = self.lookback
        base_ds = pd.date_range("2000-01-01", periods=lb, freq="h")
        out: dict[str, np.ndarray] = {}
        used_label = ""

        for tname in self.targets:
            med = self.target_medians_[tname]
            win = batch.window_matrix([tname], lookback=lb)[:, :, 0]
            win = _causal_impute_2d_windows(win, med)

            uid = np.repeat(np.arange(n_origins, dtype=np.int64), lb)
            ds = np.tile(base_ds.to_numpy(), n_origins)
            y = win.reshape(-1)
            df_long = pd.DataFrame({"unique_id": uid, "ds": ds, "y": y})

            fc, used_label = self._run_mstl(df_long)
            if "unique_id" not in fc.columns:
                fc = fc.reset_index()
            fc = fc.sort_values(["unique_id", "ds"], kind="mergesort")
            vals = fc["MSTL_ARIMA"].to_numpy(dtype=np.float64).reshape(n_origins, self.max_h)

            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = vals[:, h - 1]
                fb = win[:, -(24 - h) - 1] if (h < 24 and lb >= 24) else win[:, -1]
                preds[:, hi] = np.where(np.isfinite(col), col, fb)
            out[tname] = preds

        self.runtime_meta = {"trend_forecaster": used_label, "lookback": self.lookback}
        return out


# Backwards-compatible aliases
StatsForecastMSTLDampedETSPredictor = StatsForecastMSTLARIMAPredictor
StatsForecastMSTLETSPredictor = StatsForecastMSTLARIMAPredictor
OnlineEW4dDiurnalPredictor = EWMADiurnalStaticARPredictor
OnlineAnomalyRidgePredictor = OnlineEWMAAnomalyRidgePredictor


# ---------------------------------------------------------------------------
# 6. Optional AutoML: AutoGluon_TimeSeries (R2_static, gated by --include-automl)
# ---------------------------------------------------------------------------


class AutoGluonTimeSeriesPredictor:
    """Zero-leakage R2_static wrapper around ``autogluon.timeseries.TimeSeriesPredictor``."""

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
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor  # type: ignore[import-not-found]

        fit_steps = _index_to_hour_steps(fit_df.index)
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
        return out

    def close(self) -> None:
        for tmp in self._tmpdirs:
            tmp.cleanup()
        self._tmpdirs.clear()
        self.predictors_.clear()


# ---------------------------------------------------------------------------
# Method registry & dependency probes
# ---------------------------------------------------------------------------


def _pkg_available(module_name: str) -> tuple[bool, str]:
    try:
        __import__(module_name)
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


SMOKE_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "expert_equal_history",
    "EWMA_Diurnal_StaticAR",
    "Anomaly-Ridge",
    "DLinear_Proxy",
    "ExtraTrees_Anomaly",
    "LightGBM_Anomaly",
    "Online_EW4d_AdaptiveAR",
    "Online_EWMA_Anomaly_Ridge",
)

DEFAULT_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "recipe_seed_eq",
    "expert_equal_history",
    "EWMA_Diurnal_StaticAR",
    "Anomaly-Ridge",
    "DHR_TargetOnly",
    "DLinear_Proxy",
    "ExtraTrees_Anomaly",
    "LightGBM_Anomaly",
    "CatBoost_Anomaly",
    "XGBoost_Anomaly",
    "StatsForecast_MSTL_ARIMA",
    "Online_EW4d_AdaptiveAR",
    "Online_EWMA_Anomaly_Ridge",
)

FULL_CPU_METHODS: tuple[str, ...] = DEFAULT_CPU_METHODS + ("Online_ExtraTrees_Refit",)

SMOKE_CPU_METHODS_V2: tuple[str, ...] = (
    "naive",
    "past_only_expert_equal_history",
    "expert_equal_history",
    "EWMA_Diurnal_StaticAR",
    "Control_Ridge",
    "ExtraTrees_Control",
    "LightGBM_Control",
    "Online_Control_Ridge",
)

DEFAULT_CPU_METHODS_V2: tuple[str, ...] = (
    "naive",
    "recipe_seed_eq",
    "past_only_expert_equal_history",
    "expert_equal_history",
    "EWMA_Diurnal_StaticAR",
    "Anomaly-Ridge",
    "Control_Ridge",
    "DLinear_Proxy",
    "ExtraTrees_Control",
    "LightGBM_Control",
    "CatBoost_Control",
    "XGBoost_Control",
    "StatsForecast_MSTL_ARIMA",
    "Online_EW4d_AdaptiveAR",
    "Online_Control_Ridge",
    "Online_ExtraTrees_Refit",
    "Online_CatBoost",
)

FULL_CPU_METHODS_V2: tuple[str, ...] = DEFAULT_CPU_METHODS_V2

ALL_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "recipe_seed",
    "recipe_seed_eq",
    "expert",
    "expert_equal_history",
    "past_only_expert",
    "past_only_expert_equal_history",
    "EWMA_Diurnal_StaticAR",
    "Anomaly-Ridge",
    "Control_Ridge",
    "DHR_TargetOnly",
    "DLinear_Proxy",
    "ExtraTrees_Anomaly",
    "LightGBM_Anomaly",
    "CatBoost_Anomaly",
    "XGBoost_Anomaly",
    "ExtraTrees_Control",
    "LightGBM_Control",
    "CatBoost_Control",
    "XGBoost_Control",
    "StatsForecast_MSTL_ARIMA",
    "Online_EW4d_AdaptiveAR",
    "Online_EWMA_Anomaly_Ridge",
    "Online_Control_Ridge",
    "Online_ExtraTrees_Refit",
    "Online_CatBoost",
    "AutoGluon_TimeSeries",
)


def _method_spec(
    method: str,
    *,
    seed: int,
    n_jobs: int,
    automl_time_limit: int,
) -> tuple[str, str, Callable[..., Any] | str, str | None, dict[str, Any]]:
    """Return ``(regime, track, make_predictor_or_builtin, optional_pkg_name, extra_meta)``."""
    if method == "naive":
        return "R1_cal_fit", TRACK_BUILTIN, "naive", None, {"family": "builtin"}
    if method == "recipe_seed":
        return "R1_cal_fit", TRACK_BUILTIN, "recipe_seed", None, {"family": "builtin"}
    if method == "recipe_seed_eq":
        return "R2_static", TRACK_BUILTIN, "recipe_seed_eq", None, {"family": "builtin"}
    if method == "expert":
        return "R1_cal_fit", TRACK_BUILTIN, "expert", None, {"family": "builtin"}
    if method == "expert_equal_history":
        return "R2_static", TRACK_BUILTIN, "expert_equal_history", None, {"family": "builtin"}
    if method == "past_only_expert":
        return "R1_cal_fit", TRACK_BUILTIN, "past_only_expert", None, {"family": "builtin", "past_only": True}
    if method == "past_only_expert_equal_history":
        return (
            "R2_static",
            TRACK_BUILTIN,
            "past_only_expert_equal_history",
            None,
            {"family": "builtin", "past_only": True},
        )
    if method == "EWMA_Diurnal_StaticAR":
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec: EWMADiurnalStaticARPredictor(spec, alpha=EWMA_DIURNAL_ALPHA, ridge_lambda=1.0),
            None,
            {"family": "statistical_linear", "alpha": EWMA_DIURNAL_ALPHA, "ridge_lambda": 1.0, "frozen_ar": True},
        )
    if method == "Online_EW4d_AdaptiveAR":
        return (
            "R3_online",
            TRACK_R3_ONLINE,
            lambda spec: OnlineEW4dAdaptiveARPredictor(
                spec, alpha=EWMA_DIURNAL_ALPHA, ridge_lambda=1.0, refit_every=72, half_life_hours=336.0
            ),
            None,
            {
                "family": "online_statistical",
                "alpha": EWMA_DIURNAL_ALPHA,
                "ridge_lambda": 1.0,
                "refit_every": 72,
                "half_life_hours": 336.0,
            },
        )
    if method == "Online_EWMA_Anomaly_Ridge":
        return (
            "R3_online",
            TRACK_R3_ONLINE,
            lambda spec: OnlineEWMAAnomalyRidgePredictor(
                spec, alpha=50.0, refit_every=24, half_life_hours=336.0, use_known_future=False
            ),
            None,
            {
                "family": "online_linear",
                "alpha": 50.0,
                "refit_every": 24,
                "half_life_hours": 336.0,
                "ewma_anchor": True,
                "use_known_future": False,
            },
        )
    if method == "Online_Control_Ridge":
        return (
            "R3_online",
            TRACK_R3_ONLINE,
            lambda spec: OnlineEWMAAnomalyRidgePredictor(
                spec, alpha=50.0, refit_every=24, half_life_hours=336.0, use_known_future=True
            ),
            None,
            {
                "family": "online_linear",
                "alpha": 50.0,
                "refit_every": 24,
                "half_life_hours": 336.0,
                "ewma_anchor": True,
                "use_known_future": True,
            },
        )
    if method == "Online_ExtraTrees_Refit":
        return (
            "R3_online",
            TRACK_R3_ONLINE,
            lambda spec, seed=seed: OnlineExtraTreesRefitPredictor(
                spec,
                seed=seed,
                n_jobs=n_jobs,
                n_estimators=100,
                refit_every=168,
                half_life_hours=504.0,
                use_known_future=True,
            ),
            None,
            {
                "family": "online_tree",
                "n_estimators": 100,
                "refit_every": 168,
                "half_life_hours": 504.0,
                "ewma_anchor": True,
            },
        )
    if method == "Online_CatBoost":
        return (
            "R3_online",
            TRACK_R3_ONLINE,
            lambda spec, seed=seed: OnlineCatBoostRefitPredictor(
                spec,
                seed=seed,
                n_jobs=n_jobs,
                iterations=220,
                refit_every=168,
                half_life_hours=504.0,
                use_known_future=True,
            ),
            "catboost",
            {
                "family": "online_gbdt",
                "iterations": 220,
                "refit_every": 168,
                "half_life_hours": 504.0,
                "ewma_anchor": True,
                "use_known_future": True,
            },
        )
    if method == "Anomaly-Ridge":
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec: AnomalyLinearPredictor(spec, variant="Anomaly-Ridge", alpha=50.0, use_known_future=False),
            None,
            {"family": "linear_anomaly", "alpha": 50.0, "ewma_anchor": True, "fit_only_safe_exog": True},
        )
    if method == "Control_Ridge":
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec: AnomalyLinearPredictor(spec, variant="Control_Ridge", alpha=50.0, use_known_future=True),
            None,
            {
                "family": "linear_control",
                "alpha": 50.0,
                "ewma_anchor": True,
                "fit_only_safe_exog": True,
                "use_known_future": True,
            },
        )
    if method == "DHR_TargetOnly":
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec: AnomalyLinearPredictor(spec, variant="DHR_TargetOnly", alpha=50.0),
            None,
            {"family": "statistical_linear", "alpha": 50.0, "ewma_anchor": True},
        )
    if method == "DLinear_Proxy":
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec: AnomalyLinearPredictor(spec, variant="DLinear_Proxy", alpha=50.0),
            None,
            {
                "family": "decomposition_linear",
                "alpha": 50.0,
                "lookback": 48,
                "kernel": 25,
                "shared_scale": True,
                "collinear_col_dropped": True,
            },
        )
    if method in ("ExtraTrees_Anomaly", "ExtraTrees_Control"):
        use_kf = method.endswith("_Control")
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec, seed=seed, m=method, kf=use_kf: AnomalyTreePredictor(
                spec, kind=m, seed=seed, n_jobs=n_jobs, use_known_future=kf
            ),
            None,
            {
                "family": "tree_ensemble",
                "native_nan": False,
                "winsorize": "1-99%",
                "ewma_anchor": True,
                "stationary_exog_only": True,
                "use_known_future": use_kf,
            },
        )
    if method in ("LightGBM_Anomaly", "LightGBM_Control"):
        use_kf = method.endswith("_Control")
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec, seed=seed, m=method, kf=use_kf: AnomalyTreePredictor(
                spec, kind=m, seed=seed, n_jobs=n_jobs, use_known_future=kf
            ),
            "lightgbm",
            {
                "family": "gbdt",
                "native_nan": True,
                "temporal_early_stopping": True,
                "embargo": "horizon+24h",
                "full_fit_refit": True,
                "ewma_anchor": True,
                "stationary_exog_only": True,
                "use_known_future": use_kf,
            },
        )
    if method in ("CatBoost_Anomaly", "CatBoost_Control"):
        use_kf = method.endswith("_Control")
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec, seed=seed, m=method, kf=use_kf: AnomalyTreePredictor(
                spec, kind=m, seed=seed, n_jobs=n_jobs, use_known_future=kf
            ),
            "catboost",
            {
                "family": "gbdt",
                "native_nan": True,
                "temporal_early_stopping": True,
                "embargo": "horizon+24h",
                "full_fit_refit": True,
                "ewma_anchor": True,
                "stationary_exog_only": True,
                "use_known_future": use_kf,
            },
        )
    if method in ("XGBoost_Anomaly", "XGBoost_Control"):
        use_kf = method.endswith("_Control")
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec, seed=seed, m=method, kf=use_kf: AnomalyTreePredictor(
                spec, kind=m, seed=seed, n_jobs=n_jobs, use_known_future=kf
            ),
            "xgboost",
            {
                "family": "gbdt",
                "native_nan": True,
                "temporal_early_stopping": True,
                "embargo": "horizon+24h",
                "full_fit_refit": True,
                "ewma_anchor": True,
                "stationary_exog_only": True,
                "use_known_future": use_kf,
            },
        )
    if method == "StatsForecast_MSTL_ARIMA":
        sf_jobs = n_jobs if n_jobs > 0 else max(1, min(os.cpu_count() or 1, 4))
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec: StatsForecastMSTLARIMAPredictor(spec, lookback=336, n_jobs=sf_jobs),
            "statsforecast",
            {"family": "statistical_forecasting", "lookback": 336, "model": "MSTL(24)+ARIMA(2,0,0)"},
        )
    if method == "AutoGluon_TimeSeries":
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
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


def _parse_seed_list(seeds_arg: Sequence[str] | None, fallback_seed: int) -> list[int]:
    tokens = _parse_csv_or_list(seeds_arg)
    if not tokens:
        return [int(fallback_seed)]
    return [int(tok) for tok in tokens]


def _fmt_score(val: float | None) -> str:
    return f"{val:+.4f}" if isinstance(val, (int, float)) and math.isfinite(val) else "   N/A"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-leakage CPU external baselines on EcologyRSI-DSH greenhouse datasets (model_selection)."
    )
    parser.add_argument(
        "--protocol",
        choices=VALID_PROTOCOLS,
        default="v1",
        help="Benchmark protocol: v1 (legacy past-only), v2 (Control World Model @1), or v2_disjoint (Control World Model @2).",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "standard", "full"),
        default="standard",
        help="Execution preset: smoke (1 ep, 96 origins), standard (default), or full.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Greenhouse datasets to run (comma or space separated). Default depends on --protocol.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of methods to run (comma or space separated). Default depends on --protocol and --mode.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional episode names or full task refs to evaluate (comma or space separated).",
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=None,
        help="Optional cap on eligible origins per task (smoke mode defaults to 96 when unset).",
    )
    parser.add_argument(
        "--probe-sample-size",
        type=int,
        default=DEFAULT_PROBE_SAMPLE_SIZE,
        help=f"Origin subsample size for v2 counterfactual probes (default: {DEFAULT_PROBE_SAMPLE_SIZE}).",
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
        default=None,
        help=(
            f"Output directory for result JSONs "
            f"(default: {DEFAULT_RESULTS_DIR} for v1, results_v2_control for v2, results_v2_control_disjoint for v2_disjoint)."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to ECOGYM_DATA_ROOT containing greenhouse/agc_* folders.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute methods even if complete JSON exists.")
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable atomic per-task checkpoints under <results_dir>/<dataset>/.tasks/.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Primary random seed (default: 0).")
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Optional multi-seed list (comma or space separated, e.g. 0,1,2).",
    )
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

    protocol = str(args.protocol)
    valid_ds = GREENHOUSE_DATASETS + GREENHOUSE_DATASETS_V2
    proto_ds = datasets_for_protocol(protocol, domain="greenhouse")
    datasets = (
        _parse_csv_or_list(args.datasets)
        if args.datasets
        else list(proto_ds)
    )
    for ds in datasets:
        if ds not in valid_ds:
            parser.error(f"Unknown greenhouse dataset {ds!r}; expected subset of {valid_ds}")
        if ds not in proto_ds:
            parser.error(
                f"Greenhouse dataset {ds!r} is incompatible with --protocol {protocol!r}; expected subset of {proto_ds}"
            )

    results_dir = args.results_dir if args.results_dir is not None else default_results_dir(protocol)

    if args.methods:
        methods = _parse_csv_or_list(args.methods)
        for m in methods:
            if m not in ALL_CPU_METHODS:
                parser.error(f"Unknown method {m!r}; available: {', '.join(ALL_CPU_METHODS)}")
    elif is_v2_protocol(protocol):
        if args.mode == "smoke":
            methods = list(SMOKE_CPU_METHODS_V2)
        elif args.mode == "full":
            methods = list(FULL_CPU_METHODS_V2)
            if args.include_automl and "AutoGluon_TimeSeries" not in methods:
                methods.append("AutoGluon_TimeSeries")
        else:
            methods = list(DEFAULT_CPU_METHODS_V2)
            if args.include_automl and "AutoGluon_TimeSeries" not in methods:
                methods.append("AutoGluon_TimeSeries")
    elif args.mode == "smoke":
        methods = list(SMOKE_CPU_METHODS)
    elif args.mode == "full":
        methods = list(FULL_CPU_METHODS)
        if args.include_automl and "AutoGluon_TimeSeries" not in methods:
            methods.append("AutoGluon_TimeSeries")
    else:
        methods = list(DEFAULT_CPU_METHODS)
        if args.include_automl and "AutoGluon_TimeSeries" not in methods:
            methods.append("AutoGluon_TimeSeries")

    requested_tasks = _parse_csv_or_list(args.tasks) if args.tasks else None
    max_origins = args.max_origins
    if args.mode == "smoke" and max_origins is None:
        max_origins = 96

    seeds = _parse_seed_list(args.seeds, args.seed)
    primary_seed = seeds[0]
    checkpoint_tasks = not args.no_checkpoint

    print(
        f"[greenhouse-cpu] protocol={protocol} | mode={args.mode} | datasets={datasets} | methods={len(methods)} | "
        f"seeds={seeds} | max_origins={max_origins or 'all'} | results_dir={results_dir} | "
        f"data_root={args.data_root or 'auto'} | n_jobs={args.n_jobs}",
        flush=True,
    )

    had_error = False
    for ds in datasets:
        ds_tasks = requested_tasks
        if ds_tasks is None and args.mode == "smoke":
            ds_tasks = [task_episode(dataset_tasks(ds, split="all")[0])]

        print(
            f"\n=== Dataset: {ds} (stage=model_selection, tasks={ds_tasks or 'all'}, max_origins={max_origins or 'all'}) ===",
            flush=True,
        )
        for method in methods:
            regime, track, make_pred, opt_pkg, extra_meta = _method_spec(
                method,
                seed=primary_seed,
                n_jobs=args.n_jobs,
                automl_time_limit=args.automl_time_limit,
            )
            if opt_pkg is not None:
                ok_pkg, err_pkg = _pkg_available(opt_pkg)
                if not ok_pkg:
                    reason = f"Optional package {opt_pkg!r} unavailable ({err_pkg})"
                    print(f"  [SKIP] {method:30s} ({regime:9s} | {track:17s}) -> {reason}", flush=True)
                    record_skipped_method(
                        ds,
                        method=method,
                        regime=regime,
                        track=track,
                        reason=reason,
                        hardware="cpu",
                        results_dir=results_dir,
                        protocol=protocol,
                        extra_meta=extra_meta,
                    )
                    continue

            payload = evaluate_dataset(
                ds,
                make_pred,
                method=method,
                regime=regime,
                track=track,
                hardware="cpu",
                results_dir=results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=primary_seed,
                seeds=seeds if len(seeds) > 1 else None,
                tasks=ds_tasks,
                max_origins=max_origins,
                protocol=protocol,
                probe_sample_size=args.probe_sample_size,
                checkpoint_tasks=checkpoint_tasks,
                catch_errors=True,
                extra_meta=extra_meta,
            )
            status = payload.get("status", "unknown")
            if status != "ok":
                had_error = True
            h_all = (payload.get("horizon_means") or {}).get("all") or {}
            h_str = "/".join(_fmt_score(h_all.get(str(h))).strip() for h in (1, 6, 24))
            probe_sum = payload.get("probe_summary") or {}
            if isinstance(probe_sum, Mapping) and "all" in probe_sum and isinstance(probe_sum["all"], Mapping):
                probe_sum = probe_sum["all"]
            probe_tag = ""
            if isinstance(probe_sum, Mapping) and probe_sum.get("pass_rate") is not None:
                probe_tag = f" | probe={100.0 * float(probe_sum['pass_rate']):4.0f}%"
                if probe_sum.get("active_control_pass_rate") is not None:
                    probe_tag += f" ac={100.0 * float(probe_sum['active_control_pass_rate']):4.0f}%"
            print(
                f"  [{status.upper():7s}] {method:30s} ({regime:9s} | {track:17s}) | "
                f"train={_fmt_score(payload.get('train_mean'))} "
                f"holdout={_fmt_score(payload.get('holdout_mean'))} "
                f"all={_fmt_score(payload.get('all_mean'))} | "
                f"1/6/24h={h_str}{probe_tag} | cov={payload.get('coverage_min', 0.0):.3f} | "
                f"{payload.get('wall_seconds', 0.0):.2f}s",
                flush=True,
            )
            if payload.get("error"):
                print(f"           error: {payload['error'][:300]}", flush=True)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
