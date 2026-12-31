#!/usr/bin/env python3
"""CPU external baseline suite for Microcosm algae datasets (B1 & B2).

Strictly evaluates ONLY on ``stage == "model_selection"`` via
``benchmarks.external_baselines.core`` (never touches ``validation`` or
``final_test``).

Domain invariants enforced across every method:
1. Structural inoculation zero gating: ``inoc_<sp>_frac == 0 -> 0.0``.
2. Well-boundary integrity: never cross the 3-day NaN barriers between 12-day
   wells when computing lags or training labels.
3. Day 1 ``dy1`` discipline: never zero-impute Day 1 ``dy1`` into tabular
   training rows (all eligible origins have ``culture_day in [2..9]``).
4. B2 Day 8 failed-snapshot NaN handling: preserve Day 9 rows cleanly via
   native NaN (GBDTs / TabFMs / AutoGluon) or a strictly causal ``culture_day>=2``
   lag-2 fallback + missingness indicator (dense sklearn models), never
   interpolating across wells.
5. Environment generality: automatically detect varying environmental drivers
   strictly from ``fit_df`` (handles both phosphorus-varying regimes and
   constant-P white-light ``nd_filter_level`` gradients without hardcoding P).
6. Exact physical 25x serial-transfer dilution operator at Day 6 -> 7:
   ``y(6+) = log10(1 + max(10**y(6-) - 1, 0) / 25.0)``.
7. Fair community-pair-grouped K-fold CV across GBDTs, linear, kernel, and
   ecological dynamical baselines so both environmental replicates of a
   community stay strictly in the same CV fold (zero same-well leakage).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

# Ensure repo root and src/ are importable regardless of working directory / invocation style.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from benchmarks.external_baselines.core import (
    DEFAULT_PROBE_SAMPLE_SIZE,
    DEFAULT_RESULTS_DIR,
    MICROCOSM_DATASETS,
    MICROCOSM_DATASETS_V2,
    MICROCOSM_DATASETS_V2_DISJOINT,
    TRACK_BUILTIN,
    TRACK_R2_SCRATCH,
    TRACK_R3_ONLINE,
    VALID_PROTOCOLS,
    CausalBatch,
    dataset_tasks,
    datasets_for_protocol,
    default_results_dir,
    detect_hardware,
    evaluate_dataset,
    is_v2_protocol,
    record_skipped_method,
)

# ---------------------------------------------------------------------------
# Shared domain constants & zero-leakage feature / physics / CV helpers
# (also imported by microcosm_gpu.py)
# ---------------------------------------------------------------------------

ENV_CANDIDATE_COLS: tuple[str, ...] = (
    "phosphorus_wc_pct",
    "nd_filter_level",
    "temperature_c",
    "nitrogen_wc_pct",
    "light_white",
    "light_red",
    "light_blue",
    "light_red_blue",
)

DILUTION_COL_BY_HORIZON: dict[int, str] = {
    1: "dilution_next_1d",
    2: "dilution_within_2d",
    3: "dilution_within_3d",
}

TARGET_BOUNDS: tuple[float, float] = (0.0, 8.0)
DILUTION_FACTOR: float = 25.0
LN10: float = math.log(10.0)


def apply_physical_dilution(y: np.ndarray | float, factor: float = DILUTION_FACTOR) -> np.ndarray | float:
    """Exact physical serial-transfer dilution in ``log10(1 + x)`` space.

    Maps pre-transfer ``y(6-)`` to post-transfer ``y(6+) = log10(1 + max(10**y - 1, 0) / factor)``
    using numerically stable ``expm1`` / ``log1p`` arithmetic.
    """
    is_scalar = np.ndim(y) == 0
    arr = np.asarray(y, dtype=np.float64)
    clipped = np.clip(arr, TARGET_BOUNDS[0], TARGET_BOUNDS[1])
    x_lin = np.maximum(np.expm1(clipped * LN10), 0.0)
    y_post = np.log1p(x_lin / float(factor)) / LN10
    if is_scalar:
        return float(y_post)
    return y_post


def inoc_col_for(target: str) -> str:
    """Map target column ``log_<sp>`` to inoculation fraction column ``inoc_<sp>_frac``."""
    stem = target[4:] if target.startswith("log_") else target
    return f"inoc_{stem}_frac"


def dilution_col_for(horizon: int) -> str:
    if horizon in DILUTION_COL_BY_HORIZON:
        return DILUTION_COL_BY_HORIZON[horizon]
    return "dilution_within_3d"


def detect_varying_env_cols(fit_df: pd.DataFrame) -> tuple[str, ...]:
    """Detect non-constant environmental driver columns strictly from ``fit_df``."""
    varying: list[str] = []
    for col in ENV_CANDIDATE_COLS:
        if col not in fit_df.columns:
            continue
        vals = fit_df[col].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size > 1 and float(np.std(finite)) > 1e-12:
            varying.append(col)
    return tuple(varying)


def df_day_steps(df: pd.DataFrame) -> np.ndarray:
    """Convert a daily DatetimeIndex to exact integer day offsets (unit-agnostic across pandas 2/3)."""
    return ((df.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1)).to_numpy(dtype=np.int64)


def ts_day_step(ts: pd.Timestamp) -> int:
    """Convert a single Timestamp to exact integer day offset (unit-agnostic across pandas 2/3)."""
    return int((pd.Timestamp(ts) - pd.Timestamp("1970-01-01")) // pd.Timedelta(days=1))


def safe_clip(values: np.ndarray) -> np.ndarray:
    return np.clip(values, TARGET_BOUNDS[0], TARGET_BOUNDS[1])


def assign_well_and_community_groups(fit_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Assign contiguous ``well_id`` and community ``group_id`` strictly inside ``fit_df``.

    - On v1 episodes (which expose ``post_dilution`` and pair 2 treatments per community),
      uses ``group_id = well_id // 2``.
    - On v2 Control World Model episodes (4/8/16 treatments per community), groups wells
      by exact inoculation signature ``inoc_*_frac`` so every environmental replicate of
      a community stays strictly in the same CV fold.
    """
    steps = df_day_steps(fit_df)
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    n = len(fit_df)
    row_well = np.full(n, -1, dtype=np.int64)
    cur_well = -1
    prev_i = -1
    for i in range(n):
        cd = cd_arr[i]
        if not np.isfinite(cd):
            prev_i = -1
            continue
        if prev_i < 0 or (steps[i] - steps[prev_i] != 1) or (cd <= cd_arr[prev_i]):
            cur_well += 1
        row_well[i] = cur_well
        prev_i = i

    if "post_dilution" not in fit_df.columns:
        inoc_cols = [c for c in fit_df.columns if str(c).startswith("inoc_") and str(c).endswith("_frac")]
        if inoc_cols:
            inoc_mat = np.column_stack([fit_df[c].to_numpy(dtype=np.float64) for c in inoc_cols])
            sig_to_gid: dict[tuple[float, ...], int] = {}
            well_to_gid: dict[int, int] = {}
            for i in range(n):
                wid = int(row_well[i])
                if wid < 0 or wid in well_to_gid:
                    continue
                row_v = inoc_mat[i]
                if not np.all(np.isfinite(row_v)):
                    continue
                sig = tuple(round(float(v), 4) for v in row_v)
                if sig not in sig_to_gid:
                    sig_to_gid[sig] = len(sig_to_gid)
                well_to_gid[wid] = sig_to_gid[sig]
            if len(sig_to_gid) >= 2:
                row_group = np.array(
                    [well_to_gid.get(int(w), int(w // 2)) if int(w) >= 0 else -1 for w in row_well],
                    dtype=np.int64,
                )
                return row_well, row_group

    row_group = np.where(row_well >= 0, row_well // 2, -1)
    return row_well, row_group


def extract_fit_microcosm_schedule(
    fit_df: pd.DataFrame,
    horizons: Sequence[int],
    future: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Extract strictly causal ``(post_dilution, days_since_dilution, dil_by_h, step_dil_next)`` for v1 or v2 ``fit_df``."""
    n = len(fit_df)
    steps = df_day_steps(fit_df)
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)

    if "post_dilution" in fit_df.columns and "days_since_dilution" in fit_df.columns:
        pd_arr = fit_df["post_dilution"].to_numpy(dtype=np.float64)
        dsd_arr = fit_df["days_since_dilution"].to_numpy(dtype=np.float64)
    else:
        pd_arr = np.full(n, np.nan, dtype=np.float64)
        dsd_arr = np.full(n, np.nan, dtype=np.float64)
        dil_ev = (
            fit_df["dilution_event"].to_numpy(dtype=np.float64)
            if "dilution_event" in fit_df.columns
            else np.zeros(n, dtype=np.float64)
        )
        in_post = False
        dsd_val = 0.0
        prev_i = -1
        for i in range(n):
            cd = cd_arr[i]
            if not np.isfinite(cd):
                in_post = False
                dsd_val = 0.0
                prev_i = -1
                continue
            if prev_i < 0 or (steps[i] - steps[prev_i] != 1) or (cd <= cd_arr[prev_i]):
                in_post = False
                dsd_val = 0.0
            if np.isfinite(dil_ev[i]) and dil_ev[i] > 0.5:
                in_post = True
                dsd_val = 1.0
            elif in_post:
                dsd_val += 1.0
            elif "dilution_event" not in fit_df.columns and cd >= 7.0:
                in_post = True
                dsd_val = max(1.0, cd - 6.0)
            pd_arr[i] = 1.0 if in_post else 0.0
            dsd_arr[i] = dsd_val
            prev_i = i

    dil_arrays: dict[int, np.ndarray] = {}
    has_fut_dil = future is not None and "dilution_event" in future
    fut_dil = np.asarray(future["dilution_event"], dtype=np.float64) if has_fut_dil and future is not None else None

    for h in horizons:
        if fut_dil is not None and fut_dil.ndim == 2 and fut_dil.shape[0] == n and fut_dil.shape[1] >= int(h):
            sl = fut_dil[:, : int(h)]
            any_fin = np.any(np.isfinite(sl), axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mx = np.nanmax(sl, axis=1)
            dil_arrays[int(h)] = np.where(any_fin, (mx > 0.5).astype(np.float64), np.nan)
        elif dilution_col_for(int(h)) in fit_df.columns:
            dil_arrays[int(h)] = fit_df[dilution_col_for(int(h))].to_numpy(dtype=np.float64)
        else:
            arr = np.full(n, np.nan, dtype=np.float64)
            ok = np.isfinite(cd_arr)
            arr[ok] = ((cd_arr[ok] < 7.0) & (cd_arr[ok] + float(h) >= 7.0)).astype(np.float64)
            dil_arrays[int(h)] = arr

    if fut_dil is not None and fut_dil.ndim == 2 and fut_dil.shape[0] == n and fut_dil.shape[1] >= 1:
        step_dil_next = np.where(np.isfinite(fut_dil[:, 0]), (fut_dil[:, 0] > 0.5).astype(np.float64), 0.0)
    elif "dilution_event" in fit_df.columns:
        dil_ev = fit_df["dilution_event"].to_numpy(dtype=np.float64)
        step_dil_next = np.zeros(n, dtype=np.float64)
        for i in range(n - 1):
            if (
                np.isfinite(cd_arr[i])
                and np.isfinite(cd_arr[i + 1])
                and (steps[i + 1] - steps[i] == 1)
                and (cd_arr[i + 1] - cd_arr[i] == 1.0)
                and np.isfinite(dil_ev[i + 1])
                and dil_ev[i + 1] > 0.5
            ):
                step_dil_next[i] = 1.0
    else:
        step_dil_next = np.where(np.isfinite(cd_arr) & (cd_arr == 6.0), 1.0, 0.0)

    return pd_arr, dsd_arr, dil_arrays, step_dil_next


def extract_batch_microcosm_schedule(
    batch: CausalBatch,
    horizons: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Extract strictly causal ``(post_dilution, days_since_dilution, dil_by_h)`` for v1 or v2 ``CausalBatch``."""
    n_orig = batch.n_origins
    avail_cols = set(batch.columns)
    avail_fut = set(batch.future_columns)
    cd0 = batch.current("culture_day")

    if "post_dilution" in avail_cols and "days_since_dilution" in avail_cols:
        pd0 = batch.current("post_dilution")
        dsd0 = batch.current("days_since_dilution")
    else:
        pd0 = np.full(n_orig, np.nan, dtype=np.float64)
        dsd0 = np.full(n_orig, np.nan, dtype=np.float64)
        if "dilution_event" in avail_cols:
            win_cd = batch.window_matrix(["culture_day"], lookback=12)[:, :, 0]
            win_de = batch.window_matrix(["dilution_event"], lookback=12)[:, :, 0]
            for i in range(n_orig):
                c0 = cd0[i]
                if not np.isfinite(c0):
                    continue
                dsd_val = 0.0
                in_post = False
                # Scan backwards inside the same well (culture_day decreases by 1 per lag)
                for lag_k in range(12):
                    idx_w = 11 - lag_k
                    ck = win_cd[i, idx_w]
                    if not np.isfinite(ck) or abs((c0 - float(lag_k)) - ck) > 1e-6:
                        break
                    dk = win_de[i, idx_w]
                    if np.isfinite(dk) and dk > 0.5:
                        in_post = True
                        dsd_val = float(lag_k + 1)
                        break
                pd0[i] = 1.0 if in_post else 0.0
                dsd0[i] = dsd_val
        else:
            ok = np.isfinite(cd0)
            pd0[ok] = (cd0[ok] >= 7.0).astype(np.float64)
            dsd0[ok] = np.maximum(0.0, cd0[ok] - 6.0)

    dil_map: dict[int, np.ndarray] = {}
    for h in horizons:
        if batch.has_known_future and "dilution_event" in avail_fut:
            traj = batch.future_trajectory(["dilution_event"], max_h=int(h))[:, :, 0]
            any_fin = np.any(np.isfinite(traj), axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mx = np.nanmax(traj, axis=1)
            dil_map[int(h)] = np.where(any_fin, (mx > 0.5).astype(np.float64), np.nan)
        elif dilution_col_for(int(h)) in avail_cols:
            dil_map[int(h)] = batch.current(dilution_col_for(int(h)))
        else:
            arr = np.full(n_orig, np.nan, dtype=np.float64)
            ok = np.isfinite(cd0)
            arr[ok] = ((cd0[ok] < 7.0) & (cd0[ok] + float(h) >= 7.0)).astype(np.float64)
            dil_map[int(h)] = arr

    return pd0, dsd0, dil_map


def extract_batch_env_matrix_for_horizon(
    batch: CausalBatch,
    vary_env: Sequence[str],
    horizon: int,
) -> np.ndarray:
    """Return ``(n_origins, len(vary_env))`` env matrix reading known-future at ``horizon`` when available."""
    n_orig = batch.n_origins
    if not vary_env:
        return np.zeros((n_orig, 0), dtype=np.float64)
    avail_fut = set(batch.future_columns)
    cols: list[np.ndarray] = []
    for c in vary_env:
        cur = batch.current(c)
        if batch.has_known_future and c in avail_fut:
            fv = batch.future_known(c, int(horizon))
            cols.append(np.where(np.isfinite(fv), fv, cur))
        else:
            cols.append(cur)
    return np.column_stack(cols)


def extract_fit_env_matrix_for_horizon(
    fit_df: pd.DataFrame,
    vary_env: Sequence[str],
    horizon: int,
    future: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Return ``(n_fit, len(vary_env))`` env matrix reading fit known-future at ``horizon`` when available."""
    n = len(fit_df)
    if not vary_env:
        return np.zeros((n, 0), dtype=np.float64)
    cols: list[np.ndarray] = []
    h_idx = int(horizon) - 1
    for c in vary_env:
        cur = fit_df[c].to_numpy(dtype=np.float64)
        if future is not None and c in future:
            farr = np.asarray(future[c], dtype=np.float64)
            if farr.ndim == 2 and farr.shape[0] == n and farr.shape[1] > h_idx:
                fv = farr[:, h_idx]
                cols.append(np.where(np.isfinite(fv), fv, cur))
                continue
        cols.append(cur)
    return np.column_stack(cols)


def make_group_val_folds(groups: np.ndarray, n_folds: int = 5) -> list[np.ndarray]:
    """Deterministic community/well-grouped validation index splits (disjoint groups per fold)."""
    grp = np.asarray(groups, dtype=np.int64)
    unique_g = np.unique(grp)
    k = min(int(n_folds), int(unique_g.size))
    if k < 2:
        return []
    g_to_fold = {int(g): idx % k for idx, g in enumerate(unique_g)}
    fold_ids = np.array([g_to_fold[int(g)] for g in grp], dtype=np.int64)
    folds = [np.flatnonzero(fold_ids == f) for f in range(k)]
    return [f for f in folds if 0 < f.size < grp.size]


def compute_fit_baseline_rmse(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    *,
    floor: float = 0.15,
) -> np.ndarray:
    """Compute fit-only persistence baseline RMSE matrix of shape ``(n_targets, n_horizons)``.

    Evaluates strictly on active inoculated rows within the same well (``culture_day >= 2``)
    so multi-horizon neural models can weight squared errors proportionally to ``ecogym``'s
    equal-weight per-cell RMSE skill metric.
    """
    steps = df_day_steps(fit_df)
    n = len(fit_df)
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    out = np.full((len(targets), len(horizons)), 0.5, dtype=np.float64)
    for si, tname in enumerate(targets):
        y_arr = fit_df[tname].to_numpy(dtype=np.float64)
        inoc_arr = fit_df[inoc_col_for(tname)].to_numpy(dtype=np.float64)
        for hi, h in enumerate(horizons):
            sq_errs: list[float] = []
            for i in range(n - h):
                cd, cd_f = cd_arr[i], cd_arr[i + h]
                if not (
                    np.isfinite(cd)
                    and cd >= 2.0
                    and np.isfinite(cd_f)
                    and (steps[i + h] - steps[i] == h)
                    and (cd_f - cd == float(h))
                ):
                    continue
                if not np.isfinite(inoc_arr[i]) or inoc_arr[i] <= 0.0:
                    continue
                if np.isfinite(y_arr[i]) and np.isfinite(y_arr[i + h]):
                    sq_errs.append(float((y_arr[i + h] - y_arr[i]) ** 2))
            if sq_errs:
                out[si, hi] = max(float(math.sqrt(float(np.mean(sq_errs)))), float(floor))
    return out


def default_persistence_matrix(
    batch: CausalBatch, targets: Sequence[str], horizons: Sequence[int]
) -> dict[str, np.ndarray]:
    """Initialize predictions with structural inoculation zero gating + persistence fallback."""
    out: dict[str, np.ndarray] = {}
    n_h = len(horizons)
    for target in targets:
        y0 = batch.current(target)
        inoc = batch.current(inoc_col_for(target))
        absent = (~np.isfinite(inoc)) | (inoc <= 0.0)
        base = np.where(absent, 0.0, np.where(np.isfinite(y0), safe_clip(y0), 0.0))
        out[target] = np.repeat(base[:, None], n_h, axis=1)
    return out


def enforce_zero_gating_batch(
    preds: dict[str, np.ndarray],
    batch: CausalBatch,
    targets: Sequence[str],
) -> dict[str, np.ndarray]:
    """Enforce structural inoculation zero gating and finite physical bounds."""
    for target in targets:
        inoc = batch.current(inoc_col_for(target))
        y0 = batch.current(target)
        absent = (~np.isfinite(inoc)) | (inoc <= 0.0)
        arr = np.asarray(preds[target], dtype=np.float64).copy()
        fallback = np.where(np.isfinite(y0), safe_clip(y0), 0.0)[:, None]
        arr = np.where(np.isfinite(arr), arr, fallback)
        arr = safe_clip(arr)
        arr[absent, :] = 0.0
        preds[target] = arr
    return preds


def pooled_feature_names(
    targets: Sequence[str], vary_env: Sequence[str], *, include_y_vec: bool = True
) -> list[str]:
    names = [f"is_sp_{t}" for t in targets]
    names.extend(
        [
            "y0",
            "dy1",
            "dy1_missing",
            "inoc_self",
            "log_total_density",
            "dtot1",
            "comp_sum",
            "richness",
            "culture_day",
            "post_dilution",
            "days_since_dilution",
            "dil_h",
            "dil_h_x_y0",
            "target_post_dil",
        ]
    )
    names.extend(f"env_{c}" for c in vary_env)
    if include_y_vec:
        names.extend(f"vec_{t}" for t in targets)
    return names


def build_pooled_train_arrays_with_groups(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    vary_env: Sequence[str],
    *,
    native_nan: bool = False,
    include_y_vec: bool = True,
    future: Mapping[str, np.ndarray] | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build cross-species pooled training tables ``(X, y_direct, y_anchor, groups)`` per horizon.

    Strictly uses rows within ``fit_df`` (``t < stage_start``), enforces
    ``culture_day >= 2`` (never injecting Day 1 ``dy1=0`` rows), never crosses
    well boundaries, trains only on inoculated active species rows, and attaches
    community ``group_id`` aligned 1-to-1 with every row.
    """
    steps = df_day_steps(fit_df)
    _, row_group = assign_well_and_community_groups(fit_df)
    n = len(fit_df)
    n_sp = len(targets)

    y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in targets])
    inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in targets])
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    pd_arr, dsd_arr, dil_arrays, _ = extract_fit_microcosm_schedule(fit_df, horizons, future=future)
    tot_arr = fit_df["log_total_density"].to_numpy(dtype=np.float64)
    rich_arr = fit_df["richness"].to_numpy(dtype=np.float64)

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    n_feat = len(pooled_feature_names(targets, vary_env, include_y_vec=include_y_vec))

    for h in horizons:
        dil_arr = dil_arrays[int(h)]
        env_mat = extract_fit_env_matrix_for_horizon(fit_df, vary_env, int(h), future=future)
        xs: list[list[float]] = []
        y_direct: list[float] = []
        y_anchor: list[float] = []
        grps: list[int] = []

        for i in range(n):
            cd = cd_arr[i]
            if not np.isfinite(cd) or cd < 2.0:
                continue
            if i + h >= n:
                continue
            cd_fut = cd_arr[i + h]
            if not np.isfinite(cd_fut) or (steps[i + h] - steps[i] != h) or (cd_fut - cd != float(h)):
                continue

            y_vec = y_mat[i]
            if not np.all(np.isfinite(y_vec)):
                continue

            has_lag1 = (
                i >= 1
                and (steps[i] - steps[i - 1] == 1)
                and np.isfinite(cd_arr[i - 1])
                and (cd - cd_arr[i - 1] == 1.0)
            )
            has_lag2 = (
                i >= 2
                and (steps[i] - steps[i - 2] == 2)
                and np.isfinite(cd_arr[i - 2])
                and (cd - cd_arr[i - 2] == 2.0)
            )

            tot = tot_arr[i]
            rich = rich_arr[i]
            post_d = pd_arr[i]
            dsd = dsd_arr[i]
            dil_h = dil_arr[i]
            if not (np.isfinite(tot) and np.isfinite(rich) and np.isfinite(dil_h)):
                continue

            tot_prev = tot_arr[i - 1] if has_lag1 else np.nan
            if np.isfinite(tot_prev):
                dtot = float(tot - tot_prev)
            elif native_nan:
                dtot = float("nan")
            else:
                tot_prev2 = tot_arr[i - 2] if has_lag2 else np.nan
                dtot = float(0.5 * (tot - tot_prev2)) if np.isfinite(tot_prev2) else 0.0

            env_vals = env_mat[i].tolist() if vary_env else []
            if env_vals and not all(np.isfinite(v) for v in env_vals):
                continue

            y_sum = float(np.sum(y_vec))
            target_post_dil = 1.0 if (post_d > 0.5 or dil_h > 0.5) else 0.0
            y_vec_list = y_vec.tolist() if include_y_vec else []
            gid = int(max(row_group[i], 0))

            for s in range(n_sp):
                inoc_s = inoc_mat[i, s]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                y_fut = y_mat[i + h, s]
                if not np.isfinite(y_fut):
                    continue

                y0 = float(y_vec[s])
                y1 = float(y_mat[i - 1, s]) if has_lag1 else float("nan")
                if np.isfinite(y1):
                    dy1 = y0 - y1
                    dy1_miss = 0.0
                elif native_nan:
                    dy1 = float("nan")
                    dy1_miss = 1.0
                else:
                    y2 = float(y_mat[i - 2, s]) if has_lag2 else float("nan")
                    dy1 = 0.5 * (y0 - y2) if np.isfinite(y2) else 0.0
                    dy1_miss = 1.0

                comp_sum = y_sum - y0
                one_hot = [1.0 if j == s else 0.0 for j in range(n_sp)]
                feat = (
                    one_hot
                    + [
                        y0,
                        dy1,
                        dy1_miss,
                        float(inoc_s),
                        float(tot),
                        dtot,
                        comp_sum,
                        float(rich),
                        float(cd),
                        float(post_d),
                        float(dsd),
                        float(dil_h),
                        float(dil_h * y0),
                        target_post_dil,
                    ]
                    + env_vals
                    + y_vec_list
                )
                xs.append(feat)
                y_direct.append(float(y_fut))
                y_anchor.append(y0)
                grps.append(gid)

        if xs:
            out[h] = (
                np.asarray(xs, dtype=np.float64),
                np.asarray(y_direct, dtype=np.float64),
                np.asarray(y_anchor, dtype=np.float64),
                np.asarray(grps, dtype=np.int64),
            )
        else:
            out[h] = (
                np.zeros((0, n_feat), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
    return out


def build_pooled_train_arrays(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    vary_env: Sequence[str],
    *,
    native_nan: bool = False,
    include_y_vec: bool = True,
    future: Mapping[str, np.ndarray] | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper returning ``{h: (X, y_direct, y_anchor)}``."""
    grouped = build_pooled_train_arrays_with_groups(
        fit_df,
        targets,
        horizons,
        vary_env,
        native_nan=native_nan,
        include_y_vec=include_y_vec,
        future=future,
    )
    return {h: (x, yd, ya) for h, (x, yd, ya, _g) in grouped.items()}


def build_pooled_test_arrays(
    batch: CausalBatch,
    targets: Sequence[str],
    horizons: Sequence[int],
    vary_env: Sequence[str],
    *,
    native_nan: bool = False,
    include_y_vec: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]]:
    """Build strictly causal cross-species pooled test rows from ``CausalBatch``.

    Returns ``{horizon: (X_test, y_anchor, [(origin_idx, sp_idx), ...])}``
    containing only active inoculated ``(origin, species)`` pairs.
    """
    n_orig = batch.n_origins
    n_sp = len(targets)
    n_feat = len(pooled_feature_names(targets, vary_env, include_y_vec=include_y_vec))

    y0_mat = np.column_stack([batch.current(t) for t in targets])
    y1_mat = np.column_stack([batch.lag(t, 1) for t in targets])
    y2_mat = np.column_stack([batch.lag(t, 2) for t in targets])
    inoc_mat = np.column_stack([batch.current(inoc_col_for(t)) for t in targets])

    cd0 = batch.current("culture_day")
    cd1 = batch.lag("culture_day", 1)
    cd2 = batch.lag("culture_day", 2)
    same_well_1 = np.isfinite(cd0) & np.isfinite(cd1) & ((cd0 - cd1) == 1.0)
    same_well_2 = np.isfinite(cd0) & np.isfinite(cd2) & ((cd0 - cd2) == 2.0)

    pd0, dsd0, dil_map = extract_batch_microcosm_schedule(batch, horizons)
    tot0 = batch.current("log_total_density")
    tot1 = batch.lag("log_total_density", 1)
    tot2 = batch.lag("log_total_density", 2)
    rich0 = batch.current("richness")

    out: dict[int, tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]] = {}
    for h in horizons:
        dil_arr = dil_map[int(h)]
        env_mat = extract_batch_env_matrix_for_horizon(batch, vary_env, int(h))
        xs: list[list[float]] = []
        anchors: list[float] = []
        metas: list[tuple[int, int]] = []

        for i in range(n_orig):
            cd = cd0[i]
            y_vec = y0_mat[i]
            if not np.isfinite(cd) or not np.all(np.isfinite(y_vec)):
                continue
            tot = tot0[i]
            rich = rich0[i]
            dil_h = dil_arr[i]
            if not (np.isfinite(tot) and np.isfinite(rich) and np.isfinite(dil_h)):
                continue

            if same_well_1[i] and np.isfinite(tot1[i]):
                dtot = float(tot - tot1[i])
            elif native_nan:
                dtot = float("nan")
            elif same_well_2[i] and np.isfinite(tot2[i]):
                dtot = float(0.5 * (tot - tot2[i]))
            else:
                dtot = 0.0

            env_vals = env_mat[i].tolist() if vary_env else []
            if env_vals and not all(np.isfinite(v) for v in env_vals):
                continue

            y_sum = float(np.sum(y_vec))
            target_post_dil = 1.0 if (pd0[i] > 0.5 or dil_h > 0.5) else 0.0
            y_vec_list = y_vec.tolist() if include_y_vec else []

            for s in range(n_sp):
                inoc_s = inoc_mat[i, s]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                y0 = float(y_vec[s])
                if same_well_1[i] and np.isfinite(y1_mat[i, s]):
                    dy1 = y0 - float(y1_mat[i, s])
                    dy1_miss = 0.0
                elif native_nan:
                    dy1 = float("nan")
                    dy1_miss = 1.0
                elif same_well_2[i] and np.isfinite(y2_mat[i, s]):
                    dy1 = 0.5 * (y0 - float(y2_mat[i, s]))
                    dy1_miss = 1.0
                else:
                    dy1 = 0.0
                    dy1_miss = 1.0

                comp_sum = y_sum - y0
                one_hot = [1.0 if j == s else 0.0 for j in range(n_sp)]
                feat = (
                    one_hot
                    + [
                        y0,
                        dy1,
                        dy1_miss,
                        float(inoc_s),
                        float(tot),
                        dtot,
                        comp_sum,
                        float(rich),
                        float(cd),
                        float(pd0[i]),
                        float(dsd0[i]),
                        float(dil_h),
                        float(dil_h * y0),
                        target_post_dil,
                    ]
                    + env_vals
                    + y_vec_list
                )
                xs.append(feat)
                anchors.append(y0)
                metas.append((i, s))

        if xs:
            out[h] = (
                np.asarray(xs, dtype=np.float64),
                np.asarray(anchors, dtype=np.float64),
                metas,
            )
        else:
            out[h] = (np.zeros((0, n_feat), dtype=np.float64), np.zeros(0, dtype=np.float64), [])
    return out


def build_species_train_xy_with_groups(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    sp_idx: int,
    horizon: int,
    vary_env: Sequence[str],
    *,
    future: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-(species, horizon) ecological features + community group IDs.

    Feature order:
        0: y0
        1: dy1 (strictly same-well, Day>=2 only; Day 9 fallback if Day 8 NaN)
        2: inoc_s
        3: dil_h
        4: dil_h * y0
        5: culture_day
        6: post_dilution
        7: days_since_dilution
        8: log_total_density
        9: richness
        10..10+E-1: varying env drivers
        10+E..: co-occurring species y_j (j != sp_idx)
    """
    steps = df_day_steps(fit_df)
    _, row_group = assign_well_and_community_groups(fit_df)
    n = len(fit_df)
    n_sp = len(targets)

    y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in targets])
    inoc_arr = fit_df[inoc_col_for(targets[sp_idx])].to_numpy(dtype=np.float64)
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    pd_arr, dsd_arr, dil_arrays, _ = extract_fit_microcosm_schedule(fit_df, [int(horizon)], future=future)
    tot_arr = fit_df["log_total_density"].to_numpy(dtype=np.float64)
    rich_arr = fit_df["richness"].to_numpy(dtype=np.float64)
    dil_arr = dil_arrays[int(horizon)]
    env_mat = extract_fit_env_matrix_for_horizon(fit_df, vary_env, int(horizon), future=future)

    n_feat = 10 + len(vary_env) + (n_sp - 1)
    xs: list[list[float]] = []
    yd: list[float] = []
    ya: list[float] = []
    gs: list[int] = []

    for i in range(n):
        cd = cd_arr[i]
        if not np.isfinite(cd) or cd < 2.0 or i + horizon >= n:
            continue
        cd_fut = cd_arr[i + horizon]
        if not np.isfinite(cd_fut) or (steps[i + horizon] - steps[i] != horizon) or (cd_fut - cd != float(horizon)):
            continue
        inoc_s = inoc_arr[i]
        if not np.isfinite(inoc_s) or inoc_s <= 0.0:
            continue
        y_vec = y_mat[i]
        y_fut = y_mat[i + horizon, sp_idx]
        if not (np.all(np.isfinite(y_vec)) and np.isfinite(y_fut)):
            continue
        tot, rich, dil_h = tot_arr[i], rich_arr[i], dil_arr[i]
        if not (np.isfinite(tot) and np.isfinite(rich) and np.isfinite(dil_h)):
            continue
        env_vals = env_mat[i].tolist() if vary_env else []
        if env_vals and not all(np.isfinite(v) for v in env_vals):
            continue

        has_lag1 = (
            i >= 1
            and (steps[i] - steps[i - 1] == 1)
            and np.isfinite(cd_arr[i - 1])
            and (cd - cd_arr[i - 1] == 1.0)
        )
        has_lag2 = (
            i >= 2
            and (steps[i] - steps[i - 2] == 2)
            and np.isfinite(cd_arr[i - 2])
            and (cd - cd_arr[i - 2] == 2.0)
        )
        y0 = float(y_vec[sp_idx])
        if has_lag1 and np.isfinite(y_mat[i - 1, sp_idx]):
            dy1 = y0 - float(y_mat[i - 1, sp_idx])
        elif has_lag2 and np.isfinite(y_mat[i - 2, sp_idx]):
            dy1 = 0.5 * (y0 - float(y_mat[i - 2, sp_idx]))
        else:
            dy1 = 0.0

        others = [float(y_vec[j]) for j in range(n_sp) if j != sp_idx]
        feat = (
            [
                y0,
                dy1,
                float(inoc_s),
                float(dil_h),
                float(dil_h * y0),
                float(cd),
                float(pd_arr[i]),
                float(dsd_arr[i]),
                float(tot),
                float(rich),
            ]
            + env_vals
            + others
        )
        xs.append(feat)
        yd.append(float(y_fut))
        ya.append(y0)
        gs.append(int(max(row_group[i], 0)))

    if not xs:
        return (
            np.zeros((0, n_feat), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(yd, dtype=np.float64),
        np.asarray(ya, dtype=np.float64),
        np.asarray(gs, dtype=np.int64),
    )


def build_species_train_xy(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    sp_idx: int,
    horizon: int,
    vary_env: Sequence[str],
    *,
    future: Mapping[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible wrapper returning ``(X, y_direct, y_anchor)``."""
    x, yd, ya, _g = build_species_train_xy_with_groups(
        fit_df, targets, sp_idx, horizon, vary_env, future=future
    )
    return x, yd, ya


def build_species_test_xy(
    batch: CausalBatch,
    targets: Sequence[str],
    sp_idx: int,
    horizon: int,
    vary_env: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Strictly causal test rows for a single species from ``CausalBatch``."""
    n_orig = batch.n_origins
    n_sp = len(targets)
    n_feat = 10 + len(vary_env) + (n_sp - 1)

    y0_mat = np.column_stack([batch.current(t) for t in targets])
    y1_sp = batch.lag(targets[sp_idx], 1)
    y2_sp = batch.lag(targets[sp_idx], 2)
    inoc_arr = batch.current(inoc_col_for(targets[sp_idx]))
    cd0 = batch.current("culture_day")
    cd1 = batch.lag("culture_day", 1)
    cd2 = batch.lag("culture_day", 2)
    same_well_1 = np.isfinite(cd0) & np.isfinite(cd1) & ((cd0 - cd1) == 1.0)
    same_well_2 = np.isfinite(cd0) & np.isfinite(cd2) & ((cd0 - cd2) == 2.0)

    pd0, dsd0, dil_map = extract_batch_microcosm_schedule(batch, [int(horizon)])
    tot0 = batch.current("log_total_density")
    rich0 = batch.current("richness")
    dil0 = dil_map[int(horizon)]
    env_mat = extract_batch_env_matrix_for_horizon(batch, vary_env, int(horizon))

    xs: list[list[float]] = []
    anchors: list[float] = []
    origin_indices: list[int] = []

    for i in range(n_orig):
        inoc_s = inoc_arr[i]
        if not np.isfinite(inoc_s) or inoc_s <= 0.0:
            continue
        cd = cd0[i]
        y_vec = y0_mat[i]
        if not (np.isfinite(cd) and np.all(np.isfinite(y_vec))):
            continue
        tot, rich, dil_h = tot0[i], rich0[i], dil0[i]
        if not (np.isfinite(tot) and np.isfinite(rich) and np.isfinite(dil_h)):
            continue
        env_vals = env_mat[i].tolist() if vary_env else []
        if env_vals and not all(np.isfinite(v) for v in env_vals):
            continue

        y0 = float(y_vec[sp_idx])
        if same_well_1[i] and np.isfinite(y1_sp[i]):
            dy1 = y0 - float(y1_sp[i])
        elif same_well_2[i] and np.isfinite(y2_sp[i]):
            dy1 = 0.5 * (y0 - float(y2_sp[i]))
        else:
            dy1 = 0.0
        others = [float(y_vec[j]) for j in range(n_sp) if j != sp_idx]
        feat = (
            [
                y0,
                dy1,
                float(inoc_s),
                float(dil_h),
                float(dil_h * y0),
                float(cd),
                float(pd0[i]),
                float(dsd0[i]),
                float(tot),
                float(rich),
            ]
            + env_vals
            + others
        )
        xs.append(feat)
        anchors.append(y0)
        origin_indices.append(i)

    if not xs:
        return np.zeros((0, n_feat), dtype=np.float64), np.zeros(0), []
    return np.asarray(xs, dtype=np.float64), np.asarray(anchors, dtype=np.float64), origin_indices


# ---------------------------------------------------------------------------
# Predictor implementations
# ---------------------------------------------------------------------------


class UnivarAR1Predictor:
    """Univariate lower bound: per-(species, horizon) AR(1) ``y(t+h) = a + b*y(t)`` with zero gating."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.models: dict[tuple[int, int], tuple[float, float]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        steps = df_day_steps(fit_df)
        n = len(fit_df)
        cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
        for si, target in enumerate(self.targets):
            y_arr = fit_df[target].to_numpy(dtype=np.float64)
            inoc_arr = fit_df[inoc_col_for(target)].to_numpy(dtype=np.float64)
            for h in self.horizons:
                xs: list[float] = []
                ys: list[float] = []
                for i in range(n - h):
                    cd, cd_f = cd_arr[i], cd_arr[i + h]
                    if not (
                        np.isfinite(cd)
                        and cd >= 2.0
                        and np.isfinite(cd_f)
                        and (steps[i + h] - steps[i] == h)
                        and (cd_f - cd == float(h))
                    ):
                        continue
                    if not np.isfinite(inoc_arr[i]) or inoc_arr[i] <= 0.0:
                        continue
                    if np.isfinite(y_arr[i]) and np.isfinite(y_arr[i + h]):
                        xs.append(float(y_arr[i]))
                        ys.append(float(y_arr[i + h]))
                if len(xs) >= 5:
                    x = np.asarray(xs, dtype=np.float64)
                    y = np.asarray(ys, dtype=np.float64)
                    xm, ym = float(x.mean()), float(y.mean())
                    denom = float(np.sum((x - xm) ** 2)) + 1.0
                    slope = float(np.sum((x - xm) * (y - ym)) / denom)
                    intercept = ym - slope * xm
                    self.models[(si, h)] = (intercept, slope)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        for si, target in enumerate(self.targets):
            y0 = batch.current(target)
            inoc = batch.current(inoc_col_for(target))
            active = np.isfinite(inoc) & (inoc > 0.0) & np.isfinite(y0)
            for hi, h in enumerate(self.horizons):
                params = self.models.get((si, h))
                if params is None:
                    continue
                intercept, slope = params
                preds[target][active, hi] = intercept + slope * y0[active]
        return enforce_zero_gating_batch(preds, batch, self.targets)


class PooledRidgePredictor:
    """Hierarchical partial-pooling Ridge regression with community-grouped CV alpha selection.

    Combines global cross-species effects with species-specific interaction deviations so
    Ridge shrinkage pulls rare/noisy species slopes toward the shared community response
    while shrinking overall residuals toward persistence ``y(t)``.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        n_folds: int = 5,
        alphas: Sequence[float] = (1.0, 5.0, 15.0, 50.0, 150.0, 400.0),
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.n_folds = int(n_folds)
        self.alphas = tuple(float(a) for a in alphas)
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, tuple[StandardScaler, Ridge]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _expand(self, x: np.ndarray) -> np.ndarray:
        n_sp = len(self.targets)
        one_hot = x[:, :n_sp]
        rest = x[:, n_sp:]
        inter = (one_hot[:, :, None] * rest[:, None, :]).reshape(x.shape[0], n_sp * rest.shape[1])
        return np.hstack([x, inter])

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays_with_groups(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True, future=future
        )
        chosen: dict[str, float] = {}
        for h in self.horizons:
            x0, y_dir, y_anc, groups = train_tables[h]
            if x0.shape[0] < 10:
                continue
            x = self._expand(x0)
            y_res = y_dir - y_anc
            folds = make_group_val_folds(groups, n_folds=self.n_folds)
            best_alpha = self.alphas[len(self.alphas) // 2]
            if folds:
                best_mse = float("inf")
                for alpha in self.alphas:
                    errs: list[float] = []
                    for va_idx in folds:
                        tr_mask = np.ones(x.shape[0], dtype=bool)
                        tr_mask[va_idx] = False
                        sc = StandardScaler().fit(x[tr_mask])
                        reg = Ridge(alpha=alpha).fit(sc.transform(x[tr_mask]), y_res[tr_mask])
                        pred = reg.predict(sc.transform(x[va_idx]))
                        errs.append(float(np.mean((pred - y_res[va_idx]) ** 2)))
                    mse = float(np.mean(errs))
                    if mse < best_mse:
                        best_mse = mse
                        best_alpha = alpha
            sc_full = StandardScaler().fit(x)
            reg_full = Ridge(alpha=best_alpha).fit(sc_full.transform(x), y_res)
            self.models[h] = (sc_full, reg_full)
            chosen[str(h)] = best_alpha
        self.runtime_meta["cv_alphas"] = chosen
        self.runtime_meta["n_folds"] = self.n_folds

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True
        )
        for hi, h in enumerate(self.horizons):
            entry = self.models.get(h)
            x0, y_anc, metas = test_tables[h]
            if entry is None or x0.shape[0] == 0:
                continue
            sc, reg = entry
            y_hat = y_anc + reg.predict(sc.transform(self._expand(x0)))
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class PooledTabularPredictor:
    """Generic cross-species pooled tabular predictor (direct or residual target)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        model_factory: Callable[[], Any],
        direct: bool = True,
        native_nan: bool = False,
        include_y_vec: bool = True,
        use_dataframe: bool = False,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.model_factory = model_factory
        self.direct = direct
        self.native_nan = native_nan
        self.include_y_vec = include_y_vec
        self.use_dataframe = use_dataframe
        self.vary_env: tuple[str, ...] = ()
        self.feat_names: list[str] = []
        self.models: dict[int, Any] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _wrap_x(self, x: np.ndarray) -> Any:
        if self.use_dataframe:
            return pd.DataFrame(x, columns=self.feat_names)
        return x

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        self.feat_names = pooled_feature_names(self.targets, self.vary_env, include_y_vec=self.include_y_vec)
        train_tables = build_pooled_train_arrays(
            fit_df,
            self.targets,
            self.horizons,
            self.vary_env,
            native_nan=self.native_nan,
            include_y_vec=self.include_y_vec,
            future=future,
        )
        for h in self.horizons:
            x_tr, y_dir, y_anc = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            y_tr = y_dir if self.direct else (y_dir - y_anc)
            model = self.model_factory()
            model.fit(self._wrap_x(x_tr), y_tr)
            self.models[h] = model

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch,
            self.targets,
            self.horizons,
            self.vary_env,
            native_nan=self.native_nan,
            include_y_vec=self.include_y_vec,
        )
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            x_te, y_anc, metas = test_tables[h]
            if model is None or x_te.shape[0] == 0:
                continue
            y_hat = np.asarray(model.predict(self._wrap_x(x_te)), dtype=np.float64).reshape(-1)
            for k, (origin_i, sp_i) in enumerate(metas):
                val = float(y_hat[k]) if self.direct else float(y_anc[k] + y_hat[k])
                preds[self.targets[sp_i]][origin_i, hi] = val
        return enforce_zero_gating_batch(preds, batch, self.targets)


class _TargetCenteredRegressor:
    """Center training target by fit-only mean before fitting (fixes CatBoost Huber f_0=0 saturation)."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator
        self._y_mean: float = 0.0

    def fit(self, x: Any, y: np.ndarray, **fit_kwargs: Any) -> _TargetCenteredRegressor:
        y_arr = np.asarray(y, dtype=np.float64)
        self._y_mean = float(np.mean(y_arr)) if y_arr.size else 0.0
        if "eval_set" in fit_kwargs and fit_kwargs["eval_set"] is not None:
            ev = fit_kwargs["eval_set"]
            if isinstance(ev, tuple) and len(ev) == 2:
                fit_kwargs["eval_set"] = (ev[0], np.asarray(ev[1], dtype=np.float64) - self._y_mean)
            elif isinstance(ev, list):
                fit_kwargs["eval_set"] = [
                    (ex, np.asarray(ey, dtype=np.float64) - self._y_mean) for ex, ey in ev
                ]
        self.estimator.fit(x, y_arr - self._y_mean, **fit_kwargs)
        return self

    def predict(self, x: Any) -> np.ndarray:
        n_rows = int(np.asarray(x).shape[0]) if hasattr(x, "shape") else len(x)
        if n_rows <= 16:
            try:
                raw = self.estimator.predict(x, thread_count=1)
            except TypeError:
                raw = self.estimator.predict(x)
        else:
            raw = self.estimator.predict(x)
        return self._y_mean + np.asarray(raw, dtype=np.float64).reshape(-1)


class PooledGroupCVGBDTPredictor:
    """Cross-species pooled GBDT with community-pair-grouped K-fold CV early stopping + K-fold bagging.

    Ensures fair apples-to-apples regularization with ``RealMLP_Pooled`` / ``TabM_Pooled`` on
    small-sample microcosm panels (16-18 wells in ``fit_df``): every fold holds out complete
    community pairs (zero same-well/same-community leakage), stops boosting on out-of-group RMSE,
    and averages all K fold estimators at inference time.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        kind: str,
        seed: int = 42,
        n_jobs: int = 1,
        n_folds: int = 5,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.kind = kind
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.n_folds = int(n_folds)
        self.use_dataframe = kind == "LightGBM_Pooled"
        self.vary_env: tuple[str, ...] = ()
        self.feat_names: list[str] = []
        self.bags: dict[int, list[Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _wrap_x(self, x: np.ndarray) -> Any:
        if self.use_dataframe:
            return pd.DataFrame(x, columns=self.feat_names)
        return x

    def _make_estimator(self, fold_seed: int, *, use_early_stopping: bool) -> Any:
        threads = max(1, self.n_jobs) if self.n_jobs > 0 else -1
        if self.kind == "LightGBM_Pooled":
            from lightgbm import LGBMRegressor  # type: ignore[import-not-found]

            return LGBMRegressor(
                n_estimators=600 if use_early_stopping else 180,
                max_depth=4,
                num_leaves=10,
                min_child_samples=10,
                learning_rate=0.03,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=fold_seed,
                n_jobs=threads,
                verbosity=-1,
            )
        if self.kind == "XGBoost_Pooled":
            from xgboost import XGBRegressor  # type: ignore[import-not-found]

            kw: dict[str, Any] = {}
            if use_early_stopping:
                kw["early_stopping_rounds"] = 30
            return XGBRegressor(
                n_estimators=600 if use_early_stopping else 180,
                max_depth=4,
                learning_rate=0.03,
                min_child_weight=5.0,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=5.0,
                tree_method="hist",
                random_state=fold_seed,
                n_jobs=threads,
                verbosity=0,
                **kw,
            )
        if self.kind in ("CatBoost_Pooled_RMSE", "CatBoost_Pooled_Huber"):
            from catboost import CatBoostRegressor  # type: ignore[import-not-found]

            is_huber = self.kind == "CatBoost_Pooled_Huber"
            reg = CatBoostRegressor(
                loss_function="Huber:delta=0.5" if is_huber else "RMSE",
                iterations=800 if use_early_stopping else 260,
                depth=5,
                learning_rate=0.03,
                l2_leaf_reg=5.0,
                random_seed=fold_seed,
                verbose=0,
                thread_count=threads,
                allow_writing_files=False,
            )
            return _TargetCenteredRegressor(reg) if is_huber else reg
        raise ValueError(f"Unknown GBDT kind {self.kind!r}")

    def _fit_one(
        self,
        est: Any,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_va: np.ndarray | None,
        y_va: np.ndarray | None,
    ) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if x_va is None or y_va is None:
                est.fit(self._wrap_x(x_tr), y_tr)
                return est
            if self.kind == "LightGBM_Pooled":
                import lightgbm as lgb  # type: ignore[import-not-found]

                est.fit(
                    self._wrap_x(x_tr),
                    y_tr,
                    eval_set=[(self._wrap_x(x_va), y_va)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            elif self.kind == "XGBoost_Pooled":
                est.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
            elif self.kind in ("CatBoost_Pooled_RMSE", "CatBoost_Pooled_Huber"):
                est.fit(
                    x_tr,
                    y_tr,
                    eval_set=(x_va, y_va),
                    early_stopping_rounds=40,
                    use_best_model=True,
                )
            else:
                est.fit(x_tr, y_tr)
        return est

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        self.feat_names = pooled_feature_names(self.targets, self.vary_env, include_y_vec=True)
        train_tables = build_pooled_train_arrays_with_groups(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True, future=future
        )
        best_iters: list[int] = []
        for h in self.horizons:
            x_all, y_dir, _, groups = train_tables[h]
            if x_all.shape[0] < 10:
                continue
            folds = make_group_val_folds(groups, n_folds=self.n_folds)
            bag: list[Any] = []
            if folds:
                for f_idx, va_idx in enumerate(folds):
                    tr_mask = np.ones(x_all.shape[0], dtype=bool)
                    tr_mask[va_idx] = False
                    if int(tr_mask.sum()) < 8 or va_idx.size < 4:
                        continue
                    est = self._make_estimator(self.seed + 31 * f_idx + h, use_early_stopping=True)
                    est = self._fit_one(est, x_all[tr_mask], y_dir[tr_mask], x_all[va_idx], y_dir[va_idx])
                    bag.append(est)
                    raw_est = est.estimator if isinstance(est, _TargetCenteredRegressor) else est
                    bi = getattr(raw_est, "best_iteration_", None)
                    if bi is None and hasattr(raw_est, "get_best_iteration"):
                        bi = raw_est.get_best_iteration()
                    if isinstance(bi, (int, np.integer)) and int(bi) > 0:
                        best_iters.append(int(bi))
            if not bag:
                est = self._make_estimator(self.seed + h, use_early_stopping=False)
                est = self._fit_one(est, x_all, y_dir, None, None)
                bag.append(est)
            self.bags[h] = bag

        self.runtime_meta["cv_strategy"] = f"community_groupcv_{self.n_folds}fold_bag"
        self.runtime_meta["n_folds"] = self.n_folds
        if best_iters:
            self.runtime_meta["mean_best_iteration"] = round(float(np.mean(best_iters)), 1)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        for hi, h in enumerate(self.horizons):
            bag = self.bags.get(h)
            x_te, _, metas = test_tables[h]
            if not bag or x_te.shape[0] == 0:
                continue
            xw = self._wrap_x(x_te)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y_hat = np.mean(
                    [np.asarray(m.predict(xw), dtype=np.float64).reshape(-1) for m in bag],
                    axis=0,
                )
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class _OnlineWellBufferMixin:
    """Shared strictly causal streaming buffer + well-boundary trigger for Track III R3_online predictors."""

    targets: tuple[str, ...]
    horizons: tuple[int, ...]
    columns: list[str]
    vary_env: tuple[str, ...]
    _times: list[pd.Timestamp]
    _day_steps: list[int]
    _rows: list[list[float]]
    _col_idx: dict[str, int]
    _future_cols: tuple[str, ...]
    _future_rows: list[np.ndarray]
    _future_max_h: int
    _well_dirty: bool
    _wells_since_refit: int
    _refit_every_wells: int
    _refit_count: int
    runtime_meta: dict[str, Any]

    def _init_buffer_from_fit(
        self,
        fit_df: pd.DataFrame,
        future: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.columns = list(fit_df.columns)
        self._col_idx = {c: i for i, c in enumerate(self.columns)}
        self._times = list(fit_df.index)
        self._day_steps = df_day_steps(fit_df).tolist()
        self._rows = fit_df.to_numpy(dtype=np.float64).tolist()
        self._well_dirty = False
        self._wells_since_refit = 0
        self._refit_count = 0

        row_well, _ = assign_well_and_community_groups(fit_df)
        n_fit_wells = int(row_well.max() + 1) if row_well.size and int(row_well.max()) >= 0 else 0
        self._refit_every_wells = max(8, n_fit_wells // 8) if n_fit_wells >= 40 else 1

        self._future_max_h = max(int(h) for h in self.horizons)
        if future:
            self._future_cols = tuple(str(c) for c in future.keys())
            first = np.asarray(next(iter(future.values())), dtype=np.float64)
            if first.ndim == 2:
                self._future_max_h = max(self._future_max_h, int(first.shape[1]))
            n0 = len(fit_df)
            tensor = np.full((n0, self._future_max_h, len(self._future_cols)), np.nan, dtype=np.float64)
            for ci, fcol in enumerate(self._future_cols):
                arr = np.asarray(future[fcol], dtype=np.float64)
                if arr.ndim == 2:
                    r = min(n0, int(arr.shape[0]))
                    w = min(self._future_max_h, int(arr.shape[1]))
                    tensor[:r, :w, ci] = arr[:r, :w]
            self._future_rows = [tensor[i].copy() for i in range(n0)]
        else:
            self._future_cols = ()
            self._future_rows = []

    def _buffer_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            np.asarray(self._rows, dtype=np.float64),
            index=pd.DatetimeIndex(self._times, name="time"),
            columns=self.columns,
        )

    def _buffer_future_dict(self) -> dict[str, np.ndarray] | None:
        if not self._future_cols or not self._future_rows:
            return None
        stacked = np.stack(self._future_rows, axis=0)  # (T, max_h, C_f)
        return {fcol: stacked[:, :, ci] for ci, fcol in enumerate(self._future_cols)}

    def _encode_future_step(self, future: pd.DataFrame | Mapping[str, Any] | None) -> np.ndarray:
        mat = np.full((self._future_max_h, len(self._future_cols)), np.nan, dtype=np.float64)
        if not self._future_cols or future is None:
            return mat
        if isinstance(future, pd.DataFrame):
            for ci, fcol in enumerate(self._future_cols):
                if fcol in future.columns:
                    arr = future[fcol].to_numpy(dtype=np.float64, copy=False)
                    w = min(self._future_max_h, int(arr.size))
                    if w > 0:
                        mat[:w, ci] = arr[:w]
        elif isinstance(future, Mapping):
            for ci, fcol in enumerate(self._future_cols):
                if fcol in future:
                    arr = np.asarray(future[fcol], dtype=np.float64).reshape(-1)
                    w = min(self._future_max_h, int(arr.size))
                    if w > 0:
                        mat[:w, ci] = arr[:w]
        return mat

    def _append_step_and_check_refit(
        self,
        ts: pd.Timestamp,
        row: dict[str, float],
        future: pd.DataFrame | Mapping[str, Any] | None = None,
    ) -> tuple[list[float], int, bool, bool]:
        """Append ``(ts, row[, future])`` causally; return ``(vec, cur_idx, is_barrier, should_refit)``."""
        vec = [float(row.get(c, np.nan)) for c in self.columns]
        self._times.append(ts)
        self._day_steps.append(ts_day_step(ts))
        self._rows.append(vec)
        if self._future_cols:
            self._future_rows.append(self._encode_future_step(future))
        cur_idx = len(self._rows) - 1

        cd = vec[self._col_idx["culture_day"]]
        if not np.isfinite(cd):
            should_refit = False
            if self._well_dirty:
                self._wells_since_refit += 1
                self._well_dirty = False
                if self._wells_since_refit >= self._refit_every_wells:
                    should_refit = True
                    self._wells_since_refit = 0
            return vec, cur_idx, True, should_refit

        should_refit = False
        if (cd == 1.0) and self._well_dirty:
            self._wells_since_refit += 1
            if self._wells_since_refit >= self._refit_every_wells:
                should_refit = True
                self._wells_since_refit = 0
        self._well_dirty = True
        return vec, cur_idx, False, should_refit

    def _causal_post_dilution_at(self, vec: list[float], cur_idx: int, cd: float) -> tuple[float, float]:
        if "post_dilution" in self._col_idx and "days_since_dilution" in self._col_idx:
            return vec[self._col_idx["post_dilution"]], vec[self._col_idx["days_since_dilution"]]
        if "dilution_event" in self._col_idx:
            de_i = self._col_idx["dilution_event"]
            cd_i = self._col_idx["culture_day"]
            cur_day = self._day_steps[cur_idx]
            for lag_k in range(12):
                pos = cur_idx - lag_k
                if pos < 0:
                    break
                if (cur_day - self._day_steps[pos]) != lag_k:
                    break
                ck = self._rows[pos][cd_i]
                if not np.isfinite(ck) or abs((cd - float(lag_k)) - ck) > 1e-6:
                    break
                dk = self._rows[pos][de_i]
                if np.isfinite(dk) and dk > 0.5:
                    return 1.0, float(lag_k + 1)
            return 0.0, 0.0
        post_d = 1.0 if cd >= 7.0 else 0.0
        dsd = max(0.0, cd - 6.0)
        return post_d, dsd

    def _build_step_features(
        self,
        vec: list[float],
        cur_idx: int,
        *,
        native_nan: bool,
        future: pd.DataFrame | Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, list[float]], dict[int, tuple[np.ndarray, list[int]]]]:
        """Build default persistence outputs + strictly causal single-origin pooled features per horizon."""
        t_idx = [self._col_idx[t] for t in self.targets]
        inoc_idx = [self._col_idx[inoc_col_for(t)] for t in self.targets]
        y_vec = np.array([vec[j] for j in t_idx], dtype=np.float64)
        inoc_vec = np.array([vec[j] for j in inoc_idx], dtype=np.float64)

        out: dict[str, list[float]] = {}
        for s, t in enumerate(self.targets):
            if not np.isfinite(inoc_vec[s]) or inoc_vec[s] <= 0.0:
                out[t] = [0.0 for _ in self.horizons]
            else:
                y0 = float(y_vec[s]) if np.isfinite(y_vec[s]) else 0.0
                out[t] = [float(np.clip(y0, TARGET_BOUNDS[0], TARGET_BOUNDS[1])) for _ in self.horizons]

        if not np.all(np.isfinite(y_vec)):
            return out, {}

        cd = vec[self._col_idx["culture_day"]]
        tot = vec[self._col_idx["log_total_density"]]
        rich = vec[self._col_idx["richness"]]
        post_d, dsd = self._causal_post_dilution_at(vec, cur_idx, cd)
        if not (np.isfinite(tot) and np.isfinite(rich)):
            return out, {}

        cur_day = self._day_steps[cur_idx]
        cd_i = self._col_idx["culture_day"]
        tot_i = self._col_idx["log_total_density"]

        has_lag1 = False
        if cur_idx >= 1:
            prev_cd = self._rows[cur_idx - 1][cd_i]
            has_lag1 = (cur_day - self._day_steps[cur_idx - 1] == 1) and np.isfinite(prev_cd) and (cd - prev_cd == 1.0)
        has_lag2 = False
        if cur_idx >= 2:
            prev2_cd = self._rows[cur_idx - 2][cd_i]
            has_lag2 = (
                (cur_day - self._day_steps[cur_idx - 2] == 2)
                and np.isfinite(prev2_cd)
                and (cd - prev2_cd == 2.0)
            )

        if has_lag1 and np.isfinite(self._rows[cur_idx - 1][tot_i]):
            dtot = float(tot - self._rows[cur_idx - 1][tot_i])
        elif native_nan:
            dtot = float("nan")
        elif has_lag2 and np.isfinite(self._rows[cur_idx - 2][tot_i]):
            dtot = float(0.5 * (tot - self._rows[cur_idx - 2][tot_i]))
        else:
            dtot = 0.0

        base_env_vals = [vec[self._col_idx[c]] for c in self.vary_env]

        def _fut_col_vec(col: str) -> np.ndarray | None:
            if future is None:
                return None
            if isinstance(future, pd.DataFrame) and col in future.columns:
                return future[col].to_numpy(dtype=np.float64, copy=False)
            if isinstance(future, Mapping) and col in future:
                return np.asarray(future[col], dtype=np.float64).reshape(-1)
            return None

        fut_de_vec = _fut_col_vec("dilution_event")
        n_sp = len(self.targets)
        y_sum = float(np.sum(y_vec))
        y_vec_list = y_vec.tolist()
        per_h: dict[int, tuple[np.ndarray, list[int]]] = {}

        for h in self.horizons:
            h_int = int(h)
            if fut_de_vec is not None and fut_de_vec.size >= h_int:
                sl = fut_de_vec[:h_int]
                if np.any(np.isfinite(sl)):
                    dil_h = 1.0 if float(np.nanmax(sl)) > 0.5 else 0.0
                else:
                    dil_h = float("nan")
            elif dilution_col_for(h_int) in self._col_idx:
                dil_h = vec[self._col_idx[dilution_col_for(h_int)]]
            else:
                dil_h = 1.0 if (cd < 7.0 and cd + h_int >= 7.0) else 0.0
            if not np.isfinite(dil_h):
                continue

            env_vals: list[float] = []
            for ci, c in enumerate(self.vary_env):
                fv = _fut_col_vec(c)
                if fv is not None and fv.size >= h_int and np.isfinite(fv[h_int - 1]):
                    env_vals.append(float(fv[h_int - 1]))
                else:
                    env_vals.append(float(base_env_vals[ci]))
            if env_vals and not all(np.isfinite(v) for v in env_vals):
                continue

            target_post_dil = 1.0 if (post_d > 0.5 or dil_h > 0.5) else 0.0
            rows_x: list[list[float]] = []
            active_sp: list[int] = []
            for s in range(n_sp):
                if not np.isfinite(inoc_vec[s]) or inoc_vec[s] <= 0.0:
                    continue
                y0 = float(y_vec[s])
                if has_lag1 and np.isfinite(self._rows[cur_idx - 1][t_idx[s]]):
                    dy1 = y0 - float(self._rows[cur_idx - 1][t_idx[s]])
                    dy1_miss = 0.0
                elif native_nan:
                    dy1 = float("nan")
                    dy1_miss = 1.0
                elif has_lag2 and np.isfinite(self._rows[cur_idx - 2][t_idx[s]]):
                    dy1 = 0.5 * (y0 - float(self._rows[cur_idx - 2][t_idx[s]]))
                    dy1_miss = 1.0
                else:
                    dy1 = 0.0
                    dy1_miss = 1.0
                one_hot = [1.0 if j == s else 0.0 for j in range(n_sp)]
                feat = (
                    one_hot
                    + [
                        y0,
                        dy1,
                        dy1_miss,
                        float(inoc_vec[s]),
                        float(tot),
                        dtot,
                        y_sum - y0,
                        float(rich),
                        float(cd),
                        float(post_d),
                        float(dsd),
                        float(dil_h),
                        float(dil_h * y0),
                        target_post_dil,
                    ]
                    + env_vals
                    + y_vec_list
                )
                rows_x.append(feat)
                active_sp.append(s)
            if rows_x:
                per_h[h_int] = (np.asarray(rows_x, dtype=np.float64), active_sp)
        return out, per_h


class ExtraTreesOnlinePredictor(_OnlineWellBufferMixin):
    """Regime 3 strict causal well-boundary online ExtraTrees refit (Track III)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        n_estimators: int = 300,
        min_samples_leaf: int = 3,
        seed: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.columns: list[str] = []
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, ExtraTreesRegressor] = {}
        self._times: list[pd.Timestamp] = []
        self._day_steps: list[int] = []
        self._rows: list[list[float]] = []
        self._col_idx: dict[str, int] = {}
        self._future_cols: tuple[str, ...] = ()
        self._future_rows: list[np.ndarray] = []
        self._future_max_h: int = max(int(h) for h in self.horizons)
        self._well_dirty: bool = False
        self._wells_since_refit: int = 0
        self._refit_every_wells: int = 1
        self._refit_count: int = 0
        self.runtime_meta: dict[str, Any] = {}

    def _fit_from_buffer(self) -> None:
        df = self._buffer_dataframe()
        fut = self._buffer_future_dict()
        cand_vary_env = detect_varying_env_cols(df)
        train_tables = build_pooled_train_arrays(
            df,
            self.targets,
            self.horizons,
            cand_vary_env,
            native_nan=False,
            include_y_vec=True,
            future=fut,
        )
        new_models: dict[int, ExtraTreesRegressor] = {}
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            model = ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                random_state=self.seed + h,
                n_jobs=self.n_jobs,
            )
            model.fit(x_tr, y_dir)
            new_models[h] = model
        if new_models:
            self.vary_env = cand_vary_env
            self.models = new_models
            self._refit_count += 1
            self.runtime_meta["online_refits"] = self._refit_count
            self.runtime_meta["refit_every_wells"] = self._refit_every_wells

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self._init_buffer_from_fit(fit_df, future=future)
        self._fit_from_buffer()

    @staticmethod
    def _fast_et_predict(model: ExtraTreesRegressor, rows_x: np.ndarray) -> np.ndarray:
        """Exact Cython tree-leaf inference (bit-for-bit identical to ``model.predict``, 25x+ faster on small batches)."""
        x32 = np.ascontiguousarray(rows_x, dtype=np.float32)
        acc = np.zeros(x32.shape[0], dtype=np.float64)
        for est in model.estimators_:
            acc += est.tree_.predict(x32)[:, 0]
        acc /= float(len(model.estimators_))
        return acc

    def forecast_step(
        self,
        ts: pd.Timestamp,
        row: dict[str, float],
        future: pd.DataFrame | None = None,
    ) -> dict[str, list[float]]:
        vec, cur_idx, is_barrier, should_refit = self._append_step_and_check_refit(ts, row, future=future)
        if should_refit:
            self._fit_from_buffer()
        if is_barrier:
            return {t: [0.0 for _ in self.horizons] for t in self.targets}

        out, per_h = self._build_step_features(vec, cur_idx, native_nan=False, future=future)
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            entry = per_h.get(h)
            if model is None or entry is None:
                continue
            rows_x, active_sp = entry
            y_hat = self._fast_et_predict(model, rows_x)
            for s, pv in zip(active_sp, y_hat, strict=True):
                if np.isfinite(pv):
                    out[self.targets[s]][hi] = float(np.clip(pv, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True
        )
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            x_te, _, metas = test_tables[h]
            if model is None or x_te.shape[0] == 0:
                continue
            y_hat = self._fast_et_predict(model, x_te)
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class CatBoostOnlinePredictor(_OnlineWellBufferMixin):
    """Regime 3 strict causal well-boundary online CatBoost refit (Track III).

    Selects optimal Huber boosting iteration count strictly on ``fit_df`` via community-
    grouped CV, then refits on expanding causal well history at well boundaries during
    ``model_selection`` (native NaN handling preserved).
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        seed: int = 42,
        n_jobs: int = 1,
        n_folds: int = 5,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.n_folds = int(n_folds)
        self.columns: list[str] = []
        self.vary_env: tuple[str, ...] = ()
        self.best_iters: dict[int, int] = {}
        self.models: dict[int, _TargetCenteredRegressor] = {}
        self._times: list[pd.Timestamp] = []
        self._day_steps: list[int] = []
        self._rows: list[list[float]] = []
        self._col_idx: dict[str, int] = {}
        self._future_cols: tuple[str, ...] = ()
        self._future_rows: list[np.ndarray] = []
        self._future_max_h: int = max(int(h) for h in self.horizons)
        self._well_dirty: bool = False
        self._wells_since_refit: int = 0
        self._refit_every_wells: int = 1
        self._refit_count: int = 0
        self.runtime_meta: dict[str, Any] = {}

    def _make_cb(self, iterations: int, seed_offset: int) -> _TargetCenteredRegressor:
        from catboost import CatBoostRegressor  # type: ignore[import-not-found]

        threads = max(1, self.n_jobs) if self.n_jobs > 0 else -1
        reg = CatBoostRegressor(
            loss_function="Huber:delta=0.5",
            iterations=int(iterations),
            depth=5,
            learning_rate=0.035,
            l2_leaf_reg=5.0,
            random_seed=self.seed + seed_offset,
            verbose=0,
            thread_count=threads,
            allow_writing_files=False,
        )
        return _TargetCenteredRegressor(reg)

    def _fit_from_buffer(self, *, calibrate_iters: bool = False) -> None:
        df = self._buffer_dataframe()
        fut = self._buffer_future_dict()
        cand_vary_env = detect_varying_env_cols(df)
        train_tables = build_pooled_train_arrays_with_groups(
            df, self.targets, self.horizons, cand_vary_env, native_nan=True, include_y_vec=True, future=fut
        )
        new_models: dict[int, _TargetCenteredRegressor] = {}
        for h in self.horizons:
            x_tr, y_dir, _, groups = train_tables[h]
            if x_tr.shape[0] < 10:
                continue
            if calibrate_iters or h not in self.best_iters:
                folds = make_group_val_folds(groups, n_folds=min(self.n_folds, 4))
                fold_iters: list[int] = []
                for f_idx, va_idx in enumerate(folds):
                    tr_mask = np.ones(x_tr.shape[0], dtype=bool)
                    tr_mask[va_idx] = False
                    if int(tr_mask.sum()) < 8 or va_idx.size < 4:
                        continue
                    est = self._make_cb(700, 31 * f_idx + h)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        est.fit(
                            x_tr[tr_mask],
                            y_dir[tr_mask],
                            eval_set=(x_tr[va_idx], y_dir[va_idx]),
                            early_stopping_rounds=40,
                            use_best_model=True,
                        )
                    bi = est.estimator.get_best_iteration()
                    if isinstance(bi, (int, np.integer)) and int(bi) > 0:
                        fold_iters.append(int(bi))
                chosen = int(round(float(np.median(fold_iters)) * 1.1)) if fold_iters else 260
                self.best_iters[h] = int(np.clip(chosen, 80, 500))

            est_full = self._make_cb(self.best_iters[h], h)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est_full.fit(x_tr, y_dir)
            new_models[h] = est_full
        if new_models:
            self.vary_env = cand_vary_env
            self.models = new_models
            self._refit_count += 1
            self.runtime_meta["online_refits"] = self._refit_count
            self.runtime_meta["refit_every_wells"] = self._refit_every_wells
            self.runtime_meta["calibrated_iters"] = {str(k): v for k, v in self.best_iters.items()}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self._init_buffer_from_fit(fit_df, future=future)
        self._fit_from_buffer(calibrate_iters=True)

    def forecast_step(
        self,
        ts: pd.Timestamp,
        row: dict[str, float],
        future: pd.DataFrame | None = None,
    ) -> dict[str, list[float]]:
        vec, cur_idx, is_barrier, should_refit = self._append_step_and_check_refit(ts, row, future=future)
        if should_refit:
            self._fit_from_buffer(calibrate_iters=False)
        if is_barrier:
            return {t: [0.0 for _ in self.horizons] for t in self.targets}

        out, per_h = self._build_step_features(vec, cur_idx, native_nan=True, future=future)
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            entry = per_h.get(h)
            if model is None or entry is None:
                continue
            rows_x, active_sp = entry
            y_hat = model.predict(rows_x)
            for s, pv in zip(active_sp, y_hat, strict=True):
                if np.isfinite(pv):
                    out[self.targets[s]][hi] = float(np.clip(pv, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            x_te, _, metas = test_tables[h]
            if model is None or x_te.shape[0] == 0:
                continue
            y_hat = model.predict(x_te)
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class PerSpeciesSklearnPredictor:
    """Per-(species, horizon) standardized sklearn model (SVR, GPR, Huber) with optional group-CV."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        estimator_factory: Callable[[], Any],
        residual: bool = False,
        col_selector: Callable[[int, int], list[int]] | None = None,
        cv_candidates: Sequence[Callable[[], Any]] | None = None,
        n_folds: int = 5,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.estimator_factory = estimator_factory
        self.residual = residual
        self.col_selector = col_selector
        self.cv_candidates = list(cv_candidates) if cv_candidates else None
        self.n_folds = int(n_folds)
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[tuple[int, int], tuple[StandardScaler, Any, list[int] | None]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        for si in range(len(self.targets)):
            for h in self.horizons:
                x_tr, y_dir, y_anc, groups = build_species_train_xy_with_groups(
                    fit_df, self.targets, si, h, self.vary_env, future=future
                )
                if x_tr.shape[0] < 6:
                    continue
                cols = self.col_selector(x_tr.shape[1], len(self.vary_env)) if self.col_selector else None
                x_use = x_tr[:, cols] if cols is not None else x_tr
                y_tr = (y_dir - y_anc) if self.residual else y_dir

                chosen_factory = self.estimator_factory
                if self.cv_candidates and x_use.shape[0] >= 12:
                    folds = make_group_val_folds(groups, n_folds=self.n_folds)
                    if folds:
                        best_mse = float("inf")
                        for cand_factory in self.cv_candidates:
                            errs: list[float] = []
                            for va_idx in folds:
                                tr_mask = np.ones(x_use.shape[0], dtype=bool)
                                tr_mask[va_idx] = False
                                if int(tr_mask.sum()) < 5:
                                    continue
                                sc_f = StandardScaler().fit(x_use[tr_mask])
                                with warnings.catch_warnings():
                                    warnings.simplefilter("ignore")
                                    est_f = cand_factory()
                                    est_f.fit(sc_f.transform(x_use[tr_mask]), y_tr[tr_mask])
                                    pv = est_f.predict(sc_f.transform(x_use[va_idx]))
                                errs.append(float(np.mean((pv - y_tr[va_idx]) ** 2)))
                            if errs:
                                mse = float(np.mean(errs))
                                if mse < best_mse:
                                    best_mse = mse
                                    chosen_factory = cand_factory

                scaler = StandardScaler()
                z_tr = scaler.fit_transform(x_use)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est = chosen_factory()
                    est.fit(z_tr, y_tr)
                self.models[(si, h)] = (scaler, est, cols)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        for si, target in enumerate(self.targets):
            for hi, h in enumerate(self.horizons):
                entry = self.models.get((si, h))
                if entry is None:
                    continue
                scaler, est, cols = entry
                x_te, y_anc, orig_idxs = build_species_test_xy(batch, self.targets, si, h, self.vary_env)
                if x_te.shape[0] == 0:
                    continue
                x_use = x_te[:, cols] if cols is not None else x_te
                z_te = scaler.transform(x_use)
                y_hat = np.asarray(est.predict(z_te), dtype=np.float64).reshape(-1)
                for k, orig_i in enumerate(orig_idxs):
                    preds[target][orig_i, hi] = float(y_anc[k] + y_hat[k]) if self.residual else float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class SMapPredictor:
    """Canonical Empirical Dynamic Modeling S-Map (Sugihara 1994) & MDR S-Map (Chang et al. 2021).

    - ``EDM_SMap`` (``multiview=False``): canonical isotropic Euclidean state-space distance
      with well-grouped LOOCV over nonlinearity ``theta in {0.5, 1, 1.5, 2.5, 4}`` and local
      Ridge ``alpha in {4, 12, 30}``, using mean-normalized exponential weights ``w / mean(w)``.
    - ``MDR_SMap_EN`` (``multiview=True``): precomputes vectorized pairwise distance matrices
      once per ecological view, scores each view via well-grouped Simplex Projection LOOCV
      skill ``rho_v``, forms ``rho_v``-weighted multiview distances over top views, screens
      ``theta`` via fast closed-form well-grouped LOOCV, and tunes Elastic-Net ``alpha`` via
      community-pair-grouped K-fold CV.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        multiview: bool = False,
        theta_grid: Sequence[float] = (0.5, 1.0, 1.5, 2.5, 4.0),
        ridge_alphas: Sequence[float] = (4.0, 12.0, 30.0),
        en_alphas: Sequence[float] = (0.01, 0.04, 0.12),
        en_l1_ratio: float = 0.5,
        max_views: int = 5,
        n_folds: int = 5,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.multiview = bool(multiview)
        self.theta_grid = tuple(float(t) for t in theta_grid)
        self.ridge_alphas = tuple(float(a) for a in ridge_alphas)
        self.en_alphas = tuple(float(a) for a in en_alphas)
        self.en_l1_ratio = float(en_l1_ratio)
        self.max_views = int(max_views)
        self.n_folds = int(n_folds)
        self.vary_env: tuple[str, ...] = ()
        self.store: dict[tuple[int, int], tuple[StandardScaler, np.ndarray, np.ndarray, float, float, list[tuple[float, list[int], float]] | None]] = {}
        self.runtime_meta: dict[str, Any] = {}

    @staticmethod
    def _candidate_views(p: int, n_env: int) -> list[list[int]]:
        # Indices match build_species_train_xy:
        # 0:y0, 1:dy1, 2:inoc, 3:dil, 4:dil*y0, 5:cd, 6:post_d, 7:dsd, 8:tot, 9:rich,
        # 10..10+n_env-1: env, 10+n_env..p-1: competitors
        env_cols = list(range(10, 10 + n_env))
        comp_cols = list(range(10 + n_env, p))
        raw_views = [
            [0, 1, 3, 4],
            [0, 2, 3, 5, 6],
            [0, 3, 5, 8, 9] + env_cols,
            [0, 3, 5] + comp_cols,
            [0, 1, 3, 5, 8] + env_cols,
            [0, 2, 3, 4, 5, 6, 7],
            list(range(p)),
        ]
        for c in comp_cols:
            raw_views.append([0, 3, 5, c] + env_cols)
        seen: set[tuple[int, ...]] = set()
        out: list[list[int]] = []
        for v in raw_views:
            key = tuple(sorted(set(v)))
            if key and key not in seen:
                seen.add(key)
                out.append(list(key))
        return out

    @staticmethod
    def _pairwise_euclidean(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
        """Vectorized Euclidean distance matrix via Gram identity."""
        sq_a = np.sum(z_a * z_a, axis=1)
        sq_b = np.sum(z_b * z_b, axis=1)
        return np.sqrt(np.maximum(sq_a[:, None] + sq_b[None, :] - 2.0 * (z_a @ z_b.T), 0.0))

    @staticmethod
    def _single_view_dists(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
        return SMapPredictor._pairwise_euclidean(z_a, z_b)

    @staticmethod
    def _simplex_skill_from_dmat(dmat: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int) -> float:
        """Well-grouped LOOCV Simplex Projection skill (R^2 clipped >= 0) from precomputed distances."""
        n = y.size
        y_hat = np.empty(n, dtype=np.float64)
        for i in range(n):
            mask = groups != groups[i]
            if not np.any(mask):
                y_hat[i] = float(y.mean())
                continue
            di = dmat[i, mask]
            yi = y[mask]
            kk = min(k, di.size)
            idx = np.argpartition(di, kk - 1)[:kk]
            dk = di[idx]
            yk = yi[idx]
            dmin = max(float(dk.min()), 1e-6)
            w = np.exp(-dk / dmin)
            w_sum = float(w.sum())
            y_hat[i] = float(np.dot(w, yk) / w_sum) if w_sum > 1e-12 else float(yk.mean())
        mse = float(np.mean((y_hat - y) ** 2))
        var = max(float(np.var(y)), 1e-8)
        return max(0.0, 1.0 - mse / var)

    @staticmethod
    def _normalized_weights(d: np.ndarray, theta: float) -> np.ndarray:
        dbar = float(np.mean(d))
        if dbar <= 1e-12 or theta <= 0.0:
            return np.ones_like(d, dtype=np.float64)
        w = np.exp(-theta * d / dbar)
        wm = float(np.mean(w))
        return (w / wm) if wm > 1e-12 else np.ones_like(d, dtype=np.float64)

    @staticmethod
    def _weighted_ridge_predict(
        z_tr: np.ndarray, y_tr: np.ndarray, z0: np.ndarray, w: np.ndarray, alpha: float
    ) -> float:
        n_tr, p = z_tr.shape
        sw = np.sqrt(np.maximum(w, 1e-12))
        a_mat = np.column_stack([np.ones(n_tr), z_tr]) * sw[:, None]
        b_vec = y_tr * sw
        reg = np.eye(p + 1, dtype=np.float64) * float(alpha)
        reg[0, 0] = 1e-8
        coef = np.linalg.solve(a_mat.T @ a_mat + reg, a_mat.T @ b_vec)
        return float(coef[0] + z0 @ coef[1:])

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        chosen_thetas: list[float] = []
        for si in range(len(self.targets)):
            for h in self.horizons:
                x_tr, y_dir, _, groups = build_species_train_xy_with_groups(
                    fit_df, self.targets, si, h, self.vary_env, future=future
                )
                if x_tr.shape[0] < 8:
                    continue
                scaler = StandardScaler().fit(x_tr)
                z_tr = scaler.transform(x_tr)
                n_tr, p = z_tr.shape

                selected_views: list[tuple[float, list[int], float]] | None = None
                if self.multiview:
                    cands = self._candidate_views(p, len(self.vary_env))
                    scored: list[tuple[float, list[int], np.ndarray]] = []
                    for v in cands:
                        dv = self._pairwise_euclidean(z_tr[:, v], z_tr[:, v])
                        k_nn = min(len(v) + 2, max(3, n_tr // 5))
                        skill = self._simplex_skill_from_dmat(dv, y_dir, groups, k_nn)
                        scored.append((skill, v, dv))
                    scored.sort(key=lambda item: item[0], reverse=True)
                    top = [(max(s, 0.02), v, dv) for s, v, dv in scored[: min(self.max_views, len(scored))]]
                    sw_tot = sum(s for s, _, _ in top)
                    selected_views = []
                    dmat = np.zeros((n_tr, n_tr), dtype=np.float64)
                    for s_val, v, dv in top:
                        wt = s_val / sw_tot
                        dbar = float(np.mean(dv))
                        selected_views.append((wt, v, dbar))
                        if dbar > 1e-12:
                            dmat += wt * (dv / dbar)
                else:
                    dmat = self._single_view_dists(z_tr, z_tr)

                if self.multiview:
                    # Stage 1: fast well-grouped LOOCV over theta via closed-form weighted Ridge
                    best_theta = 1.5
                    best_ridge_mse = float("inf")
                    for th in self.theta_grid:
                        errs: list[float] = []
                        for i in range(n_tr):
                            mask = groups != groups[i]
                            if int(mask.sum()) < 5:
                                continue
                            w = self._normalized_weights(dmat[i, mask], th)
                            pv = self._weighted_ridge_predict(z_tr[mask], y_dir[mask], z_tr[i], w, 4.0)
                            errs.append((pv - y_dir[i]) ** 2)
                        if errs:
                            mse = float(np.mean(errs))
                            if mse < best_ridge_mse:
                                best_ridge_mse = mse
                                best_theta = th

                    # Stage 2: compact community-grouped K-fold CV over Elastic-Net alpha at best_theta
                    best_reg = 0.04
                    folds = make_group_val_folds(groups, n_folds=min(self.n_folds, 5))
                    if folds:
                        best_en_mse = float("inf")
                        for en_a in self.en_alphas:
                            errs = []
                            for va_idx in folds:
                                tr_mask = np.ones(n_tr, dtype=bool)
                                tr_mask[va_idx] = False
                                if int(tr_mask.sum()) < 6:
                                    continue
                                sub_va = (
                                    va_idx
                                    if va_idx.size <= 6
                                    else va_idx[np.linspace(0, va_idx.size - 1, 6, dtype=np.int64)]
                                )
                                for vi in sub_va:
                                    w = self._normalized_weights(dmat[vi, tr_mask], best_theta)
                                    try:
                                        with warnings.catch_warnings():
                                            warnings.simplefilter("ignore")
                                            en = ElasticNet(alpha=en_a, l1_ratio=self.en_l1_ratio, max_iter=600)
                                            en.fit(z_tr[tr_mask], y_dir[tr_mask], sample_weight=w)
                                            pv = float(en.predict(z_tr[vi : vi + 1])[0])
                                    except Exception:
                                        pv = self._weighted_ridge_predict(z_tr[tr_mask], y_dir[tr_mask], z_tr[vi], w, 4.0)
                                    errs.append((pv - y_dir[vi]) ** 2)
                            if errs:
                                mse = float(np.mean(errs))
                                if mse < best_en_mse:
                                    best_en_mse = mse
                                    best_reg = en_a
                else:
                    best_theta, best_reg = 1.5, 12.0
                    best_mse = float("inf")
                    for th in self.theta_grid:
                        for al in self.ridge_alphas:
                            errs = []
                            for i in range(n_tr):
                                mask = groups != groups[i]
                                if int(mask.sum()) < 5:
                                    continue
                                w = self._normalized_weights(dmat[i, mask], th)
                                pv = self._weighted_ridge_predict(z_tr[mask], y_dir[mask], z_tr[i], w, al)
                                errs.append((pv - y_dir[i]) ** 2)
                            if errs:
                                mse = float(np.mean(errs))
                                if mse < best_mse:
                                    best_mse = mse
                                    best_theta, best_reg = th, al

                chosen_thetas.append(best_theta)
                self.store[(si, h)] = (scaler, z_tr, y_dir, best_theta, best_reg, selected_views)

        if chosen_thetas:
            self.runtime_meta["mean_cv_theta"] = round(float(np.mean(chosen_thetas)), 3)
            self.runtime_meta["multiview"] = self.multiview

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        for si, target in enumerate(self.targets):
            for hi, h in enumerate(self.horizons):
                entry = self.store.get((si, h))
                if entry is None:
                    continue
                scaler, z_tr, y_tr, theta, reg_val, sel_views = entry
                x_te, _, orig_idxs = build_species_test_xy(batch, self.targets, si, h, self.vary_env)
                if x_te.shape[0] == 0:
                    continue
                z_te = scaler.transform(x_te)
                if sel_views is not None:
                    dmat = np.zeros((z_te.shape[0], z_tr.shape[0]), dtype=np.float64)
                    for wt, v, dbar_fit in sel_views:
                        dv = self._pairwise_euclidean(z_te[:, v], z_tr[:, v])
                        if dbar_fit > 1e-12:
                            dmat += wt * (dv / dbar_fit)
                else:
                    dmat = self._single_view_dists(z_te, z_tr)

                for k, orig_i in enumerate(orig_idxs):
                    z0 = z_te[k]
                    w = self._normalized_weights(dmat[k], theta)
                    if self.multiview:
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                en = ElasticNet(alpha=reg_val, l1_ratio=self.en_l1_ratio, max_iter=1000)
                                en.fit(z_tr, y_tr, sample_weight=w)
                                pv = float(en.predict(z0[None, :])[0])
                        except Exception:
                            pv = self._weighted_ridge_predict(z_tr, y_tr, z0, w, 4.0)
                    else:
                        pv = self._weighted_ridge_predict(z_tr, y_tr, z0, w, reg_val)
                    preds[target][orig_i, hi] = pv
        return enforce_zero_gating_batch(preds, batch, self.targets)


class _OneStepEcologicalPulsePredictor:
    """Shared base for canonical 1-step ecological dynamical models with exact 25x dilution.

    Applies the exact physical 25x dilution operator ``y(6+) = apply_physical_dilution(y(6-))``
    instantaneously at Day 6 -> 6+, separates continuous 1-day growth dynamics (Days 1..5, 7..11)
    from low-DoF post-dilution 24h regrowth (Day 6+ -> 7), selects Ridge regularization via
    community-pair-grouped K-fold CV strictly on ``fit_df``, and rolls out iteratively for
    ``h = 1, 2, 3`` with structural inoculation zero gating.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        mode: str,
        n_folds: int = 5,
        alphas: Sequence[float] = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.mode = mode  # "mar1_gompertz" | "glv_abundance"
        self.n_folds = int(n_folds)
        self.alphas = tuple(float(a) for a in alphas)
        self.vary_env: tuple[str, ...] = ()
        self.x_scale_: np.ndarray = np.ones(len(self.targets), dtype=np.float64)
        self.growth_models: dict[int, tuple[StandardScaler, Ridge]] = {}
        self.dil_models: dict[int, tuple[StandardScaler | None, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _grow_features(
        self,
        y_vec: np.ndarray,
        si: int,
        inoc_s: float,
        cd: float,
        post_d: float,
        dsd: float,
        env_vals: list[float],
    ) -> list[float]:
        dsd_pos = max(0.0, float(dsd))
        day_in_phase = dsd_pos if post_d > 0.5 else float(cd)
        if self.mode == "glv_abundance":
            # Canonical abundance-space gLV (Stein et al. 2013):
            # d ln(1 + x_i) / dt = r_i + sum_j a_ij (x_j / x_scale_j) + sat(x_i) + c_i^T u
            x_lin = np.maximum(np.expm1(np.clip(y_vec, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * LN10), 0.0)
            x_scaled = np.clip(x_lin / self.x_scale_, 0.0, 4.0)
            sat_self = float(x_scaled[si] / (1.0 + x_scaled[si]))
            return [*x_scaled.tolist(), sat_self, inoc_s, day_in_phase / 6.0, post_d, dsd_pos / 6.0, *env_vals]
        # Canonical MAR(1) / discrete-time Gompertz (Ives et al. 2003):
        # y_i(t+1) - y_i(t) = a_i + sum_j b_ij y_j(t) + c_i^T u(t)
        return [*y_vec.tolist(), inoc_s, day_in_phase / 6.0, post_d, dsd_pos / 6.0, *env_vals]

    @staticmethod
    def _dil_features(y_phys: np.ndarray, si: int, inoc_s: float, env_vals: list[float]) -> list[float]:
        # Low-DoF post-25x-dilution 24h regrowth features starting from exact y(6+)
        return [float(y_phys[si]), inoc_s] + env_vals

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        steps = df_day_steps(fit_df)
        _, row_group = assign_well_and_community_groups(fit_df)
        pd_arr, dsd_arr, _, step_dil_next = extract_fit_microcosm_schedule(fit_df, self.horizons, future=future)
        n = len(fit_df)

        y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in self.targets])
        inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in self.targets])
        cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
        env_mat = extract_fit_env_matrix_for_horizon(fit_df, self.vary_env, 1, future=future)

        # Fit-only robust carrying-capacity abundance scale (75th pct of linear density)
        scales: list[float] = []
        for si in range(len(self.targets)):
            active = np.isfinite(y_mat[:, si]) & np.isfinite(inoc_mat[:, si]) & (inoc_mat[:, si] > 0.0)
            x_lin = np.maximum(np.expm1(np.clip(y_mat[active, si], TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * LN10), 0.0)
            scales.append(max(float(np.percentile(x_lin, 75)) if x_lin.size else 1.0, 1.0))
        self.x_scale_ = np.asarray(scales, dtype=np.float64)

        chosen_alphas: dict[str, float] = {}
        for si, tname in enumerate(self.targets):
            xs: list[list[float]] = []
            ys: list[float] = []
            gs: list[int] = []
            dxs: list[list[float]] = []
            dys: list[float] = []

            for i in range(n - 1):
                cd, cd1 = cd_arr[i], cd_arr[i + 1]
                if not (np.isfinite(cd) and np.isfinite(cd1) and (steps[i + 1] - steps[i] == 1) and (cd1 - cd == 1.0)):
                    continue
                inoc_s = inoc_mat[i, si]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                y_vec = y_mat[i]
                y_next = y_mat[i + 1, si]
                if not (np.all(np.isfinite(y_vec)) and np.isfinite(y_next)):
                    continue
                env_vals = env_mat[i].tolist() if self.vary_env else []
                if env_vals and not all(np.isfinite(v) for v in env_vals):
                    continue
                act = (np.isfinite(inoc_mat[i]) & (inoc_mat[i] > 0.0)).astype(np.float64)
                if step_dil_next[i] > 0.5:
                    y_phys = apply_physical_dilution(y_vec) * act
                    dxs.append(self._dil_features(y_phys, si, float(inoc_s), env_vals))
                    dys.append(float(y_next - y_phys[si]))
                else:
                    post_d = float(pd_arr[i]) if np.isfinite(pd_arr[i]) else (1.0 if cd >= 7.0 else 0.0)
                    dsd = float(dsd_arr[i]) if np.isfinite(dsd_arr[i]) else max(0.0, cd - 6.0)
                    xs.append(self._grow_features(y_vec * act, si, float(inoc_s), float(cd), post_d, dsd, env_vals))
                    ys.append(float(y_next - y_vec[si]))
                    gs.append(int(max(row_group[i], 0)))

            if len(xs) >= 8:
                x_arr = np.asarray(xs, dtype=np.float64)
                y_arr = np.asarray(ys, dtype=np.float64)
                g_arr = np.asarray(gs, dtype=np.int64)
                folds = make_group_val_folds(g_arr, n_folds=self.n_folds)
                best_a = 10.0
                if folds:
                    best_mse = float("inf")
                    for alpha in self.alphas:
                        errs: list[float] = []
                        for va_idx in folds:
                            tr_mask = np.ones(x_arr.shape[0], dtype=bool)
                            tr_mask[va_idx] = False
                            if int(tr_mask.sum()) < 5:
                                continue
                            sc = StandardScaler().fit(x_arr[tr_mask])
                            rg = Ridge(alpha=alpha).fit(sc.transform(x_arr[tr_mask]), y_arr[tr_mask])
                            pv = rg.predict(sc.transform(x_arr[va_idx]))
                            errs.append(float(np.mean((pv - y_arr[va_idx]) ** 2)))
                        if errs:
                            mse = float(np.mean(errs))
                            if mse < best_mse:
                                best_mse = mse
                                best_a = alpha
                sc_full = StandardScaler().fit(x_arr)
                self.growth_models[si] = (sc_full, Ridge(alpha=best_a).fit(sc_full.transform(x_arr), y_arr))
                chosen_alphas[tname] = best_a

            if len(dxs) >= 6:
                dx_arr = np.asarray(dxs, dtype=np.float64)
                dy_arr = np.asarray(dys, dtype=np.float64)
                sc_d = StandardScaler().fit(dx_arr)
                self.dil_models[si] = (sc_d, Ridge(alpha=15.0).fit(sc_d.transform(dx_arr), dy_arr))
            elif dys:
                self.dil_models[si] = (None, float(np.mean(dys)))

        self.runtime_meta["mode"] = self.mode
        self.runtime_meta["exact_dilution_factor"] = DILUTION_FACTOR
        self.runtime_meta["cv_alphas"] = chosen_alphas

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        n_orig = batch.n_origins
        n_sp = len(self.targets)
        y0_mat = np.column_stack([batch.current(t) for t in self.targets])
        inoc_mat = np.column_stack([batch.current(inoc_col_for(t)) for t in self.targets])
        cd0 = batch.current("culture_day")
        pd0, dsd0, _ = extract_batch_microcosm_schedule(batch, self.horizons)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}
        has_fut_dil = batch.has_known_future and ("dilution_event" in set(batch.future_columns))
        fut_dil_traj = (
            batch.future_trajectory(["dilution_event"], max_h=max_h)[:, :, 0]
            if has_fut_dil
            else None
        )
        env_by_step = {
            step: extract_batch_env_matrix_for_horizon(batch, self.vary_env, step)
            for step in range(1, max_h + 1)
        }

        for i in range(n_orig):
            if not (np.isfinite(cd0[i]) and np.all(np.isfinite(y0_mat[i]))):
                continue
            inoc_v = inoc_mat[i]
            act = (np.isfinite(inoc_v) & (inoc_v > 0.0)).astype(np.float64)
            y_cur = safe_clip(y0_mat[i]) * act
            post_d_cur = float(pd0[i]) if np.isfinite(pd0[i]) else (1.0 if cd0[i] >= 7.0 else 0.0)
            dsd_cur = float(dsd0[i]) if np.isfinite(dsd0[i]) else max(0.0, float(cd0[i]) - 6.0)

            for step in range(1, max_h + 1):
                env_vals = env_by_step[step][i].tolist() if self.vary_env else []
                if env_vals and not all(np.isfinite(v) for v in env_vals):
                    break
                cd_step = float(cd0[i]) + float(step - 1)
                if fut_dil_traj is not None and np.isfinite(fut_dil_traj[i, step - 1]):
                    is_dil = bool(fut_dil_traj[i, step - 1] > 0.5)
                else:
                    is_dil = bool(cd_step == 6.0)

                y_next = np.zeros(n_sp, dtype=np.float64)
                if is_dil:
                    y_phys = apply_physical_dilution(y_cur) * act
                    for si in range(n_sp):
                        if act[si] < 0.5:
                            continue
                        dm = self.dil_models.get(si)
                        if dm is None:
                            dy = 0.0
                        elif dm[0] is None:
                            dy = float(dm[1])
                        else:
                            sc_d, rg_d = dm
                            feat_d = self._dil_features(y_phys, si, float(inoc_v[si]), env_vals)
                            dy = float(rg_d.predict(sc_d.transform([feat_d]))[0])
                        y_next[si] = float(np.clip(y_phys[si] + dy, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                    post_d_cur = 1.0
                    dsd_cur = 1.0
                else:
                    for si in range(n_sp):
                        if act[si] < 0.5:
                            continue
                        entry = self.growth_models.get(si)
                        if entry is None:
                            y_next[si] = y_cur[si]
                            continue
                        sc, rg = entry
                        feat = self._grow_features(y_cur, si, float(inoc_v[si]), cd_step, post_d_cur, dsd_cur, env_vals)
                        dy = float(rg.predict(sc.transform([feat]))[0])
                        y_next[si] = float(np.clip(y_cur[si] + dy, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                    if post_d_cur > 0.5:
                        dsd_cur += 1.0
                y_cur = y_next
                if step in h_to_idx:
                    hi = h_to_idx[step]
                    for si, t in enumerate(self.targets):
                        preds[t][i, hi] = y_cur[si]
        return enforce_zero_gating_batch(preds, batch, self.targets)


class MAR1GompertzPulsePredictor(_OneStepEcologicalPulsePredictor):
    """Canonical 1-step log-linear MAR(1)/Gompertz (Ives et al. 2003) + exact 25x dilution rollout."""

    def __init__(self, spec: dict[str, Any], *, n_folds: int = 5) -> None:
        super().__init__(spec, mode="mar1_gompertz", n_folds=n_folds)


class GLVAbundancePulsePredictor(_OneStepEcologicalPulsePredictor):
    """Canonical abundance-space gLV (Stein et al. 2013) + exact 25x dilution rollout."""

    def __init__(self, spec: dict[str, Any], *, n_folds: int = 5) -> None:
        super().__init__(spec, mode="glv_abundance", n_folds=n_folds)


class PySINDyDiscretePulsePredictor:
    """Canonical discrete-time SINDYc (Brunton et al. 2016; Kaptanoglu et al. 2022) + exact 25x dilution.

    Fits a sparse degree-2 polynomial discrete-time 1-day growth map ``dy = F(y_t, u_t)``
    strictly on continuous growth transitions (``culture_day != 6``), using
    ``pysindy.SINDy(discrete_time=True, feature_library=PolynomialLibrary(degree=2), optimizer=STLSQ)``
    when ``pysindy`` is installed (or an identical built-in STLSQ fallback on the exact
    degree-2 polynomial library when absent). Selects ``(alpha, threshold)`` via
    community-pair-grouped CV, applies the exact physical 25x dilution operator plus low-DoF
    post-dilution regrowth at Day 6 -> 7, and rolls out iteratively for ``h = 1, 2, 3``.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        n_folds: int = 5,
        alphas: Sequence[float] = (5.0, 20.0, 60.0, 150.0),
        thresholds: Sequence[float] = (0.005, 0.02, 0.05),
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.n_folds = int(n_folds)
        self.alphas = tuple(float(a) for a in alphas)
        self.thresholds = tuple(float(t) for t in thresholds)
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, tuple[str, Any, StandardScaler, Any]] = {}
        self.dil_models: dict[int, tuple[StandardScaler | None, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    @staticmethod
    def _poly2(z: np.ndarray) -> np.ndarray:
        p = z.shape[1]
        cols = [z]
        for a in range(p):
            for b in range(a, p):
                cols.append((z[:, a] * z[:, b])[:, None])
        return np.hstack(cols)

    @staticmethod
    def _fit_builtin_stlsq(theta: np.ndarray, y: np.ndarray, alpha: float, threshold: float) -> tuple[np.ndarray, float]:
        xm = theta.mean(axis=0)
        ym = float(y.mean())
        tc = theta - xm
        yc = y - ym
        m = theta.shape[1]
        active = np.ones(m, dtype=bool)
        coef = np.zeros(m, dtype=np.float64)
        for _ in range(10):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            a = tc[:, idx]
            w = np.linalg.solve(a.T @ a + float(alpha) * np.eye(idx.size), a.T @ yc)
            coef = np.zeros(m, dtype=np.float64)
            coef[idx] = w
            next_active = np.abs(coef) >= float(threshold)
            if not next_active.any() or np.array_equal(next_active, active):
                break
            active = next_active
        intercept = ym - float(xm @ coef)
        return coef, intercept

    @staticmethod
    def _state_control(
        y_vec: np.ndarray,
        inoc_s: float,
        cd: float,
        post_d: float,
        env_vals: list[float],
        dsd: float | None = None,
    ) -> tuple[list[float], list[float]]:
        if post_d > 0.5:
            day_in_phase = max(0.0, float(dsd)) if dsd is not None else max(0.0, float(cd) - 6.0)
        else:
            day_in_phase = float(cd)
        return y_vec.tolist(), [inoc_s, day_in_phase / 6.0, post_d, *env_vals]

    @staticmethod
    def _dil_features(y_phys: np.ndarray, si: int, inoc_s: float, env_vals: list[float]) -> list[float]:
        return [float(y_phys[si]), inoc_s] + env_vals

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        steps = df_day_steps(fit_df)
        _, row_group = assign_well_and_community_groups(fit_df)
        pd_arr, dsd_arr, _, step_dil_next = extract_fit_microcosm_schedule(fit_df, self.horizons, future=future)
        n = len(fit_df)

        y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in self.targets])
        inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in self.targets])
        cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
        env_mat = extract_fit_env_matrix_for_horizon(fit_df, self.vary_env, 1, future=future)

        ps_mod = None
        try:
            import pysindy as ps  # type: ignore[import-not-found]

            ps_mod = ps
        except Exception:
            ps_mod = None

        backend_used = "builtin_discrete_stlsq"
        chosen_cfgs: dict[str, list[float]] = {}

        for si, tname in enumerate(self.targets):
            xs_state: list[list[float]] = []
            us_ctrl: list[list[float]] = []
            ys: list[float] = []
            gs: list[int] = []
            dxs: list[list[float]] = []
            dys: list[float] = []

            for i in range(n - 1):
                cd, cd1 = cd_arr[i], cd_arr[i + 1]
                if not (np.isfinite(cd) and np.isfinite(cd1) and (steps[i + 1] - steps[i] == 1) and (cd1 - cd == 1.0)):
                    continue
                inoc_s = inoc_mat[i, si]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                y_vec = y_mat[i]
                y_next = y_mat[i + 1, si]
                if not (np.all(np.isfinite(y_vec)) and np.isfinite(y_next)):
                    continue
                env_vals = env_mat[i].tolist() if self.vary_env else []
                if env_vals and not all(np.isfinite(v) for v in env_vals):
                    continue
                act = (np.isfinite(inoc_mat[i]) & (inoc_mat[i] > 0.0)).astype(np.float64)
                if step_dil_next[i] > 0.5:
                    y_phys = apply_physical_dilution(y_vec) * act
                    dxs.append(self._dil_features(y_phys, si, float(inoc_s), env_vals))
                    dys.append(float(y_next - y_phys[si]))
                else:
                    post_d = float(pd_arr[i]) if np.isfinite(pd_arr[i]) else (1.0 if cd >= 7.0 else 0.0)
                    dsd = float(dsd_arr[i]) if np.isfinite(dsd_arr[i]) else max(0.0, cd - 6.0)
                    st_v, ctrl_v = self._state_control(y_vec * act, float(inoc_s), float(cd), post_d, env_vals, dsd=dsd)
                    xs_state.append(st_v)
                    us_ctrl.append(ctrl_v)
                    ys.append(float(y_next - y_vec[si]))
                    gs.append(int(max(row_group[i], 0)))

            if len(dxs) >= 6:
                dx_arr = np.asarray(dxs, dtype=np.float64)
                dy_arr = np.asarray(dys, dtype=np.float64)
                sc_d = StandardScaler().fit(dx_arr)
                self.dil_models[si] = (sc_d, Ridge(alpha=15.0).fit(sc_d.transform(dx_arr), dy_arr))
            elif dys:
                self.dil_models[si] = (None, float(np.mean(dys)))

            if len(xs_state) < 10:
                continue

            x_full = np.hstack([np.asarray(xs_state, dtype=np.float64), np.asarray(us_ctrl, dtype=np.float64)])
            y_arr = np.asarray(ys, dtype=np.float64)
            g_arr = np.asarray(gs, dtype=np.int64)
            folds = make_group_val_folds(g_arr, n_folds=self.n_folds)

            best_alpha, best_thresh = 20.0, 0.02
            if folds:
                best_mse = float("inf")
                for alpha in self.alphas:
                    for thresh in self.thresholds:
                        errs: list[float] = []
                        for va_idx in folds:
                            tr_mask = np.ones(x_full.shape[0], dtype=bool)
                            tr_mask[va_idx] = False
                            if int(tr_mask.sum()) < 8:
                                continue
                            sc_f = StandardScaler().fit(x_full[tr_mask])
                            th_tr = self._poly2(sc_f.transform(x_full[tr_mask]))
                            c_f, b_f = self._fit_builtin_stlsq(th_tr, y_arr[tr_mask], alpha, thresh)
                            th_va = self._poly2(sc_f.transform(x_full[va_idx]))
                            errs.append(float(np.mean((b_f + th_va @ c_f - y_arr[va_idx]) ** 2)))
                        if errs:
                            mse = float(np.mean(errs))
                            if mse < best_mse:
                                best_mse = mse
                                best_alpha, best_thresh = alpha, thresh

            sc_all = StandardScaler().fit(x_full)
            z_all = sc_all.transform(x_full)
            chosen_cfgs[tname] = [best_alpha, best_thresh]

            fitted_pysindy = False
            if ps_mod is not None:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = ps_mod.SINDy(
                            discrete_time=True,
                            feature_library=ps_mod.PolynomialLibrary(
                                degree=2, include_interaction=True, include_bias=True
                            ),
                            optimizer=ps_mod.STLSQ(
                                threshold=best_thresh, alpha=best_alpha, unbias=False, max_iter=20
                            ),
                        )
                        # PySINDy requires x.shape[1] == x_dot.shape[1]: pass 1D focal state x = z[:, si:si+1],
                        # all other species + controls as u, and centered target increment (y_arr - y_mean)[:, None]
                        # so the intercept/mean offset is never penalized or thresholded away.
                        z_st_1d = z_all[:, si : si + 1]
                        z_u = np.hstack([z_all[:, :si], z_all[:, si + 1 :]])
                        y_mean = float(np.mean(y_arr))
                        model.fit(z_st_1d, u=z_u, x_dot=(y_arr - y_mean)[:, None])
                        _chk = np.asarray(model.predict(z_st_1d[:1], u=z_u[:1]), dtype=np.float64).reshape(-1)
                        if _chk.size >= 1 and math.isfinite(float(_chk[0])):
                            self.models[si] = ("pysindy_sindy", model, sc_all, (si, y_mean))
                            backend_used = "pysindy.SINDy(discrete_time=True)"
                            fitted_pysindy = True
                except Exception:
                    fitted_pysindy = False

            if not fitted_pysindy:
                if ps_mod is not None:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            lib = ps_mod.PolynomialLibrary(degree=2, include_interaction=True, include_bias=False)
                            th = np.array(lib.fit_transform(z_all), dtype=np.float64, subok=False)
                            th_m = th.mean(axis=0)
                            y_m = float(y_arr.mean())
                            opt = ps_mod.STLSQ(threshold=best_thresh, alpha=best_alpha, unbias=False, max_iter=20)
                            opt.fit(th - th_m, (y_arr - y_m)[:, None])
                            coef = np.array(opt.coef_, dtype=np.float64, subok=False).reshape(-1)
                            intercept = y_m - float(th_m @ coef)
                        self.models[si] = ("pysindy_stlsq", lib, sc_all, (coef, intercept))
                        backend_used = "pysindy.PolynomialLibrary+STLSQ"
                        fitted_pysindy = True
                    except Exception:
                        fitted_pysindy = False
                if not fitted_pysindy:
                    th = self._poly2(z_all)
                    coef, intercept = self._fit_builtin_stlsq(th, y_arr, best_alpha, best_thresh)
                    self.models[si] = ("builtin_stlsq", None, sc_all, (coef, intercept))

        self.runtime_meta["backend_used"] = backend_used
        self.runtime_meta["exact_dilution_factor"] = DILUTION_FACTOR
        self.runtime_meta["cv_alpha_threshold"] = chosen_cfgs

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        n_orig = batch.n_origins
        n_sp = len(self.targets)
        y0_mat = np.column_stack([batch.current(t) for t in self.targets])
        inoc_mat = np.column_stack([batch.current(inoc_col_for(t)) for t in self.targets])
        cd0 = batch.current("culture_day")
        pd0, dsd0, _ = extract_batch_microcosm_schedule(batch, self.horizons)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}
        has_fut_dil = batch.has_known_future and ("dilution_event" in set(batch.future_columns))
        fut_dil_traj = (
            batch.future_trajectory(["dilution_event"], max_h=max_h)[:, :, 0]
            if has_fut_dil
            else None
        )
        env_by_step = {
            step: extract_batch_env_matrix_for_horizon(batch, self.vary_env, step)
            for step in range(1, max_h + 1)
        }

        for i in range(n_orig):
            if not (np.isfinite(cd0[i]) and np.all(np.isfinite(y0_mat[i]))):
                continue
            inoc_v = inoc_mat[i]
            act = (np.isfinite(inoc_v) & (inoc_v > 0.0)).astype(np.float64)
            y_cur = safe_clip(y0_mat[i]) * act
            post_d_cur = float(pd0[i]) if np.isfinite(pd0[i]) else (1.0 if cd0[i] >= 7.0 else 0.0)
            dsd_cur = float(dsd0[i]) if np.isfinite(dsd0[i]) else max(0.0, float(cd0[i]) - 6.0)

            for step in range(1, max_h + 1):
                env_vals = env_by_step[step][i].tolist() if self.vary_env else []
                if env_vals and not all(np.isfinite(v) for v in env_vals):
                    break
                cd_step = float(cd0[i]) + float(step - 1)
                if fut_dil_traj is not None and np.isfinite(fut_dil_traj[i, step - 1]):
                    is_dil = bool(fut_dil_traj[i, step - 1] > 0.5)
                else:
                    is_dil = bool(cd_step == 6.0)
                y_next = np.zeros(n_sp, dtype=np.float64)
                if is_dil:
                    y_phys = apply_physical_dilution(y_cur) * act
                    for si in range(n_sp):
                        if act[si] < 0.5:
                            continue
                        dm = self.dil_models.get(si)
                        if dm is None:
                            dy = 0.0
                        elif dm[0] is None:
                            dy = float(dm[1])
                        else:
                            sc_d, rg_d = dm
                            feat_d = self._dil_features(y_phys, si, float(inoc_v[si]), env_vals)
                            dy = float(rg_d.predict(sc_d.transform([feat_d]))[0])
                        y_next[si] = float(np.clip(y_phys[si] + dy, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                    post_d_cur = 1.0
                    dsd_cur = 1.0
                else:
                    for si in range(n_sp):
                        if act[si] < 0.5:
                            continue
                        entry = self.models.get(si)
                        if entry is None:
                            y_next[si] = y_cur[si]
                            continue
                        kind, obj, sc, payload = entry
                        st_v, ctrl_v = self._state_control(
                            y_cur, float(inoc_v[si]), cd_step, post_d_cur, env_vals, dsd=dsd_cur
                        )
                        z_row = sc.transform(np.asarray([st_v + ctrl_v], dtype=np.float64))
                        if kind == "pysindy_sindy":
                            sp_col, y_mean = payload
                            z_st_1d = z_row[:, sp_col : sp_col + 1]
                            z_u = np.hstack([z_row[:, :sp_col], z_row[:, sp_col + 1 :]])
                            dy = float(
                                y_mean
                                + np.asarray(obj.predict(z_st_1d, u=z_u), dtype=np.float64).reshape(-1)[0]
                            )
                        elif kind == "pysindy_stlsq":
                            coef, intercept = payload
                            th = np.array(obj.transform(z_row), dtype=np.float64, subok=False)
                            dy = float(intercept + (th @ coef)[0])
                        else:
                            coef, intercept = payload
                            th = self._poly2(z_row)
                            dy = float(intercept + (th @ coef)[0])
                        y_next[si] = float(np.clip(y_cur[si] + dy, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                    if post_d_cur > 0.5:
                        dsd_cur += 1.0
                y_cur = y_next
                if step in h_to_idx:
                    hi = h_to_idx[step]
                    for si, t in enumerate(self.targets):
                        preds[t][i, hi] = y_cur[si]
        return enforce_zero_gating_batch(preds, batch, self.targets)


class AutoGluonTabularPooledPredictor:
    """Optional AutoGluon-Tabular pooled direct predictor (gracefully skipped if absent)."""

    def __init__(self, spec: dict[str, Any], *, time_limit: int = 40, seed: int = 42, n_jobs: int = 1) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.time_limit = int(time_limit)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.vary_env: tuple[str, ...] = ()
        self.feat_names: list[str] = []
        self.models: dict[int, Any] = {}
        self._tmp_root: Path | None = None
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        from autogluon.tabular import TabularPredictor  # type: ignore[import-not-found]

        self.vary_env = detect_varying_env_cols(fit_df)
        self.feat_names = pooled_feature_names(self.targets, self.vary_env, include_y_vec=True)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True, future=future
        )
        self._tmp_root = Path(tempfile.mkdtemp(prefix="ecogym_ag_micro_"))
        cpus = self.n_jobs if self.n_jobs > 0 else max(1, min(4, os.cpu_count() or 1))
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 12:
                continue
            df_tr = pd.DataFrame(x_tr, columns=self.feat_names)
            df_tr["__target__"] = y_dir
            ag_dir = self._tmp_root / f"h{h}"
            predictor = TabularPredictor(
                label="__target__",
                problem_type="regression",
                eval_metric="root_mean_squared_error",
                path=str(ag_dir),
                verbosity=0,
            )
            predictor.fit(
                train_data=df_tr,
                time_limit=self.time_limit,
                presets="medium_quality",
                num_cpus=cpus,
                ag_args_fit={"random_seed": self.seed + h},
            )
            self.models[h] = predictor

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            x_te, _, metas = test_tables[h]
            if model is None or x_te.shape[0] == 0:
                continue
            df_te = pd.DataFrame(x_te, columns=self.feat_names)
            y_hat = np.asarray(model.predict(df_te), dtype=np.float64).reshape(-1)
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)

    def close(self) -> None:
        self.models.clear()
        if self._tmp_root is not None:
            shutil.rmtree(self._tmp_root, ignore_errors=True)
            self._tmp_root = None


# ---------------------------------------------------------------------------
# Method registry, mode defaults, and CLI
# ---------------------------------------------------------------------------


def _pkg_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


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


def _parse_seeds(seed: int, seeds_arg: Sequence[str] | None) -> list[int]:
    if not seeds_arg:
        return [int(seed)]
    parsed = [int(tok) for tok in _parse_csv_or_list(seeds_arg)]
    return parsed if parsed else [int(seed)]


def _method_registry(
    *,
    automl_time_limit: int = 40,
    n_jobs: int = 1,
    n_folds: int = 5,
) -> dict[str, dict[str, Any]]:
    return {
        # Built-ins
        "naive": {
            "regime": "R1_cal_fit",
            "track": TRACK_BUILTIN,
            "builder": "naive",
            "requires": None,
            "meta": {"family": "builtin"},
        },
        "recipe_seed_eq": {
            "regime": "R2_static",
            "track": TRACK_BUILTIN,
            "builder": "recipe_seed_eq",
            "requires": None,
            "meta": {"family": "builtin"},
        },
        "expert_equal_history": {
            "regime": "R2_static",
            "track": TRACK_BUILTIN,
            "builder": "expert_equal_history",
            "requires": None,
            "meta": {"family": "builtin"},
        },
        "past_only_expert": {
            "regime": "R1_cal_fit",
            "track": TRACK_BUILTIN,
            "builder": "past_only_expert",
            "requires": None,
            "meta": {"family": "builtin", "past_only": True},
        },
        "past_only_expert_equal_history": {
            "regime": "R2_static",
            "track": TRACK_BUILTIN,
            "builder": "past_only_expert_equal_history",
            "requires": None,
            "meta": {"family": "builtin", "past_only": True},
        },
        # Track II: Univariate lower bound & pooled linear
        "Univar_AR1": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: UnivarAR1Predictor(spec),
            "requires": None,
            "meta": {"family": "linear_univar"},
        },
        "Pooled_Ridge": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledRidgePredictor(spec, n_folds=n_folds),
            "requires": None,
            "meta": {"family": "linear_pooled", "hierarchical_partial_pooling": True},
        },
        # Track II: Pooled tree ensembles
        "Pooled_ET_Direct": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledTabularPredictor(
                spec,
                model_factory=lambda: ExtraTreesRegressor(
                    n_estimators=300, min_samples_leaf=3, random_state=int(seed), n_jobs=n_jobs
                ),
                direct=True,
                native_nan=False,
                include_y_vec=True,
            ),
            "requires": None,
            "meta": {"family": "tree_ensemble"},
        },
        "Pooled_ET_Residual": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledTabularPredictor(
                spec,
                model_factory=lambda: ExtraTreesRegressor(
                    n_estimators=300, min_samples_leaf=3, random_state=int(seed), n_jobs=n_jobs
                ),
                direct=False,
                native_nan=False,
                include_y_vec=True,
            ),
            "requires": None,
            "meta": {"family": "tree_ensemble"},
        },
        # Track II: Pooled GBDTs with community-pair-grouped CV early stopping + K-fold bagging
        "CatBoost_Pooled_RMSE": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledGroupCVGBDTPredictor(
                spec, kind="CatBoost_Pooled_RMSE", seed=int(seed), n_jobs=n_jobs, n_folds=n_folds
            ),
            "requires": "catboost",
            "meta": {"family": "gbdt", "loss": "RMSE", "native_nan": True},
        },
        "CatBoost_Pooled_Huber": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledGroupCVGBDTPredictor(
                spec, kind="CatBoost_Pooled_Huber", seed=int(seed), n_jobs=n_jobs, n_folds=n_folds
            ),
            "requires": "catboost",
            "meta": {"family": "gbdt", "loss": "Huber:delta=0.5", "target_centered": True, "native_nan": True},
        },
        "LightGBM_Pooled": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledGroupCVGBDTPredictor(
                spec, kind="LightGBM_Pooled", seed=int(seed), n_jobs=n_jobs, n_folds=n_folds
            ),
            "requires": "lightgbm",
            "meta": {"family": "gbdt", "subsample_freq": 1, "native_nan": True},
        },
        "XGBoost_Pooled": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PooledGroupCVGBDTPredictor(
                spec, kind="XGBoost_Pooled", seed=int(seed), n_jobs=n_jobs, n_folds=n_folds
            ),
            "requires": "xgboost",
            "meta": {"family": "gbdt", "native_nan": True},
        },
        # Track II: Robust kernels & regularized linear
        "SVR_RBF": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PerSpeciesSklearnPredictor(
                spec,
                estimator_factory=lambda: SVR(kernel="rbf", C=2.0, epsilon=0.1, gamma="scale"),
                residual=False,
                cv_candidates=[
                    lambda c=c: SVR(kernel="rbf", C=c, epsilon=0.1, gamma="scale")
                    for c in (1.0, 2.0)
                ],
                n_folds=n_folds,
            ),
            "requires": None,
            "meta": {"family": "kernel_regression"},
        },
        "GPR_Matern_White": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PerSpeciesSklearnPredictor(
                spec,
                estimator_factory=lambda: GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0) * Matern(length_scale=2.0, nu=1.5) + WhiteKernel(noise_level=0.1),
                    normalize_y=True,
                    random_state=int(seed),
                    n_restarts_optimizer=1,
                ),
                residual=False,
            ),
            "requires": None,
            "meta": {"family": "gaussian_process"},
        },
        "Huber_a10": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PerSpeciesSklearnPredictor(
                spec,
                estimator_factory=lambda: HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=500),
                residual=True,
            ),
            "requires": None,
            "meta": {"family": "robust_linear"},
        },
        # Track II: Canonical Ecological Dynamics & Sparse Identification
        "EDM_SMap": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: SMapPredictor(spec, multiview=False),
            "requires": None,
            "meta": {"family": "ecological_dynamics", "citation": "Sugihara (1994)"},
        },
        "MDR_SMap_EN": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: SMapPredictor(spec, multiview=True, n_folds=n_folds),
            "requires": None,
            "meta": {"family": "ecological_dynamics", "citation": "Chang et al. (2021)"},
        },
        "MAR1_Gompertz_Pulse": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: MAR1GompertzPulsePredictor(spec, n_folds=n_folds),
            "requires": None,
            "meta": {"family": "ecological_dynamics", "citation": "Ives et al. (2003)"},
        },
        "gLV_Abundance_Pulse": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: GLVAbundancePulsePredictor(spec, n_folds=n_folds),
            "requires": None,
            "meta": {"family": "ecological_dynamics", "citation": "Stein et al. (2013)"},
        },
        "PySINDy_Discrete_Pulse": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: PySINDyDiscretePulsePredictor(spec, n_folds=n_folds),
            "requires": None,
            "meta": {"family": "sparse_identification", "citation": "Brunton et al. (2016); Kaptanoglu et al. (2022)"},
        },
        # Track III: Causal Online Streaming Baselines (R3_online)
        "ExtraTrees_Online": {
            "regime": "R3_online",
            "track": TRACK_R3_ONLINE,
            "builder": lambda spec, seed=42: ExtraTreesOnlinePredictor(
                spec, n_estimators=300, min_samples_leaf=3, seed=int(seed), n_jobs=n_jobs
            ),
            "requires": None,
            "meta": {"family": "online_tree_ensemble"},
        },
        "CatBoost_Online": {
            "regime": "R3_online",
            "track": TRACK_R3_ONLINE,
            "builder": lambda spec, seed=42: CatBoostOnlinePredictor(
                spec, seed=int(seed), n_jobs=n_jobs, n_folds=n_folds
            ),
            "requires": "catboost",
            "meta": {"family": "online_gbdt", "loss": "Huber:delta=0.5"},
        },
        # Optional AutoML
        "AutoGluon_Tabular_Pooled": {
            "regime": "R2_static",
            "track": TRACK_R2_SCRATCH,
            "builder": lambda spec, seed=42: AutoGluonTabularPooledPredictor(
                spec, time_limit=automl_time_limit, seed=int(seed), n_jobs=n_jobs
            ),
            "requires": "autogluon.tabular",
            "meta": {"family": "automl"},
        },
    }


DEFAULT_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "recipe_seed_eq",
    "expert_equal_history",
    "Univar_AR1",
    "Pooled_Ridge",
    "Pooled_ET_Direct",
    "Pooled_ET_Residual",
    "CatBoost_Pooled_RMSE",
    "CatBoost_Pooled_Huber",
    "LightGBM_Pooled",
    "XGBoost_Pooled",
    "SVR_RBF",
    "GPR_Matern_White",
    "Huber_a10",
    "EDM_SMap",
    "MDR_SMap_EN",
    "MAR1_Gompertz_Pulse",
    "gLV_Abundance_Pulse",
    "PySINDy_Discrete_Pulse",
    "ExtraTrees_Online",
    "CatBoost_Online",
)

SMOKE_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "expert_equal_history",
    "Pooled_Ridge",
    "Pooled_ET_Direct",
    "CatBoost_Pooled_Huber",
    "MAR1_Gompertz_Pulse",
    "gLV_Abundance_Pulse",
    "PySINDy_Discrete_Pulse",
    "EDM_SMap",
    "ExtraTrees_Online",
)

SMOKE_CPU_METHODS_V2: tuple[str, ...] = (
    "naive",
    "past_only_expert_equal_history",
    "expert_equal_history",
    "Pooled_Ridge",
    "Pooled_ET_Direct",
    "CatBoost_Pooled_Huber",
    "LightGBM_Pooled",
    "MAR1_Gompertz_Pulse",
    "ExtraTrees_Online",
)

DEFAULT_CPU_METHODS_V2: tuple[str, ...] = (
    "naive",
    "recipe_seed_eq",
    "past_only_expert_equal_history",
    "expert_equal_history",
    "Univar_AR1",
    "Pooled_Ridge",
    "Pooled_ET_Direct",
    "Pooled_ET_Residual",
    "CatBoost_Pooled_RMSE",
    "CatBoost_Pooled_Huber",
    "LightGBM_Pooled",
    "XGBoost_Pooled",
    "SVR_RBF",
    "GPR_Matern_White",
    "Huber_a10",
    "EDM_SMap",
    "MDR_SMap_EN",
    "MAR1_Gompertz_Pulse",
    "gLV_Abundance_Pulse",
    "PySINDy_Discrete_Pulse",
    "ExtraTrees_Online",
    "CatBoost_Online",
)

ALL_CPU_METHODS: tuple[str, ...] = (
    DEFAULT_CPU_METHODS
    + ("past_only_expert", "past_only_expert_equal_history", "AutoGluon_Tabular_Pooled")
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CPU external baselines for microcosm algae datasets (model_selection ONLY)."
    )
    parser.add_argument(
        "--protocol",
        choices=VALID_PROTOCOLS,
        default="v1",
        help="Benchmark protocol: v1 (legacy), v2 (legacy @1 Control World Model), or v2_disjoint (@2 physically well-disjoint).",
    )
    parser.add_argument(
        "--mode",
        default="standard",
        choices=("smoke", "standard", "full"),
        help="Execution tier: smoke (fast sanity check on 1 ep/dataset), standard (full suite), full (same + optional AutoML if installed).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Microcosm dataset(s) to evaluate (space or comma separated). Default depends on --protocol.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of CPU methods to run (space or comma separated).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional subset of task refs or episode names (space or comma separated).",
    )
    parser.add_argument(
        "--max-origins",
        type=int,
        default=None,
        help="Optional cap on scored origins per task (for smoke tests).",
    )
    parser.add_argument(
        "--probe-sample-size",
        type=int,
        default=DEFAULT_PROBE_SAMPLE_SIZE,
        help=f"Origin subsample size for v2 counterfactual probes (default: {DEFAULT_PROBE_SAMPLE_SIZE}).",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="Number of community-grouped CV folds (default: 2 in smoke, 5 in standard/full).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="CPU threads for tree/GBDT estimators (default: 1; use 2 or -1 on Colab).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            f"Output directory for standardized per-method JSON files "
            f"(default: {DEFAULT_RESULTS_DIR} for v1, results_v2_control for v2, results_v2_control_disjoint for v2_disjoint)."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional ECOGYM_DATA_ROOT (microcosm CSVs are bundled in ecogym).",
    )
    parser.add_argument(
        "--include-automl",
        action="store_true",
        help="Also run AutoGluon_Tabular_Pooled if autogluon.tabular is installed.",
    )
    parser.add_argument(
        "--automl-time-limit",
        type=int,
        default=40,
        help="AutoGluon per-horizon time limit in seconds (default: 40).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute methods even if a complete status='ok' JSON already exists.",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable atomic per-task checkpoints under .tasks/.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed (default: 42).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Optional multi-seed list (space or comma separated, e.g. 0,1,2).",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="List available CPU methods and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_methods:
        for m in ALL_CPU_METHODS:
            print(m)
        return 0

    protocol = str(args.protocol)
    valid_ds = MICROCOSM_DATASETS + MICROCOSM_DATASETS_V2 + MICROCOSM_DATASETS_V2_DISJOINT
    proto_ds = datasets_for_protocol(protocol, domain="microcosm")
    datasets = (
        _parse_csv_or_list(args.datasets)
        if args.datasets
        else list(proto_ds)
    )
    for ds in datasets:
        if ds not in valid_ds:
            print(
                f"ERROR: unknown dataset {ds!r}; expected subset of {valid_ds}",
                file=sys.stderr,
            )
            return 2
        if ds not in proto_ds:
            print(
                f"ERROR: dataset {ds!r} is incompatible with --protocol {protocol!r}; expected subset of {proto_ds}",
                file=sys.stderr,
            )
            return 2

    results_dir = args.results_dir if args.results_dir is not None else default_results_dir(protocol)
    n_folds = int(args.n_folds) if args.n_folds is not None else (2 if args.mode == "smoke" else 5)
    registry = _method_registry(
        automl_time_limit=args.automl_time_limit,
        n_jobs=args.n_jobs,
        n_folds=n_folds,
    )

    if args.methods is not None:
        methods = _parse_csv_or_list(args.methods)
    elif is_v2_protocol(protocol):
        if args.mode == "smoke":
            methods = list(SMOKE_CPU_METHODS_V2)
        else:
            methods = list(DEFAULT_CPU_METHODS_V2)
            if args.include_automl and "AutoGluon_Tabular_Pooled" not in methods:
                methods.append("AutoGluon_Tabular_Pooled")
    elif args.mode == "smoke":
        methods = list(SMOKE_CPU_METHODS)
    else:
        methods = list(DEFAULT_CPU_METHODS)
        if args.include_automl and "AutoGluon_Tabular_Pooled" not in methods:
            methods.append("AutoGluon_Tabular_Pooled")

    unknown = [m for m in methods if m not in registry]
    if unknown:
        print(f"ERROR: unknown method(s): {unknown}. Available: {sorted(registry)}", file=sys.stderr)
        return 2

    explicit_tasks = _parse_csv_or_list(args.tasks) if args.tasks else None
    seeds = _parse_seeds(args.seed, args.seeds)
    hw = detect_hardware("cpu")
    print(
        f"[microcosm_cpu] protocol={protocol} | mode={args.mode} | Hardware={hw['label']} | datasets={datasets} | "
        f"methods={len(methods)} | n_folds={n_folds} | n_jobs={args.n_jobs} | seeds={seeds} | "
        f"results_dir={results_dir}",
        flush=True,
    )

    had_error = False
    for dataset in datasets:
        ds_tasks: Sequence[str] | None = explicit_tasks
        if ds_tasks is None and args.mode == "smoke":
            ds_tasks = [dataset_tasks(dataset, "train")[0]]
        print(
            f"\n=== Dataset: {dataset} (stage=model_selection, tasks={len(ds_tasks) if ds_tasks else 'all'}) ===",
            flush=True,
        )
        for method in methods:
            entry = registry[method]
            req = entry["requires"]
            regime = entry["regime"]
            track = entry["track"]
            base_meta = {"suite_script": "microcosm_cpu.py", "mode": args.mode, **dict(entry.get("meta") or {})}

            if req is not None and not _pkg_available(req):
                reason = f"Optional package '{req}' is not installed in this environment."
                record_skipped_method(
                    dataset,
                    method=method,
                    regime=regime,
                    track=track,
                    reason=reason,
                    hardware=hw,
                    results_dir=results_dir,
                    protocol=protocol,
                    extra_meta={**base_meta, "missing_package": req},
                )
                print(f"  [SKIP] {method:30s} ({regime:9s}, {track}) -> {reason}", flush=True)
                continue

            payload = evaluate_dataset(
                dataset,
                entry["builder"],
                method=method,
                regime=regime,
                track=track,
                hardware=hw,
                results_dir=results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=seeds[0],
                seeds=seeds if len(seeds) > 1 else None,
                tasks=ds_tasks,
                max_origins=args.max_origins,
                protocol=protocol,
                probe_sample_size=args.probe_sample_size,
                checkpoint_tasks=not args.no_checkpoint,
                extra_meta=base_meta,
            )
            tr = payload.get("train_mean")
            ho = payload.get("holdout_mean")
            al = payload.get("all_mean")
            cov = payload.get("coverage_min") or 0.0
            sec = payload.get("wall_seconds") or 0.0
            st = str(payload.get("status") or "error")
            if st != "ok":
                had_error = True
            tr_s = f"{tr:+.4f}" if isinstance(tr, (int, float)) else "  None"
            ho_s = f"{ho:+.4f}" if isinstance(ho, (int, float)) else "  None"
            al_s = f"{al:+.4f}" if isinstance(al, (int, float)) else "  None"
            probe_sum = payload.get("probe_summary") or {}
            if isinstance(probe_sum, Mapping) and "all" in probe_sum and isinstance(probe_sum["all"], Mapping):
                probe_sum = probe_sum["all"]
            probe_tag = ""
            if isinstance(probe_sum, Mapping) and probe_sum.get("pass_rate") is not None:
                probe_tag = f" | probe={100.0 * float(probe_sum['pass_rate']):4.0f}%"
                if probe_sum.get("active_control_pass_rate") is not None:
                    probe_tag += f" ac={100.0 * float(probe_sum['active_control_pass_rate']):4.0f}%"
            print(
                f"  [{st.upper():4s}] {method:30s} ({regime:9s}) | "
                f"train={tr_s} holdout={ho_s} all={al_s}{probe_tag} | cov_min={cov:.3f} | {sec:.2f}s",
                flush=True,
            )
            if st != "ok" and payload.get("error"):
                print(f"         error: {str(payload['error'])[:300]}", flush=True)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
