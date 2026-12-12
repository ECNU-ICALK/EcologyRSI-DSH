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
6. Explicit Day 6->7 25x dilution crossing flags known at origin ``t``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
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
    DEFAULT_RESULTS_DIR,
    MICROCOSM_DATASETS,
    CausalBatch,
    detect_hardware,
    evaluate_dataset,
    record_skipped_method,
)

# ---------------------------------------------------------------------------
# Shared domain constants & zero-leakage feature / trajectory helpers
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


def build_pooled_train_arrays(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    vary_env: Sequence[str],
    *,
    native_nan: bool = False,
    include_y_vec: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build cross-species pooled training tables ``(X, y_direct, y_anchor)`` per horizon.

    Strictly uses rows within ``fit_df`` (``t < stage_start``), enforces
    ``culture_day >= 2`` (never injecting Day 1 ``dy1=0`` rows), never crosses
    well boundaries, and trains only on inoculated active species rows.
    """
    steps = df_day_steps(fit_df)
    n = len(fit_df)
    n_sp = len(targets)

    y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in targets])
    inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in targets])
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    pd_arr = fit_df["post_dilution"].to_numpy(dtype=np.float64)
    dsd_arr = fit_df["days_since_dilution"].to_numpy(dtype=np.float64)
    tot_arr = fit_df["log_total_density"].to_numpy(dtype=np.float64)
    rich_arr = fit_df["richness"].to_numpy(dtype=np.float64)
    env_mat = (
        np.column_stack([fit_df[c].to_numpy(dtype=np.float64) for c in vary_env])
        if vary_env
        else np.zeros((n, 0), dtype=np.float64)
    )
    dil_arrays = {h: fit_df[dilution_col_for(h)].to_numpy(dtype=np.float64) for h in horizons}

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    n_feat = len(pooled_feature_names(targets, vary_env, include_y_vec=include_y_vec))

    for h in horizons:
        dil_arr = dil_arrays[h]
        xs: list[list[float]] = []
        y_direct: list[float] = []
        y_anchor: list[float] = []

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
            target_post_dil = 1.0 if (cd + h >= 7.0) else 0.0
            y_vec_list = y_vec.tolist() if include_y_vec else []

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

        if xs:
            out[h] = (
                np.asarray(xs, dtype=np.float64),
                np.asarray(y_direct, dtype=np.float64),
                np.asarray(y_anchor, dtype=np.float64),
            )
        else:
            out[h] = (
                np.zeros((0, n_feat), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
    return out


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

    pd0 = batch.current("post_dilution")
    dsd0 = batch.current("days_since_dilution")
    tot0 = batch.current("log_total_density")
    tot1 = batch.lag("log_total_density", 1)
    tot2 = batch.lag("log_total_density", 2)
    rich0 = batch.current("richness")
    env_mat = (
        np.column_stack([batch.current(c) for c in vary_env])
        if vary_env
        else np.zeros((n_orig, 0), dtype=np.float64)
    )
    dil_map = {h: batch.current(dilution_col_for(h)) for h in horizons}

    out: dict[int, tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]] = {}
    for h in horizons:
        dil_arr = dil_map[h]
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
            target_post_dil = 1.0 if (cd + h >= 7.0) else 0.0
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


def build_species_train_xy(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    sp_idx: int,
    horizon: int,
    vary_env: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-(species, horizon) ecological features for single-species models.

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
    n = len(fit_df)
    n_sp = len(targets)

    y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in targets])
    inoc_arr = fit_df[inoc_col_for(targets[sp_idx])].to_numpy(dtype=np.float64)
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    pd_arr = fit_df["post_dilution"].to_numpy(dtype=np.float64)
    dsd_arr = fit_df["days_since_dilution"].to_numpy(dtype=np.float64)
    tot_arr = fit_df["log_total_density"].to_numpy(dtype=np.float64)
    rich_arr = fit_df["richness"].to_numpy(dtype=np.float64)
    dil_arr = fit_df[dilution_col_for(horizon)].to_numpy(dtype=np.float64)
    env_mat = (
        np.column_stack([fit_df[c].to_numpy(dtype=np.float64) for c in vary_env])
        if vary_env
        else np.zeros((n, 0), dtype=np.float64)
    )

    n_feat = 10 + len(vary_env) + (n_sp - 1)
    xs: list[list[float]] = []
    yd: list[float] = []
    ya: list[float] = []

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

    if not xs:
        return np.zeros((0, n_feat), dtype=np.float64), np.zeros(0), np.zeros(0)
    return np.asarray(xs, dtype=np.float64), np.asarray(yd, dtype=np.float64), np.asarray(ya, dtype=np.float64)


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

    pd0 = batch.current("post_dilution")
    dsd0 = batch.current("days_since_dilution")
    tot0 = batch.current("log_total_density")
    rich0 = batch.current("richness")
    dil0 = batch.current(dilution_col_for(horizon))
    env_mat = (
        np.column_stack([batch.current(c) for c in vary_env])
        if vary_env
        else np.zeros((n_orig, 0), dtype=np.float64)
    )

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
                    # Mild Ridge shrinkage on slope for numerical stability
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

    def _wrap_x(self, x: np.ndarray) -> Any:
        if self.use_dataframe:
            return pd.DataFrame(x, columns=self.feat_names)
        return x

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        self.feat_names = pooled_feature_names(self.targets, self.vary_env, include_y_vec=self.include_y_vec)
        train_tables = build_pooled_train_arrays(
            fit_df,
            self.targets,
            self.horizons,
            self.vary_env,
            native_nan=self.native_nan,
            include_y_vec=self.include_y_vec,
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


class ExtraTreesOnlinePredictor:
    """Regime 3 strict causal well-boundary online ExtraTrees refit.

    Fits initially on ``fit_df`` (``t < stage_start``). During ``model_selection``
    streaming via ``forecast_step(ts, row)``, appends each observed row to its
    causal buffer and triggers a refit ONLY at well boundaries (entering the
    3-day NaN barrier after Day 12, or Day 1 of a newly started well) using
    exclusively rows with timestamp ``<= ts`` and labels ``i + h <= current_idx``.
    """

    def __init__(self, spec: dict[str, Any], *, n_estimators: int = 300, min_samples_leaf: int = 3) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.columns: list[str] = []
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, ExtraTreesRegressor] = {}
        self._times: list[pd.Timestamp] = []
        self._rows: list[list[float]] = []
        self._col_idx: dict[str, int] = {}
        self._well_dirty: bool = False

    def _fit_from_buffer(self) -> None:
        df = pd.DataFrame(
            np.asarray(self._rows, dtype=np.float64),
            index=pd.DatetimeIndex(self._times, name="time"),
            columns=self.columns,
        )
        # Re-detect varying env columns strictly from causal history observed so far
        self.vary_env = detect_varying_env_cols(df)
        train_tables = build_pooled_train_arrays(
            df,
            self.targets,
            self.horizons,
            self.vary_env,
            native_nan=False,
            include_y_vec=True,
        )
        new_models: dict[int, ExtraTreesRegressor] = {}
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            model = ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                random_state=42,
                n_jobs=1,
            )
            model.fit(x_tr, y_dir)
            new_models[h] = model
        if new_models:
            self.models = new_models

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.columns = list(fit_df.columns)
        self._col_idx = {c: i for i, c in enumerate(self.columns)}
        self._times = list(fit_df.index)
        self._rows = fit_df.to_numpy(dtype=np.float64).tolist()
        self._well_dirty = False
        self._fit_from_buffer()

    def forecast_step(self, ts: pd.Timestamp, row: dict[str, float]) -> dict[str, list[float]]:
        vec = [float(row.get(c, np.nan)) for c in self.columns]
        self._times.append(ts)
        self._rows.append(vec)
        cur_idx = len(self._rows) - 1

        cd = vec[self._col_idx["culture_day"]]
        if not np.isfinite(cd):
            # Entering the 3-day NaN barrier after a completed 12-day well -> safe causal refit
            if self._well_dirty:
                self._fit_from_buffer()
                self._well_dirty = False
            return {t: [0.0 for _ in self.horizons] for t in self.targets}

        if cd == 1.0 and self._well_dirty:
            # Fallback well boundary if no NaN barrier preceded Day 1
            self._fit_from_buffer()
            self._well_dirty = False

        # Mark current well as having observed data once active rows arrive
        self._well_dirty = True

        # Build strictly causal single-origin features using rows <= cur_idx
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
            return out

        tot = vec[self._col_idx["log_total_density"]]
        rich = vec[self._col_idx["richness"]]
        post_d = vec[self._col_idx["post_dilution"]]
        dsd = vec[self._col_idx["days_since_dilution"]]
        if not (np.isfinite(tot) and np.isfinite(rich)):
            return out

        # Strictly causal lag-1 and lag-2 lookups inside current well
        cur_day = ts_day_step(ts)
        cd_i = self._col_idx["culture_day"]
        tot_i = self._col_idx["log_total_density"]

        has_lag1 = False
        if cur_idx >= 1:
            prev_day = ts_day_step(self._times[cur_idx - 1])
            prev_cd = self._rows[cur_idx - 1][cd_i]
            has_lag1 = (cur_day - prev_day == 1) and np.isfinite(prev_cd) and (cd - prev_cd == 1.0)
        has_lag2 = False
        if cur_idx >= 2:
            prev2_day = ts_day_step(self._times[cur_idx - 2])
            prev2_cd = self._rows[cur_idx - 2][cd_i]
            has_lag2 = (cur_day - prev2_day == 2) and np.isfinite(prev2_cd) and (cd - prev2_cd == 2.0)

        if has_lag1 and np.isfinite(self._rows[cur_idx - 1][tot_i]):
            dtot = float(tot - self._rows[cur_idx - 1][tot_i])
        elif has_lag2 and np.isfinite(self._rows[cur_idx - 2][tot_i]):
            dtot = float(0.5 * (tot - self._rows[cur_idx - 2][tot_i]))
        else:
            dtot = 0.0

        env_vals = [vec[self._col_idx[c]] for c in self.vary_env]
        if env_vals and not all(np.isfinite(v) for v in env_vals):
            return out

        n_sp = len(self.targets)
        y_sum = float(np.sum(y_vec))
        y_vec_list = y_vec.tolist()

        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            if model is None:
                continue
            dil_h = vec[self._col_idx[dilution_col_for(h)]]
            if not np.isfinite(dil_h):
                continue
            target_post_dil = 1.0 if (cd + h >= 7.0) else 0.0
            rows_x: list[list[float]] = []
            active_sp: list[int] = []
            for s in range(n_sp):
                if not np.isfinite(inoc_vec[s]) or inoc_vec[s] <= 0.0:
                    continue
                y0 = float(y_vec[s])
                if has_lag1 and np.isfinite(self._rows[cur_idx - 1][t_idx[s]]):
                    dy1 = y0 - float(self._rows[cur_idx - 1][t_idx[s]])
                    dy1_miss = 0.0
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
                y_hat = model.predict(np.asarray(rows_x, dtype=np.float64))
                for s, pv in zip(active_sp, y_hat, strict=True):
                    if np.isfinite(pv):
                        out[self.targets[s]][hi] = float(np.clip(pv, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
        return out


class PerSpeciesSklearnPredictor:
    """Per-(species, horizon) standardized sklearn model (SVR, GPR, Huber, gLV-Pulse-Ridge)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        estimator_factory: Callable[[], Any],
        residual: bool = False,
        col_selector: Callable[[int, int], list[int]] | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.estimator_factory = estimator_factory
        self.residual = residual
        self.col_selector = col_selector
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[tuple[int, int], tuple[StandardScaler, Any, list[int] | None]] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        for si in range(len(self.targets)):
            for h in self.horizons:
                x_tr, y_dir, y_anc = build_species_train_xy(fit_df, self.targets, si, h, self.vary_env)
                if x_tr.shape[0] < 6:
                    continue
                cols = self.col_selector(x_tr.shape[1], len(self.vary_env)) if self.col_selector else None
                x_use = x_tr[:, cols] if cols is not None else x_tr
                scaler = StandardScaler()
                z_tr = scaler.fit_transform(x_use)
                y_tr = (y_dir - y_anc) if self.residual else y_dir
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    est = self.estimator_factory()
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
    """Empirical Dynamic Modeling S-Map & Multiview Distance Regularized S-Map (MDR S-Map).

    - ``multiview=False``: classic Sugihara (1994) EDM S-Map with exponential distance
      weights ``exp(-theta * d / d_bar)`` and local Ridge regularization.
    - ``multiview=True``: Chang et al. (Ecology Letters 2021) MDR S-Map combining
      multiview ecological distances with weighted Elastic-Net local Jacobian estimation.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        theta: float = 2.0,
        multiview: bool = False,
        ridge_alpha: float = 2.0,
        en_alpha: float = 0.04,
        en_l1_ratio: float = 0.5,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.theta = theta
        self.multiview = multiview
        self.ridge_alpha = ridge_alpha
        self.en_alpha = en_alpha
        self.en_l1_ratio = en_l1_ratio
        self.vary_env: tuple[str, ...] = ()
        self.store: dict[tuple[int, int], tuple[StandardScaler, np.ndarray, np.ndarray]] = {}

    def _views(self, p: int, n_env: int) -> list[list[int]]:
        # Indices match build_species_train_xy:
        # 0:y0, 1:dy1, 2:inoc, 3:dil, 4:dil*y0, 5:cd, 6:post_d, 7:dsd, 8:tot, 9:rich,
        # 10..10+n_env-1: env, 10+n_env..p-1: competitors
        env_cols = list(range(10, 10 + n_env))
        comp_cols = list(range(10 + n_env, p))
        views = [
            [0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9] + env_cols,
            [0, 2, 3, 5] + comp_cols,
            list(range(p)),
        ]
        return [v for v in views if v]

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        for si in range(len(self.targets)):
            for h in self.horizons:
                x_tr, y_dir, _ = build_species_train_xy(fit_df, self.targets, si, h, self.vary_env)
                if x_tr.shape[0] < 6:
                    continue
                scaler = StandardScaler()
                z_tr = scaler.fit_transform(x_tr)
                self.store[(si, h)] = (scaler, z_tr, y_dir)

    def _local_weights(self, z_tr: np.ndarray, z0: np.ndarray) -> np.ndarray:
        n_tr, p = z_tr.shape
        if not self.multiview:
            dists = np.linalg.norm(z_tr - z0[None, :], axis=1)
            dbar = float(np.mean(dists))
            return np.ones(n_tr) if dbar <= 1e-12 else np.exp(-self.theta * dists / dbar)

        views = self._views(p, len(self.vary_env))
        norm_dists = np.zeros(n_tr, dtype=np.float64)
        used = 0
        for cols in views:
            d = np.linalg.norm(z_tr[:, cols] - z0[cols][None, :], axis=1)
            dbar = float(np.mean(d))
            if dbar > 1e-12:
                norm_dists += d / dbar
                used += 1
        if used == 0:
            return np.ones(n_tr)
        return np.exp(-self.theta * (norm_dists / used))

    def _weighted_ridge_predict(self, z_tr: np.ndarray, y_tr: np.ndarray, z0: np.ndarray, w: np.ndarray) -> float:
        n_tr, p = z_tr.shape
        sw = np.sqrt(np.maximum(w, 1e-12))
        a_mat = np.column_stack([np.ones(n_tr), z_tr]) * sw[:, None]
        b_vec = y_tr * sw
        reg = np.eye(p + 1, dtype=np.float64) * self.ridge_alpha
        reg[0, 0] = 1e-8
        coef = np.linalg.solve(a_mat.T @ a_mat + reg, a_mat.T @ b_vec)
        return float(coef[0] + z0 @ coef[1:])

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        for si, target in enumerate(self.targets):
            for hi, h in enumerate(self.horizons):
                entry = self.store.get((si, h))
                if entry is None:
                    continue
                scaler, z_tr, y_tr = entry
                x_te, _, orig_idxs = build_species_test_xy(batch, self.targets, si, h, self.vary_env)
                if x_te.shape[0] == 0:
                    continue
                z_te = scaler.transform(x_te)
                for k, orig_i in enumerate(orig_idxs):
                    z0 = z_te[k]
                    w = self._local_weights(z_tr, z0)
                    if self.multiview:
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                en = ElasticNet(alpha=self.en_alpha, l1_ratio=self.en_l1_ratio, max_iter=1500)
                                en.fit(z_tr, y_tr, sample_weight=w)
                                pv = float(en.predict(z0[None, :])[0])
                        except Exception:
                            pv = self._weighted_ridge_predict(z_tr, y_tr, z0, w)
                    else:
                        pv = self._weighted_ridge_predict(z_tr, y_tr, z0, w)
                    preds[target][orig_i, hi] = pv
        return enforce_zero_gating_batch(preds, batch, self.targets)


class GLVIterPulsePredictor:
    """Discrete generalized Lotka-Volterra 1-step iterative rollout with explicit Day 6->7 pulse dilution."""

    def __init__(self, spec: dict[str, Any], *, alpha: float = 10.0) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.alpha = alpha
        self.vary_env: tuple[str, ...] = ()
        self.step_models: dict[int, tuple[StandardScaler, Ridge]] = {}

    def _step_features(
        self,
        y_vec: np.ndarray,
        sp_idx: int,
        inoc_s: float,
        dil_1d: float,
        cd: float,
        post_d: float,
        dsd: float,
        env_vals: list[float],
    ) -> list[float]:
        y_s = float(y_vec[sp_idx])
        return (
            y_vec.tolist()
            + [y_s * y_s, inoc_s, dil_1d, dil_1d * y_s, cd, post_d, dsd]
            + env_vals
        )

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        steps = df_day_steps(fit_df)
        n = len(fit_df)
        y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in self.targets])
        inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in self.targets])
        cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
        pd_arr = fit_df["post_dilution"].to_numpy(dtype=np.float64)
        dsd_arr = fit_df["days_since_dilution"].to_numpy(dtype=np.float64)
        d1_arr = fit_df["dilution_next_1d"].to_numpy(dtype=np.float64)
        env_mat = (
            np.column_stack([fit_df[c].to_numpy(dtype=np.float64) for c in self.vary_env])
            if self.vary_env
            else np.zeros((n, 0), dtype=np.float64)
        )

        for si in range(len(self.targets)):
            xs: list[list[float]] = []
            ys: list[float] = []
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
                xs.append(
                    self._step_features(
                        y_vec, si, float(inoc_s), float(d1_arr[i]), float(cd), float(pd_arr[i]), float(dsd_arr[i]), env_vals
                    )
                )
                ys.append(float(y_next - y_vec[si]))
            if len(xs) >= 6:
                sc = StandardScaler()
                z = sc.fit_transform(np.asarray(xs, dtype=np.float64))
                rg = Ridge(alpha=self.alpha).fit(z, np.asarray(ys, dtype=np.float64))
                self.step_models[si] = (sc, rg)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        n_orig = batch.n_origins
        n_sp = len(self.targets)
        y0_mat = np.column_stack([batch.current(t) for t in self.targets])
        inoc_mat = np.column_stack([batch.current(inoc_col_for(t)) for t in self.targets])
        cd0 = batch.current("culture_day")
        env_mat = (
            np.column_stack([batch.current(c) for c in self.vary_env])
            if self.vary_env
            else np.zeros((n_orig, 0), dtype=np.float64)
        )
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        for i in range(n_orig):
            if not (np.isfinite(cd0[i]) and np.all(np.isfinite(y0_mat[i]))):
                continue
            env_vals = env_mat[i].tolist() if self.vary_env else []
            if env_vals and not all(np.isfinite(v) for v in env_vals):
                continue
            inoc_v = inoc_mat[i]
            y_cur = np.where(inoc_v > 0.0, safe_clip(y0_mat[i]), 0.0)
            for step in range(1, max_h + 1):
                cd_step = float(cd0[i]) + float(step - 1)
                post_d = 1.0 if cd_step >= 7.0 else 0.0
                dsd = max(0.0, cd_step - 6.0)
                dil_1d = 1.0 if cd_step == 6.0 else 0.0
                y_next = np.zeros(n_sp, dtype=np.float64)
                for si in range(n_sp):
                    if not np.isfinite(inoc_v[si]) or inoc_v[si] <= 0.0:
                        y_next[si] = 0.0
                        continue
                    entry = self.step_models.get(si)
                    if entry is None:
                        y_next[si] = y_cur[si]
                        continue
                    sc, rg = entry
                    feat = self._step_features(y_cur, si, float(inoc_v[si]), dil_1d, cd_step, post_d, dsd, env_vals)
                    dy = float(rg.predict(sc.transform(np.asarray([feat], dtype=np.float64)))[0])
                    y_next[si] = float(np.clip(y_cur[si] + dy, TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                y_cur = y_next
                if step in h_to_idx:
                    hi = h_to_idx[step]
                    for si, t in enumerate(self.targets):
                        preds[t][i, hi] = y_cur[si]
        return enforce_zero_gating_batch(preds, batch, self.targets)


class PolySINDyPulsePredictor:
    """Sparse degree-2 polynomial SINDy with scheduled dilution control.

    When ``use_pysindy=True`` and ``pysindy`` is installed, uses
    ``pysindy.feature_library.PolynomialLibrary`` + ``pysindy.optimizers.STLSQ``.
    Otherwise uses a pure NumPy/sklearn degree-2 polynomial interaction library
    with iterative hard-thresholded Ridge (STLSQ) sparse regression.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        use_pysindy: bool = False,
        alpha: float = 15.0,
        threshold: float = 0.02,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.use_pysindy = use_pysindy
        self.alpha = alpha
        self.threshold = threshold
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[tuple[int, int], tuple[Any, StandardScaler, np.ndarray, float]] = {}

    def _base_state(self, x_raw: np.ndarray) -> np.ndarray:
        # Compact state + control columns: y0, inoc, dil_h, cd, post_d, tot, varying env, competitors
        keep = [0, 2, 3, 5, 6, 8] + list(range(10, x_raw.shape[1]))
        return x_raw[:, keep]

    def _build_poly(self, z: np.ndarray) -> np.ndarray:
        # Degree-2 polynomial library: linear terms + squares + focal interactions (col 0 * all)
        n, p = z.shape
        cols = [z, z[:, : min(p, 6)] ** 2]
        # Pairwise interactions with focal y0 (col 0) and dilution (col 2)
        focal = z[:, 0:1]
        dil = z[:, 2:3]
        cols.append(focal * z[:, 1:])
        cols.append(dil * z[:, 3:])
        return np.hstack(cols)

    def _fit_stlsq(self, theta: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        # Standardized sparse thresholded least squares (STLSQ)
        n, m = theta.shape
        xm = theta.mean(axis=0)
        ym = float(y.mean())
        tc = theta - xm
        yc = y - ym
        active = np.ones(m, dtype=bool)
        coef = np.zeros(m, dtype=np.float64)
        for _ in range(5):
            idx = np.flatnonzero(active)
            if idx.size == 0:
                break
            a = tc[:, idx]
            w = np.linalg.solve(a.T @ a + self.alpha * np.eye(idx.size), a.T @ yc)
            coef = np.zeros(m, dtype=np.float64)
            coef[idx] = w
            next_active = np.abs(coef) >= self.threshold
            if not next_active.any() or np.array_equal(next_active, active):
                break
            active = next_active
        intercept = ym - float(xm @ coef)
        return coef, intercept

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        ps_lib_cls = None
        ps_opt_cls = None
        if self.use_pysindy:
            import pysindy as ps  # type: ignore[import-not-found]

            ps_lib_cls = ps.PolynomialLibrary
            ps_opt_cls = ps.STLSQ

        for si in range(len(self.targets)):
            for h in self.horizons:
                x_tr, y_dir, y_anc = build_species_train_xy(fit_df, self.targets, si, h, self.vary_env)
                if x_tr.shape[0] < 8:
                    continue
                base = self._base_state(x_tr)
                sc = StandardScaler()
                z = sc.fit_transform(base)
                y_res = y_dir - y_anc

                if self.use_pysindy and ps_lib_cls is not None and ps_opt_cls is not None:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        lib = ps_lib_cls(degree=2, include_interaction=True, include_bias=False)
                        theta = np.array(lib.fit_transform(z), dtype=np.float64, subok=False)
                        theta_mean = theta.mean(axis=0)
                        y_mean = float(y_res.mean())
                        # unbias=False preserves L2 alpha regularization when p (~66-77) >= n (~48-80)
                        opt = ps_opt_cls(threshold=self.threshold, alpha=self.alpha, unbias=False, max_iter=20)
                        opt.fit(theta - theta_mean, (y_res - y_mean)[:, None])
                        coef = np.array(opt.coef_, dtype=np.float64, subok=False).reshape(-1)
                        intercept = y_mean - float(theta_mean @ coef)
                    self.models[(si, h)] = (lib, sc, coef, intercept)
                else:
                    theta = self._build_poly(z)
                    coef, intercept = self._fit_stlsq(theta, y_res)
                    self.models[(si, h)] = (None, sc, coef, intercept)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        for si, target in enumerate(self.targets):
            for hi, h in enumerate(self.horizons):
                entry = self.models.get((si, h))
                if entry is None:
                    continue
                lib, sc, coef, intercept = entry
                x_te, y_anc, orig_idxs = build_species_test_xy(batch, self.targets, si, h, self.vary_env)
                if x_te.shape[0] == 0:
                    continue
                z = sc.transform(self._base_state(x_te))
                theta = (
                    np.array(lib.transform(z), dtype=np.float64, subok=False)
                    if lib is not None
                    else self._build_poly(z)
                )
                dy = intercept + np.asarray(theta @ coef, dtype=np.float64).reshape(-1)
                for k, orig_i in enumerate(orig_idxs):
                    preds[target][orig_i, hi] = float(y_anc[k] + dy[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class AutoGluonTabularPooledPredictor:
    """Optional AutoGluon-Tabular pooled direct predictor (gracefully skipped if absent)."""

    def __init__(self, spec: dict[str, Any], *, time_limit: int = 40) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.time_limit = time_limit
        self.vary_env: tuple[str, ...] = ()
        self.feat_names: list[str] = []
        self.models: dict[int, Any] = {}
        self._tmp_root: Path | None = None

    def fit(self, fit_df: pd.DataFrame) -> None:
        from autogluon.tabular import TabularPredictor  # type: ignore[import-not-found]

        self.vary_env = detect_varying_env_cols(fit_df)
        self.feat_names = pooled_feature_names(self.targets, self.vary_env, include_y_vec=True)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        self._tmp_root = Path(tempfile.mkdtemp(prefix="ecogym_ag_micro_"))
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
                num_cpus=max(1, min(4, os.cpu_count() or 1)),
            )
            self.models[h] = predictor

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        try:
            for hi, h in enumerate(self.horizons):
                model = self.models.get(h)
                x_te, _, metas = test_tables[h]
                if model is None or x_te.shape[0] == 0:
                    continue
                df_te = pd.DataFrame(x_te, columns=self.feat_names)
                y_hat = np.asarray(model.predict(df_te), dtype=np.float64).reshape(-1)
                for k, (origin_i, sp_i) in enumerate(metas):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        finally:
            if self._tmp_root is not None:
                shutil.rmtree(self._tmp_root, ignore_errors=True)
                self._tmp_root = None
        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# Method registry & dependency checks
# ---------------------------------------------------------------------------


def _pkg_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def _glv_col_selector(total_cols: int, n_env: int) -> list[int]:
    # Exclude dy1 (1), log_total_density (8), richness (9) -> pure gLV + pulse dilution + env + competitors
    return [0, 2, 3, 4, 5, 6, 7] + list(range(10, total_cols))


class _TargetCenteredRegressor:
    """Center training target by fit-only mean before fitting (fixes CatBoost Huber f_0=0 saturation)."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator
        self._y_mean: float = 0.0

    def fit(self, x: Any, y: np.ndarray) -> _TargetCenteredRegressor:
        y_arr = np.asarray(y, dtype=np.float64)
        self._y_mean = float(np.mean(y_arr)) if y_arr.size else 0.0
        self.estimator.fit(x, y_arr - self._y_mean)
        return self

    def predict(self, x: Any) -> np.ndarray:
        return self._y_mean + np.asarray(self.estimator.predict(x), dtype=np.float64).reshape(-1)


def _make_catboost(loss: str, *, center_target: bool = False) -> Callable[[], Any]:
    def _factory() -> Any:
        from catboost import CatBoostRegressor  # type: ignore[import-not-found]

        reg = CatBoostRegressor(
            loss_function=loss,
            iterations=500,
            depth=5,
            learning_rate=0.04,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
            thread_count=1,
            allow_writing_files=False,
        )
        return _TargetCenteredRegressor(reg) if center_target else reg

    return _factory


def _make_lightgbm() -> Any:
    from lightgbm import LGBMRegressor  # type: ignore[import-not-found]

    return LGBMRegressor(
        n_estimators=300,
        max_depth=4,
        num_leaves=12,
        min_child_samples=10,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )


def _make_xgboost() -> Any:
    from xgboost import XGBRegressor  # type: ignore[import-not-found]

    return XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.04,
        min_child_weight=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=1,
        verbosity=0,
    )


def _method_registry(automl_time_limit: int = 40) -> dict[str, dict[str, Any]]:
    return {
        # Built-ins & univariate lower bound
        "naive": {"regime": "R1_cal_fit", "builder": "naive", "requires": None},
        "Univar_AR1": {
            "regime": "R2_static",
            "builder": lambda spec: UnivarAR1Predictor(spec),
            "requires": None,
        },
        "recipe_seed_eq": {"regime": "R2_static", "builder": "recipe_seed_eq", "requires": None},
        "expert_equal_history": {"regime": "R2_static", "builder": "expert_equal_history", "requires": None},
        # Pooled & online tree ensembles
        "Pooled_ET_Direct": {
            "regime": "R2_static",
            "builder": lambda spec: PooledTabularPredictor(
                spec,
                model_factory=lambda: ExtraTreesRegressor(
                    n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=1
                ),
                direct=True,
                native_nan=False,
                include_y_vec=True,
            ),
            "requires": None,
        },
        "Pooled_ET_Residual": {
            "regime": "R2_static",
            "builder": lambda spec: PooledTabularPredictor(
                spec,
                model_factory=lambda: ExtraTreesRegressor(
                    n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=1
                ),
                direct=False,
                native_nan=False,
                include_y_vec=True,
            ),
            "requires": None,
        },
        "ExtraTrees_Online": {
            "regime": "R3_online",
            "builder": lambda spec: ExtraTreesOnlinePredictor(spec, n_estimators=300, min_samples_leaf=3),
            "requires": None,
        },
        # Pooled GBDTs (direct target, native NaN)
        "CatBoost_Pooled_RMSE": {
            "regime": "R2_static",
            "builder": lambda spec: PooledTabularPredictor(
                spec, model_factory=_make_catboost("RMSE"), direct=True, native_nan=True, include_y_vec=True
            ),
            "requires": "catboost",
        },
        "CatBoost_Pooled_Huber": {
            "regime": "R2_static",
            "builder": lambda spec: PooledTabularPredictor(
                spec,
                model_factory=_make_catboost("Huber:delta=0.5", center_target=True),
                direct=True,
                native_nan=True,
                include_y_vec=True,
            ),
            "requires": "catboost",
        },
        "LightGBM_Pooled": {
            "regime": "R2_static",
            "builder": lambda spec: PooledTabularPredictor(
                spec,
                model_factory=_make_lightgbm,
                direct=True,
                native_nan=True,
                include_y_vec=True,
                use_dataframe=True,
            ),
            "requires": "lightgbm",
        },
        "XGBoost_Pooled": {
            "regime": "R2_static",
            "builder": lambda spec: PooledTabularPredictor(
                spec, model_factory=_make_xgboost, direct=True, native_nan=True, include_y_vec=True
            ),
            "requires": "xgboost",
        },
        # Robust kernels & regularized linear
        "SVR_RBF": {
            "regime": "R2_static",
            "builder": lambda spec: PerSpeciesSklearnPredictor(
                spec, estimator_factory=lambda: SVR(kernel="rbf", C=2.0, epsilon=0.1, gamma="scale"), residual=False
            ),
            "requires": None,
        },
        "GPR_Matern_White": {
            "regime": "R2_static",
            "builder": lambda spec: PerSpeciesSklearnPredictor(
                spec,
                estimator_factory=lambda: GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0) * Matern(length_scale=2.0, nu=1.5) + WhiteKernel(noise_level=0.1),
                    normalize_y=True,
                    random_state=42,
                    n_restarts_optimizer=1,
                ),
                residual=False,
            ),
            "requires": None,
        },
        "Huber_a10": {
            "regime": "R2_static",
            "builder": lambda spec: PerSpeciesSklearnPredictor(
                spec,
                estimator_factory=lambda: HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=500),
                residual=True,
            ),
            "requires": None,
        },
        # Ecological dynamics & SciML (MicroCastBench prior spectrum)
        "EDM_SMap": {
            "regime": "R2_static",
            "builder": lambda spec: SMapPredictor(spec, theta=2.0, multiview=False, ridge_alpha=2.0),
            "requires": None,
        },
        "MDR_SMap_EN": {
            "regime": "R2_static",
            "builder": lambda spec: SMapPredictor(
                spec, theta=2.0, multiview=True, en_alpha=0.04, en_l1_ratio=0.5
            ),
            "requires": None,
        },
        "gLV_Pulse_Ridge": {
            "regime": "R2_static",
            "builder": lambda spec: PerSpeciesSklearnPredictor(
                spec,
                estimator_factory=lambda: Ridge(alpha=10.0),
                residual=True,
                col_selector=_glv_col_selector,
            ),
            "requires": None,
        },
        "gLV_Iter_Pulse": {
            "regime": "R2_static",
            "builder": lambda spec: GLVIterPulsePredictor(spec, alpha=10.0),
            "requires": None,
        },
        "Poly_SINDy_Ridge": {
            "regime": "R2_static",
            "builder": lambda spec: PolySINDyPulsePredictor(spec, use_pysindy=False, alpha=15.0, threshold=0.02),
            "requires": None,
        },
        "PySINDy_Pulse": {
            "regime": "R2_static",
            "builder": lambda spec: PolySINDyPulsePredictor(spec, use_pysindy=True, alpha=20.0, threshold=0.05),
            "requires": "pysindy",
        },
        # Optional AutoML
        "AutoGluon_Tabular_Pooled": {
            "regime": "R2_static",
            "builder": lambda spec: AutoGluonTabularPooledPredictor(spec, time_limit=automl_time_limit),
            "requires": "autogluon.tabular",
        },
    }


DEFAULT_CPU_METHODS: tuple[str, ...] = (
    "naive",
    "Univar_AR1",
    "recipe_seed_eq",
    "expert_equal_history",
    "Pooled_ET_Direct",
    "Pooled_ET_Residual",
    "ExtraTrees_Online",
    "CatBoost_Pooled_RMSE",
    "CatBoost_Pooled_Huber",
    "LightGBM_Pooled",
    "XGBoost_Pooled",
    "SVR_RBF",
    "GPR_Matern_White",
    "Huber_a10",
    "EDM_SMap",
    "MDR_SMap_EN",
    "gLV_Pulse_Ridge",
    "gLV_Iter_Pulse",
    "Poly_SINDy_Ridge",
    "PySINDy_Pulse",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CPU external baselines for microcosm_algae_b1_2026 and microcosm_algae_b2_2026 (model_selection ONLY)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(MICROCOSM_DATASETS),
        choices=list(MICROCOSM_DATASETS),
        help="Microcosm dataset(s) to evaluate.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of CPU methods to run (default: full CPU suite).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Output directory for standardized per-method JSON files.",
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
        "--seed",
        type=int,
        default=42,
        help="Random seed passed to core.evaluate_dataset.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    registry = _method_registry(automl_time_limit=args.automl_time_limit)

    if args.methods is not None:
        methods = list(args.methods)
    else:
        methods = list(DEFAULT_CPU_METHODS)
        if args.include_automl and "AutoGluon_Tabular_Pooled" not in methods:
            methods.append("AutoGluon_Tabular_Pooled")

    unknown = [m for m in methods if m not in registry]
    if unknown:
        print(f"ERROR: unknown method(s): {unknown}. Available: {sorted(registry)}", file=sys.stderr)
        return 2

    hw = detect_hardware("cpu")
    print(f"[microcosm_cpu] Hardware: {hw['label']} | results_dir={args.results_dir}", flush=True)

    for dataset in args.datasets:
        print(f"\n=== Dataset: {dataset} (stage=model_selection) ===", flush=True)
        for method in methods:
            entry = registry[method]
            req = entry["requires"]
            regime = entry["regime"]
            if req is not None and not _pkg_available(req):
                reason = f"Optional package '{req}' is not installed in this environment."
                record_skipped_method(
                    dataset,
                    method=method,
                    regime=regime,
                    reason=reason,
                    hardware=hw,
                    results_dir=args.results_dir,
                    extra_meta={"suite_script": "microcosm_cpu.py", "missing_package": req},
                )
                print(f"  [SKIP] {method:24s} ({regime}) -> {reason}", flush=True)
                continue

            payload = evaluate_dataset(
                dataset,
                entry["builder"],
                method=method,
                regime=regime,
                hardware=hw,
                results_dir=args.results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=args.seed,
                extra_meta={"suite_script": "microcosm_cpu.py"},
            )
            tr = payload.get("train_mean")
            ho = payload.get("holdout_mean")
            al = payload.get("all_mean")
            cov = payload.get("coverage_min")
            sec = payload.get("wall_seconds")
            st = payload.get("status")
            tr_s = f"{tr:+.4f}" if isinstance(tr, (int, float)) else "  None"
            ho_s = f"{ho:+.4f}" if isinstance(ho, (int, float)) else "  None"
            al_s = f"{al:+.4f}" if isinstance(al, (int, float)) else "  None"
            print(
                f"  [{st.upper():4s}] {method:24s} ({regime:10s}) | "
                f"train={tr_s} holdout={ho_s} all={al_s} | cov_min={cov:.3f} | {sec:.2f}s",
                flush=True,
            )
            if st != "ok" and payload.get("error"):
                print(f"         error: {payload['error'][:300]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
