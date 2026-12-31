#!/usr/bin/env python3
"""GPU external baseline suite for EcologyRSI-DSH greenhouse datasets (v2.1-Final).

Covers both built-in greenhouse datasets strictly on ``stage == "model_selection"``:
- ``agc_cucumber_2018`` (4 train + 1 holdout ``Sonoma``)
- ``agc_tomato_2019`` (4 train + 1 holdout ``IUACAAS``)

Four-Track GPU baseline families (all strictly zero-leakage):
1. Track I — Foundation Models (``track1_foundation``, zero-shot / ICL, ``R2_static``):
   - ``Chronos2_Univar``, ``Chronos2_Covariates`` (``amazon/chronos-2``, 9-quantile mean for RMSE)
   - ``ChronosBolt_Base`` (``amazon/chronos-bolt-base``, T5-safe precision, 9-quantile mean)
   - ``TimesFM25_Univar`` (``google/timesfm-2.5-200m-pytorch``)
   - ``TiRex2_Univar``, ``TiRex2_Multivar`` (``NX-AI/TiRex-2``, ``sm >= 8.0`` guard, quantile mean)
   - ``TabICLv2_Anomaly`` (``tabicl.TabICLRegressor`` on causal EWMA diurnal-anomaly features)
   - ``--mode full`` gated: ``TimesFM25_XReg`` (cross-batch safeguard), ``Chronos3_Small_Univar``,
     ``Chronos3_Small_Covariates`` (also enabled by ``--include-chronos3``)
2. Track II — Deep RevIN Time Series & Tabular DL (``track2_r2_scratch``, ``R2_static``):
   - ``DLinear_RevIN``, ``PatchTST_RevIN``, ``iTransformer_RevIN``, ``TimeXer_RevIN``,
     ``GRU_Residual``: baseline-RMSE-weighted MSE loss, anchor-residual formulation,
     wide-IQR spike-guarded per-window RevIN on targets + top-8 fit-selected exogenous
     variates, strict ``max(horizons) + 24h`` timestamp embargo, ``tr``-only preprocessing,
     and 100% full-fit refit at ``best_epoch``.
   - ``TabM_Anomaly``: 3-fold ``max(48, horizon + 24)``-embargoed temporal CV bagging on
     EWMA diurnal-anomaly features with per-fold ``tr``-only preprocessing.
3. Track III — Online Streaming Adaptation (``track3_r3_online``, ``R3_online``):
   - ``Online_Chronos2_BiasCal``: verified batch-independent frozen Chronos-2 base +
     strictly causal sequential EWMA residual bias calibration updated ONLY when realized
     ``y(t_origin + h)`` arrives at ``t_now >= t_origin + h`` (fast, zero timeout!).

Operational resilience for Google Colab GPUs (T4 / L4 / A100) and Apple MPS:
- Wide robust spike guard ``[p01 - 3*IQR, p99 + 3*IQR]`` (6*std fallback when IQR==0) on raw
  continuous exogenous inputs so genuine seasonal excursions are never flattened.
- Shape-altering adversarial cross-batch independence verification (``core.verify_batch_independence``)
  and ``point_extract_mode`` persisted to every result JSON.
- T4-safe autocast precision (``core.select_autocast_dtype``), VRAM-aware default batch sizing
  (``core.recommended_batch_size``), and automatic CUDA OOM batch halving.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import math
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Ensure repo root and src/ are importable whether invoked as script or module.
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _candidate in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from benchmarks.external_baselines.core import (  # noqa: E402
    ALLOWED_STAGE,
    DEFAULT_PROBE_SAMPLE_SIZE,
    DEFAULT_RESULTS_DIR,
    GREENHOUSE_DATASETS,
    GREENHOUSE_DATASETS_V2,
    TRACK_FOUNDATION,
    TRACK_R2_SCRATCH,
    TRACK_R3_ONLINE,
    VALID_PROTOCOLS,
    CausalBatch,
    clear_accelerator_cache,
    cuda_compute_capability,
    dataset_tasks,
    datasets_for_protocol,
    default_results_dir,
    detect_hardware,
    evaluate_dataset,
    is_v2_protocol,
    load_result_json,
    perturb_tsfm_item,
    recommended_batch_size,
    record_skipped_method,
    result_path,
    run_batched_with_oom_backoff,
    select_autocast_dtype,
    set_global_seed,
    task_episode,
    verify_batch_independence,
)
from benchmarks.external_baselines.greenhouse_cpu import (  # noqa: E402
    FitOnlyPreprocessor,
    _causal_impute_2d_windows,
    _FitCausalSource,
    _index_to_hour_steps,
    _lookup_future_fit_labels,
    _parse_csv_or_list,
    _parse_seed_list,
    _src_unix_steps,
    build_anomaly_tree_features,
    filter_live_exog_columns,
    select_live_future_columns,
    temporal_train_val_split,
)

# ---------------------------------------------------------------------------
# PyTorch device, precision, model cache, and causal helper utilities
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, Any] = {}
_CHRONOS_RAW_CACHE: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
_CHRONOS_WEATHER_ORIGIN_CACHE: dict[
    tuple[Any, ...], tuple[dict[tuple[int, str], dict[str, np.ndarray]], dict[str, Any]]
] = {}
QUANTILE_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _import_torch() -> Any:
    import torch  # type: ignore[import-not-found]

    return torch


def resolve_torch_device(requested: str = "auto") -> str:
    req = str(requested).strip().lower()
    torch = _import_torch()
    if req == "cpu":
        return "cpu"
    if req in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_device_cache(device: str | None = None) -> None:
    if device == "cpu":
        gc.collect()
        return
    clear_accelerator_cache()


def _release_model_cache(keep_prefix: str | None = None, *, device: str | None = None) -> None:
    keys = list(_MODEL_CACHE.keys())
    for k in keys:
        if keep_prefix is None or not k.startswith(keep_prefix):
            _MODEL_CACHE.pop(k, None)
    if keep_prefix is None:
        _CHRONOS_RAW_CACHE.clear()
        _CHRONOS_WEATHER_ORIGIN_CACHE.clear()
    _clear_device_cache(device)


def _disable_cross_learning_kwargs(pipe: Any, fn: Any) -> dict[str, Any]:
    """Explicitly disable cross-series / joint-batch attention on Chronos-2/3 pipelines."""
    candidates = (
        "cross_learning",
        "predict_batches_jointly",
        "joint_prediction",
        "use_cross_learning",
    )
    found: set[str] = set()
    accepts_var_kw = False
    for target in (fn, getattr(pipe, "predict", None)):
        if target is None:
            continue
        try:
            params = inspect.signature(target).parameters
        except (TypeError, ValueError):
            continue
        for p in params.values():
            if target is fn and p.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_var_kw = True
        for name in candidates:
            if name in params:
                found.add(name)
    if not found and accepts_var_kw:
        found.add("cross_learning")
    return {name: False for name in sorted(found)}


def _clock_harmonics_for_steps(steps: np.ndarray) -> np.ndarray:
    """Deterministic clock harmonics ``(sin24, cos24, sin12, cos12)`` for Unix integer hour steps."""
    hod = np.asarray(steps, dtype=np.float64) % 24.0
    ang1 = 2.0 * np.pi * hod / 24.0
    ang2 = 4.0 * np.pi * hod / 24.0
    return np.stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)], axis=-1)


def _fit_exog_stats(
    fit_df: pd.DataFrame,
    cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute fit-only ``(median, lo_guard, hi_guard, mean, std)`` with wide robust spike guard.

    Uses ``[p01 - 3*IQR, p99 + 3*IQR]`` (falling back to ``6*std`` when ``IQR == 0``) instead
    of hard ``[p01, p99]`` clipping so genuine seasonal excursions in outside climate/root-zone
    series are preserved while extreme sensor glitches are safely bounded.
    """
    if not cols:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty, np.ones(0, dtype=np.float64)
    mat = fit_df[list(cols)].to_numpy(dtype=np.float64, copy=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(mat), mat, med[None, :])
    p01 = np.percentile(imp, 1.0, axis=0)
    q25 = np.percentile(imp, 25.0, axis=0)
    q75 = np.percentile(imp, 75.0, axis=0)
    p99 = np.percentile(imp, 99.0, axis=0)
    raw_std = imp.std(axis=0)
    raw_std = np.where(raw_std > 1e-8, raw_std, 1.0)
    iqr = np.maximum(q75 - q25, 0.0)
    span = np.maximum(p99 - p01, 0.0)
    margin = np.maximum(np.maximum(3.0 * iqr, 6.0 * raw_std), 2.0 * span)
    lo_guard = p01 - margin
    hi_guard = p99 + margin
    guarded = np.clip(imp, lo_guard[None, :], hi_guard[None, :])
    mean = guarded.mean(axis=0)
    std = guarded.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return med, lo_guard, hi_guard, mean, std


def _apply_exog_transform(
    arr: np.ndarray,
    med: np.ndarray,
    lo_guard: np.ndarray,
    hi_guard: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    preserve_nan: bool = False,
    standardize: bool = True,
) -> np.ndarray:
    """Apply fit-only wide-IQR spike guard (and optional imputation/standardization) to ``(..., C)``."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.shape[-1] == 0:
        return out
    nan_mask = ~np.isfinite(out)
    out = np.where(nan_mask, med, out)
    out = np.clip(out, lo_guard, hi_guard)
    if standardize:
        out = (out - mean) / std
    if preserve_nan:
        out = np.where(nan_mask, np.nan, out)
    return out


def _fit_future_stats(
    fit_df: pd.DataFrame,
    future_dict: Mapping[str, np.ndarray] | None,
    cols: Sequence[str],
    future_pairings: Mapping[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute fit-only ``(median, lo_guard, hi_guard, mean, std)`` for known-future columns."""
    if not cols:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty, np.ones(0, dtype=np.float64)
    pairings = future_pairings or {}
    n_c = len(cols)
    med = np.zeros(n_c, dtype=np.float64)
    lo_guard = np.full(n_c, -1e9, dtype=np.float64)
    hi_guard = np.full(n_c, 1e9, dtype=np.float64)
    mean = np.zeros(n_c, dtype=np.float64)
    std = np.ones(n_c, dtype=np.float64)

    for ci, fcol in enumerate(cols):
        samples: list[np.ndarray] = []
        pcol = str(pairings.get(fcol, fcol))
        if pcol in fit_df.columns:
            p_vals = fit_df[pcol].to_numpy(dtype=np.float64, copy=False).reshape(-1)
            p_fin = p_vals[np.isfinite(p_vals)]
            if p_fin.size:
                samples.append(p_fin)
        if future_dict is not None and fcol in future_dict:
            f_vals = np.asarray(future_dict[fcol], dtype=np.float64).reshape(-1)
            f_fin = f_vals[np.isfinite(f_vals)]
            if f_fin.size:
                samples.append(f_fin)
        if not samples:
            continue
        vec = np.concatenate(samples)
        m = float(np.median(vec))
        p01, q25, q75, p99 = np.percentile(vec, [1.0, 25.0, 75.0, 99.0])
        raw_sd = float(np.std(vec))
        raw_sd = raw_sd if raw_sd > 1e-8 else 1.0
        iqr = max(float(q75 - q25), 0.0)
        span = max(float(p99 - p01), 0.0)
        margin = max(3.0 * iqr, 6.0 * raw_sd, 2.0 * span, 1.0)
        lo = float(p01 - margin)
        hi = float(p99 + margin)
        guarded = np.clip(vec, lo, hi)
        sd = float(np.std(guarded))
        med[ci] = m
        lo_guard[ci] = lo
        hi_guard[ci] = hi
        mean[ci] = float(np.mean(guarded))
        std[ci] = sd if sd > 1e-8 else 1.0
    return med, lo_guard, hi_guard, mean, std


def _extract_past_and_future_series(
    src: CausalBatch | _FitCausalSource,
    lookback: int,
    max_h: int,
    known_future_cols: Sequence[str],
    future_pairings: Mapping[str, str],
    fut_stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    standardize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return causally imputed ``(past_3d, fut_3d)`` of shapes ``(N, L, C_f)`` and ``(N, max_h, C_f)``."""
    n = src.n_origins
    c_f = len(known_future_cols)
    if c_f == 0:
        return (
            np.zeros((n, lookback, 0), dtype=np.float64),
            np.zeros((n, max_h, 0), dtype=np.float64),
        )
    med, lo_g, hi_g, mean, std = fut_stats
    past_out = np.empty((n, lookback, c_f), dtype=np.float64)
    fut_raw = src.future_trajectory(known_future_cols, max_h=max_h)
    fut_out = np.empty((n, max_h, c_f), dtype=np.float64)
    avail_past = set(getattr(src, "columns", ()))
    if not avail_past and hasattr(src, "col_index"):
        avail_past = set(src.col_index.keys())

    for ci, fcol in enumerate(known_future_cols):
        pcol = str(future_pairings.get(fcol, fcol))
        if pcol in avail_past:
            p_raw = src.window_matrix([pcol], lookback=lookback)[:, :, 0]
            p_imp = _causal_impute_2d_windows(p_raw, float(med[ci]))
        else:
            p_imp = np.full((n, lookback), float(med[ci]), dtype=np.float64)
        past_out[:, :, ci] = p_imp

        f_slice = fut_raw[:, :, ci].copy()
        last_past = p_imp[:, -1]
        for h_idx in range(max_h):
            bad = ~np.isfinite(f_slice[:, h_idx])
            if np.any(bad):
                prev = last_past if h_idx == 0 else f_slice[:, h_idx - 1]
                f_slice[bad, h_idx] = prev[bad]
        fut_out[:, :, ci] = f_slice

    past_out = _apply_exog_transform(
        past_out, med, lo_g, hi_g, mean, std, preserve_nan=False, standardize=standardize
    )
    fut_out = _apply_exog_transform(
        fut_out, med, lo_g, hi_g, mean, std, preserve_nan=False, standardize=standardize
    )
    return past_out, fut_out


def _select_top_exog_by_fit_corr(
    fit_df: pd.DataFrame,
    candidates: Sequence[str],
    targets: Sequence[str],
    *,
    max_exog: int = 8,
) -> list[str]:
    """Rank candidate exogenous columns strictly on ``fit_df`` by max abs diff-correlation with targets."""
    if len(candidates) <= max_exog:
        return list(candidates)
    tgt_diffs = []
    for tname in targets:
        y = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
        tgt_diffs.append(np.diff(y))
    scores: list[tuple[float, str]] = []
    for col in candidates:
        x = fit_df[col].to_numpy(dtype=np.float64, copy=False)
        dx = np.diff(x)
        best_c = 0.0
        for dy in tgt_diffs:
            ok = np.isfinite(dx) & np.isfinite(dy)
            if int(np.sum(ok)) < 20:
                continue
            sx = float(np.std(dx[ok]))
            sy = float(np.std(dy[ok]))
            if sx > 1e-10 and sy > 1e-10:
                c = abs(float(np.corrcoef(dx[ok], dy[ok])[0, 1]))
                if math.isfinite(c) and c > best_c:
                    best_c = c
        scores.append((best_c, str(col)))
    scores.sort(key=lambda pair: (-pair[0], pair[1]))
    return [col for _, col in scores[: int(max_exog)]]


def _horizon_baseline_flags(
    spec: Mapping[str, Any],
    targets: Sequence[str],
    horizons: Sequence[int],
) -> tuple[int, tuple[bool, ...], tuple[bool, ...]]:
    """Return ``(season_steps, horizon_is_seasonal, step_is_seasonal)`` matching ``_compute_spec_baseline_anchor``."""
    baselines = spec.get("baselines") or {}
    season = max(0, int(spec.get("season_steps", 24)))
    h_list = [int(h) for h in horizons]
    max_h = max(h_list) if h_list else 0

    def _is_seas_h(h: int) -> bool:
        if season <= 0 or h > season or not targets:
            return False
        n_seas = sum(1 for t in targets if baselines.get(f"{t}@{h}", "persistence") == "seasonal")
        return n_seas > 0 and n_seas * 2 >= len(targets)

    horizon_is_seasonal = tuple(_is_seas_h(h) for h in h_list)
    any_seasonal = any(horizon_is_seasonal)
    h_to_seas = {h: flag for h, flag in zip(h_list, horizon_is_seasonal, strict=True)}
    step_flags: list[bool] = []
    for s in range(1, max_h + 1):
        if s in h_to_seas:
            step_flags.append(h_to_seas[s])
        elif any_seasonal and season > 0 and s <= season:
            step_flags.append(True)
        else:
            step_flags.append(False)
    return season, horizon_is_seasonal, tuple(step_flags)


def _compute_anchor_aligned_future_deltas(
    kf_past: np.ndarray,
    kf_fut: np.ndarray,
    *,
    spec: Mapping[str, Any],
    targets: Sequence[str],
    horizons: Sequence[int],
) -> np.ndarray:
    """Compute strictly causal anchor-aligned known-future deltas of shape ``(N, max_h, C_f)``.

    For each future step ``s = 1..max_h``:
    - Seasonal-anchored steps (e.g. ``h=6, 24`` on greenhouse) subtract the same-hour-yesterday
      causal past reference ``p(t + s - season)`` (lag ``season - s >= 0``), eliminating the
      diurnal wave error injected by subtracting current ``p(t)``.
    - Persistence-anchored steps (e.g. ``h=1`` or ``s > season``) subtract current ``p(t)`` (lag 0).
    """
    n, max_h, c_f = kf_fut.shape
    if n == 0 or max_h == 0 or c_f == 0:
        return np.zeros((n, max_h, c_f), dtype=np.float32)
    past_lb = int(kf_past.shape[1])
    if past_lb <= 0:
        return np.asarray(kf_fut, dtype=np.float32)

    season, _h_seas, step_is_seasonal = _horizon_baseline_flags(spec, targets, horizons)
    ref = np.empty((n, max_h, c_f), dtype=np.float64)
    p_now = kf_past[:, -1, :]
    for j in range(max_h):
        s = j + 1
        use_seas = j < len(step_is_seasonal) and step_is_seasonal[j]
        if use_seas and season > 0 and s <= season:
            lag_k = season - s  # strictly >= 0 (never future)
            if lag_k < past_lb:
                ref[:, j, :] = kf_past[:, past_lb - 1 - lag_k, :]
            else:
                ref[:, j, :] = p_now
        else:
            ref[:, j, :] = p_now
    return (np.asarray(kf_fut, dtype=np.float64) - ref).astype(np.float32)


def _compute_spec_baseline_anchor(
    src: CausalBatch | _FitCausalSource,
    targets: Sequence[str],
    horizons: Sequence[int],
    spec: Mapping[str, Any],
    target_medians: np.ndarray,
) -> np.ndarray:
    """Strictly causal baseline anchor of shape ``(N, H, C_t)`` matching ``spec['baselines']``."""
    baselines = spec.get("baselines") or {}
    season = int(spec.get("season_steps", 24))
    n = src.n_origins
    out = np.empty((n, len(horizons), len(targets)), dtype=np.float64)
    for ti, tname in enumerate(targets):
        med = float(target_medians[ti])
        y0 = src.lag(tname, 0)
        pers = np.where(np.isfinite(y0), y0, med)
        for hi, h in enumerate(horizons):
            kind = baselines.get(f"{tname}@{int(h)}", "persistence")
            if kind == "seasonal" and int(h) <= season:
                seas = src.lag(tname, season - int(h))
                out[:, hi, ti] = np.where(np.isfinite(seas), seas, pers)
            else:
                out[:, hi, ti] = pers
    return out


# ---------------------------------------------------------------------------
# 1. TSFM Family: Chronos-2 / Chronos-Bolt / Chronos-3 (Track I / R2_static)
# ---------------------------------------------------------------------------


def _is_corrupt_checkpoint_error(exc: BaseException) -> bool:
    """Detect corrupted / truncated HuggingFace or PyTorch checkpoint cache errors (e.g. Drive FUSE mmap)."""
    txt = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in txt
        for tok in (
            "safetensor",
            "header too large",
            "pop from empty list",
            "unpickl",
            "invalid load key",
            "unexpected eof",
            "ran out of input",
            "corrupt",
        )
    )


def _load_chronos_pipeline(model_id: str, device: str, *, force_fp32: bool = False) -> tuple[Any, str]:
    prec_tag = "fp32" if force_fp32 else select_autocast_dtype(device)
    # T5-based Chronos-Bolt overflows in fp16 on Turing GPUs (T4); use fp32 on sm < 8.0.
    if "bolt" in model_id.lower() and prec_tag == "fp16":
        prec_tag = "fp32"
    cache_key = f"chronos::{model_id}::{device}::{prec_tag}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    _release_model_cache(keep_prefix="chronos::", device=device)
    torch = _import_torch()
    from chronos import BaseChronosPipeline  # type: ignore[import-not-found]

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[prec_tag]

    def _do_load(*, force_download: bool = False) -> Any:
        extra: dict[str, Any] = {"force_download": True} if force_download else {}
        try:
            return BaseChronosPipeline.from_pretrained(model_id, device_map=device, dtype=dtype, **extra)
        except TypeError:
            try:
                return BaseChronosPipeline.from_pretrained(model_id, device_map=device, torch_dtype=dtype, **extra)
            except TypeError:
                return BaseChronosPipeline.from_pretrained(model_id, device_map=device, torch_dtype=dtype)

    try:
        pipe = _do_load(force_download=False)
    except Exception as exc:
        if not _is_corrupt_checkpoint_error(exc):
            raise
        print(
            f"    [CACHE-HEAL] {model_id}: corrupt HF cache ({type(exc).__name__}: {exc}); retrying with force_download=True.",
            flush=True,
        )
        pipe = _do_load(force_download=True)
    result = (pipe, prec_tag)
    _MODEL_CACHE[cache_key] = result
    return result


def _extract_chronos_point_forecast_with_mode(
    quantiles: Any, mean: Any, n_items: int, pred_len: int
) -> tuple[np.ndarray, str]:
    """Compute RMSE-optimal point forecast (mean over symmetric quantile grid) + extraction mode tag."""

    def _to_2d(src: Any, *, prefer_quantile_mean: bool) -> np.ndarray:
        out = np.full((n_items, pred_len), np.nan, dtype=np.float64)
        if isinstance(src, (list, tuple)):
            for i in range(min(n_items, len(src))):
                item = src[i]
                arr = item.detach().float().cpu().numpy() if hasattr(item, "detach") else np.asarray(item, dtype=np.float64)
                if arr.ndim == 3:
                    arr = arr[0]
                if arr.ndim == 2:
                    if arr.shape[0] == pred_len and arr.shape[1] != pred_len:
                        vec = np.nanmean(arr, axis=1) if prefer_quantile_mean else arr[:, arr.shape[1] // 2]
                    elif arr.shape[1] == pred_len and arr.shape[0] != pred_len:
                        vec = np.nanmean(arr, axis=0) if prefer_quantile_mean else arr[0, :]
                    else:
                        vec = np.nanmean(arr, axis=-1) if prefer_quantile_mean else arr[0, :]
                else:
                    vec = arr.reshape(-1)
                out[i, : min(pred_len, vec.size)] = vec[:pred_len]
            return out

        arr = src.detach().float().cpu().numpy() if hasattr(src, "detach") else np.asarray(src, dtype=np.float64)
        if arr.ndim == 4:
            arr = arr[:, 0]
        if arr.ndim == 3:
            if arr.shape[1] == pred_len and arr.shape[2] != pred_len:
                arr = np.nanmean(arr, axis=2) if prefer_quantile_mean else arr[:, :, arr.shape[2] // 2]
            elif arr.shape[2] == pred_len and arr.shape[1] != pred_len:
                arr = np.nanmean(arr, axis=1) if prefer_quantile_mean else arr[:, 0, :]
            else:
                arr = np.nanmean(arr, axis=-1) if prefer_quantile_mean else arr[:, :, arr.shape[-1] // 2]
        elif arr.ndim == 1:
            arr = arr[None, :]
        out[: min(n_items, arr.shape[0]), : min(pred_len, arr.shape[1])] = arr[:n_items, :pred_len]
        return out

    if quantiles is not None:
        q_mean = _to_2d(quantiles, prefer_quantile_mean=True)
        if np.any(np.isfinite(q_mean)):
            return q_mean, f"quantile_grid_mean_{len(QUANTILE_GRID)}"
    if mean is not None:
        return _to_2d(mean, prefer_quantile_mean=False), "pipeline_mean_fallback"
    return np.full((n_items, pred_len), np.nan, dtype=np.float64), "empty_nan"


def _extract_chronos_point_forecast(quantiles: Any, mean: Any, n_items: int, pred_len: int) -> np.ndarray:
    arr, _mode = _extract_chronos_point_forecast_with_mode(quantiles, mean, n_items, pred_len)
    return arr


def _split_future_columns_by_role(
    spec: Mapping[str, Any],
    cols: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Partition known-future columns into ``(weather_cols, action_cols)``.

    Uses declarative ``spec['known_future_specs']`` / ``spec['columns']`` role tags
    first and fails closed on actuator/setpoint naming tokens so no control action
    column can ever leak into a weather-only foundation-model future covariate set.
    """
    kf_specs = spec.get("known_future_specs")
    col_specs = spec.get("columns")
    action_tokens = (
        "setpoint",
        "action",
        "actuator",
        "heating",
        "ventilation",
        "co2_dos",
        "co2_set",
        "humid",
        "lighting",
        "lamp",
        "screen",
        "curtain",
        "irrigation",
        "window",
        "valve",
        "pipe",
    )
    weather_cols: list[str] = []
    action_cols: list[str] = []
    for raw_col in cols:
        col = str(raw_col)
        role = ""
        if isinstance(kf_specs, Mapping) and isinstance(kf_specs.get(col), Mapping):
            role = str(kf_specs[col].get("role", "")).strip().lower()
        if not role and isinstance(col_specs, Mapping) and isinstance(col_specs.get(col), Mapping):
            role = str(col_specs[col].get("role", "")).strip().lower()
        low = col.lower()
        is_action = role in ("action", "control", "actuator", "intervention") or (
            role not in ("weather_forecast", "weather", "exogenous_forecast", "driver", "clock")
            and any(tok in low for tok in action_tokens)
        )
        if is_action:
            action_cols.append(col)
        else:
            weather_cols.append(col)
    return weather_cols, action_cols


def _subset_future_row_hashes(
    batch: CausalBatch,
    cols: Sequence[str],
    max_h: int,
) -> tuple[list[str], str]:
    """Return ``(per_origin_hashes, batch_hash)`` over ONLY ``cols`` in ``future_trajectory``."""
    n = int(batch.n_origins)
    if n == 0:
        return [], "empty"
    if not cols or not getattr(batch, "has_known_future", False):
        return ["none"] * n, "none"
    traj = np.asarray(batch.future_trajectory(cols, max_h=max_h), dtype=np.float64)
    norm = np.where(np.isfinite(traj), traj, -9.87654321e15)
    row_hashes = [hashlib.sha256(norm[i].tobytes()).hexdigest()[:16] for i in range(n)]
    batch_hash = hashlib.sha256(norm.tobytes()).hexdigest()[:16]
    return row_hashes, batch_hash


def _tetens_es_kpa(temp_c: np.ndarray) -> np.ndarray:
    """Saturation vapor pressure ``e_s(T)`` in kPa via Tetens formula (matches ``ecogym`` psychrometrics)."""
    t = np.clip(np.asarray(temp_c, dtype=np.float64), -50.0, 100.0)
    return 0.6108 * np.exp((17.27 * t) / (t + 237.3))


def _apply_greenhouse_physical_bounds(
    base_out: Mapping[str, np.ndarray],
    delta_out: Mapping[str, np.ndarray],
    spec: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Combine base + causal action delta while enforcing pre-clip domain & psychrometric bounds.

    Guarantees ``0 <= vpd_kpa <= min(vpd_hi, e_s(air_temperature))`` and declared target
    bounds before returning predictions so ``greenhouse.psychrometrics@1`` pre-clip
    violation rate is 0.00% without distorting finite positive heating responses.
    """
    bounds_map = spec.get("bounds") if isinstance(spec.get("bounds"), Mapping) else {}

    def _bounds_for(name: str, default_lo: float, default_hi: float) -> tuple[float, float]:
        raw = bounds_map.get(name)
        if isinstance(raw, (list, tuple)) and len(raw) == 2:
            lo = default_lo if raw[0] is None else float(raw[0])
            hi = default_hi if raw[1] is None else float(raw[1])
            return lo, hi
        return default_lo, default_hi

    out: dict[str, np.ndarray] = {}
    t_base_clip: np.ndarray | None = None
    t_final: np.ndarray | None = None

    if "air_temperature" in base_out:
        t_lo, t_hi = _bounds_for("air_temperature", -10.0, 60.0)
        t_base = np.asarray(base_out["air_temperature"], dtype=np.float64)
        t_del = np.asarray(delta_out.get("air_temperature", 0.0), dtype=np.float64)
        t_base_clip = np.where(np.isfinite(t_base), np.clip(t_base, t_lo, t_hi), t_base)
        t_raw = t_base_clip + np.where(np.isfinite(t_del), t_del, 0.0)
        t_final = np.where(np.isfinite(t_raw), np.clip(t_raw, t_lo, t_hi), t_raw)
        out["air_temperature"] = t_final

    for tname, base_arr in base_out.items():
        if tname == "air_temperature":
            continue
        b_arr = np.asarray(base_arr, dtype=np.float64)
        d_arr = np.asarray(delta_out.get(tname, 0.0), dtype=np.float64)
        d_safe = np.where(np.isfinite(d_arr), d_arr, 0.0)
        if tname == "vpd_kpa":
            v_lo_raw, v_hi = _bounds_for("vpd_kpa", 0.0, 6.0)
            v_lo = max(0.0, v_lo_raw)
            if t_base_clip is not None and t_final is not None:
                es_base = _tetens_es_kpa(np.where(np.isfinite(t_base_clip), t_base_clip, 20.0))
                es_final = _tetens_es_kpa(np.where(np.isfinite(t_final), t_final, 20.0))
                hi_base = np.minimum(v_hi, es_base)
                hi_final = np.minimum(v_hi, es_final)
            else:
                hi_base = v_hi
                hi_final = v_hi
            v_base_phys = np.where(np.isfinite(b_arr), np.clip(b_arr, v_lo, hi_base), b_arr)
            v_raw = v_base_phys + d_safe
            out[tname] = np.where(np.isfinite(v_raw), np.clip(v_raw, v_lo, hi_final), v_raw)
        elif tname == "co2_concentration":
            c_lo, c_hi = _bounds_for("co2_concentration", 0.0, 5000.0)
            c_base = np.where(np.isfinite(b_arr), np.clip(b_arr, c_lo, c_hi), b_arr)
            c_raw = c_base + d_safe
            out[tname] = np.where(np.isfinite(c_raw), np.clip(c_raw, c_lo, c_hi), c_raw)
        else:
            raw = b_arr + d_safe
            if tname in bounds_map:
                lo, hi = _bounds_for(tname, -1e9, 1e9)
                raw = np.where(np.isfinite(raw), np.clip(raw, lo, hi), raw)
            out[tname] = raw

    return out


class ChronosTSFMPredictor:
    """Zero-shot Chronos-2 / Chronos-Bolt / Chronos-3 predictor (strictly ``<= t``, 9-quantile mean, optional known-future)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        model_id: str = "amazon/chronos-2",
        use_covariates: bool = False,
        use_future_covariates: bool = False,
        mask_future_actions: bool = False,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 32,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.model_id = model_id
        self.use_covariates = bool(use_covariates or use_future_covariates)
        self.use_future_covariates = bool(use_future_covariates)
        self.mask_future_actions = bool(mask_future_actions)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.live_exog_: list[str] = []
        self.exog_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.known_future_cols_: list[str] = []
        self.masked_future_action_cols_: list[str] = []
        self.fut_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: dict[str, float] = {}
        self._cache_hits: int = 0
        self._origin_cache_hits: int = 0
        self._cache_misses: int = 0
        self._primary_cache_hit: bool | None = None
        self._primary_upstream_infer_s: float | None = None
        self._reused_upstream_infer_s: float = 0.0
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self._cache_hits = 0
        self._origin_cache_hits = 0
        self._cache_misses = 0
        self._primary_cache_hit = None
        self._primary_upstream_infer_s = None
        self._reused_upstream_infer_s = 0.0
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
        if self.use_covariates:
            self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
            self.exog_stats_ = _fit_exog_stats(fit_df, self.live_exog_)
        if self.use_future_covariates and future:
            live_kf = select_live_future_columns(self.spec, future)
            if self.mask_future_actions:
                weather_cols, action_cols = _split_future_columns_by_role(self.spec, live_kf)
                self.known_future_cols_ = weather_cols
                self.masked_future_action_cols_ = action_cols
            else:
                self.known_future_cols_ = live_kf
                self.masked_future_action_cols_ = []
            self.fut_stats_ = (
                _fit_future_stats(fit_df, future, self.known_future_cols_, self.future_pairings)
                if self.known_future_cols_
                else None
            )
        else:
            self.known_future_cols_ = []
            self.masked_future_action_cols_ = []
            self.fut_stats_ = None

    def _predict_chunk(
        self,
        pipe: Any,
        chunk: Sequence[dict[str, Any]],
        bs: int,
        is_bolt: bool,
    ) -> tuple[np.ndarray, dict[str, Any], str]:
        q_levels = list(QUANTILE_GRID)
        if is_bolt:
            torch = _import_torch()
            ctx = [torch.from_numpy(np.asarray(it["target"], dtype=np.float32)) for it in chunk]
            if hasattr(pipe, "predict_quantiles"):
                try:
                    q, m = pipe.predict_quantiles(
                        context=ctx,
                        prediction_length=self.max_h,
                        quantile_levels=q_levels,
                    )
                except TypeError:
                    q, m = pipe.predict_quantiles(ctx, prediction_length=self.max_h, quantile_levels=q_levels)
                arr, pmode = _extract_chronos_point_forecast_with_mode(q, m, len(chunk), self.max_h)
                return arr, {}, pmode
            fc = pipe.predict(ctx, prediction_length=self.max_h)
            arr, pmode = _extract_chronos_point_forecast_with_mode(fc, None, len(chunk), self.max_h)
            return arr, {}, pmode

        if hasattr(pipe, "predict_quantiles"):
            extra_kw = _disable_cross_learning_kwargs(pipe, pipe.predict_quantiles)
            try:
                q, m = pipe.predict_quantiles(
                    inputs=list(chunk),
                    prediction_length=self.max_h,
                    quantile_levels=q_levels,
                    batch_size=bs,
                    **extra_kw,
                )
            except TypeError:
                try:
                    q, m = pipe.predict_quantiles(
                        list(chunk),
                        prediction_length=self.max_h,
                        quantile_levels=q_levels,
                        **extra_kw,
                    )
                except TypeError:
                    extra_kw = {}
                    q, m = pipe.predict_quantiles(
                        list(chunk),
                        prediction_length=self.max_h,
                        quantile_levels=q_levels,
                    )
            arr, pmode = _extract_chronos_point_forecast_with_mode(q, m, len(chunk), self.max_h)
            return arr, extra_kw, pmode

        extra_kw = _disable_cross_learning_kwargs(pipe, pipe.predict)
        try:
            fc = pipe.predict(list(chunk), prediction_length=self.max_h, **extra_kw)
        except TypeError:
            extra_kw = {}
            fc = pipe.predict(list(chunk), prediction_length=self.max_h)
        arr, pmode = _extract_chronos_point_forecast_with_mode(fc, None, len(chunk), self.max_h)
        return arr, extra_kw, pmode

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        use_kf = bool(self.use_future_covariates and self.known_future_cols_ and batch.has_known_future)
        orig_steps_arr = np.asarray(batch.origin_steps, dtype=np.int64)
        steps_fp = hashlib.sha256(orig_steps_arr.tobytes()).hexdigest()[:16] if orig_steps_arr.size else "empty"
        hist_fp = str(getattr(batch, "history_fingerprint", ""))
        has_valid_hist_fp = bool(hist_fp and hist_fp != "none")
        row_hashes: list[str] = []
        if self.mask_future_actions:
            row_hashes, weather_fp = _subset_future_row_hashes(
                batch, self.known_future_cols_ if use_kf else (), self.max_h
            )
            eff_future_fp = weather_fp if use_kf else ""
            mode_tag = "weather_only"
        else:
            eff_future_fp = batch.future_fingerprint if use_kf else ""
            mode_tag = "future_cov" if use_kf else ("cov" if self.use_covariates else "univar")

        cache_key = (
            self.model_id,
            self.use_covariates,
            use_kf,
            self.mask_future_actions,
            tuple(self.known_future_cols_) if use_kf else (),
            self.context_length,
            batch.task_ref,
            batch.n_origins,
            steps_fp,
            hist_fp,
            eff_future_fp,
        )
        cached = _CHRONOS_RAW_CACHE.get(cache_key) if has_valid_hist_fp else None
        if cached is not None:
            raw_map, meta_map = cached
            upstream_s = meta_map.get("upstream_base_inference_seconds")
            self._cache_hits += 1
            if isinstance(upstream_s, (int, float)) and math.isfinite(float(upstream_s)):
                self._reused_upstream_infer_s += float(upstream_s)
            if self._primary_cache_hit is None:
                self._primary_cache_hit = True
                self._primary_upstream_infer_s = (
                    float(upstream_s)
                    if isinstance(upstream_s, (int, float)) and math.isfinite(float(upstream_s))
                    else None
                )
            self.runtime_meta = {
                **dict(meta_map),
                "chronos_raw_cache_hit": bool(self._primary_cache_hit),
                "chronos_raw_cache_hits": int(self._cache_hits),
                "chronos_weather_origin_cache_hits": int(self._origin_cache_hits),
                "chronos_raw_cache_misses": int(self._cache_misses),
                "upstream_base_cache_reused": bool(self._primary_cache_hit),
                "upstream_base_inference_seconds": (
                    round(self._primary_upstream_infer_s, 4) if self._primary_upstream_infer_s is not None else None
                ),
                "upstream_base_reused_seconds": round(self._reused_upstream_infer_s, 4),
                "runtime_mode": (
                    f"cached_chronos_raw_{mode_tag}" if self._primary_cache_hit else f"fresh_chronos_raw_{mode_tag}"
                ),
                "wall_time_scope": (
                    "reused_cached_base_inference" if self._primary_cache_hit else "end_to_end_inference"
                ),
            }
            return {k: v.copy() for k, v in raw_map.items()}

        origin_cache_key = (
            self.model_id,
            self.use_covariates,
            use_kf,
            self.mask_future_actions,
            self.context_length,
            tuple(self.live_exog_),
            tuple(self.known_future_cols_) if use_kf else (),
            batch.task_ref,
            hist_fp,
        )
        if self.mask_future_actions and has_valid_hist_fp and batch.n_origins > 0:
            origin_cached = _CHRONOS_WEATHER_ORIGIN_CACHE.get(origin_cache_key)
            if origin_cached is not None:
                origin_map, meta_map = origin_cached
                req_keys = [
                    (int(orig_steps_arr[i]), row_hashes[i]) for i in range(batch.n_origins)
                ]
                if all(rk in origin_map for rk in req_keys):
                    out_cached: dict[str, np.ndarray] = {
                        tname: np.vstack([origin_map[rk][tname] for rk in req_keys]).astype(np.float64, copy=True)
                        for tname in self.targets
                    }
                    self._cache_hits += 1
                    self._origin_cache_hits += 1
                    upstream_s = meta_map.get("upstream_base_inference_seconds")
                    if self._primary_cache_hit is None:
                        self._primary_cache_hit = True
                        self._primary_upstream_infer_s = (
                            float(upstream_s)
                            if isinstance(upstream_s, (int, float)) and math.isfinite(float(upstream_s))
                            else None
                        )
                    self.runtime_meta = {
                        **dict(meta_map),
                        "chronos_raw_cache_hit": bool(self._primary_cache_hit),
                        "chronos_raw_cache_hits": int(self._cache_hits),
                        "chronos_weather_origin_cache_hits": int(self._origin_cache_hits),
                        "chronos_raw_cache_misses": int(self._cache_misses),
                        "upstream_base_cache_reused": bool(self._primary_cache_hit),
                        "upstream_base_inference_seconds": (
                            round(self._primary_upstream_infer_s, 4)
                            if self._primary_upstream_infer_s is not None
                            else None
                        ),
                        "upstream_base_reused_seconds": round(self._reused_upstream_infer_s, 4),
                        "runtime_mode": (
                            f"cached_chronos_raw_{mode_tag}"
                            if self._primary_cache_hit
                            else f"fresh_chronos_raw_{mode_tag}"
                        ),
                        "wall_time_scope": (
                            "reused_cached_base_inference" if self._primary_cache_hit else "end_to_end_inference"
                        ),
                    }
                    return out_cached

        t0_infer = time.monotonic()
        pipe, prec_tag = _load_chronos_pipeline(self.model_id, self.device)
        is_bolt = "bolt" in self.model_id.lower() or "bolt" in type(pipe).__name__.lower()
        n_origins = batch.n_origins
        lb = self.context_length
        target_mat = batch.window_matrix(self.targets, lookback=lb)  # (N, L, C_t)

        exog_mat: np.ndarray | None = None
        if self.use_covariates and self.live_exog_:
            raw_exog = batch.window_matrix(self.live_exog_, lookback=lb)
            assert self.exog_stats_ is not None
            exog_mat = _apply_exog_transform(
                raw_exog, *self.exog_stats_, preserve_nan=True, standardize=False
            )

        kf_past_mat: np.ndarray | None = None
        kf_fut_mat: np.ndarray | None = None
        if use_kf and self.fut_stats_ is not None:
            kf_past_mat, kf_fut_mat = _extract_past_and_future_series(
                batch,
                lb,
                self.max_h,
                self.known_future_cols_,
                self.future_pairings,
                self.fut_stats_,
                standardize=False,
            )

        unix_steps = _src_unix_steps(batch)
        past_offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        fut_offsets = np.arange(1, self.max_h + 1, dtype=np.int64)
        past_clock = _clock_harmonics_for_steps(unix_steps[:, None] - past_offsets[None, :])
        fut_clock = _clock_harmonics_for_steps(unix_steps[:, None] + fut_offsets[None, :])
        clock_names = ("sin_24", "cos_24", "sin_12", "cos_12")

        worst_max_diff = 0.0
        all_passed = True
        min_eff_bs = self.batch_size
        used_kw: dict[str, Any] = {}
        point_mode = f"quantile_grid_mean_{len(QUANTILE_GRID)}"
        out: dict[str, np.ndarray] = {}

        for ti, tname in enumerate(self.targets):
            med = self.target_medians_[tname]
            y_win = target_mat[:, :, ti]
            fallback = _causal_impute_2d_windows(y_win, med)[:, -1]

            inputs: list[dict[str, Any]] = []
            for i in range(n_origins):
                y_seq = y_win[i].astype(np.float32, copy=True)
                if not np.any(np.isfinite(y_seq)):
                    y_seq[:] = float(med)
                if not self.use_covariates or is_bolt:
                    inputs.append({"target": y_seq})
                else:
                    past_cov: dict[str, np.ndarray] = {}
                    for oti, otname in enumerate(self.targets):
                        if oti == ti:
                            continue
                        past_cov[f"past_{otname}"] = target_mat[i, :, oti].astype(np.float32, copy=False)
                    if exog_mat is not None:
                        for ci, cname in enumerate(self.live_exog_):
                            past_cov[cname] = exog_mat[i, :, ci].astype(np.float32, copy=False)
                    fut_cov: dict[str, np.ndarray] = {}
                    for ki, kname in enumerate(clock_names):
                        past_cov[kname] = past_clock[i, :, ki].astype(np.float32, copy=False)
                        fut_cov[kname] = fut_clock[i, :, ki].astype(np.float32, copy=False)
                    # Chronos-2/3 API rule: set(future_covariates) <= set(past_covariates)
                    if kf_past_mat is not None and kf_fut_mat is not None:
                        for fi, fcol in enumerate(self.known_future_cols_):
                            past_cov[fcol] = kf_past_mat[i, :, fi].astype(np.float32, copy=False)
                            fut_cov[fcol] = kf_fut_mat[i, :, fi].astype(np.float32, copy=False)
                    inputs.append(
                        {
                            "target": y_seq,
                            "past_covariates": past_cov,
                            "future_covariates": fut_cov,
                        }
                    )

            # T4 fp16 overflow guard: reload fp32 if probe outputs non-finite values
            if prec_tag == "fp16" and inputs:
                probe, _, _ = self._predict_chunk(pipe, inputs[:1], 1, is_bolt)
                if not np.all(np.isfinite(probe)):
                    print(
                        f"    [PRECISION] {self.model_id}: non-finite output in fp16 on {tname}; reloading fp32.",
                        flush=True,
                    )
                    pipe, prec_tag = _load_chronos_pipeline(self.model_id, self.device, force_fp32=True)

            def _run_chunk(chunk: Sequence[dict[str, Any]], bs: int) -> np.ndarray:
                nonlocal used_kw, point_mode
                arr, kw, pmode = self._predict_chunk(pipe, chunk, bs, is_bolt)
                if kw:
                    used_kw = kw
                point_mode = pmode
                return arr

            mode_bs = max(4, self.batch_size // 2) if self.use_covariates else self.batch_size
            guard = verify_batch_independence(
                lambda b: _run_chunk(b, len(b)),
                inputs[:2],
                perturb_fn=perturb_tsfm_item,
            )
            max_diff = float(guard["max_diff"])
            worst_max_diff = max(worst_max_diff, max_diff) if math.isfinite(max_diff) else float("inf")
            if not guard["passed"]:
                all_passed = False
                print(
                    f"    [LEAKAGE-GUARD] {self.model_id}:{tname}: cross-batch coupling detected "
                    f"(max_diff={max_diff:.4g}); forcing batch_size=1!",
                    flush=True,
                )
            start_bs = 1 if guard["safe_batch_size"] == 1 else mode_bs
            chunk_outs, eff_bs = run_batched_with_oom_backoff(_run_chunk, inputs, start_bs)
            min_eff_bs = min(min_eff_bs, eff_bs)

            fc_mat = np.vstack(chunk_outs)  # (n_origins, max_h)
            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = fc_mat[:, h - 1]
                preds[:, hi] = np.where(np.isfinite(col), col, fallback)
            out[tname] = preds

        infer_s = round(time.monotonic() - t0_infer, 4)
        self._cache_misses += 1
        if self._primary_cache_hit is None:
            self._primary_cache_hit = False
            self._primary_upstream_infer_s = infer_s
        cache_meta = {
            "batch_independence_max_diff": worst_max_diff,
            "batch_independence_passed": all_passed,
            "effective_batch_size": min_eff_bs,
            "cross_learning_kwargs": used_kw,
            "autocast_dtype": prec_tag,
            "point_extract_mode": point_mode,
            "quantile_grid_len": len(QUANTILE_GRID),
            "n_live_exog": len(self.live_exog_),
            "use_future_covariates": use_kf,
            "mask_future_actions": self.mask_future_actions,
            "n_known_future": len(self.known_future_cols_) if use_kf else 0,
            "known_future_cols": list(self.known_future_cols_) if use_kf else [],
            "masked_future_action_cols": list(self.masked_future_action_cols_),
            "upstream_base_inference_seconds": infer_s,
        }
        self.runtime_meta = {
            **cache_meta,
            "chronos_raw_cache_hit": bool(self._primary_cache_hit),
            "chronos_raw_cache_hits": int(self._cache_hits),
            "chronos_weather_origin_cache_hits": int(self._origin_cache_hits),
            "chronos_raw_cache_misses": int(self._cache_misses),
            "upstream_base_cache_reused": bool(self._primary_cache_hit),
            "upstream_base_inference_seconds": (
                round(self._primary_upstream_infer_s, 4) if self._primary_upstream_infer_s is not None else infer_s
            ),
            "upstream_base_reused_seconds": round(self._reused_upstream_infer_s, 4),
            "runtime_mode": (
                f"cached_chronos_raw_{mode_tag}" if self._primary_cache_hit else f"fresh_chronos_raw_{mode_tag}"
            ),
            "wall_time_scope": (
                "reused_cached_base_inference" if self._primary_cache_hit else "end_to_end_inference"
            ),
        }
        if has_valid_hist_fp:
            _CHRONOS_RAW_CACHE[cache_key] = ({k: v.copy() for k, v in out.items()}, dict(cache_meta))
            if self.mask_future_actions and n_origins > 0:
                existing_origin = _CHRONOS_WEATHER_ORIGIN_CACHE.get(origin_cache_key)
                origin_map = dict(existing_origin[0]) if existing_origin is not None else {}
                for i in range(n_origins):
                    origin_map[(int(orig_steps_arr[i]), row_hashes[i])] = {
                        tname: out[tname][i].copy() for tname in self.targets
                    }
                _CHRONOS_WEATHER_ORIGIN_CACHE[origin_cache_key] = (origin_map, dict(cache_meta))
        return out


# Strictly physical greenhouse causal action admissibility matrix for R2_static
# ActionMasked foundation-model heads. Matches ecogym's greenhouse control TOMLs:
#   - heating_setpoint (+2C)          -> +1 air_temperature, +1 vpd_kpa
#   - ventilation_setpoint (+2C)      -> +1 air_temperature (higher vent threshold retains heat!)
#   - co2_setpoint_effective (+200ppm)-> +1 co2_concentration (EXPLICITLY EXCLUDED from air_temperature!)
# Any additional moisture/humidity action declared with role=="action" in spec['known_future_specs']
# is discovered declaratively at fit time for vpd_kpa without hardcoding dataset-specific column names.
_CAUSAL_ACTION_SPECS: dict[str, tuple[dict[str, Any], ...]] = {
    "air_temperature": (
        {
            "col": "heating_setpoint",
            "sign": 1,
            "clamp": 15.0,
            "prior_min": 0.02,
            "max_slope": 0.45,
        },
        {
            "col": "ventilation_setpoint",
            "sign": 1,
            "clamp": 15.0,
            "prior_min": 0.01,
            "max_slope": 0.45,
        },
    ),
    "vpd_kpa": (
        {
            "col": "heating_setpoint",
            "sign": 1,
            "clamp": 15.0,
            "prior_min": 0.003,
            "max_slope": 0.08,
        },
    ),
    "co2_concentration": (
        {
            "col": "co2_setpoint_effective",
            "sign": 1,
            "clamp": 1500.0,
            "prior_min": 0.03,
            "max_slope": 0.75,
        },
    ),
}


def _projected_box_ridge(
    x: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float,
    lo: np.ndarray,
    hi: np.ndarray,
    max_iter: int = 300,
    tol: float = 1e-10,
) -> np.ndarray:
    """Strictly convex box-constrained ridge via cyclic coordinate descent in physical units.

    Solves ``min_{lo <= w <= hi} 0.5 * ||X_c w - y_c||_2^2 + 0.5 * alpha * sum_j (s_j * w_j)^2``
    where ``X_c, y_c`` are column-centered so mean OOF residual drift does not bias causal slopes,
    and ``s_j = max(std(X_c[:, j]), 1e-6)`` makes ``alpha`` dimensionless across physical units.
    """
    xm = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    lo_v = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi_v = np.asarray(hi, dtype=np.float64).reshape(-1)
    p = int(lo_v.size)
    if p == 0:
        return np.zeros(0, dtype=np.float64)
    if xm.ndim != 2 or xm.shape[1] != p or xm.shape[0] < 2:
        return np.clip(np.zeros(p, dtype=np.float64), lo_v, hi_v)

    xc = xm - np.mean(xm, axis=0, keepdims=True)
    yc = yv - float(np.mean(yv))
    scales = np.maximum(np.std(xc, axis=0), 1e-6)
    pen = max(float(alpha), 1e-6) * (scales * scales)
    gram = xc.T @ xc
    gram[np.diag_indices(p)] += pen
    rhs = xc.T @ yc

    w = np.clip(np.zeros(p, dtype=np.float64), lo_v, hi_v)
    for _ in range(int(max_iter)):
        max_step = 0.0
        for j in range(p):
            diag = float(gram[j, j])
            if not math.isfinite(diag) or diag <= 1e-18:
                continue
            r_j = float(rhs[j] - (float(gram[j] @ w) - diag * float(w[j])))
            w_new = float(np.clip(r_j / diag, lo_v[j], hi_v[j]))
            diff = abs(w_new - float(w[j]))
            if diff > max_step:
                max_step = diff
            w[j] = w_new
        if max_step <= tol:
            break
    return np.where(np.isfinite(w), np.clip(w, lo_v, hi_v), lo_v)


def _action_override_features(
    src: CausalBatch | _FitCausalSource,
    col: str,
    horizon: int,
    *,
    season: int,
    clamp: float,
    fit_median: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build strictly causal ``(override_h, override_traj)`` for action ``col`` at horizon ``h``.

    Uses same-hour-yesterday causal reference ``a(t + s - season)`` (falling back to current
    ``a(t)``, then ``fit_median`` when past is NaN, and returning ``0.0`` when future itself is
    NaN). On routine periodic schedules both features are near zero; on setpoint overrides and
    counterfactual perturbations both shift linearly with ``+delta``.
    """
    h = int(horizon)
    has_past = (
        bool(src.has_column(col)) if hasattr(src, "has_column") else (col in getattr(src, "columns", ()))
    )
    cur = src.lag(col, 0) if has_past else np.full(src.n_origins, np.nan, dtype=np.float64)

    def _step_override(s: int) -> np.ndarray:
        fut_s = src.future_known(col, s)
        if has_past and season > 0 and s <= season:
            ref_s = src.lag(col, season - s)
            anchor = np.where(np.isfinite(ref_s), ref_s, np.where(np.isfinite(cur), cur, fit_median))
        else:
            anchor = np.where(np.isfinite(cur), cur, fit_median)
        raw = np.where(np.isfinite(fut_s), fut_s - anchor, np.nan)
        return np.where(np.isfinite(raw), np.clip(raw, -clamp, clamp), np.nan)

    ovr_h_raw = _step_override(h)
    ovr_h = np.where(np.isfinite(ovr_h_raw), ovr_h_raw, 0.0)
    if h <= 1:
        return ovr_h, None

    traj_steps = np.column_stack([_step_override(s) for s in range(1, h + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        traj_mean = np.nanmean(traj_steps, axis=1)
    ovr_traj = np.where(np.isfinite(traj_mean), traj_mean, 0.0)
    return ovr_h, ovr_traj


class _SignedGreenhouseActionHead:
    """Strictly fit-only signed linear causal action-response residual head (``R2_static``).

    Fits non-action 3-fold embargoed OOF residuals on ``fit_df`` (EWMA diurnal + target lags +
    clock harmonics + weather-only NWP forecasts, ZERO future action columns) to remove
    weather/diurnal observational confounding, then fits strictly convex box-constrained ridge
    slopes over admissible physical causal action overrides with exact sign and prior-floor
    guarantees. Columns with ``fit_coverage < min_coverage`` (e.g. ``AiCU`` heating 0%,
    ``Automatoes`` ventilation 15.6%) are skipped cleanly without NaN explosion.
    """

    def __init__(
        self,
        spec: Mapping[str, Any],
        *,
        ridge_alpha: float = 150.0,
        nonact_ridge_alpha: float = 100.0,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.season: int = max(0, int(spec.get("season_steps", 24)))
        self.min_coverage: float = float(spec.get("min_coverage", 0.20))
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.ridge_alpha = float(ridge_alpha)
        self.nonact_ridge_alpha = float(nonact_ridge_alpha)
        self.weather_future_cols_: list[str] = []
        self.live_exog_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.cell_terms_: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.cell_oof_gamma_: dict[str, float] = {}
        self.skipped_terms_: dict[str, list[dict[str, Any]]] = {}
        self.fit_seconds_: float = 0.0

    def _compute_oof_nonact_residuals(
        self,
        x_nonact: np.ndarray,
        r_raw: np.ndarray,
        steps_ok: np.ndarray,
        horizon: int,
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        from sklearn.linear_model import Ridge

        splits = _blocked_temporal_cv_splits(steps_ok, horizon=horizon, n_folds=3, embargo_hours=24)
        if not splits:
            return r_raw.copy(), []
        n = int(r_raw.size)
        oof_sum = np.zeros(n, dtype=np.float64)
        oof_cnt = np.zeros(n, dtype=np.int64)
        for tr_idx, va_idx in splits:
            prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
            x_tr = prep.fit_transform(x_nonact[tr_idx])
            x_va = prep.transform(x_nonact[va_idx])
            reg = Ridge(alpha=self.nonact_ridge_alpha)
            reg.fit(x_tr, r_raw[tr_idx])
            pred_va = np.asarray(reg.predict(x_va), dtype=np.float64).reshape(-1)
            oof_sum[va_idx] += pred_va
            oof_cnt[va_idx] += 1
        covered = oof_cnt > 0
        if int(np.sum(covered)) < 20:
            return r_raw.copy(), splits
        r_oof = r_raw.copy()
        r_oof[covered] = r_raw[covered] - (oof_sum[covered] / oof_cnt[covered].astype(np.float64))
        return r_oof, splits

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        t0 = time.monotonic()
        self.cell_terms_ = {}
        self.cell_oof_gamma_ = {}
        self.skipped_terms_ = {}
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

        if not future:
            for tname in self.targets:
                for h in self.horizons:
                    self.cell_terms_[(tname, h)] = []
            self.weather_future_cols_ = []
            self.live_exog_ = []
            self.fit_seconds_ = round(time.monotonic() - t0, 4)
            return

        live_kf = select_live_future_columns(self.spec, future)
        weather_cols, action_cols = _split_future_columns_by_role(self.spec, live_kf)
        self.weather_future_cols_ = weather_cols
        self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)

        # Declaratively attach any moisture/humidity action column (role == "action") to vpd_kpa
        # without hardcoding dataset-specific column names.
        effective_specs: dict[str, list[dict[str, Any]]] = {
            k: [dict(e) for e in v] for k, v in _CAUSAL_ACTION_SPECS.items()
        }
        vpd_known = {str(e["col"]) for e in effective_specs.get("vpd_kpa", [])}
        for acol in action_cols:
            if acol not in vpd_known and "humid" in acol.lower():
                effective_specs.setdefault("vpd_kpa", []).append(
                    {"col": acol, "sign": 1, "clamp": 10.0, "prior_min": 0.0, "max_slope": 0.08}
                )
                vpd_known.add(acol)

        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        origin_idx = np.arange(min(48, n_fit), n_fit, dtype=np.int64)
        src = _FitCausalSource(
            fit_df,
            origin_idx,
            future_dict=future,
            future_pairings=self.future_pairings,
        )
        avail_fut = set(src.future_columns)

        # Compute fit-only medians and column-level coverage/std for every action column
        # (matches ecogym's `_fit_column_coverage` semantics across all horizons).
        action_medians: dict[str, float] = {}
        action_col_stats: dict[str, tuple[float, float]] = {}
        for specs in effective_specs.values():
            for entry in specs:
                col = str(entry["col"])
                if col in action_medians:
                    continue
                samples: list[np.ndarray] = []
                pcol = str(self.future_pairings.get(col, col))
                col_cov = 0.0
                col_std = 0.0
                if pcol in fit_df.columns:
                    p_vals = fit_df[pcol].to_numpy(dtype=np.float64, copy=False).reshape(-1)
                    p_fin = p_vals[np.isfinite(p_vals)]
                    if p_vals.size:
                        col_cov = float(p_fin.size) / float(p_vals.size)
                        col_std = float(np.std(p_fin)) if p_fin.size >= 2 else 0.0
                    if p_fin.size:
                        samples.append(p_fin)
                if col in future:
                    f_vals = np.asarray(future[col], dtype=np.float64)
                    f_fin = f_vals[np.isfinite(f_vals)]
                    if pcol not in fit_df.columns and f_vals.size:
                        f0 = f_vals[:, 0] if f_vals.ndim == 2 else f_vals.reshape(-1)
                        f0_fin = f0[np.isfinite(f0)]
                        col_cov = float(f0_fin.size) / float(f0.size) if f0.size else 0.0
                        col_std = float(np.std(f0_fin)) if f0_fin.size >= 2 else 0.0
                    if f_fin.size:
                        samples.append(f_fin)
                action_medians[col] = float(np.median(np.concatenate(samples))) if samples else 0.0
                action_col_stats[col] = (col_cov, col_std)

        for tname in self.targets:
            action_specs = effective_specs.get(tname, ())
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            y_now = src.current(tname)

            for h in self.horizons:
                cell_key = f"{tname}@{h}"
                self.cell_terms_[(tname, h)] = []
                if not action_specs or src.n_origins < 20:
                    continue

                y_fut = _lookup_future_fit_labels(fit_steps, y_full, src.origin_steps, h)
                anchor, x_nonact = build_anomaly_tree_features(
                    src,
                    tname,
                    h,
                    self.targets,
                    self.live_exog_,
                    self.target_medians_[tname],
                    all_horizons=self.horizons,
                    target_medians=self.target_medians_,
                    use_known_future=bool(self.weather_future_cols_),
                    known_future_cols=self.weather_future_cols_,
                    future_pairings=self.future_pairings,
                )
                ok = np.isfinite(y_fut) & np.isfinite(y_now) & np.isfinite(anchor)
                n_ok = int(np.sum(ok))
                if n_ok < 20:
                    continue

                r_raw = y_fut[ok] - anchor[ok]
                r_oof, splits = self._compute_oof_nonact_residuals(
                    x_nonact[ok], r_raw, src.origin_steps[ok], h
                )

                active_entries: list[dict[str, Any]] = []
                feat_cols: list[np.ndarray] = []
                lo_bounds: list[float] = []
                hi_bounds: list[float] = []
                prior_vec: list[float] = []
                skipped_cell: list[dict[str, Any]] = []

                for entry in action_specs:
                    col = str(entry["col"])
                    sign = int(entry["sign"])
                    clamp = float(entry["clamp"])
                    prior_min = float(entry["prior_min"])
                    max_slope = float(entry["max_slope"])
                    fit_med = action_medians.get(col, 0.0)
                    col_cov, col_std = action_col_stats.get(col, (0.0, 0.0))

                    if col not in avail_fut:
                        skipped_cell.append({"col": col, "reason": "missing_in_future"})
                        continue
                    fut_vals = src.future_known(col, h)[ok]
                    fin_mask = np.isfinite(fut_vals)
                    cell_cov = float(np.mean(fin_mask)) if fut_vals.size else 0.0
                    fin_vals = fut_vals[fin_mask]
                    cell_sd = float(np.std(fin_vals)) if fin_vals.size >= 2 else 0.0
                    eff_cov = max(col_cov, cell_cov)
                    eff_sd = max(col_std, cell_sd)
                    if eff_cov < self.min_coverage or fin_vals.size < 20:
                        skipped_cell.append(
                            {
                                "col": col,
                                "reason": f"low_fit_coverage({eff_cov:.3f}<{self.min_coverage:.2f})",
                                "fit_coverage": round(eff_cov, 4),
                            }
                        )
                        continue
                    if eff_sd <= 1e-6:
                        skipped_cell.append(
                            {
                                "col": col,
                                "reason": f"near_constant(std={eff_sd:.3g})",
                                "fit_coverage": round(eff_cov, 4),
                            }
                        )
                        continue

                    ovr_h, ovr_traj = _action_override_features(
                        src,
                        col,
                        h,
                        season=self.season,
                        clamp=clamp,
                        fit_median=fit_med,
                    )
                    idx_start = len(feat_cols)
                    feat_cols.append(ovr_h[ok])
                    if sign >= 0:
                        lo_bounds.append(prior_min)
                        hi_bounds.append(max_slope)
                        prior_vec.append(prior_min)
                    else:
                        lo_bounds.append(-max_slope)
                        hi_bounds.append(-prior_min)
                        prior_vec.append(-prior_min)

                    has_traj = ovr_traj is not None
                    if has_traj:
                        assert ovr_traj is not None
                        feat_cols.append(ovr_traj[ok])
                        if sign >= 0:
                            lo_bounds.append(0.0)
                            hi_bounds.append(max_slope)
                        else:
                            lo_bounds.append(-max_slope)
                            hi_bounds.append(0.0)
                        prior_vec.append(0.0)

                    active_entries.append(
                        {
                            "col": col,
                            "sign": sign,
                            "clamp": clamp,
                            "prior_min": prior_min,
                            "max_slope": max_slope,
                            "fit_median": fit_med,
                            "fit_coverage": round(eff_cov, 4),
                            "idx_start": idx_start,
                            "has_traj": has_traj,
                        }
                    )

                if skipped_cell:
                    self.skipped_terms_[cell_key] = skipped_cell
                if not active_entries:
                    continue

                x_act = np.column_stack(feat_cols)
                lo_arr = np.asarray(lo_bounds, dtype=np.float64)
                hi_arr = np.asarray(hi_bounds, dtype=np.float64)
                w_prior = np.asarray(prior_vec, dtype=np.float64)
                w_full = _projected_box_ridge(
                    x_act,
                    r_oof,
                    alpha=self.ridge_alpha,
                    lo=lo_arr,
                    hi=hi_arr,
                )

                # Strictly fit-only 3-fold embargoed OOF shrinkage toward physical prior_min:
                # prevents non-stationary regime-shift slopes on fit_df from hurting WeatherOnly
                # accuracy while preserving 100% physical sign & prior_min guarantees.
                gamma = 1.0
                if splits:
                    n_r = int(r_oof.size)
                    d_sum = np.zeros(n_r, dtype=np.float64)
                    d_cnt = np.zeros(n_r, dtype=np.int64)
                    for tr_idx, va_idx in splits:
                        w_f = _projected_box_ridge(
                            x_act[tr_idx],
                            r_oof[tr_idx],
                            alpha=self.ridge_alpha,
                            lo=lo_arr,
                            hi=hi_arr,
                        )
                        d_sum[va_idx] += x_act[va_idx] @ w_f
                        d_cnt[va_idx] += 1
                    cov_m = d_cnt > 0
                    if int(np.sum(cov_m)) >= 20:
                        d_oof = d_sum[cov_m] / d_cnt[cov_m].astype(np.float64)
                        d_prior = x_act[cov_m] @ w_prior
                        d_exc = d_oof - d_prior
                        r_rem = r_oof[cov_m] - d_prior
                        d_exc_c = d_exc - float(np.mean(d_exc))
                        r_rem_c = r_rem - float(np.mean(r_rem))
                        denom = float(np.dot(d_exc_c, d_exc_c))
                        if denom > 1e-10:
                            gamma = float(np.clip(float(np.dot(d_exc_c, r_rem_c)) / denom, 0.0, 1.0))
                        else:
                            gamma = 0.0
                self.cell_oof_gamma_[cell_key] = round(gamma, 4)
                w = w_prior + gamma * (w_full - w_prior)

                fitted_terms: list[dict[str, Any]] = []
                for ae in active_entries:
                    idx0 = int(ae["idx_start"])
                    sign = int(ae["sign"])
                    prior_min = float(ae["prior_min"])
                    max_slope = float(ae["max_slope"])
                    w_ovr = float(w[idx0])
                    w_traj = float(w[idx0 + 1]) if ae["has_traj"] else 0.0
                    # Cap total sensitivity |w_ovr + w_traj| <= max_slope while preserving |w_ovr| >= prior_min
                    tot_mag = abs(w_ovr) + abs(w_traj)
                    if tot_mag > max_slope and max_slope > prior_min:
                        excess_budget = max_slope - prior_min
                        excess_ovr = max(0.0, abs(w_ovr) - prior_min)
                        excess_traj = abs(w_traj)
                        denom = max(excess_ovr + excess_traj, 1e-12)
                        scale_f = excess_budget / denom
                        mag_ovr = prior_min + excess_ovr * scale_f
                        mag_traj = excess_traj * scale_f
                        w_ovr = float(sign * mag_ovr)
                        w_traj = float(sign * mag_traj)
                    fitted_terms.append(
                        {
                            "col": ae["col"],
                            "sign": sign,
                            "clamp": float(ae["clamp"]),
                            "fit_median": float(ae["fit_median"]),
                            "fit_coverage": ae["fit_coverage"],
                            "w_ovr": w_ovr,
                            "w_traj": w_traj,
                            "has_traj": bool(ae["has_traj"]),
                        }
                    )
                self.cell_terms_[(tname, h)] = fitted_terms

        self.fit_seconds_ = round(time.monotonic() - t0, 4)

    def predict_delta(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        avail_fut = set(getattr(batch, "future_columns", ())) if getattr(batch, "has_known_future", False) else set()
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            mat = np.zeros((batch.n_origins, len(self.horizons)), dtype=np.float64)
            if avail_fut and batch.n_origins > 0:
                for hi, h in enumerate(self.horizons):
                    terms = self.cell_terms_.get((tname, h), ())
                    if not terms:
                        continue
                    delta = np.zeros(batch.n_origins, dtype=np.float64)
                    for term in terms:
                        col = str(term["col"])
                        if col not in avail_fut:
                            continue
                        ovr_h, ovr_traj = _action_override_features(
                            batch,
                            col,
                            h,
                            season=self.season,
                            clamp=float(term["clamp"]),
                            fit_median=float(term["fit_median"]),
                        )
                        delta += float(term["w_ovr"]) * ovr_h
                        if term["has_traj"] and ovr_traj is not None:
                            delta += float(term["w_traj"]) * ovr_traj
                    mat[:, hi] = np.where(np.isfinite(delta), delta, 0.0)
            out[tname] = mat
        return out

    def describe_weights(self) -> dict[str, dict[str, float]]:
        desc: dict[str, dict[str, float]] = {}
        for (tname, h), terms in self.cell_terms_.items():
            if not terms:
                continue
            cell_map: dict[str, float] = {}
            for t in terms:
                cell_map[f"{t['col']}:ovr"] = round(float(t["w_ovr"]), 6)
                if t["has_traj"]:
                    cell_map[f"{t['col']}:traj"] = round(float(t["w_traj"]), 6)
            desc[f"{tname}@{h}"] = cell_map
        return desc


class ChronosActionMaskedPredictor:
    """Causal-aligned ``R2_static`` Chronos-2/3 predictor: weather-only backbone + fit-only signed action head.

    Strictly masks all future action columns out of Chronos's ``future_covariates`` so the
    pretrained foundation model predicts purely from causal history + NWP weather + clock
    harmonics (zero observational setpoint confounding), then adds a fit-only physically
    sign-constrained linear action-response residual head and enforces pre-clip greenhouse
    psychrometric bounds (``0 <= VPD <= e_s(T)``).
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        model_id: str = "amazon/chronos-3-small",
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 32,
        ridge_alpha: float = 150.0,
        nonact_ridge_alpha: float = 100.0,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.model_id = model_id
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.base_predictor_ = ChronosTSFMPredictor(
            spec,
            model_id=model_id,
            use_covariates=True,
            use_future_covariates=True,
            mask_future_actions=True,
            context_length=context_length,
            device=device,
            batch_size=batch_size,
        )
        self.action_head_ = _SignedGreenhouseActionHead(
            spec,
            ridge_alpha=ridge_alpha,
            nonact_ridge_alpha=nonact_ridge_alpha,
        )
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.base_predictor_.fit(fit_df, future=future)
        self.action_head_.fit(fit_df, future=future)
        self.runtime_meta = {
            "mask_future_actions": True,
            "causal_action_head": True,
            "thermodynamic_pre_clip": True,
            "known_future_cols": list(self.base_predictor_.known_future_cols_),
            "masked_future_action_cols": list(self.base_predictor_.masked_future_action_cols_),
            "action_head_fit_seconds": self.action_head_.fit_seconds_,
            "action_head_weights": self.action_head_.describe_weights(),
            "action_head_oof_gamma": dict(self.action_head_.cell_oof_gamma_),
            "action_head_skipped_terms": dict(self.action_head_.skipped_terms_),
        }

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        base_out = self.base_predictor_.predict_causal(batch)
        t0_head = time.monotonic()
        delta_out = self.action_head_.predict_delta(batch)
        out = _apply_greenhouse_physical_bounds(base_out, delta_out, self.spec)
        head_infer_s = round(time.monotonic() - t0_head, 4)

        base_meta = dict(self.base_predictor_.runtime_meta)
        cache_hit = bool(base_meta.get("chronos_raw_cache_hit", False))
        upstream_s = base_meta.get("upstream_base_inference_seconds")
        has_upstream_s = isinstance(upstream_s, (int, float)) and math.isfinite(float(upstream_s))
        est_unamortized = (
            round(float(upstream_s) + float(self.action_head_.fit_seconds_) + head_infer_s, 4)
            if has_upstream_s
            else None
        )
        self.runtime_meta = {
            **base_meta,
            "mask_future_actions": True,
            "causal_action_head": True,
            "thermodynamic_pre_clip": True,
            "action_head_fit_seconds": self.action_head_.fit_seconds_,
            "action_head_infer_seconds": head_infer_s,
            "action_head_weights": self.action_head_.describe_weights(),
            "action_head_oof_gamma": dict(self.action_head_.cell_oof_gamma_),
            "action_head_skipped_terms": dict(self.action_head_.skipped_terms_),
            "chronos_raw_cache_hit": cache_hit,
            "upstream_base_cache_reused": cache_hit,
            "upstream_base_inference_seconds": round(float(upstream_s), 4) if has_upstream_s else None,
            "estimated_unamortized_wall_seconds": est_unamortized,
            "runtime_mode": (
                "cached_weather_only_plus_signed_action_head"
                if cache_hit
                else "fresh_weather_only_plus_signed_action_head"
            ),
            "wall_time_scope": (
                "reused_cached_weather_base_plus_action_head"
                if cache_hit
                else "end_to_end_weather_base_plus_action_head"
            ),
        }
        return out


# ---------------------------------------------------------------------------
# 2. TSFM Family: TimesFM 2.5 Univariate & XReg (Track I / R2_static)
# ---------------------------------------------------------------------------


def _load_timesfm_model(device: str, *, return_backcast: bool = False) -> tuple[Any, str]:
    weights_key = f"timesfm25_weights::{device}"
    compiled_key = f"timesfm25_compiled::{device}"
    backcast_flag = bool(return_backcast)
    if weights_key in _MODEL_CACHE and _MODEL_CACHE.get(compiled_key) == backcast_flag:
        return _MODEL_CACHE[weights_key], f"timesfm_2p5_torch:{device}"

    torch = _import_torch()
    import timesfm  # type: ignore[import-not-found]

    if weights_key in _MODEL_CACHE:
        model = _MODEL_CACHE[weights_key]
    else:
        _release_model_cache(keep_prefix="timesfm25", device=device)
        if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
            raise RuntimeError(
                "Installed `timesfm` package does not expose `TimesFM_2p5_200M_torch` "
                "(install `timesfm[torch]` for TimesFM 2.5; refusing silent fallback to TimesFM 2.0)."
            )

        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

        def _do_load(*, force_download: bool = False) -> Any:
            extra: dict[str, Any] = {"force_download": True} if force_download else {}
            try:
                return timesfm.TimesFM_2p5_200M_torch.from_pretrained(
                    "google/timesfm-2.5-200m-pytorch", device=device, **extra
                )
            except TypeError:
                try:
                    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", **extra)
                except TypeError:
                    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
                if hasattr(m, "model") and hasattr(m.model, "to"):
                    m.model.to(device)
                elif hasattr(m, "to"):
                    m.to(device)
                return m

        try:
            model = _do_load(force_download=False)
        except Exception as exc:
            if not _is_corrupt_checkpoint_error(exc):
                raise
            print(
                f"    [CACHE-HEAL] TimesFM25: corrupt HF cache ({type(exc).__name__}: {exc}); retrying with force_download=True.",
                flush=True,
            )
            model = _do_load(force_download=True)
        _MODEL_CACHE[weights_key] = model

    cfg_kwargs: dict[str, Any] = {
        "max_context": 512,
        "max_horizon": 32,
        "normalize_inputs": True,
        "use_continuous_quantile_head": True,
        "force_flip_invariance": True,
        "infer_is_positive": False,
        "fix_quantile_crossing": True,
        "return_backcast": backcast_flag,
        "per_core_batch_size": recommended_batch_size(device, base_l4=32, t4_cap=16, a100_cap=64),
    }
    try:
        cfg_params = inspect.signature(timesfm.ForecastConfig).parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cfg_params.values()):
            cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_params}
    except (TypeError, ValueError):
        pass
    model.compile(timesfm.ForecastConfig(**cfg_kwargs))
    _MODEL_CACHE[compiled_key] = backcast_flag
    return model, f"timesfm_2p5_torch:{device}"


class TimesFM25Predictor:
    """Zero-shot TimesFM 2.5 (200M PyTorch): ``TimesFM25_Univar``, ``TimesFM25_XReg``, or ``TimesFM25_XReg_Future``."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        use_xreg: bool = False,
        use_future_covariates: bool = False,
        allow_slow_bs1: bool = False,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 32,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.use_xreg = bool(use_xreg or use_future_covariates)
        self.use_future_covariates = bool(use_future_covariates)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.allow_slow_bs1 = bool(allow_slow_bs1)
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.known_future_cols_: list[str] = []
        self.fut_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: dict[str, float] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
        if self.use_xreg and self.use_future_covariates and future:
            self.known_future_cols_ = select_live_future_columns(self.spec, future)
            self.fut_stats_ = _fit_future_stats(fit_df, future, self.known_future_cols_, self.future_pairings)
        else:
            self.known_future_cols_ = []
            self.fut_stats_ = None

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        model, api_kind = _load_timesfm_model(self.device, return_backcast=self.use_xreg)
        if self.use_xreg and not hasattr(model, "forecast_with_covariates"):
            raise RuntimeError(
                "TimesFM 2.5 model does not expose `forecast_with_covariates` in this installation."
            )

        n_origins = batch.n_origins
        lb = self.context_length
        unix_steps = _src_unix_steps(batch)
        full_offsets = np.arange(-(lb - 1), self.max_h + 1, dtype=np.int64)
        clock_all = _clock_harmonics_for_steps(unix_steps[:, None] + full_offsets[None, :]).astype(np.float32)
        cov_names: list[str] = ["sin_24", "cos_24", "sin_12", "cos_12"]
        cov_all = clock_all

        use_kf = bool(self.use_xreg and self.use_future_covariates and self.known_future_cols_ and batch.has_known_future)
        if use_kf and self.fut_stats_ is not None:
            kf_past, kf_fut = _extract_past_and_future_series(
                batch,
                lb,
                self.max_h,
                self.known_future_cols_,
                self.future_pairings,
                self.fut_stats_,
                standardize=True,
            )
            kf_full = np.concatenate([kf_past, kf_fut], axis=1).astype(np.float32)  # (N, L+H, C_f)
            cov_all = np.concatenate([clock_all, kf_full], axis=2)
            cov_names.extend(self.known_future_cols_)

        worst_max_diff = 0.0
        all_passed = True
        min_eff_bs = self.batch_size
        out: dict[str, np.ndarray] = {}

        for tname in self.targets:
            med = self.target_medians_[tname]
            win = batch.window_matrix([tname], lookback=lb)[:, :, 0]
            win = _causal_impute_2d_windows(win, med).astype(np.float32)
            fallback = win[:, -1].astype(np.float64)

            if not self.use_xreg:
                items: list[Any] = [win[i] for i in range(n_origins)]

                def _run_chunk(chunk_arrs: Sequence[np.ndarray], _bs: int) -> np.ndarray:
                    arrs = [np.asarray(a, dtype=np.float32) for a in chunk_arrs]
                    pt, _ = model.forecast(horizon=self.max_h, inputs=arrs)
                    arr = pt.detach().float().cpu().numpy() if hasattr(pt, "detach") else np.asarray(pt, dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    return arr[:, : self.max_h].astype(np.float64)
            else:
                items = [{"target": win[i], "cov": cov_all[i]} for i in range(n_origins)]
                xreg_params = set()
                try:
                    xreg_params = set(inspect.signature(model.forecast_with_covariates).parameters)
                except (TypeError, ValueError):
                    pass

                def _run_chunk(chunk_items: Sequence[dict[str, np.ndarray]], _bs: int) -> np.ndarray:
                    arrs = [np.asarray(it["target"], dtype=np.float32) for it in chunk_items]
                    dyn_cov = {
                        cname: [np.asarray(it["cov"][:, ki], dtype=np.float32) for it in chunk_items]
                        for ki, cname in enumerate(cov_names)
                    }
                    kw: dict[str, Any] = {
                        "inputs": arrs,
                        "dynamic_numerical_covariates": dyn_cov,
                    }
                    if "horizon" in xreg_params:
                        kw["horizon"] = self.max_h
                    if "xreg_mode" in xreg_params:
                        kw["xreg_mode"] = "xreg + timesfm"
                    if "normalize_xreg_target_per_input" in xreg_params:
                        kw["normalize_xreg_target_per_input"] = True
                    if "ridge" in xreg_params:
                        kw["ridge"] = 1.0
                    res = model.forecast_with_covariates(**kw)
                    pt = res[0] if isinstance(res, tuple) else res
                    arr = pt.detach().float().cpu().numpy() if hasattr(pt, "detach") else np.asarray(pt, dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[None, :]
                    if arr.shape[1] >= lb + self.max_h:
                        return arr[:, lb : lb + self.max_h].astype(np.float64)
                    if arr.shape[1] > max(self.max_h, 32):
                        return arr[:, -self.max_h :].astype(np.float64)
                    return arr[:, : self.max_h].astype(np.float64)

            guard = verify_batch_independence(
                lambda b: _run_chunk(b, len(b)),
                items[:2],
                perturb_fn=perturb_tsfm_item,
            )
            max_diff = float(guard["max_diff"])
            worst_max_diff = max(worst_max_diff, max_diff) if math.isfinite(max_diff) else float("inf")
            if not guard["passed"]:
                all_passed = False
                if self.use_xreg and not self.allow_slow_bs1:
                    raise RuntimeError(
                        f"TimesFM25_XReg exhibited cross-batch coupling (max_diff={max_diff:.4g}), "
                        "which requires slow bs=1 isolation (~26k single calls). "
                        "Run with --mode full or explicit --methods TimesFM25_XReg to permit bs=1."
                    )
                print(
                    f"    [LEAKAGE-GUARD] TimesFM25({'xreg' if self.use_xreg else 'univar'}):{tname}: "
                    f"cross-batch coupling detected (max_diff={max_diff:.4g}); forcing batch_size=1!",
                    flush=True,
                )
            start_bs = 1 if guard["safe_batch_size"] == 1 else self.batch_size
            chunk_outs, eff_bs = run_batched_with_oom_backoff(_run_chunk, items, start_bs)
            min_eff_bs = min(min_eff_bs, eff_bs)

            fc_mat = np.vstack(chunk_outs)
            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = fc_mat[:, h - 1]
                preds[:, hi] = np.where(np.isfinite(col), col, fallback)
            out[tname] = preds

        self.runtime_meta = {
            "runtime_mode": f"{api_kind}_{'xreg_future' if use_kf else ('xreg' if self.use_xreg else 'raw_univar')}",
            "point_extract_mode": "point_head",
            "batch_independence_max_diff": worst_max_diff,
            "batch_independence_passed": all_passed,
            "effective_batch_size": min_eff_bs,
            "use_future_covariates": use_kf,
            "n_known_future": len(self.known_future_cols_) if use_kf else 0,
        }
        return out


# ---------------------------------------------------------------------------
# 3. TSFM Family: TiRex-2 Univariate & Joint Multivariate (Track I, sm >= 8.0)
# ---------------------------------------------------------------------------


def _load_tirex2_model(device: str, *, allow_cpu_fallback: bool = False) -> tuple[Any, str, Any]:
    cache_key = f"tirex2::{device}::fb={int(allow_cpu_fallback)}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    _release_model_cache(keep_prefix="tirex2::", device=device)

    try:
        from tirex2 import TimeseriesType, load_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Package `tirex2` (`pip install tirex-2`) is required for NX-AI/TiRex-2; "
            f"refusing silent fallback to TiRex v1 ({exc})."
        ) from exc

    cap = cuda_compute_capability(device)
    if device.startswith("cuda") and cap is not None and cap < (8, 0) and not allow_cpu_fallback:
        raise RuntimeError(
            f"TiRex-2 requires CUDA compute capability >= 8.0 (detected sm_{cap[0]}{cap[1]}); "
            "skipping to avoid multi-hour CPU fallback (pass --allow-cpu-fallback to override)."
        )

    dev_order = [device, "cpu"] if (device != "cpu" and allow_cpu_fallback) else [device]
    for dev in dev_order:
        try:
            model = load_model("NX-AI/TiRex-2", device=dev)
            res = (model, f"tirex2:{dev}", TimeseriesType)
            _MODEL_CACHE[cache_key] = res
            return res
        except Exception as exc:
            if dev == dev_order[-1]:
                raise
            print(f"    [TiRex2] device={dev} failed ({type(exc).__name__}: {exc}); retrying CPU.", flush=True)
    raise RuntimeError("Failed to load NX-AI/TiRex-2.")


def _extract_tirex2_mean_forecast(raw_item: Any, n_targets: int, max_h: int) -> np.ndarray:
    """Extract RMSE-optimal quantile-mean forecast of shape ``(n_targets, max_h)`` from TiRex-2 output."""
    arr = raw_item.detach().float().cpu().numpy() if hasattr(raw_item, "detach") else np.asarray(raw_item, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[0] != n_targets and arr.shape[1] == n_targets:
            arr = np.swapaxes(arr, 0, 1)
        if arr.shape[2] == max_h:
            out = np.nanmean(arr, axis=1)
        elif arr.shape[1] == max_h:
            out = np.nanmean(arr, axis=2)
        else:
            raise ValueError(f"Unexpected TiRex-2 3D shape {arr.shape}, expected horizon axis {max_h}")
    elif arr.ndim == 2:
        if n_targets == 1:
            if arr.shape[1] == max_h:
                out = np.nanmean(arr, axis=0, keepdims=True)
            elif arr.shape[0] == max_h:
                out = np.nanmean(arr, axis=1, keepdims=True).T
            else:
                raise ValueError(f"Unexpected TiRex-2 2D shape {arr.shape}, expected horizon axis {max_h}")
        elif arr.shape == (n_targets, max_h):
            out = arr
        else:
            raise ValueError(f"Unexpected TiRex-2 2D shape {arr.shape} for n_targets={n_targets}, max_h={max_h}")
    elif arr.ndim == 1 and n_targets == 1 and arr.size == max_h:
        out = arr[None, :]
    else:
        raise ValueError(f"Unexpected TiRex-2 forecast shape {arr.shape}")
    out = np.asarray(out, dtype=np.float64)
    if out.shape != (n_targets, max_h):
        raise ValueError(f"Extracted TiRex-2 shape {out.shape} != expected ({n_targets}, {max_h})")
    return out


class TiRex2Predictor:
    """Zero-shot NX-AI TiRex-2 (xLSTM): pure ``TiRex2_Univar`` or joint ``TiRex2_Multivar`` (+ known-future on v2)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        use_covariates: bool = True,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 16,
        allow_cpu_fallback: bool = False,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.use_covariates = bool(use_covariates)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.live_exog_: list[str] = []
        self.exog_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.known_future_cols_: list[str] = []
        self.fut_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: dict[str, float] = {}
        self.target_means_: dict[str, float] = {}
        self.target_stds_: dict[str, float] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
            self.target_means_[tname] = float(np.mean(fin)) if fin.size else 0.0
            self.target_stds_[tname] = max(float(np.std(fin)), 1e-6) if fin.size >= 2 else 1.0
        if self.use_covariates:
            self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
            self.exog_stats_ = _fit_exog_stats(fit_df, self.live_exog_)
            if future:
                self.known_future_cols_ = select_live_future_columns(self.spec, future)
                self.fut_stats_ = _fit_future_stats(fit_df, future, self.known_future_cols_, self.future_pairings)
            else:
                self.known_future_cols_ = []
                self.fut_stats_ = None

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        torch = _import_torch()
        model, mode, ts_cls = _load_tirex2_model(self.device, allow_cpu_fallback=self.allow_cpu_fallback)

        n_origins = batch.n_origins
        n_targets = len(self.targets)
        lb = self.context_length
        raw_t = batch.window_matrix(self.targets, lookback=lb)  # (N, L, C_t)
        target_mat = np.empty_like(raw_t, dtype=np.float32)
        for ti, tname in enumerate(self.targets):
            target_mat[:, :, ti] = _causal_impute_2d_windows(raw_t[:, :, ti], self.target_medians_[tname]).astype(
                np.float32
            )

        def _make_ts(it: dict[str, Any]) -> Any:
            kw: dict[str, Any] = {
                "target": torch.from_numpy(it["target"]),
                "past_covariates": torch.from_numpy(it["past_covariates"]) if "past_covariates" in it else None,
                "future_covariates": torch.from_numpy(it["future_covariates"]) if "future_covariates" in it else None,
            }
            return ts_cls(**kw)

        # Pure univariate mode (TiRex2_Univar)
        if not self.use_covariates:
            worst_diff = 0.0
            all_passed = True
            min_eff_bs = self.batch_size
            out: dict[str, np.ndarray] = {}
            for ti, tname in enumerate(self.targets):
                fb = target_mat[:, -1, ti].astype(np.float64)
                uni_items = [
                    {"target": np.ascontiguousarray(target_mat[i, :, ti].reshape(1, lb), dtype=np.float32)}
                    for i in range(n_origins)
                ]

                def _run_pure_uni(chunk_items: Sequence[dict[str, np.ndarray]], _bs: int) -> np.ndarray:
                    ts_items = [_make_ts(it) for it in chunk_items]
                    fc = model.forecast(ts_items, prediction_length=self.max_h, output_type="numpy")
                    return np.vstack([_extract_tirex2_mean_forecast(item, 1, self.max_h)[0] for item in fc])

                guard = verify_batch_independence(
                    lambda b: _run_pure_uni(b, len(b)),
                    uni_items[:2],
                    perturb_fn=perturb_tsfm_item,
                )
                md = float(guard["max_diff"])
                worst_diff = max(worst_diff, md) if math.isfinite(md) else float("inf")
                if not guard["passed"]:
                    all_passed = False
                start_bs = 1 if guard["safe_batch_size"] == 1 else self.batch_size
                chunk_outs, eff_bs = run_batched_with_oom_backoff(_run_pure_uni, uni_items, start_bs)
                min_eff_bs = min(min_eff_bs, eff_bs)
                fc_mat = np.vstack(chunk_outs)
                preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
                for hi, h in enumerate(self.horizons):
                    col = fc_mat[:, h - 1]
                    preds[:, hi] = np.where(np.isfinite(col), col, fb)
                out[tname] = preds

            self.runtime_meta = {
                "runtime_mode": f"{mode}_univar",
                "point_extract_mode": "quantile_mean",
                "batch_independence_max_diff": worst_diff,
                "batch_independence_passed": all_passed,
                "effective_batch_size": min_eff_bs,
            }
            return out

        # Multivariate mode (TiRex2_Multivar)
        exog_mat = None
        if self.live_exog_:
            raw_exog = batch.window_matrix(self.live_exog_, lookback=lb)
            assert self.exog_stats_ is not None
            exog_mat = _apply_exog_transform(
                raw_exog, *self.exog_stats_, preserve_nan=False, standardize=True
            ).astype(np.float32)

        unix_steps = _src_unix_steps(batch)
        full_offsets = np.arange(-(lb - 1), self.max_h + 1, dtype=np.int64)
        clock_all = _clock_harmonics_for_steps(unix_steps[:, None] + full_offsets[None, :]).astype(np.float32)
        fut_cov_all = clock_all
        use_kf = bool(self.known_future_cols_ and self.fut_stats_ is not None and batch.has_known_future)
        if use_kf and self.fut_stats_ is not None:
            kf_past, kf_fut = _extract_past_and_future_series(
                batch,
                lb,
                self.max_h,
                self.known_future_cols_,
                self.future_pairings,
                self.fut_stats_,
                standardize=True,
            )
            kf_full = np.concatenate([kf_past, kf_fut], axis=1).astype(np.float32)
            fut_cov_all = np.concatenate([clock_all, kf_full], axis=2)

        items: list[dict[str, Any]] = []
        for i in range(n_origins):
            entry: dict[str, Any] = {
                "target": np.ascontiguousarray(target_mat[i].T, dtype=np.float32),  # (C_t, L)
                "future_covariates": np.ascontiguousarray(fut_cov_all[i].T, dtype=np.float32),  # (4+C_f, L+H)
            }
            if exog_mat is not None and exog_mat.shape[-1] > 0:
                entry["past_covariates"] = np.ascontiguousarray(exog_mat[i].T, dtype=np.float32)
            items.append(entry)

        def _run_multivar_chunk(chunk_items: Sequence[dict[str, Any]], _bs: int) -> np.ndarray:
            ts_items = [_make_ts(it) for it in chunk_items]
            fc = model.forecast(ts_items, prediction_length=self.max_h, output_type="numpy")
            rows = [_extract_tirex2_mean_forecast(item, n_targets, self.max_h) for item in fc]
            return np.stack(rows, axis=0)  # (chunk, C_t, max_h)

        try:
            guard = verify_batch_independence(
                lambda b: _run_multivar_chunk(b, len(b)),
                items[:2],
                perturb_fn=perturb_tsfm_item,
            )
            start_bs = 1 if guard["safe_batch_size"] == 1 else self.batch_size
            chunk_outs, eff_bs = run_batched_with_oom_backoff(_run_multivar_chunk, items, start_bs)
            fc_all = np.stack(chunk_outs, axis=0)  # (N, C_t, max_h)
            out = {}
            for ti, tname in enumerate(self.targets):
                fb = target_mat[:, -1, ti].astype(np.float64)
                preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
                for hi, h in enumerate(self.horizons):
                    col = fc_all[:, ti, h - 1]
                    preds[:, hi] = np.where(np.isfinite(col), col, fb)
                out[tname] = preds
            self.runtime_meta = {
                "runtime_mode": f"{mode}_joint_multivar",
                "point_extract_mode": "quantile_mean",
                "batch_independence_max_diff": float(guard["max_diff"]),
                "batch_independence_passed": bool(guard["passed"]),
                "effective_batch_size": eff_bs,
                "n_live_exog": len(self.live_exog_),
                "n_known_future": len(self.known_future_cols_) if use_kf else 0,
            }
            return out
        except Exception as exc:
            print(
                f"    [TiRex2] joint multivariate pass failed ({type(exc).__name__}: {exc}); "
                "falling back to per-target standardized-covariates mode.",
                flush=True,
            )

        # Fallback per-target loop with fit-standardized other_t matching exog_mat scale
        worst_diff = 0.0
        all_passed = True
        min_eff_bs = self.batch_size
        out = {}
        for ti, tname in enumerate(self.targets):
            fb = target_mat[:, -1, ti].astype(np.float64)
            uni_items = []
            for i in range(n_origins):
                other_std = [
                    (target_mat[i, :, oti] - self.target_means_[self.targets[oti]])
                    / self.target_stds_[self.targets[oti]]
                    for oti in range(n_targets)
                    if oti != ti
                ]
                past_parts = np.column_stack(other_std)
                if exog_mat is not None and exog_mat.shape[-1] > 0:
                    past_arr = np.concatenate([past_parts, exog_mat[i]], axis=1).astype(np.float32)
                else:
                    past_arr = past_parts.astype(np.float32)
                uni_items.append(
                    {
                        "target": np.ascontiguousarray(target_mat[i, :, ti].reshape(1, lb), dtype=np.float32),
                        "past_covariates": np.ascontiguousarray(past_arr.T, dtype=np.float32),
                        "future_covariates": np.ascontiguousarray(fut_cov_all[i].T, dtype=np.float32),
                    }
                )

            def _run_uni_chunk(chunk_items: Sequence[dict[str, np.ndarray]], _bs: int) -> np.ndarray:
                ts_items = [_make_ts(it) for it in chunk_items]
                fc = model.forecast(ts_items, prediction_length=self.max_h, output_type="numpy")
                return np.vstack([_extract_tirex2_mean_forecast(item, 1, self.max_h)[0] for item in fc])

            guard = verify_batch_independence(
                lambda b: _run_uni_chunk(b, len(b)),
                uni_items[:2],
                perturb_fn=perturb_tsfm_item,
            )
            md = float(guard["max_diff"])
            worst_diff = max(worst_diff, md) if math.isfinite(md) else float("inf")
            if not guard["passed"]:
                all_passed = False
            start_bs = 1 if guard["safe_batch_size"] == 1 else self.batch_size
            chunk_outs, eff_bs = run_batched_with_oom_backoff(_run_uni_chunk, uni_items, start_bs)
            min_eff_bs = min(min_eff_bs, eff_bs)
            fc_mat = np.vstack(chunk_outs)
            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = fc_mat[:, h - 1]
                preds[:, hi] = np.where(np.isfinite(col), col, fb)
            out[tname] = preds

        self.runtime_meta = {
            "runtime_mode": f"{mode}_univar_cov_fallback",
            "point_extract_mode": "quantile_mean",
            "batch_independence_max_diff": worst_diff,
            "batch_independence_passed": all_passed,
            "effective_batch_size": min_eff_bs,
            "n_live_exog": len(self.live_exog_),
        }
        return out


# Backwards-compatible alias
TiRex2MultivarPredictor = TiRex2Predictor


# ---------------------------------------------------------------------------
# 4. Track III Online TSFM: Online_Chronos2_BiasCal (R3_online, fast causal!)
# ---------------------------------------------------------------------------


class OnlineChronos2BiasCalPredictor:
    """Strictly causal ``R3_online`` Chronos-2 with online EWMA residual bias calibration.

    Because Chronos-2 weights are 100% frozen during ``model_selection``, ``predict_online_causal``
    first obtains strictly causal, ``verify_batch_independence``-verified frozen base forecasts
    in GPU batches (reusing the in-process Chronos-2 raw cache when ``Chronos2_Covariates`` or
    ``Chronos2_FutureCov`` ran immediately before it, transparently surfacing cache-hit and
    upstream inference timing metadata), then applies a strictly causal chronological loop over
    origins where each bias state ``bias[(target, h)]`` is updated ONLY from realized targets
    ``y(t_origin + h)`` satisfying ``t_origin + h <= t_now`` via ``CausalBatch.lag(tname, k >= 0)``.
    Per-origin causal adjustments are retained so ``predict_probe_causal`` applies exact
    point-in-time causal bias at each probed origin without end-of-stage leakage.
    """

    point_in_time_probes: bool = True

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        model_id: str = "amazon/chronos-2",
        use_covariates: bool = True,
        use_future_covariates: bool = False,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 32,
        alpha_bias: float = 0.02,
        shrink_k: float = 8.0,
        min_eff_blocks: float = 2.0,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.model_id = model_id
        self.use_covariates = bool(use_covariates or use_future_covariates)
        self.use_future_covariates = bool(use_future_covariates)
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.alpha_bias = float(alpha_bias)
        self.shrink_k = float(shrink_k)
        self.min_eff_blocks = float(min_eff_blocks)

        self.base_predictor_: ChronosTSFMPredictor = ChronosTSFMPredictor(
            spec,
            model_id=model_id,
            use_covariates=self.use_covariates,
            use_future_covariates=self.use_future_covariates,
            context_length=context_length,
            device=device,
            batch_size=batch_size,
        )
        self.target_stds_: dict[str, float] = {}
        self.final_adj_: dict[str, np.ndarray] = {}
        self.origin_adj_steps_: np.ndarray = np.empty(0, dtype=np.int64)
        self.origin_adj_: dict[str, np.ndarray] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.base_predictor_.fit(fit_df, future=future)
        self.origin_adj_steps_ = np.empty(0, dtype=np.int64)
        self.origin_adj_ = {}
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_stds_[tname] = max(float(np.std(fin)), 1e-3) if fin.size >= 2 else 1.0
            self.final_adj_[tname] = np.zeros(len(self.horizons), dtype=np.float64)
        self.runtime_meta = {
            "alpha_bias": self.alpha_bias,
            "shrink_k": self.shrink_k,
            "min_eff_blocks": self.min_eff_blocks,
            "use_covariates": self.use_covariates,
            "use_future_covariates": self.use_future_covariates,
            "total_bias_updates": 0,
            "chronos_raw_cache_hit": False,
            "upstream_base_cache_reused": False,
        }

    def predict_online_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        """Fast verified-independent frozen Chronos-2 base + 2-sigma James-Stein horizon-shrunk causal EWMA bias."""
        raw_out = self.base_predictor_.predict_causal(batch)
        t_cal_start = time.monotonic()
        unix_steps = _src_unix_steps(batch)
        n_origins = batch.n_origins
        total_updates = 0
        ewma_n_cap = (2.0 - self.alpha_bias) / max(self.alpha_bias, 1e-6)
        out: dict[str, np.ndarray] = {}
        self.origin_adj_steps_ = np.asarray(batch.origin_steps, dtype=np.int64).copy()
        self.origin_adj_ = {}

        for tname in self.targets:
            raw_mat = raw_out[tname]  # (n_origins, len(horizons))
            y_now_arr = batch.lag(tname, 0)
            clip_lim = 3.0 * self.target_stds_[tname]
            bias = np.zeros(len(self.horizons), dtype=np.float64)
            m2 = np.zeros(len(self.horizons), dtype=np.float64)
            n_upd = np.zeros(len(self.horizons), dtype=np.int64)
            pending: dict[tuple[int, int], float] = {}
            lag_cache: dict[int, np.ndarray] = {0: y_now_arr}
            cal_mat = np.empty_like(raw_mat, dtype=np.float64)
            adj_mat = np.zeros((n_origins, len(self.horizons)), dtype=np.float64)

            for i in range(n_origins):
                t_now = int(unix_steps[i])
                # 1. Strictly causal update: realize ONLY previously issued forecasts with t_orig + h <= t_now
                ready = [k for k in pending if (k[0] + self.horizons[k[1]]) <= t_now]
                if ready:
                    ready.sort()
                    for rkey in ready:
                        raw_prev = pending.pop(rkey)
                        t_orig, hi = rkey
                        lag_k = t_now - (t_orig + self.horizons[hi])
                        # CausalBatch.lag strictly enforces lag_k >= 0 (never future!)
                        if lag_k not in lag_cache:
                            lag_cache[lag_k] = batch.lag(tname, lag_k)
                        y_real = float(lag_cache[lag_k][i])
                        if math.isfinite(y_real) and math.isfinite(raw_prev):
                            err = float(np.clip(y_real - raw_prev, -clip_lim, clip_lim))
                            if n_upd[hi] == 0:
                                bias[hi] = err
                                m2[hi] = err * err
                            else:
                                bias[hi] = (1.0 - self.alpha_bias) * bias[hi] + self.alpha_bias * err
                                m2[hi] = (1.0 - self.alpha_bias) * m2[hi] + self.alpha_bias * (err * err)
                            n_upd[hi] += 1
                            total_updates += 1

                # 2. Conservative 2-sigma overlap-adjusted James-Stein shrinkage:
                #    accounts for h-step overlap in horizon-h errors (N_eff = N_window / h) so
                #    already well-calibrated horizons (e.g. h=24 noisy weather shocks) do not add variance.
                for hi, h in enumerate(self.horizons):
                    rv = float(raw_mat[i, hi])
                    pending[(t_now, hi)] = rv
                    n_eff = min(float(n_upd[hi]), ewma_n_cap) / float(max(h, 1))
                    if n_eff >= self.min_eff_blocks:
                        ramp = n_eff / (n_eff + max(self.shrink_k, 0.0))
                        var_err = max(m2[hi] - bias[hi] * bias[hi], 1e-8)
                        se2 = var_err / max(n_eff, 1.0)
                        b2 = bias[hi] * bias[hi]
                        js_gate = max(0.0, (b2 - 4.0 * se2) / max(b2 + 4.0 * se2, 1e-12))
                        shrink = ramp * js_gate
                    else:
                        shrink = 0.0
                    adj_val = shrink * bias[hi]
                    adj_mat[i, hi] = adj_val
                    cal_mat[i, hi] = rv + adj_val

            self.origin_adj_[tname] = adj_mat
            # Retain final online shrunk bias summary (probes use point-in-time origin_adj_ instead)
            final_adj = np.zeros(len(self.horizons), dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                n_eff = min(float(n_upd[hi]), ewma_n_cap) / float(max(h, 1))
                if n_eff >= self.min_eff_blocks:
                    ramp = n_eff / (n_eff + max(self.shrink_k, 0.0))
                    var_err = max(m2[hi] - bias[hi] * bias[hi], 1e-8)
                    se2 = var_err / max(n_eff, 1.0)
                    b2 = bias[hi] * bias[hi]
                    js_gate = max(0.0, (b2 - 4.0 * se2) / max(b2 + 4.0 * se2, 1e-12))
                    final_adj[hi] = ramp * js_gate * bias[hi]
            self.final_adj_[tname] = final_adj
            out[tname] = cal_mat

        cal_s = round(time.monotonic() - t_cal_start, 4)
        base_meta = dict(self.base_predictor_.runtime_meta)
        cache_hit = bool(base_meta.get("chronos_raw_cache_hit", False))
        upstream_s = base_meta.get("upstream_base_inference_seconds")
        has_upstream_s = isinstance(upstream_s, (int, float)) and math.isfinite(float(upstream_s))
        est_unamortized = round(float(upstream_s) + cal_s, 4) if has_upstream_s else None
        if cache_hit:
            up_txt = f"{float(upstream_s):.2f}s" if has_upstream_s else "unknown"
            timing_note = (
                f"Reused in-process _CHRONOS_RAW_CACHE for {self.model_id} "
                f"(upstream base inference {up_txt} excluded from incremental wall_seconds)"
            )
        else:
            timing_note = f"End-to-end fresh {self.model_id} base inference + causal EWMA calibration"

        self.runtime_meta = {
            **base_meta,
            "alpha_bias": self.alpha_bias,
            "shrink_k": self.shrink_k,
            "min_eff_blocks": self.min_eff_blocks,
            "use_covariates": self.use_covariates,
            "use_future_covariates": self.use_future_covariates,
            "online_calibration_mode": "batched_frozen_base_causal_ewma",
            "runtime_mode": (
                "cached_frozen_base_causal_ewma" if cache_hit else "fresh_frozen_base_causal_ewma"
            ),
            "shrinkage_policy": "james_stein_2sigma_overlap_adjusted",
            "total_bias_updates": total_updates,
            "point_in_time_probes": True,
            "calibration_seconds": cal_s,
            "chronos_raw_cache_hit": cache_hit,
            "upstream_base_cache_reused": cache_hit,
            "upstream_base_inference_seconds": round(float(upstream_s), 4) if has_upstream_s else None,
            "estimated_unamortized_wall_seconds": est_unamortized,
            "wall_time_scope": (
                "incremental_calibration_only_cache_hit" if cache_hit else "end_to_end_base_plus_calibration"
            ),
            "timing_note": timing_note,
        }
        return out

    def predict_probe_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        """Apply exact point-in-time causal bias at each probed origin (zero end-of-stage leakage)."""
        raw_out = self.base_predictor_.predict_causal(batch)
        probe_steps = np.asarray(batch.origin_steps, dtype=np.int64)
        hist_steps = self.origin_adj_steps_
        if hist_steps.size > 0 and probe_steps.size > 0:
            idx = np.searchsorted(hist_steps, probe_steps, side="right") - 1
            valid = idx >= 0
            safe_idx = np.clip(idx, 0, hist_steps.size - 1)
        else:
            valid = np.zeros(probe_steps.size, dtype=bool)
            safe_idx = np.zeros(probe_steps.size, dtype=np.int64)

        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            hist_adj = self.origin_adj_.get(tname)
            if hist_adj is not None and hist_adj.shape[0] == hist_steps.size and hist_steps.size > 0:
                adj = np.where(valid[:, None], hist_adj[safe_idx], 0.0)
            else:
                adj = np.zeros((batch.n_origins, len(self.horizons)), dtype=np.float64)
            out[tname] = raw_out[tname] + adj
        return out


# ---------------------------------------------------------------------------
# 5. Deep RevIN Time Series & GRU Residual (Track II / R2_static, Native PyTorch)
# ---------------------------------------------------------------------------


def _build_revin_modules() -> dict[str, Any]:
    """Lazily define canonical PyTorch RevIN architectures + GRU_Residual."""
    torch = _import_torch()
    nn = torch.nn

    class RevIN(nn.Module):
        """Parameter-free Reversible Instance Normalization (affine=False for zero small-sample drift)."""

        def __init__(self, eps: float = 1e-5) -> None:
            super().__init__()
            self.eps = eps

        def normalize(self, x: Any) -> tuple[Any, Any, Any]:
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
            return (x - mean) / std, mean, std

    class MovingAvgDecomp(nn.Module):
        def __init__(self, kernel_size: int = 25) -> None:
            super().__init__()
            self.kernel_size = kernel_size
            self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

        def forward(self, x: Any) -> tuple[Any, Any]:
            pad = (self.kernel_size - 1) // 2
            front = x[:, :1, :].repeat(1, pad, 1)
            end = x[:, -1:, :].repeat(1, pad, 1)
            x_pad = torch.cat([front, x, end], dim=1)
            trend = self.avg(x_pad.transpose(1, 2)).transpose(1, 2)
            seasonal = x - trend
            return trend, seasonal

    class DLinearRevINNet(nn.Module):
        """Canonical DLinear (Zeng et al., AAAI 2023) with 1/seq_len init & anchor-residual RevIN."""

        def __init__(self, seq_len: int, n_targets: int, n_horizons: int, kernel: int = 25) -> None:
            super().__init__()
            self.revin = RevIN()
            self.decomp = MovingAvgDecomp(kernel_size=kernel)
            self.trend_heads = nn.ModuleList([nn.Linear(seq_len, n_horizons) for _ in range(n_targets)])
            self.seas_heads = nn.ModuleList([nn.Linear(seq_len, n_horizons) for _ in range(n_targets)])
            init_val = 1.0 / float(seq_len)
            for head in list(self.trend_heads) + list(self.seas_heads):
                nn.init.constant_(head.weight, init_val)
                nn.init.zeros_(head.bias)

        def forward(
            self, y_hist: Any, anchor: Any, exog_hist: Any = None, clock_hist: Any = None, fut_traj: Any = None
        ) -> Any:
            del exog_hist, clock_hist, fut_traj
            yn, _mean, std = self.revin.normalize(y_hist)
            trend, seas = self.decomp(yn)
            outs = []
            for c in range(y_hist.shape[2]):
                outs.append(self.trend_heads[c](trend[:, :, c]) + self.seas_heads[c](seas[:, :, c]))
            delta_norm = torch.stack(outs, dim=-1)
            return anchor + std * delta_norm

    class DLinearRevINExogNet(nn.Module):
        """Regularized DLinear + past-exog summary + horizon-aligned known-future control/NWP fusion head."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_horizons: int,
            n_fut: int = 0,
            max_h: int = 24,
            kernel: int = 25,
            *,
            n_exog: int = 0,
            n_clock: int = 0,
            horizons: Sequence[int] | None = None,
            horizon_is_seasonal: Sequence[bool] | None = None,
            step_is_seasonal: Sequence[bool] | None = None,
            target_scales: Sequence[float] | None = None,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.seq_len = int(seq_len)
            self.n_targets = int(n_targets)
            self.n_horizons = int(n_horizons)
            self.n_exog = int(n_exog)
            self.n_clock = int(n_clock)
            self.n_fut = int(n_fut)
            self.max_h = int(max_h)
            if horizons is not None:
                h_tuple = tuple(int(h) for h in horizons)
            elif self.n_horizons == 1:
                h_tuple = (self.max_h,)
            else:
                h_tuple = tuple(min(self.max_h, i + 1) for i in range(self.n_horizons))
            if len(h_tuple) != self.n_horizons:
                raise ValueError(f"len(horizons)={len(h_tuple)} != n_horizons={self.n_horizons}")
            self.horizons: tuple[int, ...] = h_tuple
            self.horizon_is_seasonal: tuple[bool, ...] = (
                tuple(bool(x) for x in horizon_is_seasonal)
                if horizon_is_seasonal is not None
                else tuple(False for _ in range(self.n_horizons))
            )
            self.step_is_seasonal: tuple[bool, ...] = (
                tuple(bool(x) for x in step_is_seasonal)
                if step_is_seasonal is not None
                else tuple(False for _ in range(self.max_h))
            )

            self.revin_y = RevIN()
            self.revin_e = RevIN()
            self.decomp = MovingAvgDecomp(kernel_size=kernel)
            self.drop = nn.Dropout(dropout)

            # Fit-only target-scale buffer keeps exogenous/future responses well-conditioned
            # instead of multiplying them by volatile per-window RevIN std.
            if target_scales is not None and len(target_scales) == self.n_targets:
                ts = torch.tensor(
                    [max(float(s), 1e-4) for s in target_scales], dtype=torch.float32
                ).view(1, 1, self.n_targets)
                self.register_buffer("target_scale", ts)
                self._has_target_scale = True
            else:
                self.register_buffer("target_scale", torch.ones(1, 1, self.n_targets, dtype=torch.float32))
                self._has_target_scale = False

            self.trend_heads = nn.ModuleList(
                [nn.Linear(self.seq_len, self.n_horizons) for _ in range(self.n_targets)]
            )
            self.seas_heads = nn.ModuleList(
                [nn.Linear(self.seq_len, self.n_horizons) for _ in range(self.n_targets)]
            )
            init_std = 1e-3 / math.sqrt(max(self.seq_len, 1))
            for head in list(self.trend_heads) + list(self.seas_heads):
                nn.init.normal_(head.weight, mean=0.0, std=init_std)
                nn.init.zeros_(head.bias)

            # Compact, strictly causal past-exogenous + clock summary branch:
            # per exog channel -> [latest, 6h delta, 24h delta] + latest clock harmonics.
            self.exog_feat_dim = 3 * self.n_exog + self.n_clock
            if self.exog_feat_dim > 0:
                self.exog_heads = nn.ModuleList(
                    [nn.Linear(self.exog_feat_dim, self.n_horizons) for _ in range(self.n_targets)]
                )
                for eh in self.exog_heads:
                    nn.init.zeros_(eh.weight)
                    nn.init.zeros_(eh.bias)
            else:
                self.exog_heads = nn.ModuleList()

            # Horizon-aligned known-future fusion head: per (target, horizon) consumes
            # [f_end(t+h), f_window_mean(1..h) - f_end(t+h)] (2 * n_fut compact features)
            # instead of an unregularized flattened (max_h * n_fut) projection.
            if self.n_fut > 0:
                self.fut_heads = nn.ModuleList(
                    [
                        nn.ModuleList([nn.Linear(2 * self.n_fut, 1) for _ in range(self.n_horizons)])
                        for _ in range(self.n_targets)
                    ]
                )
                for tgt_heads in self.fut_heads:
                    for fh in tgt_heads:
                        nn.init.zeros_(fh.weight)
                        nn.init.zeros_(fh.bias)
            else:
                self.fut_heads = nn.ModuleList()

        def _extract_exog_summary(
            self, exog_hist: Any, clock_hist: Any, *, batch_size: int, device: Any
        ) -> Any:
            parts: list[Any] = []
            if self.n_exog > 0:
                if exog_hist is not None and exog_hist.shape[2] > 0:
                    en, _, _ = self.revin_e.normalize(exog_hist)
                    en = 6.0 * torch.tanh(en / 6.0)
                    seq_l = int(en.shape[1])
                    e_now = en[:, -1, :]
                    e_d6 = e_now - en[:, -min(6, seq_l) :, :].mean(dim=1)
                    e_d24 = e_now - en[:, -min(24, seq_l) :, :].mean(dim=1)
                    parts.extend([e_now, e_d6, e_d24])
                else:
                    parts.append(torch.zeros((batch_size, 3 * self.n_exog), dtype=torch.float32, device=device))
            if self.n_clock > 0:
                if clock_hist is not None and clock_hist.shape[2] > 0:
                    parts.append(clock_hist[:, -1, :])
                else:
                    parts.append(torch.zeros((batch_size, self.n_clock), dtype=torch.float32, device=device))
            if not parts:
                return None
            return torch.cat(parts, dim=-1)

        def _horizon_future_features(self, fut_traj: Any, hi: int) -> Any:
            h = max(1, min(int(self.horizons[hi]), int(fut_traj.shape[1])))
            f_end = fut_traj[:, h - 1, :]
            if h == 1:
                f_ramp = torch.zeros_like(f_end)
            else:
                is_seas = hi < len(self.horizon_is_seasonal) and self.horizon_is_seasonal[hi]
                if is_seas and len(self.step_is_seasonal) >= h:
                    sel = [j for j in range(h) if self.step_is_seasonal[j]]
                    f_mean = fut_traj[:, sel, :].mean(dim=1) if sel else fut_traj[:, :h, :].mean(dim=1)
                else:
                    f_mean = fut_traj[:, :h, :].mean(dim=1)
                f_ramp = f_mean - f_end
            feat = torch.cat([f_end, f_ramp], dim=-1)
            return 6.0 * torch.tanh(feat / 6.0)

        def forward(
            self, y_hist: Any, anchor: Any, exog_hist: Any = None, clock_hist: Any = None, fut_traj: Any = None
        ) -> Any:
            b = int(y_hist.shape[0])
            yn, _mean, std = self.revin_y.normalize(y_hist)
            trend, seas = self.decomp(yn)
            trend_d = self.drop(trend)
            seas_d = self.drop(seas)

            endo_outs = []
            for c in range(self.n_targets):
                endo_outs.append(self.trend_heads[c](trend_d[:, :, c]) + self.seas_heads[c](seas_d[:, :, c]))
            delta_endo = torch.stack(endo_outs, dim=-1)

            if self._has_target_scale:
                endo_scale = torch.minimum(torch.clamp(std, min=1e-3), 3.0 * self.target_scale)
                ext_scale = self.target_scale
            else:
                endo_scale = std
                ext_scale = std

            delta_ext = torch.zeros_like(delta_endo)
            if self.exog_feat_dim > 0 and len(self.exog_heads) == self.n_targets:
                exog_feat = self._extract_exog_summary(
                    exog_hist, clock_hist, batch_size=b, device=y_hist.device
                )
                if exog_feat is not None:
                    exog_feat = self.drop(exog_feat)
                    exog_outs = [self.exog_heads[c](exog_feat) for c in range(self.n_targets)]
                    delta_ext = delta_ext + torch.stack(exog_outs, dim=-1)

            if (
                self.n_fut > 0
                and fut_traj is not None
                and fut_traj.shape[2] > 0
                and len(self.fut_heads) == self.n_targets
            ):
                fut_feats = [self.drop(self._horizon_future_features(fut_traj, hi)) for hi in range(self.n_horizons)]
                fut_outs = []
                for c in range(self.n_targets):
                    h_cols = [self.fut_heads[c][hi](fut_feats[hi]) for hi in range(self.n_horizons)]
                    fut_outs.append(torch.cat(h_cols, dim=1))
                delta_ext = delta_ext + torch.stack(fut_outs, dim=-1)

            return anchor + endo_scale * delta_endo + ext_scale * delta_ext

    class PatchTSTRevINNet(nn.Module):
        """Canonical Channel-Independent PatchTST (Nie et al., ICLR 2023) with end-replication padding."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_horizons: int,
            patch_len: int = 12,
            stride: int = 6,
            d_model: int = 32,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.patch_len = patch_len
            self.stride = stride
            self.pad_end = nn.ReplicationPad1d((0, stride))
            self.n_patches = (seq_len + stride - patch_len) // stride + 1
            self.revin = RevIN()
            self.patch_proj = nn.Linear(patch_len, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(self.n_patches * d_model, n_horizons)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head.bias)

        def forward(
            self, y_hist: Any, anchor: Any, exog_hist: Any = None, clock_hist: Any = None, fut_traj: Any = None
        ) -> Any:
            del exog_hist, clock_hist, fut_traj
            b, _l, c = y_hist.shape
            yn, _mean, std = self.revin.normalize(y_hist)
            xc = self.pad_end(yn.transpose(1, 2)).reshape(b * c, -1)
            patches = xc.unfold(dimension=1, size=self.patch_len, step=self.stride)
            tok = self.drop(self.patch_proj(patches) + self.pos_emb)
            h = self.norm(self.encoder(tok))
            delta_norm = self.head(h.reshape(b * c, -1)).reshape(b, c, -1).transpose(1, 2)
            return anchor + std * delta_norm

    class iTransformerRevINNet(nn.Module):
        """Canonical Inverted Transformer (Liu et al., ICLR 2024): permutation-equivariant + all-variate RevIN."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_exog: int,
            n_clock: int,
            n_horizons: int,
            d_model: int = 32,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            del n_exog, n_clock
            self.n_targets = n_targets
            self.revin_y = RevIN()
            self.revin_e = RevIN()
            self.var_embed = nn.Linear(seq_len, d_model)
            self.drop = nn.Dropout(dropout)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, n_horizons)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head.bias)

        def forward(
            self, y_hist: Any, anchor: Any, exog_hist: Any = None, clock_hist: Any = None, fut_traj: Any = None
        ) -> Any:
            del fut_traj
            yn, _mean, std = self.revin_y.normalize(y_hist)
            parts = [yn]
            if exog_hist is not None and exog_hist.shape[2] > 0:
                en, _, _ = self.revin_e.normalize(exog_hist)
                parts.append(en)
            if clock_hist is not None and clock_hist.shape[2] > 0:
                parts.append(clock_hist)
            all_v = torch.cat(parts, dim=2)
            tok = self.drop(self.var_embed(all_v.transpose(1, 2)))
            h = self.norm(self.encoder(tok))
            tgt_h = h[:, : self.n_targets, :]
            delta_norm = self.head(tgt_h).transpose(1, 2)
            return anchor + std * delta_norm

    class TimeXerBlock(nn.Module):
        def __init__(self, d_model: int, nhead: int, dropout: float = 0.2) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )
            self.drop = nn.Dropout(dropout)

        def forward(self, endo: Any, exo: Any) -> Any:
            x_n = self.norm1(endo)
            sa, _ = self.self_attn(x_n, x_n, x_n, need_weights=False)
            endo = endo + self.drop(sa)
            glb = endo[:, -1:, :]
            kv = self.norm_kv(exo)
            ca, _ = self.cross_attn(self.norm_q(glb), kv, kv, need_weights=False)
            endo = torch.cat([endo[:, :-1, :], glb + self.drop(ca)], dim=1)
            endo = endo + self.ffn(self.norm2(endo))
            return endo

    class TimeXerRevINNet(nn.Module):
        """Canonical TimeXer (Wang et al., NeurIPS 2024) with learnable variable-identity & modality embeddings."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_exog: int,
            n_clock: int,
            n_horizons: int,
            n_fut: int = 0,
            max_h: int = 24,
            patch_len: int = 12,
            stride: int = 6,
            d_model: int = 32,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.2,
            *,
            target_scales: Sequence[float] | None = None,
        ) -> None:
            super().__init__()
            self.n_targets = int(n_targets)
            self.n_exog = int(n_exog)
            self.n_clock = int(n_clock)
            self.n_fut = int(n_fut)
            self.n_horizons = int(n_horizons)
            self.max_h = int(max_h)
            self.patch_len = int(patch_len)
            self.stride = int(stride)
            self.d_model = int(d_model)
            self.pad_end = nn.ReplicationPad1d((0, self.stride))
            self.n_patches = (int(seq_len) + self.stride - self.patch_len) // self.stride + 1
            self.revin_y = RevIN()
            self.revin_e = RevIN()

            if target_scales is not None and len(target_scales) == self.n_targets:
                ts = torch.tensor(
                    [max(float(s), 1e-4) for s in target_scales], dtype=torch.float32
                ).view(1, 1, self.n_targets)
                self.register_buffer("target_scale", ts)
                self._has_target_scale = True
            else:
                self.register_buffer("target_scale", torch.ones(1, 1, self.n_targets, dtype=torch.float32))
                self._has_target_scale = False

            emb_std = 1.0 / math.sqrt(float(self.d_model))
            self.patch_proj = nn.Linear(self.patch_len, self.d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, self.d_model) * 0.02)
            self.glb_tokens = nn.Parameter(torch.randn(self.n_targets, 1, 1, self.d_model) * emb_std)

            # Learnable variable-identity embeddings per semantic variate group + past/future modality embeddings.
            # Ensures cross-attention cleanly distinguishes every actuator and exogenous channel.
            self.target_var_emb = nn.Parameter(torch.randn(1, self.n_targets, self.d_model) * emb_std)
            self.exog_var_emb = (
                nn.Parameter(torch.randn(1, self.n_exog, self.d_model) * emb_std) if self.n_exog > 0 else None
            )
            self.clock_var_emb = (
                nn.Parameter(torch.randn(1, self.n_clock, self.d_model) * emb_std) if self.n_clock > 0 else None
            )
            self.fut_var_emb = (
                nn.Parameter(torch.randn(1, self.n_fut, self.d_model) * emb_std) if self.n_fut > 0 else None
            )
            self.modality_emb = nn.Parameter(torch.randn(2, 1, 1, self.d_model) * emb_std)

            self.exo_proj = nn.Linear(int(seq_len), self.d_model)
            if self.n_fut > 0:
                # Zero-bias value projection: routine days (delta == 0) emit zero future residual,
                # while fut_var_emb + modality_emb[1] carry distinct channel identities into keys.
                self.fut_proj = nn.Linear(self.max_h, self.d_model, bias=False)
                self.fut_horizon_q = nn.Parameter(
                    torch.randn(self.n_targets, self.n_horizons, self.d_model) * emb_std
                )
                self.fut_norm_q = nn.LayerNorm(self.d_model)
                self.fut_norm_k = nn.LayerNorm(self.d_model)
                self.fut_cross_attn = nn.MultiheadAttention(
                    self.d_model, nhead, dropout=dropout, bias=False, batch_first=True
                )
                self.fut_out_heads = nn.ModuleList(
                    [nn.Linear(self.d_model, 1, bias=False) for _ in range(self.n_targets)]
                )
                for fh in self.fut_out_heads:
                    nn.init.normal_(fh.weight, mean=0.0, std=1e-3)
            else:
                self.fut_proj = None
                self.fut_horizon_q = None
                self.fut_norm_q = None
                self.fut_norm_k = None
                self.fut_cross_attn = None
                self.fut_out_heads = nn.ModuleList()

            self.drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([TimeXerBlock(self.d_model, nhead, dropout) for _ in range(num_layers)])
            self.norm = nn.LayerNorm(self.d_model)
            self.heads = nn.ModuleList(
                [nn.Linear((self.n_patches + 1) * self.d_model, self.n_horizons) for _ in range(self.n_targets)]
            )
            for head in self.heads:
                nn.init.normal_(head.weight, mean=0.0, std=0.01)
                nn.init.zeros_(head.bias)

        def forward(
            self, y_hist: Any, anchor: Any, exog_hist: Any = None, clock_hist: Any = None, fut_traj: Any = None
        ) -> Any:
            b = int(y_hist.shape[0])
            yn, _mean, std = self.revin_y.normalize(y_hist)

            aux_toks: list[Any] = []
            if exog_hist is not None and exog_hist.shape[2] > 0:
                en, _, _ = self.revin_e.normalize(exog_hist)
                en_tok = self.exo_proj(en.transpose(1, 2))
                if self.exog_var_emb is not None:
                    en_tok = en_tok + self.exog_var_emb[:, : en.shape[2], :]
                aux_toks.append(en_tok + self.modality_emb[0])
            if clock_hist is not None and clock_hist.shape[2] > 0:
                ck_tok = self.exo_proj(clock_hist.transpose(1, 2))
                if self.clock_var_emb is not None:
                    ck_tok = ck_tok + self.clock_var_emb[:, : clock_hist.shape[2], :]
                aux_toks.append(ck_tok + self.modality_emb[0])
            aux_tok_bank = torch.cat(aux_toks, dim=1) if aux_toks else None

            fut_val: Any = None
            fut_tok: Any = None
            fut_key: Any = None
            if self.fut_proj is not None and fut_traj is not None and fut_traj.shape[2] > 0:
                fut_c = 6.0 * torch.tanh(fut_traj / 6.0)
                fut_val = self.fut_proj(fut_c.transpose(1, 2))
                fut_id = self.fut_var_emb[:, : fut_c.shape[2], :] if self.fut_var_emb is not None else 0.0
                fut_tok_raw = fut_val + fut_id + self.modality_emb[1]
                fut_tok = self.drop(fut_tok_raw)
                assert self.fut_norm_k is not None
                fut_key = self.fut_norm_k(fut_tok_raw)

            endo_outs: list[Any] = []
            fut_outs: list[Any] = []
            for c in range(self.n_targets):
                other_idx = [j for j in range(self.n_targets) if j != c]
                past_toks: list[Any] = []
                if other_idx:
                    ot_tok = (
                        self.exo_proj(yn[:, :, other_idx].transpose(1, 2))
                        + self.target_var_emb[:, other_idx, :]
                        + self.modality_emb[0]
                    )
                    past_toks.append(ot_tok)
                if aux_tok_bank is not None:
                    past_toks.append(aux_tok_bank)
                if past_toks:
                    exo_tok = self.drop(torch.cat(past_toks, dim=1))
                else:
                    exo_tok = self.drop(
                        self.exo_proj(yn.transpose(1, 2)) + self.target_var_emb + self.modality_emb[0]
                    )
                kv_tok = torch.cat([exo_tok, fut_tok], dim=1) if fut_tok is not None else exo_tok

                yc_pad = self.pad_end(yn[:, :, c : c + 1].transpose(1, 2)).squeeze(1)
                patches = yc_pad.unfold(dimension=1, size=self.patch_len, step=self.stride)
                p_tok = self.drop(self.patch_proj(patches) + self.pos_emb)
                glb = self.glb_tokens[c].expand(b, -1, -1)
                endo = torch.cat([p_tok, glb], dim=1)
                for blk in self.blocks:
                    endo = blk(endo, kv_tok)
                endo = self.norm(endo)
                endo_outs.append(self.heads[c](endo.reshape(b, -1)))

                if (
                    fut_val is not None
                    and fut_key is not None
                    and self.fut_cross_attn is not None
                    and self.fut_horizon_q is not None
                    and self.fut_norm_q is not None
                ):
                    glb_out = endo[:, -1:, :]
                    q_fut = self.fut_norm_q(glb_out + self.fut_horizon_q[c].unsqueeze(0))
                    fut_ctx, _ = self.fut_cross_attn(q_fut, fut_key, self.drop(fut_val), need_weights=False)
                    fut_outs.append(self.fut_out_heads[c](fut_ctx).squeeze(-1))

            delta_endo = torch.stack(endo_outs, dim=-1)
            if self._has_target_scale:
                endo_scale = torch.minimum(torch.clamp(std, min=1e-3), 3.0 * self.target_scale)
                ext_scale = self.target_scale
            else:
                endo_scale = std
                ext_scale = std

            pred = anchor + endo_scale * delta_endo
            if fut_outs:
                delta_fut = torch.stack(fut_outs, dim=-1)
                pred = pred + ext_scale * delta_fut
            return pred

    class GRUResidualNet(nn.Module):
        """Compact 2-layer GRU predicting anchor-relative residuals over RevIN-normalized inputs."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_exog: int,
            n_clock: int,
            n_horizons: int,
            hidden_size: int = 64,
            num_layers: int = 2,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            del seq_len
            self.n_targets = n_targets
            self.n_horizons = n_horizons
            self.revin_y = RevIN()
            self.revin_e = RevIN()
            in_dim = n_targets + n_exog + n_clock
            self.gru = nn.GRU(
                input_size=in_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(hidden_size + in_dim)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden_size + in_dim, n_horizons * n_targets)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.head.bias)

        def forward(
            self, y_hist: Any, anchor: Any, exog_hist: Any = None, clock_hist: Any = None, fut_traj: Any = None
        ) -> Any:
            del fut_traj
            b = y_hist.shape[0]
            yn, _mean, std = self.revin_y.normalize(y_hist)
            parts = [yn]
            if exog_hist is not None and exog_hist.shape[2] > 0:
                en, _, _ = self.revin_e.normalize(exog_hist)
                parts.append(en)
            if clock_hist is not None and clock_hist.shape[2] > 0:
                parts.append(clock_hist)
            x_seq = torch.cat(parts, dim=2)
            out_seq, _ = self.gru(x_seq)
            feat = self.drop(self.norm(torch.cat([out_seq[:, -1, :], x_seq[:, -1, :]], dim=-1)))
            delta_norm = self.head(feat).reshape(b, self.n_horizons, self.n_targets)
            return anchor + std * delta_norm

    return {
        "DLinear_RevIN": DLinearRevINNet,
        "DLinear_RevIN_Exog": DLinearRevINExogNet,
        "PatchTST_RevIN": PatchTSTRevINNet,
        "iTransformer_RevIN": iTransformerRevINNet,
        "TimeXer_RevIN": TimeXerRevINNet,
        "TimeXer_RevIN_Future": TimeXerRevINNet,
        "GRU_Residual": GRUResidualNet,
    }


class DeepRevINTimeSeriesPredictor:
    """Per-episode ``R2_static`` PyTorch RevIN/GRU predictor with baseline-RMSE loss, optional known-future & full-fit refit."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        arch: str,
        lookback: int = 96,
        device: str = "cuda",
        batch_size: int = 32,
        max_epochs: int = 80,
        patience: int = 12,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        seed: int = 0,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.arch = arch
        self.lookback = int(lookback)
        self.device = device
        self.batch_size = max(8, int(batch_size))
        self.max_epochs = max(5, int(max_epochs))
        self.patience = int(patience)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.uses_known_future = arch in ("DLinear_RevIN_Exog", "TimeXer_RevIN_Future")
        self.uses_exog = arch in (
            "DLinear_RevIN_Exog",
            "TimeXer_RevIN",
            "TimeXer_RevIN_Future",
            "iTransformer_RevIN",
            "GRU_Residual",
        )
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})

        self.live_exog_: list[str] = []
        self.exog_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.known_future_cols_: list[str] = []
        self.fut_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: np.ndarray | None = None
        self.target_scales_: np.ndarray | None = None
        self.model_: Any = None
        self.runtime_meta: dict[str, Any] = {}

    def _compute_fit_stats(
        self,
        sub_df: pd.DataFrame,
        live_exog: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
        medians = []
        scales = []
        for tname in self.targets:
            vals = sub_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            medians.append(float(np.median(fin)) if fin.size else 0.0)
            sd = float(np.std(fin)) if fin.size >= 2 else 1.0
            scales.append(max(sd, 1e-3))
        exog_stats = _fit_exog_stats(sub_df, live_exog) if (self.uses_exog and live_exog) else None
        return np.asarray(medians, dtype=np.float64), np.asarray(scales, dtype=np.float64), exog_stats

    def _build_tensors(
        self,
        src: CausalBatch | _FitCausalSource,
        target_medians: np.ndarray,
        live_exog: Sequence[str],
        exog_stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        known_future_cols: Sequence[str] = (),
        fut_stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lb = self.lookback
        y_raw = src.window_matrix(self.targets, lookback=lb)
        y_win = np.empty_like(y_raw, dtype=np.float32)
        for ti in range(len(self.targets)):
            y_win[:, :, ti] = _causal_impute_2d_windows(y_raw[:, :, ti], float(target_medians[ti])).astype(np.float32)

        anchor = _compute_spec_baseline_anchor(src, self.targets, self.horizons, self.spec, target_medians).astype(
            np.float32
        )

        if (
            self.uses_known_future
            and known_future_cols
            and fut_stats is not None
            and getattr(src, "has_known_future", False)
        ):
            season = max(0, int(self.spec.get("season_steps", 24)))
            past_lb = max(lb, season)
            kf_past, kf_fut = _extract_past_and_future_series(
                src,
                past_lb,
                self.max_h,
                known_future_cols,
                self.future_pairings,
                fut_stats,
                standardize=True,
            )
            fut_win = _compute_anchor_aligned_future_deltas(
                kf_past,
                kf_fut,
                spec=self.spec,
                targets=self.targets,
                horizons=self.horizons,
            )
        else:
            fut_win = np.zeros((src.n_origins, self.max_h, 0), dtype=np.float32)

        if not self.uses_exog:
            empty = np.zeros((src.n_origins, lb, 0), dtype=np.float32)
            return y_win, anchor, empty, empty, fut_win

        unix_steps = _src_unix_steps(src)
        offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        clock_win = _clock_harmonics_for_steps(unix_steps[:, None] - offsets[None, :]).astype(np.float32)

        if live_exog and exog_stats is not None:
            raw_exog = src.window_matrix(live_exog, lookback=lb)
            exog_win = _apply_exog_transform(
                raw_exog, *exog_stats, preserve_nan=False, standardize=False
            ).astype(np.float32)
        else:
            exog_win = np.zeros((src.n_origins, lb, 0), dtype=np.float32)
        return y_win, anchor, exog_win, clock_win, fut_win

    def _make_model(
        self,
        n_exog: int,
        n_clock: int,
        n_fut: int = 0,
        target_scales: Sequence[float] | None = None,
    ) -> Any:
        nets = _build_revin_modules()
        cls = nets[self.arch]
        n_targets = len(self.targets)
        n_horizons = len(self.horizons)
        if self.arch in ("DLinear_RevIN", "PatchTST_RevIN"):
            return cls(self.lookback, n_targets, n_horizons)
        if self.arch == "DLinear_RevIN_Exog":
            _season, h_is_seas, s_is_seas = _horizon_baseline_flags(self.spec, self.targets, self.horizons)
            return cls(
                self.lookback,
                n_targets,
                n_horizons,
                n_fut=n_fut,
                max_h=self.max_h,
                n_exog=n_exog,
                n_clock=n_clock,
                horizons=self.horizons,
                horizon_is_seasonal=h_is_seas,
                step_is_seasonal=s_is_seas,
                target_scales=target_scales,
            )
        if self.arch == "TimeXer_RevIN_Future":
            return cls(
                self.lookback,
                n_targets,
                n_exog,
                n_clock,
                n_horizons,
                n_fut=n_fut,
                max_h=self.max_h,
                target_scales=target_scales,
            )
        if self.arch == "TimeXer_RevIN":
            return cls(
                self.lookback,
                n_targets,
                n_exog,
                n_clock,
                n_horizons,
                target_scales=target_scales,
            )
        return cls(self.lookback, n_targets, n_exog, n_clock, n_horizons)

    def _build_optimizer(self, model: Any) -> Any:
        torch = _import_torch()
        base_wd = self.weight_decay
        if self.arch == "DLinear_RevIN_Exog":
            base_wd = max(base_wd, 5e-2)
        elif self.arch == "TimeXer_RevIN_Future":
            base_wd = max(base_wd, 2e-2)
        decay_params: list[Any] = []
        emb_params: list[Any] = []
        no_decay_params: list[Any] = []
        emb_tokens = ("var_emb", "pos_emb", "glb_tokens", "modality_emb", "horizon_q")
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if any(tok in name for tok in emb_tokens):
                emb_params.append(param)
            elif param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": base_wd})
        if emb_params:
            groups.append({"params": emb_params, "weight_decay": min(base_wd, 1e-3)})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=self.lr)

    def _cell_base_rmse(self, anchor: np.ndarray, y_fut: np.ndarray, target_scales: np.ndarray) -> np.ndarray:
        err2 = (anchor.astype(np.float64) - y_fut.astype(np.float64)) ** 2
        rmse = np.sqrt(np.mean(err2, axis=0))
        floor = np.maximum(1e-3 * target_scales[None, :], 1e-4)
        return np.maximum(rmse, floor).astype(np.float32)

    def _train_model(
        self,
        tr_y: np.ndarray,
        tr_anc: np.ndarray,
        tr_e: np.ndarray,
        tr_c: np.ndarray,
        tr_f: np.ndarray,
        tr_lbl: np.ndarray,
        cell_rmse: np.ndarray,
        *,
        va_bundle: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        epochs: int,
        seed: int,
        target_scales: Sequence[float] | None = None,
    ) -> tuple[Any, int]:
        torch = _import_torch()
        set_global_seed(seed)
        n_tr = int(tr_y.shape[0])
        model = self._make_model(
            int(tr_e.shape[2]),
            int(tr_c.shape[2]),
            int(tr_f.shape[2]),
            target_scales=target_scales,
        ).to(self.device)
        rmse_t = torch.tensor(cell_rmse, dtype=torch.float32, device=self.device).unsqueeze(0)
        optimizer = self._build_optimizer(model)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

        t_tr_y = torch.from_numpy(tr_y)
        t_tr_a = torch.from_numpy(tr_anc)
        t_tr_e = torch.from_numpy(tr_e)
        t_tr_c = torch.from_numpy(tr_c)
        t_tr_f = torch.from_numpy(tr_f)
        t_tr_l = torch.from_numpy(tr_lbl)

        if va_bundle is not None:
            t_va_y = torch.from_numpy(va_bundle[0]).to(self.device)
            t_va_a = torch.from_numpy(va_bundle[1]).to(self.device)
            t_va_e = torch.from_numpy(va_bundle[2]).to(self.device)
            t_va_c = torch.from_numpy(va_bundle[3]).to(self.device)
            t_va_f = torch.from_numpy(va_bundle[4]).to(self.device)
            t_va_l = torch.from_numpy(va_bundle[5]).to(self.device)

        rng = np.random.default_rng(seed)
        best_val = float("inf")
        best_epoch = 1 if va_bundle is not None else epochs
        best_state: dict[str, Any] | None = None
        stale = 0
        bs = max(8, min(self.batch_size, n_tr))

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                by = t_tr_y[idx].to(self.device)
                ba = t_tr_a[idx].to(self.device)
                be = t_tr_e[idx].to(self.device)
                bc = t_tr_c[idx].to(self.device)
                bf = t_tr_f[idx].to(self.device)
                bl = t_tr_l[idx].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                pred = model(by, ba, be, bc, bf)
                loss = torch.mean(((pred - bl) / rmse_t) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if va_bundle is not None:
                model.eval()
                with torch.no_grad():
                    vpred = model(t_va_y, t_va_a, t_va_e, t_va_c, t_va_f)
                    vloss = float(torch.mean(((vpred - t_va_l) / rmse_t) ** 2).item())
                if math.isfinite(vloss) and vloss < best_val - 1e-6:
                    best_val = vloss
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if va_bundle is not None and best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model, best_epoch

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        _release_model_cache(device=self.device)
        set_global_seed(self.seed)

        self.known_future_cols_ = (
            select_live_future_columns(self.spec, future) if (self.uses_known_future and future) else []
        )
        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        min_start = min(self.lookback, max(0, n_fit - 1))
        origin_idx = np.arange(min_start, n_fit, dtype=np.int64)
        src = _FitCausalSource(
            fit_df,
            origin_idx,
            future_dict=future if self.known_future_cols_ else None,
            future_pairings=self.future_pairings,
        )

        y_fut_all = np.full((src.n_origins, len(self.horizons), len(self.targets)), np.nan, dtype=np.float64)
        for ti, tname in enumerate(self.targets):
            col_vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            for hi, h in enumerate(self.horizons):
                y_fut_all[:, hi, ti] = _lookup_future_fit_labels(fit_steps, col_vals, src.origin_steps, h)

        valid = np.all(np.isfinite(y_fut_all), axis=(1, 2))
        valid_pos = np.flatnonzero(valid)
        valid_steps = src.origin_steps[valid]

        all_live_exog = filter_live_exog_columns(fit_df, self.targets) if self.uses_exog else []
        if valid_pos.size < 32:
            self.live_exog_ = _select_top_exog_by_fit_corr(fit_df, all_live_exog, self.targets, max_exog=8)
            self.target_medians_, self.target_scales_, self.exog_stats_ = self._compute_fit_stats(
                fit_df, self.live_exog_
            )
            self.fut_stats_ = (
                _fit_future_stats(fit_df, future, self.known_future_cols_, self.future_pairings)
                if self.known_future_cols_
                else None
            )
            self.model_ = None
            return

        max_h = max(self.horizons)
        split = temporal_train_val_split(valid_steps, horizon=max_h, val_fraction=0.18, embargo_hours=24)
        if split is not None:
            tr_idx, va_idx = split
            tr_cutoff_step = int(valid_steps[tr_idx[-1]]) + max_h
            tr_mask = fit_steps <= tr_cutoff_step
            tr_df = fit_df.loc[tr_mask]
            tr_live = filter_live_exog_columns(tr_df, self.targets) if self.uses_exog else []
            tr_exog = _select_top_exog_by_fit_corr(tr_df, tr_live, self.targets, max_exog=8)
            tr_meds, tr_scales, tr_exog_stats = self._compute_fit_stats(tr_df, tr_exog)
            tr_fut_dict = (
                {
                    c: np.asarray(future[c], dtype=np.float64)[tr_mask]
                    for c in self.known_future_cols_
                    if future and c in future
                }
                if self.known_future_cols_
                else None
            )
            tr_fut_stats = (
                _fit_future_stats(tr_df, tr_fut_dict, self.known_future_cols_, self.future_pairings)
                if self.known_future_cols_
                else None
            )

            y_all_p, anc_all_p, e_all_p, c_all_p, f_all_p = self._build_tensors(
                src, tr_meds, tr_exog, tr_exog_stats, self.known_future_cols_, tr_fut_stats
            )
            y_v, anc_v, e_v, c_v, f_v = (
                y_all_p[valid],
                anc_all_p[valid],
                e_all_p[valid],
                c_all_p[valid],
                f_all_p[valid],
            )
            lbl_v = y_fut_all[valid].astype(np.float32)

            cell_rmse_tr = self._cell_base_rmse(anc_v[tr_idx], lbl_v[tr_idx], tr_scales)
            probe_model, best_epoch = self._train_model(
                y_v[tr_idx],
                anc_v[tr_idx],
                e_v[tr_idx],
                c_v[tr_idx],
                f_v[tr_idx],
                lbl_v[tr_idx],
                cell_rmse_tr,
                va_bundle=(y_v[va_idx], anc_v[va_idx], e_v[va_idx], c_v[va_idx], f_v[va_idx], lbl_v[va_idx]),
                epochs=self.max_epochs,
                seed=self.seed,
                target_scales=tr_scales,
            )
            tr_frac = float(tr_idx.size) / float(max(valid_pos.size, 1))
            del probe_model
            _clear_device_cache(self.device)
        else:
            best_epoch = min(20, self.max_epochs)
            tr_frac = 1.0

        self.live_exog_ = _select_top_exog_by_fit_corr(fit_df, all_live_exog, self.targets, max_exog=8)
        self.target_medians_, self.target_scales_, self.exog_stats_ = self._compute_fit_stats(
            fit_df, self.live_exog_
        )
        self.fut_stats_ = (
            _fit_future_stats(fit_df, future, self.known_future_cols_, self.future_pairings)
            if self.known_future_cols_
            else None
        )
        y_full, anc_full, e_full, c_full, f_full = self._build_tensors(
            src,
            self.target_medians_,
            self.live_exog_,
            self.exog_stats_,
            self.known_future_cols_,
            self.fut_stats_,
        )
        y_v, anc_v, e_v, c_v, f_v = y_full[valid], anc_full[valid], e_full[valid], c_full[valid], f_full[valid]
        lbl_v = y_fut_all[valid].astype(np.float32)
        cell_rmse_full = self._cell_base_rmse(anc_v, lbl_v, self.target_scales_)
        refit_cap = min(self.max_epochs, 40)
        scaled_epoch = round(float(best_epoch) * tr_frac)
        refit_epochs = max(2, min(refit_cap, scaled_epoch))

        self.model_, _ = self._train_model(
            y_v,
            anc_v,
            e_v,
            c_v,
            f_v,
            lbl_v,
            cell_rmse_full,
            va_bundle=None,
            epochs=refit_epochs,
            seed=self.seed + 1000,
            target_scales=self.target_scales_,
        )
        self.runtime_meta = {
            "mean_best_epoch": int(best_epoch),
            "refit_epochs": int(refit_epochs),
            "refit_epoch_cap": int(refit_cap),
            "n_exog_used": len(self.live_exog_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "anchor_aligned_future": bool(self.known_future_cols_),
            "autocast_dtype": select_autocast_dtype(self.device),
            "full_fit_refit": True,
        }

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        torch = _import_torch()
        assert self.target_medians_ is not None
        y_win, anc_win, exog_win, clock_win, fut_win = self._build_tensors(
            batch,
            self.target_medians_,
            self.live_exog_,
            self.exog_stats_,
            self.known_future_cols_,
            self.fut_stats_,
        )
        n_origins = batch.n_origins

        if self.model_ is None:
            return {tname: anc_win[:, :, ti].astype(np.float64) for ti, tname in enumerate(self.targets)}

        indices = list(range(n_origins))

        def _run_chunk(chunk_idx: Sequence[int], _bs: int) -> np.ndarray:
            idx_l = list(chunk_idx)
            by = torch.from_numpy(y_win[idx_l]).to(self.device)
            ba = torch.from_numpy(anc_win[idx_l]).to(self.device)
            be = torch.from_numpy(exog_win[idx_l]).to(self.device)
            bc = torch.from_numpy(clock_win[idx_l]).to(self.device)
            bf = torch.from_numpy(fut_win[idx_l]).to(self.device)
            with torch.no_grad():
                pred = self.model_(by, ba, be, bc, bf)
            return pred.detach().float().cpu().numpy().astype(np.float64)

        chunks, eff_bs = run_batched_with_oom_backoff(_run_chunk, indices, max(32, self.batch_size * 2))
        self.runtime_meta["effective_batch_size"] = eff_bs
        all_preds = np.stack(chunks, axis=0)
        out: dict[str, np.ndarray] = {}
        for ti, tname in enumerate(self.targets):
            fb = anc_win[:, :, ti].astype(np.float64)
            mat = all_preds[:, :, ti]
            out[tname] = np.where(np.isfinite(mat), mat, fb)
        return out

    def close(self) -> None:
        if self.model_ is not None:
            self.model_ = self.model_.to("cpu")
            self.model_ = None
        _clear_device_cache(self.device)


# ---------------------------------------------------------------------------
# 6. Tabular Foundation Model: TabICLv2_Anomaly (Track I / R2_static)
# ---------------------------------------------------------------------------


class TabICLv2AnomalyPredictor:
    """In-context tabular foundation model ``TabICLRegressor`` on EWMA diurnal-anomaly (+ optional known-future) features."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        batch_size: int = 256,
        n_estimators: int = 8,
        seed: int = 0,
        use_known_future: bool = False,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.device = device
        self.batch_size = max(16, int(batch_size))
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self.use_known_future = bool(use_known_future)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.live_exog_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.keep_cols_: dict[tuple[str, int], np.ndarray] = {}
        self.models_: dict[tuple[str, int], Any] = {}
        self._guard_cache: dict[int, dict[str, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _make_regressor(self, seed_offset: int = 0) -> Any:
        from tabicl import TabICLRegressor  # type: ignore[import-not-found]

        dev = self.device if self.device in ("cuda", "cpu") else "cpu"
        kw: dict[str, Any] = {}
        try:
            params = set(inspect.signature(TabICLRegressor.__init__).parameters)
        except (TypeError, ValueError):
            params = set()
        if "n_estimators" in params:
            kw["n_estimators"] = self.n_estimators
        if "device" in params:
            kw["device"] = dev
        if "random_state" in params:
            kw["random_state"] = self.seed + int(seed_offset)
        if "verbose" in params:
            kw["verbose"] = False
        return TabICLRegressor(**kw)

    def _purge_corrupt_tabicl_cache(self, reg: Any) -> int:
        """Delete corrupted/truncated cached TabICL ``.ckpt`` file(s) inside HF/tabicl caches."""
        removed = 0
        candidates: list[Path] = []
        mp = getattr(reg, "model_path_", None) or getattr(reg, "model_path", None)
        if mp:
            candidates.append(Path(str(mp)))
        for env_k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TABICL_CACHE_DIR"):
            val = Path(str(__import__("os").environ.get(env_k, "")).strip())
            if str(val) not in ("", ".") and val.is_dir():
                candidates.extend(val.rglob("*tabicl*.ckpt"))
        default_hf = Path.home() / ".cache" / "huggingface"
        if default_hf.is_dir():
            candidates.extend(default_hf.rglob("*tabicl*.ckpt"))
        seen: set[Path] = set()
        for p in candidates:
            try:
                rp = p.resolve()
                if rp in seen or not rp.is_file():
                    continue
                seen.add(rp)
                low = str(rp).lower()
                if any(tok in low for tok in ("hf_cache", "huggingface", "tabicl", ".cache")):
                    rp.unlink(missing_ok=True)
                    removed += 1
            except Exception:
                continue
        return removed

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        _release_model_cache(device=self.device)
        set_global_seed(self.seed)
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
        healed_cache = False

        for tname in self.targets:
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = y_full[np.isfinite(y_full)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

        for ti, tname in enumerate(self.targets):
            y_full = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            y_now = src.current(tname)

            for hi, h in enumerate(self.horizons):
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
                x_ok = x_raw[ok]
                # Drop fit-only all-NaN or strictly constant columns before passing to TabICL
                keep = np.array(
                    [
                        bool(np.any(np.isfinite(x_ok[:, j])) and float(np.nanstd(x_ok[:, j])) > 1e-12)
                        for j in range(x_ok.shape[1])
                    ],
                    dtype=bool,
                )
                if not np.any(keep):
                    keep[:] = True
                self.keep_cols_[(tname, h)] = keep
                x_fit = x_ok[:, keep].astype(np.float32)
                r_fit = (y_fut[ok] - anchor[ok]).astype(np.float32)

                reg = self._make_regressor(seed_offset=ti * 10 + hi)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        reg.fit(x_fit, r_fit)
                    except Exception as exc:
                        if not _is_corrupt_checkpoint_error(exc) or healed_cache:
                            raise
                        removed = self._purge_corrupt_tabicl_cache(reg)
                        healed_cache = True
                        print(
                            f"    [CACHE-HEAL] TabICLv2: corrupt checkpoint ({type(exc).__name__}: {exc}); "
                            f"purged {removed} cached file(s) and retrying.",
                            flush=True,
                        )
                        reg = self._make_regressor(seed_offset=ti * 10 + hi)
                        reg.fit(x_fit, r_fit)
                self.models_[(tname, h)] = reg

        self._guard_cache.clear()
        self.runtime_meta = {
            "backend_used": f"tabicl.TabICLRegressor(n_estimators={self.n_estimators})",
            "ewma_anchor": True,
            "n_live_exog": len(self.live_exog_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "cache_healed": healed_cache,
        }

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        default_bs = max(256, self.batch_size)
        min_eff_bs = default_bs
        all_passed = bool(self.runtime_meta.get("batch_independence_passed", True))
        prev_diff = self.runtime_meta.get("batch_independence_max_diff")
        worst_max_diff = (
            float(prev_diff)
            if isinstance(prev_diff, (int, float)) and not isinstance(prev_diff, bool)
            else 0.0
        )
        saw_checked = False
        label_prefix = "TabICLv2_Control" if self.use_known_future else "TabICLv2_Anomaly"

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
                reg = self.models_[(tname, h)]
                keep = self.keep_cols_[(tname, h)]
                x32 = x_raw[:, keep].astype(np.float32)
                idx = list(range(batch.n_origins))

                def _predict_rows(items: Sequence[np.ndarray], _reg: Any = reg) -> np.ndarray:
                    arr = np.stack([np.asarray(it, dtype=np.float32) for it in items], axis=0)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = _reg.predict(arr)
                    return np.asarray(res, dtype=np.float64).reshape(-1)

                start_bs = default_bs
                reg_key = id(reg)
                cached_guard = self._guard_cache.get(reg_key)
                if cached_guard is not None:
                    guard = cached_guard
                    saw_checked = True
                    max_diff = float(guard["max_diff"])
                    worst_max_diff = (
                        max(worst_max_diff, max_diff)
                        if (math.isfinite(worst_max_diff) and math.isfinite(max_diff))
                        else float("inf")
                    )
                    if not guard["passed"]:
                        all_passed = False
                    if not guard["passed"] or guard.get("safe_batch_size") == 1:
                        start_bs = 1
                elif x32.shape[0] >= 2:
                    first_idx = 0
                    for i in range(x32.shape[0]):
                        if bool(np.any(np.isfinite(x32[i]))):
                            first_idx = i
                            break
                    second_idx = 1 if first_idx == 0 else 0
                    for j in range(x32.shape[0]):
                        if j != first_idx and bool(np.any(np.isfinite(x32[j]))):
                            second_idx = j
                            break
                    guard = verify_batch_independence(
                        _predict_rows,
                        [x32[first_idx].copy(), x32[second_idx].copy()],
                        perturb_fn=perturb_tsfm_item,
                        tol=1e-5,
                    )
                    if int(guard.get("n_checked") or 0) >= 2:
                        self._guard_cache[reg_key] = dict(guard)
                    saw_checked = True
                    max_diff = float(guard["max_diff"])
                    worst_max_diff = (
                        max(worst_max_diff, max_diff)
                        if (math.isfinite(worst_max_diff) and math.isfinite(max_diff))
                        else float("inf")
                    )
                    if not guard["passed"]:
                        all_passed = False
                        print(
                            f"    [LEAKAGE-GUARD] {label_prefix}:{tname}@{h}: cross-batch coupling detected "
                            f"(max_diff={max_diff:.4g}); forcing batch_size=1!",
                            flush=True,
                        )
                    if not guard["passed"] or guard.get("safe_batch_size") == 1:
                        start_bs = 1

                def _run_chunk(chunk_idx: Sequence[int], _bs: int, _reg: Any = reg, _x32: np.ndarray = x32) -> np.ndarray:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = _reg.predict(_x32[list(chunk_idx)])
                    return np.asarray(res, dtype=np.float64).reshape(-1)

                chunks, eff_bs = run_batched_with_oom_backoff(_run_chunk, idx, start_bs, min_batch_size=1)
                min_eff_bs = min(min_eff_bs, int(eff_bs))
                r_hat = np.asarray(chunks, dtype=np.float64).reshape(-1)
                preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
            out[tname] = preds
        if saw_checked or "batch_independence_passed" not in self.runtime_meta:
            self.runtime_meta["batch_independence_passed"] = all_passed
            self.runtime_meta["batch_independence_max_diff"] = worst_max_diff
        prev_bs = self.runtime_meta.get("effective_batch_size")
        self.runtime_meta["effective_batch_size"] = (
            min(int(prev_bs), min_eff_bs)
            if isinstance(prev_bs, (int, float)) and not isinstance(prev_bs, bool)
            else min_eff_bs
        )
        return out

    def close(self) -> None:
        self.models_.clear()
        self._guard_cache.clear()
        _clear_device_cache(self.device)


# ---------------------------------------------------------------------------
# 7. Tabular Deep Learning: TabM_Anomaly (Track II / R2_static, 3-fold CV bag)
# ---------------------------------------------------------------------------


def _blocked_temporal_cv_splits(
    origin_steps: np.ndarray,
    *,
    horizon: int,
    n_folds: int = 3,
    embargo_hours: int = 24,
    min_val: int = 24,
    min_train: int = 48,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate ``n_folds`` blocked temporal CV splits with strict ``max(48, horizon + embargo_hours)`` margins."""
    n = int(origin_steps.size)
    gap = max(48, max(0, int(horizon)) + max(0, int(embargo_hours)))
    if n < min_train + min_val + 16:
        single = temporal_train_val_split(origin_steps, horizon=horizon, val_fraction=0.18, embargo_hours=max(24, gap - int(horizon)))
        return [single] if single is not None else []

    edges = np.linspace(0, n, n_folds + 1, dtype=np.int64)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        vs, ve = int(edges[f]), int(edges[f + 1])
        if ve - vs < min_val:
            continue
        va_idx = np.arange(vs, ve, dtype=np.int64)
        v_first = int(origin_steps[vs])
        v_last = int(origin_steps[ve - 1])
        tr_mask = (origin_steps <= (v_first - gap)) | (origin_steps >= (v_last + gap))
        tr_idx = np.flatnonzero(tr_mask)
        if tr_idx.size >= min_train:
            splits.append((tr_idx, va_idx))

    if not splits:
        single = temporal_train_val_split(origin_steps, horizon=horizon, val_fraction=0.18, embargo_hours=24)
        if single is not None:
            splits.append(single)
    return splits


def _make_native_tabm_regressor(
    in_features: int,
    *,
    k_members: int = 16,
    d_hidden: int = 128,
    dropout: float = 0.15,
) -> Any:
    """Faithful PyTorch TabM BatchEnsemble MLP (Gorishniy et al., ICLR 2025) fallback."""
    torch = _import_torch()
    nn = torch.nn

    class BatchEnsembleLinear(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, k: int) -> None:
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)
            self.r = nn.Parameter(torch.ones(k, in_dim) + 0.05 * torch.randn(k, in_dim))
            self.s = nn.Parameter(torch.ones(k, out_dim) + 0.05 * torch.randn(k, out_dim))

        def forward(self, x: Any) -> Any:
            return self.linear(x * self.r.unsqueeze(0)) * self.s.unsqueeze(0)

    class NativeTabM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = k_members
            self.fc1 = BatchEnsembleLinear(in_features, d_hidden, k_members)
            self.norm1 = nn.LayerNorm(d_hidden)
            self.fc2 = BatchEnsembleLinear(d_hidden, d_hidden, k_members)
            self.norm2 = nn.LayerNorm(d_hidden)
            self.drop = nn.Dropout(dropout)
            self.head = BatchEnsembleLinear(d_hidden, 1, k_members)

        def forward(self, x: Any) -> Any:
            h = x.unsqueeze(1).expand(-1, self.k, -1)
            h = self.drop(torch.nn.functional.silu(self.norm1(self.fc1(h))))
            h = self.drop(torch.nn.functional.silu(self.norm2(self.fc2(h))))
            return self.head(h).squeeze(-1)

    return NativeTabM()


class _NativeTabMWrapper:
    def __init__(self, *, device: str, seed: int = 0, max_epochs: int = 80) -> None:
        self.device = device
        self.seed = seed
        self.max_epochs = max_epochs
        self.model_: Any = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

    def fit(
        self,
        x_tr: np.ndarray,
        y_tr_raw: np.ndarray,
        x_va: np.ndarray | None = None,
        y_va_raw: np.ndarray | None = None,
    ) -> None:
        torch = _import_torch()
        set_global_seed(self.seed)

        x_tr = np.asarray(x_tr, dtype=np.float32)
        y_tr_raw = np.asarray(y_tr_raw, dtype=np.float32)
        self.y_mean_ = float(np.mean(y_tr_raw))
        self.y_std_ = max(float(np.std(y_tr_raw)), 1e-4)
        y_tr = (y_tr_raw - self.y_mean_) / self.y_std_
        n_tr = int(x_tr.shape[0])

        model = _make_native_tabm_regressor(x_tr.shape[1]).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        t_xtr = torch.from_numpy(x_tr)
        t_ytr = torch.from_numpy(y_tr)
        has_val = x_va is not None and y_va_raw is not None and len(x_va) >= 8
        if has_val:
            t_xva = torch.from_numpy(np.asarray(x_va, dtype=np.float32)).to(self.device)
            t_yva = torch.from_numpy(((np.asarray(y_va_raw, dtype=np.float32) - self.y_mean_) / self.y_std_)).to(
                self.device
            )

        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_state = None
        stale = 0
        bs = min(128, n_tr)
        epochs = self.max_epochs if has_val else min(35, self.max_epochs)
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                bx = t_xtr[idx].to(self.device)
                by = t_ytr[idx].to(self.device)
                opt.zero_grad(set_to_none=True)
                out_k = model(bx)
                loss = torch.mean((out_k - by.unsqueeze(1)) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if has_val:
                model.eval()
                with torch.no_grad():
                    vpred = model(t_xva).mean(dim=1)
                    vloss = float(torch.mean((vpred - t_yva) ** 2).item())
                if math.isfinite(vloss) and vloss < best_val - 1e-6:
                    best_val = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= 12:
                        break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model_ = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        torch = _import_torch()
        assert self.model_ is not None
        xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            pred = self.model_(xt).mean(dim=1).detach().cpu().numpy().astype(np.float64)
        return pred * self.y_std_ + self.y_mean_

    def to_cpu(self) -> None:
        if self.model_ is not None:
            self.model_ = self.model_.to("cpu")


class TabMAnomalyPredictor:
    """R2_static TabM with 3-fold ``max(48, horizon + 24)``-embargoed CV bagging on EWMA anomaly (+ known-future) features."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 0,
        max_epochs: int = 80,
        use_known_future: bool = False,
    ) -> None:
        self.spec: dict[str, Any] = dict(spec)
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.device = device
        self.seed = int(seed)
        self.max_epochs = int(max_epochs)
        self.use_known_future = bool(use_known_future)
        self.future_pairings: dict[str, str] = dict(spec.get("future_pairings") or {})
        self.known_future_cols_: list[str] = []
        self.live_exog_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.ensembles_: dict[tuple[str, int], list[tuple[FitOnlyPreprocessor, Any]]] = {}
        self.backend_used_: str = "unknown"
        self.runtime_meta: dict[str, Any] = {}

    def _fit_fold(
        self,
        x_tr: np.ndarray,
        r_tr: np.ndarray,
        x_va: np.ndarray | None,
        r_va: np.ndarray | None,
        fold_seed: int,
    ) -> Any:
        try:
            from pytabkit import TabM_D_Regressor  # type: ignore[import-not-found]

            dev = self.device if self.device in ("cuda", "cpu") else "cpu"
            try:
                est = TabM_D_Regressor(device=dev, random_state=fold_seed, verbosity=0)
            except TypeError:
                est = TabM_D_Regressor(device=dev, random_state=fold_seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if x_va is not None and r_va is not None and len(x_va) >= 8:
                    est.fit(
                        x_tr.astype(np.float32),
                        r_tr.astype(np.float32),
                        X_val=x_va.astype(np.float32),
                        y_val=r_va.astype(np.float32),
                    )
                else:
                    est.fit(x_tr.astype(np.float32), r_tr.astype(np.float32))
            self.backend_used_ = "pytabkit_3fold_embargo_bag"
            return est
        except Exception as exc:
            if self.backend_used_ == "unknown":
                print(
                    f"    [TabM_Anomaly] pytabkit unavailable/incompatible ({type(exc).__name__}: {exc}); "
                    "using native PyTorch BatchEnsemble TabM (3-fold embargoed temporal CV bag).",
                    flush=True,
                )
            est = _NativeTabMWrapper(device=self.device, seed=fold_seed, max_epochs=self.max_epochs)
            est.fit(x_tr, r_tr, x_va, r_va)
            self.backend_used_ = "native_pytorch_tabm_3fold_embargo_bag"
            return est

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        _release_model_cache(device=self.device)
        set_global_seed(self.seed)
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
        fold_counts: list[int] = []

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
                x_ok = x_raw[ok]
                r_ok = y_fut[ok] - anchor[ok]
                steps_ok = src.origin_steps[ok]

                splits = _blocked_temporal_cv_splits(steps_ok, horizon=h, n_folds=3, embargo_hours=24)
                bag: list[tuple[FitOnlyPreprocessor, Any]] = []
                if splits:
                    for fi, (tr_idx, va_idx) in enumerate(splits):
                        prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
                        x_tr = prep.fit_transform(x_ok[tr_idx])
                        x_va = prep.transform(x_ok[va_idx])
                        est = self._fit_fold(x_tr, r_ok[tr_idx], x_va, r_ok[va_idx], fold_seed=self.seed + 31 * fi)
                        bag.append((prep, est))
                else:
                    prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
                    x_tr = prep.fit_transform(x_ok)
                    est = self._fit_fold(x_tr, r_ok, None, None, fold_seed=self.seed)
                    bag.append((prep, est))
                fold_counts.append(len(bag))
                self.ensembles_[(tname, h)] = bag

        self.runtime_meta = {
            "backend_used": self.backend_used_,
            "n_folds_mean": round(float(np.mean(fold_counts)), 2) if fold_counts else 0.0,
            "n_live_exog": len(self.live_exog_),
            "n_known_future": len(self.known_future_cols_),
            "use_known_future": bool(self.known_future_cols_),
            "ewma_anchor": True,
            "embargo_min_hours": 48,
            "tr_only_preprocessing": True,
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
                bag = self.ensembles_[(tname, h)]
                fold_preds = []
                for prep, est in bag:
                    x_te = prep.transform(x_raw).astype(np.float32)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        p = np.asarray(est.predict(x_te), dtype=np.float64).reshape(-1)
                    fold_preds.append(p)
                r_hat = np.nanmean(np.vstack(fold_preds), axis=0)
                preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
            out[tname] = preds
        return out

    def close(self) -> None:
        for bag in self.ensembles_.values():
            for _prep, est in bag:
                if hasattr(est, "to_cpu"):
                    est.to_cpu()
        self.ensembles_.clear()
        _clear_device_cache(self.device)


# ---------------------------------------------------------------------------
# Method registry, dependency probes, and resumable CLI
# ---------------------------------------------------------------------------


def _chronos_version_tuple() -> tuple[int, ...] | None:
    try:
        from importlib.metadata import version

        raw = version("chronos-forecasting")
        parts = []
        for tok in raw.split("."):
            digits = "".join(ch for ch in tok if ch.isdigit())
            if digits:
                parts.append(int(digits))
        return tuple(parts)
    except Exception:
        return None


def _check_gpu_method_availability(
    method: str,
    *,
    device: str = "auto",
    allow_cpu_fallback: bool = False,
) -> tuple[bool, str]:
    try:
        __import__("torch")
    except Exception as exc:
        return False, f"PyTorch unavailable ({type(exc).__name__}: {exc})"

    if method in (
        "Chronos2_Univar",
        "Chronos2_Covariates",
        "Chronos2_FutureCov",
        "Chronos2_ActionMasked",
        "ChronosBolt_Base",
        "Online_Chronos2_BiasCal",
        "Online_Chronos2_Future_BiasCal",
    ):
        try:
            __import__("chronos")
            return True, ""
        except Exception as exc:
            return False, f"chronos-forecasting unavailable ({type(exc).__name__}: {exc})"

    if method in (
        "Chronos3_Small_Univar",
        "Chronos3_Small_Covariates",
        "Chronos3_Small_FutureCov",
        "Chronos3_Small_WeatherOnly",
        "Chronos3_Small_ActionMasked",
    ):
        ver = _chronos_version_tuple()
        if ver is None or (len(ver) > 0 and ver[0] < 3):
            return False, f"chronos-forecasting>=3.0 required for {method} (installed: {ver})"
        return True, ""

    if method in ("TimesFM25_Univar", "TimesFM25_XReg", "TimesFM25_XReg_Future"):
        try:
            import timesfm  # type: ignore[import-not-found]

            if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
                return False, "Installed `timesfm` lacks `TimesFM_2p5_200M_torch` (install `timesfm[torch]`)."
            if method in ("TimesFM25_XReg", "TimesFM25_XReg_Future") and not hasattr(
                timesfm.TimesFM_2p5_200M_torch, "forecast_with_covariates"
            ):
                return False, f"Installed `timesfm` lacks `forecast_with_covariates` for {method}."
            return True, ""
        except Exception as exc:
            return False, f"timesfm unavailable ({type(exc).__name__}: {exc})"

    if method in ("TiRex2_Univar", "TiRex2_Multivar"):
        try:
            __import__("tirex2")
        except Exception as exc:
            return (
                False,
                f"`tirex2` (`pip install tirex-2`) unavailable ({type(exc).__name__}: {exc}); refusing TiRex v1 fallback.",
            )
        cap = cuda_compute_capability(device)
        if device.startswith("cuda") and cap is not None and cap < (8, 0) and not allow_cpu_fallback:
            return (
                False,
                f"{method} requires CUDA sm >= 8.0 (detected sm_{cap[0]}{cap[1]}); "
                "pass --allow-cpu-fallback to force CPU.",
            )
        return True, ""

    if method in ("TabICLv2_Anomaly", "TabICLv2_Control"):
        try:
            from tabicl import TabICLRegressor  # type: ignore[import-not-found]  # noqa: F401

            return True, ""
        except Exception as exc:
            return False, f"`tabicl` unavailable ({type(exc).__name__}: {exc})"

    return True, ""


SMOKE_GPU_METHODS: tuple[str, ...] = (
    "Chronos2_Univar",
    "DLinear_RevIN",
    "PatchTST_RevIN",
    "GRU_Residual",
)

# Order keeps amazon/chronos-2 and NX-AI/TiRex-2 hot across sibling variants (and shares raw Chronos cache!).
DEFAULT_GPU_METHODS: tuple[str, ...] = (
    "Chronos2_Univar",
    "Chronos2_Covariates",
    "Online_Chronos2_BiasCal",
    "ChronosBolt_Base",
    "TimesFM25_Univar",
    "TiRex2_Univar",
    "TiRex2_Multivar",
    "TabICLv2_Anomaly",
    "DLinear_RevIN",
    "PatchTST_RevIN",
    "iTransformer_RevIN",
    "TimeXer_RevIN",
    "GRU_Residual",
    "TabM_Anomaly",
)

FULL_GPU_METHODS: tuple[str, ...] = DEFAULT_GPU_METHODS + (
    "Chronos3_Small_Univar",
    "Chronos3_Small_Covariates",
    "TimesFM25_XReg",
)

SMOKE_GPU_METHODS_V2: tuple[str, ...] = (
    "Chronos2_Univar",
    "Chronos2_FutureCov",
    "TiRex2_Multivar",
    "DLinear_RevIN_Exog",
    "TimeXer_RevIN_Future",
    "TabICLv2_Control",
)

DEFAULT_GPU_METHODS_V2: tuple[str, ...] = (
    "Chronos2_Univar",
    "Chronos2_FutureCov",
    "Online_Chronos2_Future_BiasCal",
    "Chronos2_ActionMasked",
    "Chronos3_Small_Univar",
    "Chronos3_Small_FutureCov",
    "Chronos3_Small_WeatherOnly",
    "Chronos3_Small_ActionMasked",
    "TimesFM25_Univar",
    "TimesFM25_XReg_Future",
    "TiRex2_Univar",
    "TiRex2_Multivar",
    "TabICLv2_Control",
    "DLinear_RevIN_Exog",
    "TimeXer_RevIN_Future",
    "TabM_Control",
)

FULL_GPU_METHODS_V2: tuple[str, ...] = DEFAULT_GPU_METHODS_V2 + (
    "ChronosBolt_Base",
    "PatchTST_RevIN",
    "iTransformer_RevIN",
    "GRU_Residual",
)

ALL_GPU_METHODS: tuple[str, ...] = (
    "Chronos2_Univar",
    "Chronos2_Covariates",
    "Chronos2_FutureCov",
    "Online_Chronos2_BiasCal",
    "Online_Chronos2_Future_BiasCal",
    "Chronos2_ActionMasked",
    "ChronosBolt_Base",
    "Chronos3_Small_Univar",
    "Chronos3_Small_Covariates",
    "Chronos3_Small_FutureCov",
    "Chronos3_Small_WeatherOnly",
    "Chronos3_Small_ActionMasked",
    "TimesFM25_Univar",
    "TimesFM25_XReg",
    "TimesFM25_XReg_Future",
    "TiRex2_Univar",
    "TiRex2_Multivar",
    "TabICLv2_Anomaly",
    "TabICLv2_Control",
    "DLinear_RevIN",
    "DLinear_RevIN_Exog",
    "PatchTST_RevIN",
    "iTransformer_RevIN",
    "TimeXer_RevIN",
    "TimeXer_RevIN_Future",
    "GRU_Residual",
    "TabM_Anomaly",
    "TabM_Control",
)


def _method_spec(
    method: str,
    *,
    device: str,
    batch_size: int,
    seed: int,
    max_epochs: int,
    allow_cpu_fallback: bool,
    allow_slow_xreg_bs1: bool = False,
) -> tuple[str, str, Callable[..., Any], dict[str, Any]]:
    """Return ``(regime, track, make_predictor, extra_meta)`` with isolated per-instance ``runtime_meta``."""
    if method == "Chronos2_Univar":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-2", use_covariates=False, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-2", "covariates": False, "context_length": 512},
        )
    if method == "Chronos2_Covariates":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-2", use_covariates=True, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-2", "covariates": True, "context_length": 512},
        )
    if method == "Chronos2_FutureCov":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec,
                model_id="amazon/chronos-2",
                use_covariates=True,
                use_future_covariates=True,
                device=device,
                batch_size=batch_size,
            ),
            {
                "family": "tsfm",
                "checkpoint": "amazon/chronos-2",
                "covariates": True,
                "use_known_future": True,
                "context_length": 512,
            },
        )
    if method == "Chronos2_ActionMasked":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosActionMaskedPredictor(
                spec,
                model_id="amazon/chronos-2",
                context_length=512,
                device=device,
                batch_size=batch_size,
            ),
            {
                "family": "tsfm",
                "checkpoint": "amazon/chronos-2",
                "covariates": True,
                "use_known_future": True,
                "mask_future_actions": True,
                "causal_action_head": True,
                "thermodynamic_pre_clip": True,
                "context_length": 512,
            },
        )
    if method in ("Online_Chronos2_BiasCal", "Online_Chronos2_Future_BiasCal"):
        use_kf = method == "Online_Chronos2_Future_BiasCal"
        return (
            "R3_online",
            TRACK_R3_ONLINE,
            lambda spec, kf=use_kf: OnlineChronos2BiasCalPredictor(
                spec,
                model_id="amazon/chronos-2",
                use_covariates=True,
                use_future_covariates=kf,
                context_length=512,
                device=device,
                batch_size=batch_size,
                alpha_bias=0.02,
                shrink_k=8.0,
                min_eff_blocks=2.0,
            ),
            {
                "family": "tsfm_online",
                "checkpoint": "amazon/chronos-2",
                "covariates": True,
                "use_known_future": use_kf,
                "context_length": 512,
                "alpha_bias": 0.02,
                "shrink_k": 8.0,
                "calibration": "james_stein_2sigma_overlap_adjusted",
            },
        )
    if method == "ChronosBolt_Base":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-bolt-base", use_covariates=False, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-bolt-base", "covariates": False, "context_length": 512},
        )
    if method == "Chronos3_Small_Univar":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-3-small", use_covariates=False, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-3-small", "covariates": False, "context_length": 512},
        )
    if method == "Chronos3_Small_Covariates":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-3-small", use_covariates=True, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-3-small", "covariates": True, "context_length": 512},
        )
    if method == "Chronos3_Small_FutureCov":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec,
                model_id="amazon/chronos-3-small",
                use_covariates=True,
                use_future_covariates=True,
                device=device,
                batch_size=batch_size,
            ),
            {
                "family": "tsfm",
                "checkpoint": "amazon/chronos-3-small",
                "covariates": True,
                "use_known_future": True,
                "context_length": 512,
            },
        )
    if method == "Chronos3_Small_WeatherOnly":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosTSFMPredictor(
                spec,
                model_id="amazon/chronos-3-small",
                use_covariates=True,
                use_future_covariates=True,
                mask_future_actions=True,
                device=device,
                batch_size=batch_size,
            ),
            {
                "family": "tsfm",
                "checkpoint": "amazon/chronos-3-small",
                "covariates": True,
                "use_known_future": True,
                "mask_future_actions": True,
                "causal_action_head": False,
                "context_length": 512,
            },
        )
    if method == "Chronos3_Small_ActionMasked":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: ChronosActionMaskedPredictor(
                spec,
                model_id="amazon/chronos-3-small",
                context_length=512,
                device=device,
                batch_size=batch_size,
            ),
            {
                "family": "tsfm",
                "checkpoint": "amazon/chronos-3-small",
                "covariates": True,
                "use_known_future": True,
                "mask_future_actions": True,
                "causal_action_head": True,
                "thermodynamic_pre_clip": True,
                "context_length": 512,
            },
        )
    if method == "TimesFM25_Univar":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: TimesFM25Predictor(
                spec, use_xreg=False, context_length=512, device=device, batch_size=batch_size
            ),
            {
                "family": "tsfm",
                "checkpoint": "google/timesfm-2.5-200m-pytorch",
                "covariates": False,
                "context_length": 512,
                "force_flip_invariance": True,
            },
        )
    if method in ("TimesFM25_XReg", "TimesFM25_XReg_Future"):
        use_kf = method == "TimesFM25_XReg_Future"
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec, kf=use_kf: TimesFM25Predictor(
                spec,
                use_xreg=True,
                use_future_covariates=kf,
                allow_slow_bs1=allow_slow_xreg_bs1,
                context_length=512,
                device=device,
                batch_size=batch_size,
            ),
            {
                "family": "tsfm",
                "checkpoint": "google/timesfm-2.5-200m-pytorch",
                "covariates": True,
                "use_known_future": use_kf,
                "context_length": 512,
                "force_flip_invariance": True,
            },
        )
    if method == "TiRex2_Univar":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: TiRex2Predictor(
                spec,
                use_covariates=False,
                context_length=512,
                device=device,
                batch_size=max(4, batch_size // 2),
                allow_cpu_fallback=allow_cpu_fallback,
            ),
            {
                "family": "tsfm",
                "checkpoint": "NX-AI/TiRex-2",
                "covariates": False,
                "joint_multivar": False,
                "context_length": 512,
            },
        )
    if method == "TiRex2_Multivar":
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec: TiRex2Predictor(
                spec,
                use_covariates=True,
                context_length=512,
                device=device,
                batch_size=max(4, batch_size // 2),
                allow_cpu_fallback=allow_cpu_fallback,
            ),
            {
                "family": "tsfm",
                "checkpoint": "NX-AI/TiRex-2",
                "covariates": True,
                "joint_multivar": True,
                "context_length": 512,
            },
        )
    if method in ("TabICLv2_Anomaly", "TabICLv2_Control"):
        use_kf = method == "TabICLv2_Control"
        return (
            "R2_static",
            TRACK_FOUNDATION,
            lambda spec, seed=seed, kf=use_kf: TabICLv2AnomalyPredictor(
                spec, device=device, batch_size=max(64, batch_size * 2), seed=seed, use_known_future=kf
            ),
            {
                "family": "tabfm",
                "native_nan": True,
                "ewma_anchor": True,
                "stationary_exog_only": True,
                "use_known_future": use_kf,
            },
        )
    if method in (
        "DLinear_RevIN",
        "DLinear_RevIN_Exog",
        "PatchTST_RevIN",
        "iTransformer_RevIN",
        "TimeXer_RevIN",
        "TimeXer_RevIN_Future",
        "GRU_Residual",
    ):
        use_kf = method in ("DLinear_RevIN_Exog", "TimeXer_RevIN_Future")
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec, seed=seed, m=method: DeepRevINTimeSeriesPredictor(
                spec,
                arch=m,
                lookback=96,
                device=device,
                batch_size=batch_size,
                max_epochs=max_epochs,
                seed=seed,
            ),
            {
                "family": "deep_revin_ts",
                "implementation": "native_pytorch_revin_v3",
                "lookback": 96,
                "max_epochs": max_epochs,
                "revin": True,
                "exog_guard": "p01_p99_3iqr",
                "loss": "baseline_rmse_weighted_mse",
                "anchor_residual": True,
                "full_fit_refit": True,
                "use_known_future": use_kf,
            },
        )
    if method in ("TabM_Anomaly", "TabM_Control"):
        use_kf = method == "TabM_Control"
        return (
            "R2_static",
            TRACK_R2_SCRATCH,
            lambda spec, seed=seed, kf=use_kf: TabMAnomalyPredictor(
                spec, device=device, seed=seed, max_epochs=max_epochs, use_known_future=kf
            ),
            {
                "family": "tabular_dl",
                "winsorize": "1-99%",
                "temporal_cv_folds": 3,
                "embargo": "max(48,horizon+24)h",
                "ewma_anchor": True,
                "tr_only_preprocessing": True,
                "stationary_exog_only": True,
                "use_known_future": use_kf,
            },
        )
    raise ValueError(f"Unknown greenhouse GPU method {method!r}; choices: {', '.join(ALL_GPU_METHODS)}")


def _fmt_score(val: float | None) -> str:
    return f"{val:+.4f}" if isinstance(val, (int, float)) and math.isfinite(val) else "   N/A"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-leakage GPU external baselines on EcologyRSI-DSH greenhouse datasets (model_selection)."
    )
    parser.add_argument(
        "--protocol",
        choices=VALID_PROTOCOLS,
        default="v1",
        help="Benchmark protocol: v1 (legacy), v2 (Control World Model @1), or v2_disjoint (Control World Model @2).",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "standard", "full"),
        default="standard",
        help="Execution preset: smoke (1 ep, 96 origins, 15 epochs), standard (default), or full.",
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
        help="Subset of GPU methods to run (comma or space separated). Default depends on --protocol and --mode.",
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
        "--include-chronos3",
        action="store_true",
        help="Include Chronos-3 Small variants when chronos-forecasting>=3.0 is installed.",
    )
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="Allow TiRex2 CPU fallback on GPUs with CUDA sm < 8.0 (e.g. T4); default skips transparently.",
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
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Execution device (default: auto -> cuda > mps > cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Initial GPU batch size (default: 0 = VRAM-aware auto via core.recommended_batch_size).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Max epochs for RevIN/GRU/TabM DL models (default: 15 in smoke, 80 in standard/full).",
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
    parser.add_argument("--list-methods", action="store_true", help="List available GPU methods and exit.")
    return parser


def _is_already_complete(
    dataset: str,
    method: str,
    results_dir: Path,
    *,
    regime: str,
    req_refs: Sequence[str],
    max_origins: int | None,
    seeds: Sequence[int],
    protocol: str = "v1",
    probe_sample_size: int | None = None,
) -> bool:
    out_file = result_path(dataset, method, results_dir)
    if not out_file.is_file():
        return False
    try:
        existing = load_result_json(out_file)
        ex_extra = existing.get("extra") or {}
        ex_mo = ex_extra.get("max_origins")
        mo_match = (max_origins is None and ex_mo is None) or (
            max_origins is not None and ex_mo is not None and int(ex_mo) == int(max_origins)
        )
        ex_seeds = existing.get("seeds") or ([existing.get("seed")] if existing.get("seed") is not None else [])
        seeds_match = [int(s) for s in ex_seeds] == [int(s) for s in seeds]
        probe_match = True
        if is_v2_protocol(protocol) and probe_sample_size is not None:
            ex_ps = existing.get("probe_sample_size")
            if ex_ps is None:
                ex_ps = ex_extra.get("probe_sample_size")
            if ex_ps is not None and int(ex_ps) != int(probe_sample_size):
                probe_match = False
        return (
            existing.get("status") == "ok"
            and existing.get("stage") == ALLOWED_STAGE
            and existing.get("regime") == regime
            and mo_match
            and seeds_match
            and probe_match
            and set(req_refs) == set((existing.get("tasks") or {}).keys())
            and all((existing["tasks"][r].get("status") == "ok") for r in req_refs)
        )
    except Exception:
        return False


def _preflight_tsfm_load(method: str, device: str, *, allow_cpu_fallback: bool = False) -> tuple[bool, str]:
    """Pre-load optional TSFM checkpoint once so load/arch errors downgrade cleanly to skipped."""
    try:
        if method in (
            "Chronos2_Univar",
            "Chronos2_Covariates",
            "Chronos2_FutureCov",
            "Chronos2_ActionMasked",
            "Online_Chronos2_BiasCal",
            "Online_Chronos2_Future_BiasCal",
        ):
            _load_chronos_pipeline("amazon/chronos-2", device)
        elif method == "ChronosBolt_Base":
            _load_chronos_pipeline("amazon/chronos-bolt-base", device)
        elif method in (
            "Chronos3_Small_Univar",
            "Chronos3_Small_Covariates",
            "Chronos3_Small_FutureCov",
            "Chronos3_Small_WeatherOnly",
            "Chronos3_Small_ActionMasked",
        ):
            _load_chronos_pipeline("amazon/chronos-3-small", device)
        elif method in ("TimesFM25_Univar", "TimesFM25_XReg", "TimesFM25_XReg_Future"):
            use_bc = method in ("TimesFM25_XReg", "TimesFM25_XReg_Future")
            model, _ = _load_timesfm_model(device, return_backcast=use_bc)
            if use_bc and not hasattr(model, "forecast_with_covariates"):
                return False, "TimesFM 2.5 instance does not expose `forecast_with_covariates`."
        elif method in ("TiRex2_Univar", "TiRex2_Multivar"):
            _load_tirex2_model(device, allow_cpu_fallback=allow_cpu_fallback)
        return True, ""
    except Exception as exc:
        return False, f"Checkpoint/runtime load unavailable ({type(exc).__name__}: {exc})"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        for m in ALL_GPU_METHODS:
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

    explicit_methods = bool(args.methods)
    if args.methods:
        methods = _parse_csv_or_list(args.methods)
        for m in methods:
            if m not in ALL_GPU_METHODS:
                parser.error(f"Unknown method {m!r}; available: {', '.join(ALL_GPU_METHODS)}")
    elif is_v2_protocol(protocol):
        if args.mode == "smoke":
            methods = list(SMOKE_GPU_METHODS_V2)
        elif args.mode == "full":
            methods = list(FULL_GPU_METHODS_V2)
        else:
            methods = list(DEFAULT_GPU_METHODS_V2)
    elif args.mode == "smoke":
        methods = list(SMOKE_GPU_METHODS)
    elif args.mode == "full":
        methods = list(FULL_GPU_METHODS)
    else:
        methods = list(DEFAULT_GPU_METHODS)
        if args.include_chronos3:
            for c3 in ("Chronos3_Small_Univar", "Chronos3_Small_Covariates"):
                if c3 not in methods:
                    methods.append(c3)

    allow_slow_xreg_bs1 = bool(args.mode == "full" or explicit_methods or is_v2_protocol(protocol))
    requested_tasks = _parse_csv_or_list(args.tasks) if args.tasks else None
    max_origins = args.max_origins
    if args.mode == "smoke" and max_origins is None:
        max_origins = 96
    max_epochs = int(args.max_epochs) if args.max_epochs is not None else (15 if args.mode == "smoke" else 80)
    seeds = _parse_seed_list(args.seeds, args.seed)
    primary_seed = seeds[0]
    checkpoint_tasks = not args.no_checkpoint

    try:
        device = resolve_torch_device(args.device)
    except Exception as exc:
        print(f"[greenhouse-gpu] PyTorch unavailable ({exc}); recording skipped methods.", flush=True)
        device = "cpu"

    eff_batch_size = int(args.batch_size) if int(args.batch_size) > 0 else recommended_batch_size(device)
    hw = detect_hardware(device)
    print(
        f"[greenhouse-gpu] protocol={protocol} | mode={args.mode} | device={device} | prec={select_autocast_dtype(device)} | "
        f"hardware={hw.get('label')} | datasets={datasets} | methods={len(methods)} | results_dir={results_dir} | "
        f"batch_size={eff_batch_size} | max_epochs={max_epochs} | max_origins={max_origins or 'all'} | seeds={seeds}",
        flush=True,
    )

    ds_task_map: dict[str, list[str] | None] = {}
    for ds in datasets:
        if requested_tasks is not None:
            ds_task_map[ds] = list(requested_tasks)
        elif args.mode == "smoke":
            ds_task_map[ds] = [task_episode(dataset_tasks(ds, split="all")[0])]
        else:
            ds_task_map[ds] = None

    had_error = False
    for method in methods:
        ok_avail, reason = _check_gpu_method_availability(
            method, device=device, allow_cpu_fallback=args.allow_cpu_fallback
        )
        regime, track, make_pred, extra_meta = _method_spec(
            method,
            device=device,
            batch_size=eff_batch_size,
            seed=primary_seed,
            max_epochs=max_epochs,
            allow_cpu_fallback=args.allow_cpu_fallback,
            allow_slow_xreg_bs1=allow_slow_xreg_bs1,
        )
        if not ok_avail:
            for ds in datasets:
                print(f"  [SKIP] {ds:22s} | {method:30s} ({track:17s}) -> {reason}", flush=True)
                record_skipped_method(
                    ds,
                    method=method,
                    regime=regime,
                    track=track,
                    reason=reason,
                    hardware=hw,
                    results_dir=results_dir,
                    protocol=protocol,
                    probe_sample_size=args.probe_sample_size,
                    extra_meta=extra_meta,
                )
            continue

        needs_run = args.force or any(
            not _is_already_complete(
                ds,
                method,
                results_dir,
                regime=regime,
                req_refs=(
                    dataset_tasks(ds, split="all")
                    if ds_task_map[ds] is None
                    else [
                        r
                        for r in dataset_tasks(ds, split="all")
                        if (r in (ds_task_map[ds] or []) or task_episode(r) in (ds_task_map[ds] or []))
                    ]
                ),
                max_origins=max_origins,
                seeds=seeds,
                protocol=protocol,
                probe_sample_size=args.probe_sample_size,
            )
            for ds in datasets
        )

        if needs_run and extra_meta.get("family") in ("tsfm", "tsfm_online"):
            ok_load, load_reason = _preflight_tsfm_load(
                method, device, allow_cpu_fallback=args.allow_cpu_fallback
            )
            if not ok_load:
                for ds in datasets:
                    print(f"  [SKIP] {ds:22s} | {method:30s} ({track:17s}) -> {load_reason}", flush=True)
                    record_skipped_method(
                        ds,
                        method=method,
                        regime=regime,
                        track=track,
                        reason=load_reason,
                        hardware=hw,
                        results_dir=results_dir,
                        protocol=protocol,
                        probe_sample_size=args.probe_sample_size,
                        extra_meta=extra_meta,
                    )
                continue

        for ds in datasets:
            payload = evaluate_dataset(
                ds,
                make_pred,
                method=method,
                regime=regime,
                track=track,
                hardware=hw,
                results_dir=results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=primary_seed,
                seeds=seeds if len(seeds) > 1 else None,
                tasks=ds_task_map[ds],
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
                ac_rate = probe_sum.get("active_control_pass_rate")
                ac_part = (
                    f" ac={100.0 * float(ac_rate):4.0f}%"
                    if isinstance(ac_rate, (int, float)) and math.isfinite(float(ac_rate))
                    else ""
                )
                probe_tag = f" | probe={100.0 * float(probe_sum['pass_rate']):4.0f}%{ac_part}"
            task_extras = [
                t.get("extra") or {}
                for t in (payload.get("tasks") or {}).values()
                if isinstance(t, Mapping)
            ]
            cache_tag = ""
            if any(bool(e.get("upstream_base_cache_reused")) for e in task_extras):
                up_vals = [
                    float(e["upstream_base_inference_seconds"])
                    for e in task_extras
                    if isinstance(e.get("upstream_base_inference_seconds"), (int, float))
                    and math.isfinite(float(e["upstream_base_inference_seconds"]))
                ]
                cache_tag = (
                    f" (reused cached base ~{sum(up_vals):.1f}s)" if up_vals else " (reused cached base)"
                )
            print(
                f"  [{status.upper():7s}] {ds:22s} | {method:30s} ({regime:9s} | {track:17s}) | "
                f"train={_fmt_score(payload.get('train_mean'))} "
                f"holdout={_fmt_score(payload.get('holdout_mean'))} "
                f"all={_fmt_score(payload.get('all_mean'))} | "
                f"1/6/24h={h_str}{probe_tag} | cov={payload.get('coverage_min', 0.0):.3f} | "
                f"{payload.get('wall_seconds', 0.0):.2f}s{cache_tag}",
                flush=True,
            )
            if payload.get("error"):
                print(f"           error: {payload['error'][:300]}", flush=True)

        # Keep Chronos-2 / Chronos-3 / TimesFM-2.5 / TiRex-2 weights hot across sibling variants, release between families.
        if method not in (
            "Chronos2_Univar",
            "Chronos2_Covariates",
            "Chronos2_FutureCov",
            "Online_Chronos2_Future_BiasCal",
            "Chronos3_Small_Univar",
            "Chronos3_Small_Covariates",
            "Chronos3_Small_FutureCov",
            "Chronos3_Small_WeatherOnly",
            "TimesFM25_Univar",
            "TiRex2_Univar",
        ):
            _release_model_cache(device=device)

    _release_model_cache(device=device)
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
