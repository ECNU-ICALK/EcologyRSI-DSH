#!/usr/bin/env python3
"""GPU external baseline suite for EcologyRSI-DSH greenhouse datasets.

Covers both built-in greenhouse datasets strictly on ``stage == "model_selection"``:
- ``agc_cucumber_2018`` (4 train + 1 holdout ``Sonoma``)
- ``agc_tomato_2019`` (4 train + 1 holdout ``IUACAAS``)

Includes three GPU baseline families (all strictly ``R2_static``, zero leakage):
1. Time Series Foundation Models (TSFMs, zero-shot / covariate-aware, causal ``<= t``):
   - ``Chronos2_Univar``, ``Chronos2_Covariates`` (``amazon/chronos-2``, Apache-2.0)
   - Optional ``Chronos3_Univar``, ``Chronos3_Covariates`` (if ``chronos-forecasting>=3.0``)
   - ``TimesFM25`` (``google/timesfm-2.5-200m-pytorch``, Apache-2.0, with causal ``xreg`` if available)
   - ``TiRex2`` (``NX-AI/TiRex-2``, xLSTM with covariates; graceful CPU fallback/skip on unsupported CUDA arch)
2. Deep Multivariate Exogenous / RevIN Time Series (per-episode trained strictly on ``t < stage_start``):
   - ``PatchTST_RevIN``, ``TimeXer_RevIN``, ``DLinear_RevIN``, ``iTransformer_RevIN``
   - Faithful native PyTorch RevIN implementations (no Colab Lightning/NumPy dependency crashes)
   - Fit-only dead-column filtering (>50% NaN or constant dropped), ``humidity_deficit_setpoint`` &
     ``cumulative_*`` excluded, and fit-only 1–99% Winsorization.
3. Tabular Deep Learning on diurnal-anomaly residual features:
   - ``TabM_Anomaly`` (uses ``pytabkit.TabM_D_Regressor`` when available, with faithful PyTorch
     BatchEnsemble TabM fallback).

Operational resilience for Google Colab GPUs (T4 / L4 / A100) and Apple MPS:
- Adaptive CUDA OOM batch-size backoff with ``torch.cuda.empty_cache()``.
- In-process TSFM weight caching across compartments, released between distinct model families.
- Atomic per-method JSON persistence immediately after each method completes (resumable CLI).
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import math
import sys
import warnings
from collections.abc import Callable, Sequence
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
    DEFAULT_RESULTS_DIR,
    GREENHOUSE_DATASETS,
    CausalBatch,
    dataset_tasks,
    detect_hardware,
    evaluate_dataset,
    load_result_json,
    record_skipped_method,
    result_path,
)
from benchmarks.external_baselines.greenhouse_cpu import (  # noqa: E402
    FitOnlyPreprocessor,
    _causal_impute_2d_windows,
    _FitCausalSource,
    _index_to_hour_steps,
    _lookup_future_fit_labels,
    _parse_csv_or_list,
    build_anomaly_tree_features,
    filter_live_exog_columns,
    temporal_train_val_split,
)

# ---------------------------------------------------------------------------
# PyTorch device, memory management, and OOM backoff helpers
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, Any] = {}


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


def _clear_accelerator_cache() -> None:
    gc.collect()
    try:
        torch = _import_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def _release_model_cache(keep_prefix: str | None = None) -> None:
    keys = list(_MODEL_CACHE.keys())
    for k in keys:
        if keep_prefix is None or not k.startswith(keep_prefix):
            _MODEL_CACHE.pop(k, None)
    _clear_accelerator_cache()


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda error: out of memory" in msg or "mps backend out of memory" in msg:
        return True
    try:
        torch = _import_torch()
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    return False


def _disable_cross_learning_kwargs(pipe: Any, fn: Any) -> dict[str, Any]:
    """Explicitly disable cross-series / joint-batch attention on Chronos-2/3 pipelines.

    Inspects both ``fn`` (e.g. ``predict_quantiles``) and ``pipe.predict`` because
    ``predict_quantiles`` forwards ``**predict_kwargs`` (including ``cross_learning=False``)
    to ``pipe.predict`` in ``chronos-forecasting 3.0.0``.
    """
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


def _perturb_tsfm_item(item: Any, delta: float = 1000.0) -> Any:
    """Return a deep copy of one TSFM input item with finite values shifted by ``+delta``."""
    if isinstance(item, dict):
        out = {}
        for k, v in item.items():
            if k == "target":
                arr = np.asarray(v, dtype=np.float32).copy()
                arr = np.where(np.isfinite(arr), arr + delta, arr)
                out[k] = arr
            elif isinstance(v, np.ndarray):
                arr = v.astype(np.float32, copy=True)
                out[k] = np.where(np.isfinite(arr), arr + delta, arr).astype(np.float32)
            elif isinstance(v, dict):
                out[k] = {
                    ck: np.where(np.isfinite(cv), np.asarray(cv, dtype=np.float32) + delta, cv).astype(np.float32)
                    for ck, cv in v.items()
                }
            else:
                out[k] = copy.deepcopy(v)
        return out
    if isinstance(item, np.ndarray):
        arr = item.copy()
        return np.where(np.isfinite(arr), arr + delta, arr)
    return copy.deepcopy(item)


def _enforce_cross_batch_independence(
    items: Sequence[Any],
    run_chunk: Callable[[Sequence[Any], int], np.ndarray],
    requested_batch_size: int,
    label: str,
    *,
    perturb_fn: Callable[[Any], Any] = _perturb_tsfm_item,
    tol: float = 1e-5,
) -> tuple[int, float]:
    """Adversarial 2-item batch-perturbation check guaranteeing zero cross-origin leakage.

    Compares ``run_chunk([item_0, item_1])[0]`` vs ``run_chunk([item_0, perturbed(item_1)])[0]``
    at identical batch shape ``2``. If perturbing ``item_1`` changes ``item_0``'s forecast by
    more than ``tol`` (e.g. Chronos-3 cross-learning or pooled xreg), automatically forces
    ``batch_size = 1`` so every rolling origin is evaluated in strict isolation.
    """
    bs = max(1, int(requested_batch_size))
    if bs <= 1 or len(items) < 2:
        return 1, 0.0
    item0 = items[0]
    item1 = items[1]
    out_a = np.asarray(run_chunk([item0, item1], 2), dtype=np.float64)
    out_b = np.asarray(run_chunk([item0, perturb_fn(item1)], 2), dtype=np.float64)
    diff = np.abs(out_a[0] - out_b[0])
    max_diff = float(np.nanmax(diff)) if np.any(np.isfinite(diff)) else float("inf")
    scale = max(1.0, float(np.nanmax(np.abs(out_a[0])))) if np.any(np.isfinite(out_a[0])) else 1.0
    if not math.isfinite(max_diff) or max_diff > tol * scale:
        print(
            f"    [LEAKAGE-GUARD] {label}: cross-batch coupling detected (max_diff={max_diff:.4g}); "
            "forcing batch_size=1 for strict origin isolation!",
            flush=True,
        )
        return 1, max_diff
    print(
        f"    [LEAKAGE-GUARD] {label}: batch independence verified (max_diff={max_diff:.2e}, batch_size={bs})",
        flush=True,
    )
    return bs, max_diff


def _run_batched_with_oom_backoff(
    items: Sequence[Any],
    run_chunk: Callable[[Sequence[Any], int], list[np.ndarray] | np.ndarray],
    initial_batch_size: int,
    label: str,
) -> list[np.ndarray]:
    """Run batched GPU inference, automatically halving ``batch_size`` on OOM."""
    n = len(items)
    bs = max(1, int(initial_batch_size))
    results: list[np.ndarray] = []
    pos = 0
    while pos < n:
        end = min(n, pos + bs)
        chunk = items[pos:end]
        try:
            out = run_chunk(chunk, bs)
            if isinstance(out, np.ndarray):
                results.extend([out[i] for i in range(out.shape[0])])
            else:
                results.extend(list(out))
            pos = end
        except RuntimeError as exc:
            if _is_oom_error(exc) and bs > 1:
                _clear_accelerator_cache()
                new_bs = max(1, bs // 2)
                print(f"    [OOM] {label}: reducing batch_size {bs} -> {new_bs}", flush=True)
                bs = new_bs
                continue
            raise
    return results


def _clock_harmonics_for_steps(steps: np.ndarray) -> np.ndarray:
    """Deterministic clock harmonics ``(sin24, cos24, sin12, cos12)`` for integer hour steps."""
    hod = np.asarray(steps, dtype=np.float64) % 24.0
    ang1 = 2.0 * np.pi * hod / 24.0
    ang2 = 4.0 * np.pi * hod / 24.0
    return np.stack([np.sin(ang1), np.cos(ang1), np.sin(ang2), np.cos(ang2)], axis=-1)


def _fit_exog_stats(
    fit_df: pd.DataFrame,
    cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute fit-only (median, p01, p99, mean, std) for Winsorized standardization."""
    if not cols:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty, np.ones(0, dtype=np.float64)
    mat = fit_df[list(cols)].to_numpy(dtype=np.float64, copy=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(mat), mat, med[None, :])
    p_lo = np.percentile(imp, 1.0, axis=0)
    p_hi = np.percentile(imp, 99.0, axis=0)
    win = np.clip(imp, p_lo[None, :], p_hi[None, :])
    mean = win.mean(axis=0)
    std = win.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    return med, p_lo, p_hi, mean, std


def _apply_exog_transform(
    arr: np.ndarray,
    med: np.ndarray,
    p_lo: np.ndarray,
    p_hi: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    preserve_nan: bool = False,
    standardize: bool = True,
) -> np.ndarray:
    """Apply fit-only Winsorization (and optional imputation/standardization) to shape ``(..., C)``."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.shape[-1] == 0:
        return out
    nan_mask = ~np.isfinite(out)
    out = np.where(nan_mask, med, out)
    out = np.clip(out, p_lo, p_hi)
    if standardize:
        out = (out - mean) / std
    if preserve_nan:
        out = np.where(nan_mask, np.nan, out)
    return out


# ---------------------------------------------------------------------------
# 1. TSFM Family: Chronos-2 / Chronos-3 (R2_static, zero-shot + covariates)
# ---------------------------------------------------------------------------


def _load_chronos_pipeline(model_id: str, device: str) -> Any:
    cache_key = f"chronos::{model_id}::{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    _release_model_cache(keep_prefix="chronos::")
    torch = _import_torch()
    from chronos import BaseChronosPipeline  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    try:
        pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device, dtype=dtype)
    except TypeError:
        pipe = BaseChronosPipeline.from_pretrained(model_id, device_map=device, torch_dtype=dtype)
    _MODEL_CACHE[cache_key] = pipe
    return pipe


def _extract_chronos_point_forecast(quantiles: Any, mean: Any, n_items: int, pred_len: int) -> np.ndarray:
    """Normalize Chronos-2/3 ``predict_quantiles`` output to shape ``(n_items, pred_len)``."""
    src = mean if mean is not None else quantiles
    out = np.full((n_items, pred_len), np.nan, dtype=np.float64)
    if isinstance(src, (list, tuple)):
        for i in range(min(n_items, len(src))):
            item = src[i]
            arr = item.detach().float().cpu().numpy() if hasattr(item, "detach") else np.asarray(item, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[0, :, arr.shape[-1] // 2]
            elif arr.ndim == 2:
                # Either (n_variates, pred_len) or (pred_len, n_quantiles)
                arr = arr[0, :] if arr.shape[1] == pred_len else arr[:, arr.shape[1] // 2]
            out[i, : min(pred_len, arr.size)] = arr.reshape(-1)[:pred_len]
        return out
    arr = src.detach().float().cpu().numpy() if hasattr(src, "detach") else np.asarray(src, dtype=np.float64)
    if arr.ndim == 4:
        arr = arr[:, 0, :, arr.shape[-1] // 2]
    elif arr.ndim == 3:
        if arr.shape[1] == pred_len:
            arr = arr[:, :, arr.shape[-1] // 2]
        else:
            arr = arr[:, 0, :]
    elif arr.ndim == 1:
        arr = arr[None, :]
    out[: min(n_items, arr.shape[0]), : min(pred_len, arr.shape[1])] = arr[:n_items, :pred_len]
    return out


class ChronosTSFMPredictor:
    """Zero-shot Chronos-2 / Chronos-3 predictor (univariate or covariate-aware, strictly ``<= t``)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        model_id: str = "amazon/chronos-2",
        use_covariates: bool = False,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 64,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.model_id = model_id
        self.use_covariates = bool(use_covariates)
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = int(batch_size)
        self.live_exog_: list[str] = []
        self.exog_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: dict[str, float] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        # Zero-shot model: ONLY fit-window safety filtering, medians, and Winsor bounds.
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
        if self.use_covariates:
            self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
            self.exog_stats_ = _fit_exog_stats(fit_df, self.live_exog_)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        pipe = _load_chronos_pipeline(self.model_id, self.device)
        n_origins = batch.n_origins
        lb = self.context_length
        target_mat = batch.window_matrix(self.targets, lookback=lb)  # (N, L, 3)

        exog_mat: np.ndarray | None = None
        if self.use_covariates and self.live_exog_:
            raw_exog = batch.window_matrix(self.live_exog_, lookback=lb)
            assert self.exog_stats_ is not None
            exog_mat = _apply_exog_transform(
                raw_exog, *self.exog_stats_, preserve_nan=True, standardize=False
            )

        # Deterministic clock harmonics for context [t-L+1 .. t] and future [t+1 .. t+max_h]
        past_offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        fut_offsets = np.arange(1, self.max_h + 1, dtype=np.int64)
        past_clock = _clock_harmonics_for_steps(batch.origin_steps[:, None] - past_offsets[None, :])
        fut_clock = _clock_harmonics_for_steps(batch.origin_steps[:, None] + fut_offsets[None, :])
        clock_names = ("sin_24", "cos_24", "sin_12", "cos_12")

        out: dict[str, np.ndarray] = {}
        for ti, tname in enumerate(self.targets):
            med = self.target_medians_[tname]
            y_win = target_mat[:, :, ti]  # native NaNs preserved for Chronos-2
            fallback = _causal_impute_2d_windows(y_win, med)[:, -1]

            inputs: list[dict[str, Any]] = []
            for i in range(n_origins):
                y_seq = y_win[i].astype(np.float32, copy=True)
                if not np.any(np.isfinite(y_seq)):
                    y_seq[:] = float(med)
                if not self.use_covariates:
                    inputs.append({"target": y_seq})
                else:
                    past_cov: dict[str, np.ndarray] = {}
                    # Other indoor climate targets as strictly causal past covariates
                    for oti, otname in enumerate(self.targets):
                        if oti == ti:
                            continue
                        past_cov[f"past_{otname}"] = target_mat[i, :, oti].astype(np.float32, copy=False)
                    # Live filtered safe exogenous covariates (<= t)
                    if exog_mat is not None:
                        for ci, cname in enumerate(self.live_exog_):
                            past_cov[cname] = exog_mat[i, :, ci].astype(np.float32, copy=False)
                    # Deterministic clock harmonics known for both past and future
                    fut_cov: dict[str, np.ndarray] = {}
                    for ki, kname in enumerate(clock_names):
                        past_cov[kname] = past_clock[i, :, ki].astype(np.float32, copy=False)
                        fut_cov[kname] = fut_clock[i, :, ki].astype(np.float32, copy=False)
                    inputs.append(
                        {
                            "target": y_seq,
                            "past_covariates": past_cov,
                            "future_covariates": fut_cov,
                        }
                    )

            def _run_chunk(chunk: Sequence[dict[str, Any]], bs: int) -> np.ndarray:
                if hasattr(pipe, "predict_quantiles"):
                    extra_kw = _disable_cross_learning_kwargs(pipe, pipe.predict_quantiles)
                    try:
                        q, m = pipe.predict_quantiles(
                            inputs=list(chunk),
                            prediction_length=self.max_h,
                            quantile_levels=[0.5],
                            batch_size=bs,
                            **extra_kw,
                        )
                    except TypeError:
                        try:
                            q, m = pipe.predict_quantiles(
                                list(chunk),
                                prediction_length=self.max_h,
                                quantile_levels=[0.5],
                                **extra_kw,
                            )
                        except TypeError:
                            q, m = pipe.predict_quantiles(
                                list(chunk),
                                prediction_length=self.max_h,
                                quantile_levels=[0.5],
                            )
                    return _extract_chronos_point_forecast(q, m, len(chunk), self.max_h)
                # Fallback to pipe.predict()
                extra_kw = _disable_cross_learning_kwargs(pipe, pipe.predict)
                try:
                    fc = pipe.predict(list(chunk), prediction_length=self.max_h, **extra_kw)
                except TypeError:
                    fc = pipe.predict(list(chunk), prediction_length=self.max_h)
                return _extract_chronos_point_forecast(fc, None, len(chunk), self.max_h)

            mode_bs = max(4, self.batch_size // 2) if self.use_covariates else self.batch_size
            safe_bs, _ = _enforce_cross_batch_independence(
                inputs,
                _run_chunk,
                requested_batch_size=mode_bs,
                label=f"{self.model_id}:{tname}",
            )
            chunk_outs = _run_batched_with_oom_backoff(
                inputs,
                _run_chunk,
                initial_batch_size=safe_bs,
                label=f"{self.model_id}:{tname}",
            )
            fc_mat = np.vstack(chunk_outs)  # (n_origins, max_h)
            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = fc_mat[:, h - 1]
                preds[:, hi] = np.where(np.isfinite(col), col, fallback)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 2. TSFM Family: TimesFM 2.5 (R2_static, canonical raw zero-shot 512h)
# ---------------------------------------------------------------------------


def _load_timesfm_model(device: str) -> tuple[Any, str]:
    cache_key = f"timesfm25::{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    _release_model_cache(keep_prefix="timesfm25::")
    torch = _import_torch()
    import timesfm  # type: ignore[import-not-found]

    if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
        raise RuntimeError(
            "Installed `timesfm` package does not expose `TimesFM_2p5_200M_torch` "
            "(install `timesfm[torch]` for TimesFM 2.5; refusing silent fallback to TimesFM 2.0)."
        )

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    try:
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch", device=device
        )
    except TypeError:
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        if hasattr(model, "model") and hasattr(model.model, "to"):
            model.model.to(device)
        elif hasattr(model, "to"):
            model.to(device)

    cfg_kwargs: dict[str, Any] = {
        "max_context": 512,
        "max_horizon": 32,
        "normalize_inputs": True,
        "use_continuous_quantile_head": True,
        "force_flip_invariance": True,
        "infer_is_positive": False,
        "fix_quantile_crossing": True,
        "per_core_batch_size": 32,
    }
    try:
        cfg_params = inspect.signature(timesfm.ForecastConfig).parameters
        cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_params}
    except (TypeError, ValueError):
        pass
    model.compile(timesfm.ForecastConfig(**cfg_kwargs))
    result = (model, f"timesfm_2p5_torch:{device}")
    _MODEL_CACHE[cache_key] = result
    return result


class TimesFM25Predictor:
    """Canonical zero-shot TimesFM 2.5 (200M PyTorch, raw 512h causal context, R2_static)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 64,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = int(batch_size)
        self.runtime_meta = runtime_meta
        self.target_medians_: dict[str, float] = {}
        self.runtime_mode_: str = "unknown"

    def fit(self, fit_df: pd.DataFrame) -> None:
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        model, api_kind = _load_timesfm_model(self.device)
        n_origins = batch.n_origins
        lb = self.context_length
        self.runtime_mode_ = f"{api_kind}_raw_univar"
        if self.runtime_meta is not None:
            self.runtime_meta["runtime_mode"] = self.runtime_mode_

        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            med = self.target_medians_[tname]
            win = batch.window_matrix([tname], lookback=lb)[:, :, 0]
            win = _causal_impute_2d_windows(win, med).astype(np.float32)
            fallback = win[:, -1].astype(np.float64)
            items = [win[i] for i in range(n_origins)]

            def _run_chunk(chunk_arrs: Sequence[np.ndarray], _bs: int) -> np.ndarray:
                arrs = [np.asarray(a, dtype=np.float32) for a in chunk_arrs]
                pt, _ = model.forecast(horizon=self.max_h, inputs=arrs)
                arr = pt.detach().float().cpu().numpy() if hasattr(pt, "detach") else np.asarray(pt, dtype=np.float64)
                if arr.ndim == 1:
                    arr = arr[None, :]
                return arr[:, : self.max_h].astype(np.float64)

            safe_bs, _ = _enforce_cross_batch_independence(
                items,
                _run_chunk,
                requested_batch_size=self.batch_size,
                label=f"TimesFM25:{tname}",
            )
            chunk_outs = _run_batched_with_oom_backoff(
                items,
                _run_chunk,
                initial_batch_size=safe_bs,
                label=f"TimesFM25:{tname}",
            )
            fc_mat = np.vstack(chunk_outs)
            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = fc_mat[:, h - 1]
                preds[:, hi] = np.where(np.isfinite(col), col, fallback)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 3. TSFM Family: TiRex-2 (R2_static, NX-AI/TiRex-2 only — no silent v1 fallback)
# ---------------------------------------------------------------------------


def _load_tirex2_model(device: str) -> tuple[Any, str, Any]:
    cache_key = f"tirex2::{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    _release_model_cache(keep_prefix="tirex2::")

    try:
        from tirex2 import TimeseriesType, load_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Package `tirex2` (`pip install tirex-2`) is required for NX-AI/TiRex-2; "
            f"refusing silent fallback to TiRex v1 ({exc})."
        ) from exc

    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        try:
            model = load_model("NX-AI/TiRex-2", device=dev)
            res = (model, f"tirex2:{dev}", TimeseriesType)
            _MODEL_CACHE[cache_key] = res
            return res
        except Exception as exc:
            if dev == "cpu":
                raise
            print(f"    [TiRex2] device={dev} failed ({type(exc).__name__}: {exc}); retrying CPU.", flush=True)
    raise RuntimeError("Failed to load NX-AI/TiRex-2.")


def _extract_tirex2_median_horizon(raw_item: Any, max_h: int) -> np.ndarray:
    """Extract 1D median forecast of length ``max_h`` from TiRex-2 output.

    Official TiRex-2 returns shape ``(n_targets, n_quantiles, prediction_length)``
    (e.g. ``(1, 9, 24)``) or ``(n_quantiles, prediction_length)`` (e.g. ``(9, 24)``).
    Locates the ``max_h`` horizon axis explicitly and takes the median quantile (``q // 2``).
    """
    arr = raw_item.detach().float().cpu().numpy() if hasattr(raw_item, "detach") else np.asarray(raw_item, dtype=np.float64)
    if arr.ndim == 3:
        # (n_targets, n_quantiles, H) -> select target 0 -> (n_quantiles, H)
        arr = arr[0]
    if arr.ndim == 2:
        if arr.shape[1] == max_h:
            # Standard (n_quantiles, H): pick median quantile (index n_quantiles // 2)
            out = arr[arr.shape[0] // 2, :]
        elif arr.shape[0] == max_h:
            # Transposed (H, n_quantiles)
            out = arr[:, arr.shape[1] // 2]
        else:
            raise ValueError(f"Unexpected TiRex-2 2D forecast shape {arr.shape}, expected an axis of length {max_h}")
    elif arr.ndim == 1:
        out = arr
    else:
        raise ValueError(f"Unexpected TiRex-2 forecast ndim={arr.ndim}, shape={arr.shape}")
    out = np.asarray(out, dtype=np.float64).reshape(-1)
    if out.size != max_h:
        raise ValueError(f"Extracted TiRex-2 forecast length {out.size} != expected max_h={max_h}")
    return out


class TiRex2Predictor:
    """Zero-shot NX-AI TiRex-2 (xLSTM) with strictly causal context & covariates."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        context_length: int = 512,
        device: str = "cuda",
        batch_size: int = 32,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.max_h = max(self.horizons)
        self.context_length = int(context_length)
        self.device = device
        self.batch_size = int(batch_size)
        self.runtime_meta = runtime_meta
        self.live_exog_: list[str] = []
        self.exog_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: dict[str, float] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            self.target_medians_[tname] = float(np.median(fin)) if fin.size else 0.0
        self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
        self.exog_stats_ = _fit_exog_stats(fit_df, self.live_exog_)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        torch = _import_torch()
        model, mode, ts_cls = _load_tirex2_model(self.device)
        if self.runtime_meta is not None:
            self.runtime_meta["runtime_mode"] = mode

        n_origins = batch.n_origins
        lb = self.context_length
        target_mat = batch.window_matrix(self.targets, lookback=lb)
        exog_mat = None
        if self.live_exog_:
            raw_exog = batch.window_matrix(self.live_exog_, lookback=lb)
            assert self.exog_stats_ is not None
            exog_mat = _apply_exog_transform(raw_exog, *self.exog_stats_, preserve_nan=False, standardize=True)

        full_offsets = np.arange(-(lb - 1), self.max_h + 1, dtype=np.int64)
        clock_all = _clock_harmonics_for_steps(batch.origin_steps[:, None] + full_offsets[None, :])

        out: dict[str, np.ndarray] = {}
        for ti, tname in enumerate(self.targets):
            med = self.target_medians_[tname]
            y_win = _causal_impute_2d_windows(target_mat[:, :, ti], med).astype(np.float32)
            fallback = y_win[:, -1].astype(np.float64)

            items: list[dict[str, np.ndarray]] = []
            for i in range(n_origins):
                past_parts = [
                    _causal_impute_2d_windows(target_mat[i : i + 1, :, oti], self.target_medians_[ot])[0]
                    for oti, ot in enumerate(self.targets)
                    if oti != ti
                ]
                if exog_mat is not None and exog_mat.shape[-1] > 0:
                    past_arr = np.concatenate([np.column_stack(past_parts), exog_mat[i]], axis=1).astype(np.float32)
                else:
                    past_arr = np.column_stack(past_parts).astype(np.float32)
                # Store channel-first 2D arrays matching official TimeseriesType:
                # target: (1, L), past_covariates: (C_past, L), future_covariates: (C_fut, L+H)
                items.append(
                    {
                        "target": y_win[i][None, :],  # (1, L)
                        "past_covariates": np.ascontiguousarray(past_arr.T, dtype=np.float32),  # (C_past, L)
                        "future_covariates": np.ascontiguousarray(clock_all[i].T, dtype=np.float32),  # (4, L+H)
                    }
                )

            def _run_chunk(chunk_items: Sequence[dict[str, np.ndarray]], _bs: int) -> np.ndarray:
                ts_items = [
                    ts_cls(
                        target=torch.from_numpy(it["target"]),
                        past_covariates=torch.from_numpy(it["past_covariates"]),
                        future_covariates=torch.from_numpy(it["future_covariates"]),
                    )
                    for it in chunk_items
                ]
                fc = model.forecast(ts_items, prediction_length=self.max_h, output_type="numpy")
                rows = [_extract_tirex2_median_horizon(item, self.max_h) for item in fc]
                return np.vstack(rows)

            safe_bs, _ = _enforce_cross_batch_independence(
                items,
                _run_chunk,
                requested_batch_size=self.batch_size,
                label=f"TiRex2({mode}):{tname}",
            )
            chunk_outs = _run_batched_with_oom_backoff(
                items,
                _run_chunk,
                initial_batch_size=safe_bs,
                label=f"TiRex2({mode}):{tname}",
            )
            fc_mat = np.vstack(chunk_outs)
            preds = np.full((n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                col = fc_mat[:, h - 1]
                preds[:, hi] = np.where(np.isfinite(col), col, fallback)
            out[tname] = preds
        return out


# ---------------------------------------------------------------------------
# 4. Deep Multivariate Exogenous / RevIN Time Series (Native PyTorch, R2_static)
# ---------------------------------------------------------------------------


def _build_revin_modules() -> dict[str, Any]:
    """Lazily define PyTorch RevIN architectures so the script stays importable without torch."""
    torch = _import_torch()
    nn = torch.nn

    class RevIN(nn.Module):
        """Reversible Instance Normalization (Kim et al., ICLR 2022)."""

        def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
            super().__init__()
            self.eps = eps
            self.affine = affine
            if affine:
                self.weight = nn.Parameter(torch.ones(1, 1, num_features))
                self.bias = nn.Parameter(torch.zeros(1, 1, num_features))

        def normalize(self, x: Any) -> tuple[Any, Any, Any]:
            # x: (B, L, C)
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
            x_norm = (x - mean) / std
            if self.affine:
                x_norm = x_norm * self.weight + self.bias
            return x_norm, mean, std

        def denormalize(self, y: Any, mean: Any, std: Any) -> Any:
            # y: (B, H, C)
            if self.affine:
                y = (y - self.bias) / (self.weight + self.eps * self.eps)
            return y * std + mean

    class MovingAvgDecomp(nn.Module):
        def __init__(self, kernel_size: int = 25) -> None:
            super().__init__()
            self.kernel_size = kernel_size
            self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

        def forward(self, x: Any) -> tuple[Any, Any]:
            # x: (B, L, C)
            pad = (self.kernel_size - 1) // 2
            front = x[:, :1, :].repeat(1, pad, 1)
            end = x[:, -1:, :].repeat(1, pad, 1)
            x_pad = torch.cat([front, x, end], dim=1)
            trend = self.avg(x_pad.transpose(1, 2)).transpose(1, 2)
            seasonal = x - trend
            return trend, seasonal

    class DLinearRevINNet(nn.Module):
        """DLinear (Zeng et al., AAAI 2023) wrapped with RevIN."""

        def __init__(self, seq_len: int, n_targets: int, n_horizons: int, kernel: int = 25) -> None:
            super().__init__()
            self.revin = RevIN(n_targets, affine=True)
            self.decomp = MovingAvgDecomp(kernel_size=kernel)
            self.trend_heads = nn.ModuleList([nn.Linear(seq_len, n_horizons) for _ in range(n_targets)])
            self.seas_heads = nn.ModuleList([nn.Linear(seq_len, n_horizons) for _ in range(n_targets)])

        def forward(self, y_hist: Any, exog_hist: Any = None) -> Any:
            del exog_hist
            yn, mean, std = self.revin.normalize(y_hist)
            trend, seas = self.decomp(yn)
            outs = []
            for c in range(y_hist.shape[2]):
                outs.append(self.trend_heads[c](trend[:, :, c]) + self.seas_heads[c](seas[:, :, c]))
            pred_norm = torch.stack(outs, dim=-1)  # (B, H, C)
            return self.revin.denormalize(pred_norm, mean, std)

    class PatchTSTRevINNet(nn.Module):
        """Channel-Independent PatchTST (Nie et al., ICLR 2023) with RevIN."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_horizons: int,
            patch_len: int = 12,
            stride: int = 6,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.patch_len = patch_len
            self.stride = stride
            self.n_patches = (seq_len - patch_len) // stride + 1
            self.revin = RevIN(n_targets, affine=True)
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

        def forward(self, y_hist: Any, exog_hist: Any = None) -> Any:
            del exog_hist
            b, _l, c = y_hist.shape
            yn, mean, std = self.revin.normalize(y_hist)
            # Channel-independent unfold: (B, C, L) -> (B*C, n_patches, patch_len)
            xc = yn.transpose(1, 2).reshape(b * c, -1)
            patches = xc.unfold(dimension=1, size=self.patch_len, step=self.stride)
            tok = self.drop(self.patch_proj(patches) + self.pos_emb)
            h = self.norm(self.encoder(tok))
            pred = self.head(h.reshape(b * c, -1)).reshape(b, c, -1).transpose(1, 2)
            return self.revin.denormalize(pred, mean, std)

    class iTransformerRevINNet(nn.Module):
        """Inverted Transformer (Liu et al., ICLR 2024) over targets + filtered exogenous variates with RevIN."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_exog: int,
            n_horizons: int,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.n_targets = n_targets
            self.revin = RevIN(n_targets, affine=True)
            self.var_embed = nn.Linear(seq_len, d_model)
            self.var_emb = nn.Parameter(torch.randn(1, n_targets + n_exog, d_model) * 0.02)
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

        def forward(self, y_hist: Any, exog_hist: Any = None) -> Any:
            yn, mean, std = self.revin.normalize(y_hist)
            if exog_hist is not None and exog_hist.shape[2] > 0:
                all_v = torch.cat([yn, exog_hist], dim=2)  # (B, L, C_total)
            else:
                all_v = yn
            # Inverted: each variate's lookback becomes one token: (B, C_total, L) -> (B, C_total, D)
            tok = self.drop(self.var_embed(all_v.transpose(1, 2)) + self.var_emb)
            h = self.norm(self.encoder(tok))
            tgt_h = h[:, : self.n_targets, :]  # (B, n_targets, D)
            pred = self.head(tgt_h).transpose(1, 2)  # (B, H, n_targets)
            return self.revin.denormalize(pred, mean, std)

    class TimeXerBlock(nn.Module):
        def __init__(self, d_model: int, nhead: int, dropout: float = 0.15) -> None:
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
            # endo: (B, P+1, D) where last token is global endogenous token [GLB]
            x_n = self.norm1(endo)
            sa, _ = self.self_attn(x_n, x_n, x_n, need_weights=False)
            endo = endo + self.drop(sa)
            # Cross-attention: global endogenous token queries exogenous variate tokens
            glb = endo[:, -1:, :]
            ca, _ = self.cross_attn(self.norm_q(glb), self.norm_kv(exo), self.norm_kv(exo), need_weights=False)
            endo = torch.cat([endo[:, :-1, :], glb + self.drop(ca)], dim=1)
            endo = endo + self.ffn(self.norm2(endo))
            return endo

    class TimeXerRevINNet(nn.Module):
        """TimeXer (Wang et al., NeurIPS 2024): Patch endogenous + global-to-exogenous cross-attention + RevIN."""

        def __init__(
            self,
            seq_len: int,
            n_targets: int,
            n_exog: int,
            n_horizons: int,
            patch_len: int = 12,
            stride: int = 6,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            self.n_targets = n_targets
            self.patch_len = patch_len
            self.stride = stride
            self.n_patches = (seq_len - patch_len) // stride + 1
            self.revin = RevIN(n_targets, affine=True)
            self.patch_proj = nn.Linear(patch_len, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
            self.glb_tokens = nn.Parameter(torch.randn(n_targets, 1, 1, d_model) * 0.02)
            self.exo_proj = nn.Linear(seq_len, d_model)
            self.exo_emb = nn.Parameter(torch.randn(1, n_targets + n_exog, d_model) * 0.02)
            self.drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([TimeXerBlock(d_model, nhead, dropout) for _ in range(num_layers)])
            self.norm = nn.LayerNorm(d_model)
            self.heads = nn.ModuleList(
                [nn.Linear((self.n_patches + 1) * d_model, n_horizons) for _ in range(n_targets)]
            )

        def forward(self, y_hist: Any, exog_hist: Any = None) -> Any:
            b = y_hist.shape[0]
            yn, mean, std = self.revin.normalize(y_hist)
            # Variate-level exogenous bank includes all normalized targets + standardized exogenous
            exo_bank = torch.cat([yn, exog_hist], dim=2) if (exog_hist is not None and exog_hist.shape[2] > 0) else yn
            exo_tok = self.drop(self.exo_proj(exo_bank.transpose(1, 2)) + self.exo_emb)  # (B, C_all, D)

            outs = []
            for c in range(self.n_targets):
                patches = yn[:, :, c].unfold(dimension=1, size=self.patch_len, step=self.stride)
                p_tok = self.drop(self.patch_proj(patches) + self.pos_emb)
                glb = self.glb_tokens[c].expand(b, -1, -1)
                endo = torch.cat([p_tok, glb], dim=1)
                for blk in self.blocks:
                    endo = blk(endo, exo_tok)
                endo = self.norm(endo)
                outs.append(self.heads[c](endo.reshape(b, -1)))
            pred = torch.stack(outs, dim=-1)  # (B, H, C)
            return self.revin.denormalize(pred, mean, std)

    return {
        "DLinear_RevIN": DLinearRevINNet,
        "PatchTST_RevIN": PatchTSTRevINNet,
        "iTransformer_RevIN": iTransformerRevINNet,
        "TimeXer_RevIN": TimeXerRevINNet,
    }


class DeepRevINTimeSeriesPredictor:
    """Per-episode R2_static PyTorch RevIN predictor for PatchTST, TimeXer, DLinear, iTransformer."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        arch: str,
        lookback: int = 96,
        device: str = "cuda",
        batch_size: int = 64,
        max_epochs: int = 80,
        patience: int = 12,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.arch = arch
        self.lookback = int(lookback)
        self.device = device
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.uses_exog = arch in ("TimeXer_RevIN", "iTransformer_RevIN")

        self.live_exog_: list[str] = []
        self.exog_stats_: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.target_medians_: np.ndarray | None = None
        self.target_scales_: np.ndarray | None = None
        self.model_: Any = None

    def _build_windows(
        self,
        src: CausalBatch | _FitCausalSource,
    ) -> tuple[np.ndarray, np.ndarray]:
        lb = self.lookback
        assert self.target_medians_ is not None
        y_raw = src.window_matrix(self.targets, lookback=lb)  # (N, L, C_t)
        y_win = np.empty_like(y_raw, dtype=np.float32)
        for ti in range(len(self.targets)):
            y_win[:, :, ti] = _causal_impute_2d_windows(
                y_raw[:, :, ti], float(self.target_medians_[ti])
            ).astype(np.float32)

        if not self.uses_exog:
            return y_win, np.zeros((src.n_origins, lb, 0), dtype=np.float32)

        offsets = np.arange(lb - 1, -1, -1, dtype=np.int64)
        clock = _clock_harmonics_for_steps(src.origin_steps[:, None] - offsets[None, :]).astype(np.float32)
        if self.live_exog_:
            assert self.exog_stats_ is not None
            raw_exog = src.window_matrix(self.live_exog_, lookback=lb)
            exog_std = _apply_exog_transform(
                raw_exog, *self.exog_stats_, preserve_nan=False, standardize=True
            ).astype(np.float32)
            exog_win = np.concatenate([exog_std, clock], axis=-1)
        else:
            exog_win = clock
        return y_win, exog_win

    def fit(self, fit_df: pd.DataFrame) -> None:
        _release_model_cache()
        torch = _import_torch()
        nn = torch.nn
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        medians = []
        scales = []
        for tname in self.targets:
            vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            fin = vals[np.isfinite(vals)]
            medians.append(float(np.median(fin)) if fin.size else 0.0)
            sd = float(np.std(fin)) if fin.size >= 2 else 1.0
            scales.append(max(sd, 1e-3))
        self.target_medians_ = np.asarray(medians, dtype=np.float64)
        self.target_scales_ = np.asarray(scales, dtype=np.float64)

        if self.uses_exog:
            self.live_exog_ = filter_live_exog_columns(fit_df, self.targets)
            self.exog_stats_ = _fit_exog_stats(fit_df, self.live_exog_)

        fit_steps = _index_to_hour_steps(fit_df.index)
        n_fit = int(fit_steps.size)
        min_start = min(self.lookback, max(0, n_fit - 1))
        origin_idx = np.arange(min_start, n_fit, dtype=np.int64)
        src = _FitCausalSource(fit_df, origin_idx)
        y_win, exog_win = self._build_windows(src)

        # Build exact future targets y(t+h) strictly inside fit_df
        y_fut = np.full((src.n_origins, len(self.horizons), len(self.targets)), np.nan, dtype=np.float64)
        for ti, tname in enumerate(self.targets):
            col_vals = fit_df[tname].to_numpy(dtype=np.float64, copy=False)
            for hi, h in enumerate(self.horizons):
                y_fut[:, hi, ti] = _lookup_future_fit_labels(fit_steps, col_vals, src.origin_steps, h)

        valid = np.all(np.isfinite(y_fut), axis=(1, 2))
        y_win = y_win[valid]
        exog_win = exog_win[valid]
        y_fut = y_fut[valid].astype(np.float32)

        n_samples = int(y_win.shape[0])
        if n_samples < 32:
            self.model_ = None
            return

        # Strict temporal train/val split inside fit_df with 24h embargo
        n_val = max(24, int(0.18 * n_samples))
        n_tr = max(16, n_samples - n_val - 24)
        tr_y, tr_e, tr_lbl = y_win[:n_tr], exog_win[:n_tr], y_fut[:n_tr]
        va_y, va_e, va_lbl = y_win[n_tr + 24 :], exog_win[n_tr + 24 :], y_fut[n_tr + 24 :]
        if va_y.shape[0] < 8:
            va_y, va_e, va_lbl = y_win[-n_val:], exog_win[-n_val:], y_fut[-n_val:]

        nets = _build_revin_modules()
        cls = nets[self.arch]
        n_targets = len(self.targets)
        n_horizons = len(self.horizons)
        n_exog = int(exog_win.shape[2])

        if self.arch in ("DLinear_RevIN", "PatchTST_RevIN"):
            model = cls(self.lookback, n_targets, n_horizons)
        else:
            model = cls(self.lookback, n_targets, n_exog, n_horizons)
        model = model.to(self.device)

        scale_t = torch.tensor(self.target_scales_, dtype=torch.float32, device=self.device).view(1, 1, n_targets)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs, eta_min=1e-5)
        loss_fn = nn.SmoothL1Loss(beta=0.5)

        t_tr_y = torch.from_numpy(tr_y)
        t_tr_e = torch.from_numpy(tr_e)
        t_tr_l = torch.from_numpy(tr_lbl)
        t_va_y = torch.from_numpy(va_y).to(self.device)
        t_va_e = torch.from_numpy(va_e).to(self.device)
        t_va_l = torch.from_numpy(va_lbl).to(self.device)

        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_state: dict[str, Any] | None = None
        stale = 0
        bs = max(8, min(self.batch_size, n_tr))

        for _epoch in range(self.max_epochs):
            model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                by = t_tr_y[idx].to(self.device)
                be = t_tr_e[idx].to(self.device)
                bl = t_tr_l[idx].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                pred = model(by, be)
                loss = loss_fn(pred / scale_t, bl / scale_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                vpred = model(t_va_y, t_va_e)
                vloss = float(torch.mean(((vpred - t_va_l) / scale_t) ** 2).item())
            if math.isfinite(vloss) and vloss < best_val - 1e-6:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model_ = model

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        torch = _import_torch()
        y_win, exog_win = self._build_windows(batch)
        n_origins = batch.n_origins

        if self.model_ is None:
            return {
                tname: np.repeat(y_win[:, -1:, ti].astype(np.float64), len(self.horizons), axis=1)
                for ti, tname in enumerate(self.targets)
            }

        indices = list(range(n_origins))

        def _run_chunk(chunk_idx: Sequence[int], _bs: int) -> np.ndarray:
            by = torch.from_numpy(y_win[list(chunk_idx)]).to(self.device)
            be = torch.from_numpy(exog_win[list(chunk_idx)]).to(self.device)
            with torch.no_grad():
                pred = self.model_(by, be)
            return pred.detach().float().cpu().numpy().astype(np.float64)  # (chunk, H, C)

        chunks = _run_batched_with_oom_backoff(
            indices,
            _run_chunk,
            initial_batch_size=max(32, self.batch_size * 2),
            label=f"{self.arch}",
        )
        all_preds = np.stack(chunks, axis=0)  # (N, H, C)
        out: dict[str, np.ndarray] = {}
        for ti, tname in enumerate(self.targets):
            fb = y_win[:, -1:, ti].astype(np.float64)
            mat = all_preds[:, :, ti]
            out[tname] = np.where(np.isfinite(mat), mat, fb)

        # Free GPU memory after finishing this compartment
        self.model_ = self.model_.to("cpu")
        _clear_accelerator_cache()
        return out


# ---------------------------------------------------------------------------
# 5. Tabular Deep Learning on Diurnal-Anomaly Features: TabM_Anomaly (R2_static)
# ---------------------------------------------------------------------------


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
            # x: (B, K, in_dim)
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
            # x: (B, F) -> (B, K, F) -> (B, K)
            h = x.unsqueeze(1).expand(-1, self.k, -1)
            h = self.drop(torch.nn.functional.silu(self.norm1(self.fc1(h))))
            h = self.drop(torch.nn.functional.silu(self.norm2(self.fc2(h))))
            return self.head(h).squeeze(-1)

    return NativeTabM()


class _NativeTabMWrapper:
    def __init__(self, *, device: str, seed: int = 0) -> None:
        self.device = device
        self.seed = seed
        self.model_: Any = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        split: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        torch = _import_torch()
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n = x.shape[0]
        if split is not None:
            tr_idx, va_idx = split
            x_tr, y_tr_raw = x[tr_idx], y[tr_idx]
            x_va, y_va_raw = x[va_idx], y[va_idx]
        else:
            n_val = max(24, int(0.18 * n))
            n_tr = max(16, n - n_val - 24)
            x_tr, y_tr_raw = x[:n_tr], y[:n_tr]
            x_va, y_va_raw = x[n_tr + 24 :], y[n_tr + 24 :]
            if x_va.shape[0] < 8:
                x_va, y_va_raw = x[-n_val:], y[-n_val:]

        # Compute target mean/std strictly on train split (zero val leakage into normalization)
        self.y_mean_ = float(np.mean(y_tr_raw))
        self.y_std_ = max(float(np.std(y_tr_raw)), 1e-4)
        y_tr = (y_tr_raw - self.y_mean_) / self.y_std_
        y_va = (y_va_raw - self.y_mean_) / self.y_std_
        n_tr = int(x_tr.shape[0])

        model = _make_native_tabm_regressor(x.shape[1]).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        t_xtr = torch.from_numpy(x_tr)
        t_ytr = torch.from_numpy(y_tr)
        t_xva = torch.from_numpy(x_va).to(self.device)
        t_yva = torch.from_numpy(y_va).to(self.device)

        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_state = None
        stale = 0
        bs = min(128, n_tr)
        for _ in range(80):
            model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                bx = t_xtr[idx].to(self.device)
                by = t_ytr[idx].to(self.device)
                opt.zero_grad(set_to_none=True)
                out_k = model(bx)  # (B, K)
                # TabM trains each member independently (per-member MSE) and averages at test time
                loss = torch.mean((out_k - by.unsqueeze(1)) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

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


class TabMAnomalyPredictor:
    """R2_static TabM tabular DL on diurnal-anomaly residual features (24h-embargo temporal val split)."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 0,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: list[str] = list(spec["targets"])
        self.horizons: list[int] = [int(h) for h in spec["horizons"]]
        self.device = device
        self.seed = int(seed)
        self.runtime_meta = runtime_meta
        self.live_exog_: list[str] = []
        self.target_medians_: dict[str, float] = {}
        self.preprocessors_: dict[tuple[str, int], FitOnlyPreprocessor] = {}
        self.models_: dict[tuple[str, int], Any] = {}
        self.backend_used_: str = "unknown"

    def _fit_one(self, x_all: np.ndarray, r_all: np.ndarray, ok_steps: np.ndarray) -> Any:
        # Strict 24h-embargo temporal validation split inside fit_df so adjacent hours
        # NEVER leak into TabM early stopping!
        split = temporal_train_val_split(ok_steps, val_fraction=0.18, embargo_hours=24)
        try:
            from pytabkit import TabM_D_Regressor  # type: ignore[import-not-found]

            dev = self.device if self.device in ("cuda", "cpu") else "cpu"
            try:
                est = TabM_D_Regressor(device=dev, random_state=self.seed, verbosity=0)
            except TypeError:
                est = TabM_D_Regressor(device=dev, random_state=self.seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if split is not None:
                    tr_idx, va_idx = split
                    est.fit(
                        x_all[tr_idx].astype(np.float32),
                        r_all[tr_idx].astype(np.float32),
                        X_val=x_all[va_idx].astype(np.float32),
                        y_val=r_all[va_idx].astype(np.float32),
                    )
                else:
                    est.fit(x_all.astype(np.float32), r_all.astype(np.float32))
            self.backend_used_ = "pytabkit_temporal_val" if split is not None else "pytabkit"
            if self.runtime_meta is not None:
                self.runtime_meta["backend_used"] = self.backend_used_
            return est
        except Exception as exc:
            if self.backend_used_ == "unknown":
                print(
                    f"    [TabM_Anomaly] pytabkit unavailable/incompatible ({type(exc).__name__}: {exc}); "
                    "using native PyTorch BatchEnsemble TabM (24h-embargo temporal val).",
                    flush=True,
                )
            est = _NativeTabMWrapper(device=self.device, seed=self.seed)
            est.fit(x_all, r_all, split=split)
            self.backend_used_ = "native_pytorch_tabm_temporal_val"
            if self.runtime_meta is not None:
                self.runtime_meta["backend_used"] = self.backend_used_
            return est

    def fit(self, fit_df: pd.DataFrame) -> None:
        _release_model_cache()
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
                prep = FitOnlyPreprocessor(standardize=True, winsorize=True)
                x_tr = prep.fit_transform(x_raw[ok])
                r_tr = y_fut[ok] - anchor[ok]
                self.preprocessors_[(tname, h)] = prep
                self.models_[(tname, h)] = self._fit_one(x_tr, r_tr, src.origin_steps[ok])

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for tname in self.targets:
            preds = np.full((batch.n_origins, len(self.horizons)), np.nan, dtype=np.float64)
            for hi, h in enumerate(self.horizons):
                anchor, x_raw = build_anomaly_tree_features(
                    batch, tname, h, self.targets, self.live_exog_, self.target_medians_[tname]
                )
                x_te = self.preprocessors_[(tname, h)].transform(x_raw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r_hat = np.asarray(
                        self.models_[(tname, h)].predict(x_te.astype(np.float32)), dtype=np.float64
                    ).reshape(-1)
                preds[:, hi] = np.where(np.isfinite(r_hat), anchor + r_hat, anchor)
            out[tname] = preds
        _clear_accelerator_cache()
        return out


# ---------------------------------------------------------------------------
# Method registry, dependency checks, and resumable CLI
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


def _check_gpu_method_availability(method: str) -> tuple[bool, str]:
    try:
        __import__("torch")
    except Exception as exc:
        return False, f"PyTorch unavailable ({type(exc).__name__}: {exc})"

    if method in ("Chronos2_Univar", "Chronos2_Covariates"):
        try:
            __import__("chronos")
            return True, ""
        except Exception as exc:
            return False, f"chronos-forecasting unavailable ({type(exc).__name__}: {exc})"

    if method in ("Chronos3_Univar", "Chronos3_Covariates"):
        ver = _chronos_version_tuple()
        if ver is None or (len(ver) > 0 and ver[0] < 3):
            return False, f"chronos-forecasting>=3.0 required for {method} (installed: {ver})"
        return True, ""

    if method == "TimesFM25":
        try:
            import timesfm  # type: ignore[import-not-found]

            if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):
                return False, "Installed `timesfm` lacks `TimesFM_2p5_200M_torch` (install `timesfm[torch]`)."
            return True, ""
        except Exception as exc:
            return False, f"timesfm unavailable ({type(exc).__name__}: {exc})"

    if method == "TiRex2":
        try:
            __import__("tirex2")
            return True, ""
        except Exception as exc:
            return False, f"`tirex2` (`pip install tirex-2`) unavailable ({type(exc).__name__}: {exc}); refusing TiRex v1 fallback."

    return True, ""


DEFAULT_GPU_METHODS: tuple[str, ...] = (
    "Chronos2_Univar",
    "Chronos2_Covariates",
    "TimesFM25",
    "TiRex2",
    "DLinear_RevIN",
    "PatchTST_RevIN",
    "iTransformer_RevIN",
    "TimeXer_RevIN",
    "TabM_Anomaly",
)

ALL_GPU_METHODS: tuple[str, ...] = (
    "Chronos2_Univar",
    "Chronos2_Covariates",
    "Chronos3_Univar",
    "Chronos3_Covariates",
    "TimesFM25",
    "TiRex2",
    "DLinear_RevIN",
    "PatchTST_RevIN",
    "iTransformer_RevIN",
    "TimeXer_RevIN",
    "TabM_Anomaly",
)


def _method_spec(
    method: str,
    *,
    device: str,
    batch_size: int,
    seed: int,
    max_epochs: int,
) -> tuple[str, Callable[[dict[str, Any]], Any], dict[str, Any]]:
    if method == "Chronos2_Univar":
        return (
            "R2_static",
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-2", use_covariates=False, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-2", "covariates": False, "context_length": 512},
        )
    if method == "Chronos2_Covariates":
        return (
            "R2_static",
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-2", use_covariates=True, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-2", "covariates": True, "context_length": 512},
        )
    if method == "Chronos3_Univar":
        return (
            "R2_static",
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-3-small", use_covariates=False, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-3-small", "covariates": False, "context_length": 512},
        )
    if method == "Chronos3_Covariates":
        return (
            "R2_static",
            lambda spec: ChronosTSFMPredictor(
                spec, model_id="amazon/chronos-3-small", use_covariates=True, device=device, batch_size=batch_size
            ),
            {"family": "tsfm", "checkpoint": "amazon/chronos-3-small", "covariates": True, "context_length": 512},
        )
    if method == "TimesFM25":
        meta: dict[str, Any] = {
            "family": "tsfm",
            "checkpoint": "google/timesfm-2.5-200m-pytorch",
            "context_length": 512,
            "force_flip_invariance": True,
        }
        return (
            "R2_static",
            lambda spec, _m=meta: TimesFM25Predictor(
                spec, context_length=512, device=device, batch_size=batch_size, runtime_meta=_m
            ),
            meta,
        )
    if method == "TiRex2":
        meta = {"family": "tsfm", "checkpoint": "NX-AI/TiRex-2", "context_length": 512}
        return (
            "R2_static",
            lambda spec, _m=meta: TiRex2Predictor(
                spec,
                context_length=512,
                device=device,
                batch_size=max(8, batch_size // 2),
                runtime_meta=_m,
            ),
            meta,
        )
    if method in ("DLinear_RevIN", "PatchTST_RevIN", "iTransformer_RevIN", "TimeXer_RevIN"):
        return (
            "R2_static",
            lambda spec: DeepRevINTimeSeriesPredictor(
                spec,
                arch=method,
                lookback=96,
                device=device,
                batch_size=batch_size,
                max_epochs=max_epochs,
                seed=seed,
            ),
            {
                "family": "deep_revin_ts",
                "implementation": "native_pytorch_revin",
                "lookback": 96,
                "max_epochs": max_epochs,
                "revin": True,
                "winsorize": "1-99%",
            },
        )
    if method == "TabM_Anomaly":
        meta = {
            "family": "tabular_dl",
            "winsorize": "1-99%",
            "temporal_val_embargo_hours": 24,
            "stationary_exog_only": True,
        }
        return (
            "R2_static",
            lambda spec, _m=meta: TabMAnomalyPredictor(spec, device=device, seed=seed, runtime_meta=_m),
            meta,
        )
    raise ValueError(f"Unknown greenhouse GPU method {method!r}; choices: {', '.join(ALL_GPU_METHODS)}")


def _fmt_score(val: float | None) -> str:
    return f"{val:+.4f}" if isinstance(val, (int, float)) and math.isfinite(val) else "   N/A"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run zero-leakage GPU external baselines on EcologyRSI-DSH greenhouse datasets (model_selection)."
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
        help="Subset of GPU methods to run (comma or space separated). Default: all standard GPU methods.",
    )
    parser.add_argument(
        "--include-chronos3",
        action="store_true",
        help="Also run Chronos3_Univar and Chronos3_Covariates when chronos-forecasting>=3.0 is installed.",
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
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Execution device (default: auto -> cuda > mps > cpu).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Initial GPU batch size (default: 64).")
    parser.add_argument("--max-epochs", type=int, default=80, help="Max epochs for RevIN DL models (default: 80).")
    parser.add_argument("--force", action="store_true", help="Recompute methods even if complete JSON exists.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--list-methods", action="store_true", help="List available GPU methods and exit.")
    return parser


def _is_already_complete(dataset: str, method: str, results_dir: Path) -> bool:
    out_file = result_path(dataset, method, results_dir)
    if not out_file.is_file():
        return False
    try:
        existing = load_result_json(out_file)
        all_refs = dataset_tasks(dataset, split="all")
        return (
            existing.get("status") == "ok"
            and existing.get("stage") == ALLOWED_STAGE
            and set(all_refs).issubset(set((existing.get("tasks") or {}).keys()))
            and all((existing["tasks"][r].get("status") == "ok") for r in all_refs)
        )
    except Exception:
        return False


def _preflight_tsfm_load(method: str, device: str) -> tuple[bool, str]:
    """Pre-load optional TSFM checkpoint once so load/arch errors downgrade cleanly to skipped."""
    try:
        if method in ("Chronos2_Univar", "Chronos2_Covariates"):
            _load_chronos_pipeline("amazon/chronos-2", device)
        elif method in ("Chronos3_Univar", "Chronos3_Covariates"):
            _load_chronos_pipeline("amazon/chronos-3-small", device)
        elif method == "TimesFM25":
            _load_timesfm_model(device)
        elif method == "TiRex2":
            _load_tirex2_model(device)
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

    datasets = _parse_csv_or_list(args.datasets)
    for ds in datasets:
        if ds not in GREENHOUSE_DATASETS:
            parser.error(f"Unknown greenhouse dataset {ds!r}; expected subset of {GREENHOUSE_DATASETS}")

    if args.methods:
        methods = _parse_csv_or_list(args.methods)
        for m in methods:
            if m not in ALL_GPU_METHODS:
                parser.error(f"Unknown method {m!r}; available: {', '.join(ALL_GPU_METHODS)}")
    else:
        methods = list(DEFAULT_GPU_METHODS)
        if args.include_chronos3:
            methods = list(ALL_GPU_METHODS)
        else:
            ver = _chronos_version_tuple()
            if ver is not None and len(ver) > 0 and ver[0] >= 3:
                methods.extend(["Chronos3_Univar", "Chronos3_Covariates"])

    try:
        device = resolve_torch_device(args.device)
    except Exception as exc:
        print(f"[greenhouse-gpu] PyTorch unavailable ({exc}); recording skipped methods.", flush=True)
        device = "cpu"

    hw = detect_hardware(device)
    print(
        f"[greenhouse-gpu] device={device} | hardware={hw.get('label')} | "
        f"torch={hw.get('torch_version')} | cuda={hw.get('cuda_version')} | "
        f"datasets={datasets} | methods={len(methods)} | batch_size={args.batch_size}",
        flush=True,
    )

    had_error = False
    for method in methods:
        # Outer loop by method so cached TSFM weights stay hot across both 2018 and 2019 datasets!
        ok_avail, reason = _check_gpu_method_availability(method)
        regime, make_pred, extra_meta = _method_spec(
            method,
            device=device,
            batch_size=args.batch_size,
            seed=args.seed,
            max_epochs=args.max_epochs,
        )
        if not ok_avail:
            for ds in datasets:
                print(f"  [SKIP] {ds:18s} | {method:22s} -> {reason}", flush=True)
                record_skipped_method(
                    ds,
                    method=method,
                    regime=regime,
                    reason=reason,
                    hardware=hw,
                    results_dir=args.results_dir,
                    extra_meta=extra_meta,
                )
            continue

        # Skip heavy checkpoint download/load when resuming already-complete datasets.
        needs_run = args.force or any(not _is_already_complete(ds, method, args.results_dir) for ds in datasets)

        # Pre-flight load TSFM checkpoint once (graceful skip for optional TSFMs like TimesFM25/TiRex2/Chronos3)
        if needs_run and extra_meta.get("family") == "tsfm":
            ok_load, load_reason = _preflight_tsfm_load(method, device)
            if not ok_load:
                for ds in datasets:
                    print(f"  [SKIP] {ds:18s} | {method:22s} -> {load_reason}", flush=True)
                    record_skipped_method(
                        ds,
                        method=method,
                        regime=regime,
                        reason=load_reason,
                        hardware=hw,
                        results_dir=args.results_dir,
                        extra_meta=extra_meta,
                    )
                continue

        for ds in datasets:
            payload = evaluate_dataset(
                ds,
                make_pred,
                method=method,
                regime=regime,
                hardware=hw,
                results_dir=args.results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=args.seed,
                catch_errors=True,
                extra_meta=extra_meta,
            )
            status = payload.get("status", "unknown")
            # Gracefully downgrade gated/missing-checkpoint/unsupported-arch TSFM load errors
            # ONLY when clearly an environment/checkpoint availability error — otherwise report error!
            if status != "ok":
                had_error = True
            h_all = (payload.get("horizon_means") or {}).get("all") or {}
            h_str = "/".join(_fmt_score(h_all.get(str(h))).strip() for h in (1, 6, 24))
            print(
                f"  [{status.upper():7s}] {ds:18s} | {method:22s} ({regime:9s}) | "
                f"train={_fmt_score(payload.get('train_mean'))} "
                f"holdout={_fmt_score(payload.get('holdout_mean'))} "
                f"all={_fmt_score(payload.get('all_mean'))} | "
                f"1/6/24h={h_str} | cov={payload.get('coverage_min', 0.0):.3f} | "
                f"{payload.get('wall_seconds', 0.0):.2f}s",
                flush=True,
            )
            if payload.get("error"):
                print(f"           error: {payload['error'][:300]}", flush=True)

        # Release VRAM cleanly between model families
        if method not in ("Chronos2_Univar", "Chronos3_Univar"):
            _release_model_cache()

    _release_model_cache()
    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
