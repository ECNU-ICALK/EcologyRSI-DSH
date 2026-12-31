#!/usr/bin/env python3
"""GPU external baseline suite for Microcosm algae datasets (B1 & B2).

Strictly evaluates ONLY on ``stage == "model_selection"`` via
``benchmarks.external_baselines.core`` (never touches ``validation`` or
``final_test``).

Model families & Four-Track taxonomy:
1. Track I — Pretrained Foundation Models (``R2_static``):
   - ``TabICLv2_Pooled`` (``tabicl``, BSD-3-Clause, pooled direct + native NaN)
   - ``TabPFNv2_Pooled`` (``tabpfn``, Apache-2.0 open weights via ``ModelVersion.V2``, zero HF_TOKEN needed)
   - ``TabPFN25_Pooled`` (``tabpfn``, optional / HF-gated, graceful skip)
   - ``Chronos2_ShortSeq_Control`` (diagnostic short-trajectory TSFM control
     with T4-safe autocast precision, RMSE-aligned quantile-grid mean, OOM
     backoff, and shape-altering batch-independence verification)
2. Track II — In-Domain Tabular DL & Continuous/Sequence SciML (``R2_static``):
   - ``TabM_Pooled`` (``pytabkit`` TabM or faithful PyTorch BatchEnsemble MLP
     with community-pair-grouped CV, small-sample batch size, and pure MSE)
   - ``RealMLP_Pooled`` (``pytabkit``, community-pair-grouped CV bagging)
   - ``MiRNN_Masked`` (zero-gated missingness-aware microbial RNN with exact
     physical 25x dilution operator, preserved post-gap ``dt_obs``, and
     per-(species, horizon) baseline-RMSE-weighted pure MSE)
   - ``NSM_UDE_Pulse`` (Thompson et al. PNAS 2026 nonnegative-mediator Neural
     Species Mediator / UDE with exact physical 25x dilution at t=6+, clean
     [6, 7] RK4 integration, full causal well-prefix assimilation, ultra-compact
     neural residual, and baseline-RMSE-weighted pure MSE)
3. Track III — Causal Online Streaming Foundation Model (``R3_online``):
   - ``TabICLv2_Online`` (zero-gradient causal well-boundary in-context refit
     using native NaN pooled features strictly from observed history ``<= t``)
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from sklearn.preprocessing import StandardScaler

from benchmarks.external_baselines.core import (
    DEFAULT_PROBE_SAMPLE_SIZE,
    DEFAULT_RESULTS_DIR,
    MICROCOSM_DATASETS,
    MICROCOSM_DATASETS_V2,
    MICROCOSM_DATASETS_V2_DISJOINT,
    TRACK_FOUNDATION,
    TRACK_R2_SCRATCH,
    TRACK_R3_ONLINE,
    VALID_PROTOCOLS,
    CausalBatch,
    _future_df_from_stream,
    _steps_to_datetime_index,
    clear_accelerator_cache,
    dataset_tasks,
    datasets_for_protocol,
    default_results_dir,
    detect_hardware,
    evaluate_dataset,
    is_oom_error,
    perturb_tsfm_item,
    recommended_batch_size,
    record_skipped_method,
    run_batched_with_oom_backoff,
    select_autocast_dtype,
    set_global_seed,
    verify_batch_independence,
)
from benchmarks.external_baselines.microcosm_cpu import (
    DILUTION_FACTOR,
    LN10,
    TARGET_BOUNDS,
    _OnlineWellBufferMixin,
    build_pooled_test_arrays,
    build_pooled_train_arrays,
    build_pooled_train_arrays_with_groups,
    default_persistence_matrix,
    detect_varying_env_cols,
    df_day_steps,
    enforce_zero_gating_batch,
    extract_batch_env_matrix_for_horizon,
    inoc_col_for,
    make_group_val_folds,
)

# ---------------------------------------------------------------------------
# Device, PyTorch, and physics utilities
# ---------------------------------------------------------------------------


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def resolve_torch_device(requested: str = "auto") -> str:
    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    if not _has_torch():
        return "cpu"
    import torch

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


def _resolve_sciml_device(requested_device: str, n_wells: int, force_gpu_sciml: bool = False) -> tuple[str, str]:
    """Auto-route tiny-tensor SciML workloads to CPU to avoid GPU kernel launch overhead."""
    if force_gpu_sciml or requested_device == "cpu":
        return requested_device, "requested"
    if int(n_wells) <= 64:
        return "cpu", "auto_cpu_tiny_tensor"
    return requested_device, "requested"


def _torch_physical_dilution(y: Any, factor: float = DILUTION_FACTOR) -> Any:
    """Exact differentiable 25x serial-transfer dilution in ``log10(1 + x)`` space."""
    import torch

    clipped = torch.clamp(y, TARGET_BOUNDS[0], TARGET_BOUNDS[1])
    x_lin = torch.clamp(torch.expm1(clipped * LN10), min=0.0)
    return torch.log1p(x_lin / float(factor)) / LN10


def _filter_callable_kwargs(fn: Any, desired: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(desired)
        return {k: v for k, v in desired.items() if k in params}
    except Exception:
        return dict(desired)


def _filter_init_kwargs(cls: Any, desired: dict[str, Any]) -> dict[str, Any]:
    return _filter_callable_kwargs(getattr(cls, "__init__", cls), desired)


def _is_gated_hf_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    keywords = (
        "gated",
        "401",
        "403",
        "unauthorized",
        "forbidden",
        "hf_token",
        "hugging face",
        "huggingface",
        "access to model",
        "authentication",
        "accept the license",
        "terms of use",
        "token is required",
        "cannot access gated repo",
    )
    return any(k in msg for k in keywords)


def _parse_csv_or_list(items: Sequence[str] | None) -> list[str]:
    if not items:
        return []
    out: list[str] = []
    for raw in items:
        for tok in str(raw).split(","):
            val = tok.strip()
            if val:
                out.append(val)
    return out


def _parse_seeds(seed: int, seeds_arg: Sequence[str] | None) -> list[int]:
    if not seeds_arg:
        return [int(seed)]
    parsed = [int(tok) for tok in _parse_csv_or_list(seeds_arg)]
    return parsed if parsed else [int(seed)]


# ---------------------------------------------------------------------------
# 1. Track I & III Tabular Foundation Models: TabICLv2 (Static & Online) & TabPFN-2.5
# ---------------------------------------------------------------------------


def _select_tabfm_guard_pair(
    x32: np.ndarray,
    metas: Sequence[tuple[int, int]] | None = None,
) -> list[np.ndarray]:
    """Select 2 representative float32 rows (preferring finite features & distinct origins) for batch guard."""
    n = int(x32.shape[0])
    if n < 2:
        return [x32[0].copy()] if n == 1 else []
    idx0 = 0
    for i in range(n):
        if bool(np.any(np.isfinite(x32[i]))):
            idx0 = i
            break
    idx1 = 1 if idx0 == 0 else 0
    if metas is not None and len(metas) == n:
        orig0 = metas[idx0][0]
        for j in range(n):
            if j != idx0 and metas[j][0] != orig0 and bool(np.any(np.isfinite(x32[j]))):
                idx1 = j
                break
        else:
            for j in range(n):
                if j != idx0 and bool(np.any(np.isfinite(x32[j]))):
                    idx1 = j
                    break
    else:
        for j in range(n):
            if j != idx0 and bool(np.any(np.isfinite(x32[j]))):
                idx1 = j
                break
    return [x32[idx0].copy(), x32[idx1].copy()]


def _predict_tabfm_with_batch_guard(
    model: Any,
    x32: np.ndarray,
    *,
    default_batch_size: int,
    label: str,
    metas: Sequence[tuple[int, int]] | None = None,
    tol: float = 1e-5,
    guard_cache: dict[Any, dict[str, Any]] | None = None,
    cache_key: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute batched TabFM inference guarded by ``verify_batch_independence`` and OOM backoff."""
    n = int(x32.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64), {
            "passed": True,
            "max_diff": 0.0,
            "effective_batch_size": max(1, int(default_batch_size)),
            "n_checked": 0,
        }

    model_key: Any = id(model) if cache_key is None else cache_key
    cached_guard = guard_cache.get(model_key) if guard_cache is not None else None
    if cached_guard is not None:
        guard = cached_guard
    else:
        def _predict_rows(items: Sequence[np.ndarray]) -> np.ndarray:
            arr = np.stack([np.asarray(it, dtype=np.float32) for it in items], axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                raw = model.predict(arr)
            return np.asarray(raw, dtype=np.float64).reshape(-1)

        pair = _select_tabfm_guard_pair(x32, metas=metas)
        guard = verify_batch_independence(_predict_rows, pair, perturb_fn=perturb_tsfm_item, tol=tol)
        if not bool(guard["passed"]):
            print(
                f"    [LEAKAGE-GUARD] {label}: cross-batch coupling detected "
                f"(max_diff={float(guard['max_diff']):.4g}); forcing batch_size=1!",
                flush=True,
            )
        if guard_cache is not None and int(guard.get("n_checked") or 0) >= 2:
            guard_cache[model_key] = dict(guard)

    passed = bool(guard["passed"])
    max_diff = float(guard["max_diff"])
    start_bs = 1 if (not passed or guard.get("safe_batch_size") == 1) else max(1, int(default_batch_size))

    def _run_chunk(chunk_idx: Sequence[int], _bs: int) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = model.predict(x32[list(chunk_idx)])
        return np.asarray(raw, dtype=np.float64).reshape(-1)

    idx = list(range(n))
    chunks, eff_bs = run_batched_with_oom_backoff(_run_chunk, idx, batch_size=start_bs, min_batch_size=1)
    y_hat = np.asarray(chunks, dtype=np.float64).reshape(-1)
    return y_hat, {
        "passed": passed,
        "max_diff": max_diff,
        "effective_batch_size": int(eff_bs),
        "n_checked": int(guard.get("n_checked") or 0),
    }


def _merge_tabfm_guard_meta(
    runtime_meta: dict[str, Any],
    passed: bool,
    max_diff: float,
    eff_bs: int,
    *,
    n_checked: int = 2,
) -> None:
    """Conservatively merge TabFM batch-independence telemetry into ``runtime_meta``."""
    if n_checked < 2 and "batch_independence_passed" in runtime_meta:
        return
    prev_passed = bool(runtime_meta.get("batch_independence_passed", True))
    runtime_meta["batch_independence_passed"] = prev_passed and bool(passed)
    prev_diff = runtime_meta.get("batch_independence_max_diff")
    if isinstance(prev_diff, (int, float)) and not isinstance(prev_diff, bool):
        if math.isfinite(float(prev_diff)) and math.isfinite(max_diff):
            runtime_meta["batch_independence_max_diff"] = max(float(prev_diff), float(max_diff))
        else:
            runtime_meta["batch_independence_max_diff"] = float("inf")
    else:
        runtime_meta["batch_independence_max_diff"] = float(max_diff)
    prev_bs = runtime_meta.get("effective_batch_size")
    if isinstance(prev_bs, (int, float)) and not isinstance(prev_bs, bool):
        runtime_meta["effective_batch_size"] = min(int(prev_bs), int(eff_bs))
    else:
        runtime_meta["effective_batch_size"] = int(eff_bs)


class TabICLv2PooledPredictor:
    """TabICLv2 (BSD-3-Clause) cross-species pooled direct predictor with native NaN."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_estimators: int = 8,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, Any] = {}
        self._guard_cache: dict[int, dict[str, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _make_model(self, seed_offset: int = 0) -> tuple[Any, str]:
        from tabicl import TabICLRegressor  # type: ignore[import-not-found]

        desired = {
            "n_estimators": self.n_estimators,
            "device": self.device,
            "random_state": self.seed + seed_offset,
            "verbose": False,
        }
        kwargs = _filter_init_kwargs(TabICLRegressor, desired)
        try:
            return TabICLRegressor(**kwargs), self.device
        except Exception:
            kwargs["device"] = "cpu"
            return TabICLRegressor(**_filter_init_kwargs(TabICLRegressor, kwargs)), "cpu"

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        set_global_seed(self.seed)
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True, future=future
        )
        used_dev = self.device
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            model, used_dev = self._make_model(seed_offset=h)
            model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
            self.models[h] = model
        self._guard_cache.clear()
        self.runtime_meta = {
            "backend_used": f"tabicl.TabICLRegressor(n_estimators={self.n_estimators})",
            "device_used": used_dev,
        }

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
            x32 = x_te.astype(np.float32)
            y_hat, ginfo = _predict_tabfm_with_batch_guard(
                model,
                x32,
                default_batch_size=2048,
                label=f"TabICLv2_Pooled:h{h}",
                metas=metas,
                guard_cache=self._guard_cache,
            )
            _merge_tabfm_guard_meta(
                self.runtime_meta,
                ginfo["passed"],
                ginfo["max_diff"],
                ginfo["effective_batch_size"],
                n_checked=ginfo["n_checked"],
            )
            for k, (origin_i, sp_i) in enumerate(metas):
                if np.isfinite(y_hat[k]):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class TabICLv2OnlinePredictor(_OnlineWellBufferMixin):
    """Regime 3 strict causal well-boundary online TabICLv2 refit (Track III).

    Zero-gradient in-context adaptation: whenever a completed test well closes
    (at the 3-day NaN barrier or Day 1 of the next well), refreshes each
    horizon's TabICLRegressor context strictly on observed history ``<= t``
    while preserving native NaN handling (e.g., B2 Day 8 missing snapshots).
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_estimators: int = 8,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.columns: list[str] = []
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, Any] = {}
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
        self._model_devices: dict[int, str] = {}
        self._guard_cache: dict[Any, dict[str, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _guard_cache_key(self, model: Any, h: int) -> tuple[Any, ...]:
        dev = self._model_devices.get(int(h), self.device)
        return (type(model).__module__, type(model).__qualname__, dev, self.n_estimators, int(h))

    def _make_model(self, seed_offset: int) -> tuple[Any, str]:
        from tabicl import TabICLRegressor  # type: ignore[import-not-found]

        desired = {
            "n_estimators": self.n_estimators,
            "device": self.device,
            "random_state": self.seed + seed_offset,
            "verbose": False,
        }
        kwargs = _filter_init_kwargs(TabICLRegressor, desired)
        try:
            return TabICLRegressor(**kwargs), self.device
        except Exception:
            kwargs["device"] = "cpu"
            return TabICLRegressor(**_filter_init_kwargs(TabICLRegressor, kwargs)), "cpu"

    def _fit_from_buffer(self) -> None:
        df = self._buffer_dataframe()
        fut = self._buffer_future_dict()
        cand_vary_env = detect_varying_env_cols(df)
        train_tables = build_pooled_train_arrays(
            df, self.targets, self.horizons, cand_vary_env, native_nan=True, include_y_vec=True, future=fut
        )
        new_models: dict[int, Any] = {}
        new_devices: dict[int, str] = {}
        used_dev = self.device
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            model, used_dev = self._make_model(seed_offset=31 * self._refit_count + h)
            try:
                model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
            except RuntimeError as exc:
                if is_oom_error(exc) and used_dev != "cpu":
                    clear_accelerator_cache()
                    orig_dev = self.device
                    self.device = "cpu"
                    model, used_dev = self._make_model(seed_offset=31 * self._refit_count + h)
                    self.device = orig_dev
                    model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
                else:
                    raise
            new_models[h] = model
            new_devices[int(h)] = str(used_dev)
        if new_models:
            self.vary_env = cand_vary_env
            self.models.clear()
            self.models = new_models
            self._model_devices = new_devices
            self._refit_count += 1
            self.runtime_meta["online_refits"] = self._refit_count
            self.runtime_meta["refit_every_wells"] = self._refit_every_wells
            self.runtime_meta["device_used"] = used_dev
            self.runtime_meta["backend_used"] = f"tabicl.TabICLRegressor_online(n_estimators={self.n_estimators})"

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        set_global_seed(self.seed)
        self._guard_cache.clear()
        self._model_devices.clear()
        self._init_buffer_from_fit(fit_df, future=future)
        self._fit_from_buffer()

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

        out, per_h = self._build_step_features(vec, cur_idx, native_nan=True, future=future)
        for hi, h in enumerate(self.horizons):
            model = self.models.get(h)
            entry = per_h.get(h)
            if model is None or entry is None:
                continue
            rows_x, active_sp = entry
            gkey = self._guard_cache_key(model, h)
            y_hat, ginfo = _predict_tabfm_with_batch_guard(
                model,
                rows_x.astype(np.float32),
                default_batch_size=2048,
                label=f"TabICLv2_Online:step:h{h}",
                guard_cache=self._guard_cache,
                cache_key=gkey,
            )
            _merge_tabfm_guard_meta(
                self.runtime_meta,
                ginfo["passed"],
                ginfo["max_diff"],
                ginfo["effective_batch_size"],
                n_checked=ginfo["n_checked"],
            )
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
            gkey = self._guard_cache_key(model, h)
            y_hat, ginfo = _predict_tabfm_with_batch_guard(
                model,
                x_te.astype(np.float32),
                default_batch_size=2048,
                label=f"TabICLv2_Online:probe:h{h}",
                metas=metas,
                guard_cache=self._guard_cache,
                cache_key=gkey,
            )
            _merge_tabfm_guard_meta(
                self.runtime_meta,
                ginfo["passed"],
                ginfo["max_diff"],
                ginfo["effective_batch_size"],
                n_checked=ginfo["n_checked"],
            )
            for k, (origin_i, sp_i) in enumerate(metas):
                if np.isfinite(y_hat[k]):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)

    def predict_online_with_probes(
        self,
        stream: Any,
        raw_stream: Any,
        step: str,
        targets: Sequence[str],
        horizons: Sequence[int],
        scenarios: Sequence[Any],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Exact segment-batched causal streaming + point-in-time probe evaluation.

        Because ``self.models`` and ``self.vary_env`` are 100% frozen between well-boundary
        refits, all passive asked origins and all point-in-time counterfactual probe origins
        falling inside each frozen refit segment are flushed right before the next refit in a
        single ``_predict_tabfm_with_batch_guard`` call per horizon. Peak memory stays identical
        (one set of horizon models), zero future leakage is enforced by construction +
        ``verify_batch_independence``, and outputs match step-by-step ``forecast_step`` +
        ``predict_probe_causal`` while cutting GPU forward passes by ~30-190x.
        """
        n_targets = len(targets)
        n_horizons = len(horizons)
        max_h = max(int(h) for h in horizons)
        t_to_out = {str(t): i for i, t in enumerate(targets)}
        h_to_out = {int(h): i for i, h in enumerate(horizons)}

        predicted = np.full((n_targets, n_horizons, int(stream.ask.size)), np.nan, dtype=np.float64)
        scenario_preds = [
            np.full((n_targets, n_horizons, int(sc.ask.size)), np.nan, dtype=np.float64)
            for sc in scenarios
        ]
        asked = {int(pos): idx for idx, pos in enumerate(stream.ask)}
        columns = list(stream.columns)
        stream_times = _steps_to_datetime_index(stream.time, step)
        fcols = tuple(getattr(stream, "future_columns", ()) or ())
        stage_future = getattr(stream, "stage_future", None)
        takes_future = bool(fcols and stage_future is not None)
        n_stream = int(stream.time.size)

        inline_by_pos: dict[int, list[tuple[int, int]]] = {}
        beyond_stream_by_g: dict[int, list[int]] = {}
        for g_idx, sc in enumerate(scenarios):
            for local_idx, raw_pos in enumerate(sc.ask):
                pos = int(raw_pos)
                if pos < n_stream:
                    inline_by_pos.setdefault(pos, []).append((g_idx, local_idx))
                else:
                    beyond_stream_by_g.setdefault(g_idx, []).append(local_idx)

        seg_passive_rows: dict[int, list[np.ndarray]] = {int(h): [] for h in self.horizons}
        seg_passive_meta: dict[int, list[tuple[int, int]]] = {int(h): [] for h in self.horizons}
        seg_probe_by_g: dict[int, list[int]] = {}

        def _flush_segment() -> None:
            has_passive = any(seg_passive_rows[int(h)] for h in self.horizons)
            has_probes = bool(seg_probe_by_g)
            if not has_passive and not has_probes:
                return

            probe_entries: list[tuple[int, list[int], CausalBatch, dict[str, np.ndarray], dict[int, tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]]]] = []
            for g_idx, locs in seg_probe_by_g.items():
                sub_batch = scenarios[g_idx].batch.select_origins(locs)
                preds_g = default_persistence_matrix(sub_batch, self.targets, self.horizons)
                tables_g = build_pooled_test_arrays(
                    sub_batch, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
                )
                probe_entries.append((g_idx, locs, sub_batch, preds_g, tables_g))

            for hi, h in enumerate(self.horizons):
                h_int = int(h)
                out_hi = h_to_out.get(h_int)
                model = self.models.get(h)
                if model is None or out_hi is None:
                    continue

                blocks: list[np.ndarray] = []
                # Combined metas give distinct synthetic origin IDs across passive + probe blocks
                # so _select_tabfm_guard_pair always sees genuine multi-origin pairs.
                combined_metas: list[tuple[int, int]] = []
                syn_origin = 0

                p_rows_list = seg_passive_rows[h_int]
                p_meta_list = seg_passive_meta[h_int]
                n_passive_rows = 0
                if p_rows_list:
                    p_mat = np.vstack(p_rows_list)
                    blocks.append(p_mat)
                    n_passive_rows = int(p_mat.shape[0])
                    prev_asked = -1
                    for ask_idx, sp_i in p_meta_list:
                        if ask_idx != prev_asked:
                            syn_origin += 1
                            prev_asked = ask_idx
                        combined_metas.append((syn_origin, int(sp_i)))

                probe_slices: list[tuple[int, int, int, list[tuple[int, int]]]] = []
                offset = n_passive_rows
                for entry_idx, (_g_idx, _locs, _sub_b, _preds_g, tables_g) in enumerate(probe_entries):
                    x_te, _, metas_g = tables_g[h_int]
                    if x_te.shape[0] == 0:
                        continue
                    blocks.append(x_te)
                    probe_slices.append((entry_idx, offset, offset + int(x_te.shape[0]), metas_g))
                    offset += int(x_te.shape[0])
                    base_syn = syn_origin + 1
                    max_loc_orig = -1
                    for orig_i, sp_i in metas_g:
                        combined_metas.append((base_syn + int(orig_i), int(sp_i)))
                        if int(orig_i) > max_loc_orig:
                            max_loc_orig = int(orig_i)
                    syn_origin = base_syn + max(0, max_loc_orig) + 1

                if not blocks:
                    continue

                x32 = np.vstack(blocks).astype(np.float32, copy=False)
                gkey = self._guard_cache_key(model, h_int)
                y_hat, ginfo = _predict_tabfm_with_batch_guard(
                    model,
                    x32,
                    default_batch_size=2048,
                    label=f"TabICLv2_Online:seg{self._refit_count}:h{h_int}",
                    metas=combined_metas,
                    guard_cache=self._guard_cache,
                    cache_key=gkey,
                )
                _merge_tabfm_guard_meta(
                    self.runtime_meta,
                    ginfo["passed"],
                    ginfo["max_diff"],
                    ginfo["effective_batch_size"],
                    n_checked=ginfo["n_checked"],
                )

                for k, (ask_idx, sp_i) in enumerate(p_meta_list):
                    pv = float(y_hat[k])
                    if np.isfinite(pv):
                        out_ti = t_to_out.get(self.targets[sp_i])
                        if out_ti is not None:
                            predicted[out_ti, out_hi, ask_idx] = float(
                                np.clip(pv, TARGET_BOUNDS[0], TARGET_BOUNDS[1])
                            )

                for entry_idx, start_k, _end_k, metas_g in probe_slices:
                    preds_g = probe_entries[entry_idx][3]
                    for local_k, (origin_i, sp_i) in enumerate(metas_g):
                        pv = float(y_hat[start_k + local_k])
                        if np.isfinite(pv):
                            preds_g[self.targets[sp_i]][origin_i, hi] = pv

            for g_idx, locs, sub_batch, preds_g, _tables_g in probe_entries:
                gated = enforce_zero_gating_batch(preds_g, sub_batch, self.targets)
                for sp_name, mat in gated.items():
                    out_ti = t_to_out.get(sp_name)
                    if out_ti is None:
                        continue
                    for hi, h in enumerate(self.horizons):
                        out_hi = h_to_out.get(int(h))
                        if out_hi is None:
                            continue
                        for local_k, loc_idx in enumerate(locs):
                            scenario_preds[g_idx][out_ti, out_hi, loc_idx] = float(mat[local_k, hi])

            for h in self.horizons:
                seg_passive_rows[int(h)].clear()
                seg_passive_meta[int(h)].clear()
            seg_probe_by_g.clear()

        for pos in range(n_stream):
            ts = stream_times[pos]
            row_vals = stream.values[pos]
            row_map = {col: float(val) for col, val in zip(columns, row_vals, strict=True)}
            base_fut = _future_df_from_stream(stream, pos, step, max_h) if takes_future else None

            vec, cur_idx, is_barrier, should_refit = self._append_step_and_check_refit(
                ts, row_map, future=base_fut
            )
            if should_refit:
                _flush_segment()
                self._fit_from_buffer()

            ask_idx = asked.get(pos)
            if ask_idx is not None:
                if is_barrier:
                    predicted[:, :, ask_idx] = 0.0
                else:
                    out_init, per_h = self._build_step_features(vec, cur_idx, native_nan=True, future=base_fut)
                    for sp_name, vals in out_init.items():
                        out_ti = t_to_out.get(sp_name)
                        if out_ti is None:
                            continue
                        for hi, h in enumerate(self.horizons):
                            out_hi = h_to_out.get(int(h))
                            if out_hi is not None:
                                predicted[out_ti, out_hi, ask_idx] = float(vals[hi])
                    for h in self.horizons:
                        h_int = int(h)
                        entry = per_h.get(h_int)
                        if entry is None:
                            continue
                        rows_x, active_sp = entry
                        seg_passive_rows[h_int].append(rows_x)
                        for sp_i in active_sp:
                            seg_passive_meta[h_int].append((ask_idx, int(sp_i)))

            reqs = inline_by_pos.get(pos)
            if reqs:
                for g_idx, local_idx in reqs:
                    seg_probe_by_g.setdefault(g_idx, []).append(local_idx)

        if beyond_stream_by_g:
            for g_idx, rem_locals in beyond_stream_by_g.items():
                seg_probe_by_g.setdefault(g_idx, []).extend(rem_locals)
        _flush_segment()
        return predicted, scenario_preds


def _make_tabpfn_v2_regressor(device: str, seed: int) -> tuple[Any, str]:
    """Instantiate open-weights TabPFN v2 (Apache-2.0, zero HF_TOKEN needed)."""
    from tabpfn import TabPFNRegressor  # type: ignore[import-not-found]

    try:
        from tabpfn.constants import ModelVersion  # type: ignore[import-not-found]
    except Exception:
        from tabpfn import ModelVersion  # type: ignore[import-not-found]

    factory = getattr(TabPFNRegressor, "create_default_for_version", None)
    if factory is None:
        raise RuntimeError("Installed 'tabpfn' does not expose TabPFNRegressor.create_default_for_version.")

    desired = {"device": device, "random_state": int(seed)}
    kwargs = _filter_callable_kwargs(factory, desired)
    try:
        return factory(ModelVersion.V2, **kwargs), device
    except Exception:
        kwargs_cpu = _filter_callable_kwargs(factory, {"device": "cpu", "random_state": int(seed)})
        return factory(ModelVersion.V2, **kwargs_cpu), "cpu"


def probe_tabpfn_v2_availability(device: str) -> tuple[bool, str]:
    """Check whether open-weights TabPFN v2 (ModelVersion.V2) is installed and runnable."""
    try:
        import tabpfn  # noqa: F401
    except Exception as exc:
        return False, f"Package 'tabpfn' is not installed ({type(exc).__name__}: {exc})."

    if device == "mps":
        os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

    try:
        reg, _ = _make_tabpfn_v2_regressor(device, seed=42)
        rng = np.random.default_rng(0)
        x_dummy = rng.normal(size=(16, 4)).astype(np.float32)
        y_dummy = (x_dummy[:, 0] + 0.1 * rng.normal(size=16)).astype(np.float32)
        reg.fit(x_dummy, y_dummy)
        _ = reg.predict(x_dummy[:4])
        del reg
        clear_accelerator_cache()
        return True, "ok"
    except Exception as exc:
        return False, f"TabPFN v2 probe failed ({type(exc).__name__}: {str(exc)[:300]})"


class TabPFNv2PooledPredictor:
    """TabPFN v2 (Apache-2.0 open weights) cross-species pooled direct predictor with native NaN."""

    def __init__(self, spec: dict[str, Any], *, device: str = "cuda", seed: int = 42) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = int(seed)
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, Any] = {}
        self._guard_cache: dict[int, dict[str, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}
        if device == "mps":
            os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        set_global_seed(self.seed)
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True, future=future
        )
        used_dev = self.device
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            if x_tr.shape[0] > 9500:
                rng = np.random.default_rng(self.seed + int(h))
                keep_idx = np.sort(rng.choice(x_tr.shape[0], size=9500, replace=False))
                x_tr = x_tr[keep_idx]
                y_dir = y_dir[keep_idx]
            model, used_dev = _make_tabpfn_v2_regressor(self.device, seed=self.seed + h)
            model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
            self.models[h] = model
        self._guard_cache.clear()
        self.runtime_meta = {
            "backend_used": "tabpfn.TabPFNRegressor(ModelVersion.V2)",
            "device_used": used_dev,
        }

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
            x32 = x_te.astype(np.float32)
            y_hat, ginfo = _predict_tabfm_with_batch_guard(
                model,
                x32,
                default_batch_size=1024,
                label=f"TabPFNv2_Pooled:h{h}",
                metas=metas,
                guard_cache=self._guard_cache,
            )
            _merge_tabfm_guard_meta(
                self.runtime_meta,
                ginfo["passed"],
                ginfo["max_diff"],
                ginfo["effective_batch_size"],
                n_checked=ginfo["n_checked"],
            )
            for k, (origin_i, sp_i) in enumerate(metas):
                if np.isfinite(y_hat[k]):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


def probe_tabpfn_availability(device: str) -> tuple[bool, str]:
    """Check whether TabPFNRegressor is installed AND its weights are accessible (not HF-gated)."""
    try:
        from tabpfn import TabPFNRegressor  # type: ignore[import-not-found]
    except Exception as exc:
        return False, f"Package 'tabpfn' is not installed ({type(exc).__name__}: {exc})."

    if device == "mps":
        os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

    try:
        desired = {"device": device, "random_state": 42}
        kwargs = _filter_init_kwargs(TabPFNRegressor, desired)
        try:
            reg = TabPFNRegressor(**kwargs)
        except Exception:
            kwargs["device"] = "cpu"
            reg = TabPFNRegressor(**_filter_init_kwargs(TabPFNRegressor, kwargs))
        rng = np.random.default_rng(0)
        x_dummy = rng.normal(size=(16, 4)).astype(np.float32)
        y_dummy = (x_dummy[:, 0] + 0.1 * rng.normal(size=16)).astype(np.float32)
        reg.fit(x_dummy, y_dummy)
        _ = reg.predict(x_dummy[:4])
        del reg
        clear_accelerator_cache()
        return True, "ok"
    except Exception as exc:
        if _is_gated_hf_error(exc):
            return (
                False,
                "TabPFN-2.5 HuggingFace checkpoint is gated (requires HF_TOKEN + non-commercial license acceptance): "
                f"{type(exc).__name__}: {str(exc)[:300]}",
            )
        return False, f"TabPFN probe failed ({type(exc).__name__}: {str(exc)[:300]})"


class TabPFN25PooledPredictor:
    """TabPFN-2.5 cross-species pooled direct predictor with native NaN."""

    def __init__(self, spec: dict[str, Any], *, device: str = "cuda", seed: int = 42) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = int(seed)
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, Any] = {}
        self._guard_cache: dict[int, dict[str, Any]] = {}
        self.runtime_meta: dict[str, Any] = {}
        if device == "mps":
            os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

    def _make_model(self, seed_offset: int = 0) -> tuple[Any, str]:
        from tabpfn import TabPFNRegressor  # type: ignore[import-not-found]

        desired = {"device": self.device, "random_state": self.seed + seed_offset}
        kwargs = _filter_init_kwargs(TabPFNRegressor, desired)
        try:
            return TabPFNRegressor(**kwargs), self.device
        except Exception:
            kwargs["device"] = "cpu"
            return TabPFNRegressor(**_filter_init_kwargs(TabPFNRegressor, kwargs)), "cpu"

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        set_global_seed(self.seed)
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True, future=future
        )
        used_dev = self.device
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            if x_tr.shape[0] > 9500:
                rng = np.random.default_rng(self.seed + int(h))
                keep_idx = np.sort(rng.choice(x_tr.shape[0], size=9500, replace=False))
                x_tr = x_tr[keep_idx]
                y_dir = y_dir[keep_idx]
            model, used_dev = self._make_model(seed_offset=h)
            model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
            self.models[h] = model
        self._guard_cache.clear()
        self.runtime_meta = {
            "backend_used": "tabpfn.TabPFNRegressor",
            "device_used": used_dev,
        }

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
            y_hat, ginfo = _predict_tabfm_with_batch_guard(
                model,
                x_te.astype(np.float32),
                default_batch_size=1024,
                label=f"TabPFN25_Pooled:h{h}",
                metas=metas,
                guard_cache=self._guard_cache,
            )
            _merge_tabfm_guard_meta(
                self.runtime_meta,
                ginfo["passed"],
                ginfo["max_diff"],
                ginfo["effective_batch_size"],
                n_checked=ginfo["n_checked"],
            )
            for k, (origin_i, sp_i) in enumerate(metas):
                if np.isfinite(y_hat[k]):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 2. Track II Modern Tabular Deep Learning: TabM & RealMLP (community-grouped CV)
# ---------------------------------------------------------------------------


def _build_pytorch_tabm(in_features: int, k_ensemble: int = 16, hidden_dim: int = 128, n_blocks: int = 3) -> Any:
    """Faithful PyTorch TabM (Gorishniy et al., ICLR 2025): BatchEnsemble MLP with Fourier embeddings."""
    import torch
    import torch.nn as nn

    class PeriodicEmbedding(nn.Module):
        def __init__(self, d_in: int, n_freq: int = 6) -> None:
            super().__init__()
            self.freq = nn.Parameter(torch.randn(d_in, n_freq) * 0.5)
            self.proj = nn.Linear(d_in * (1 + 2 * n_freq), hidden_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            angles = 2.0 * math.pi * x.unsqueeze(-1) * self.freq.unsqueeze(0)
            emb = torch.cat([x.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
            return self.proj(emb.flatten(1))

    class BatchEnsembleLinear(nn.Module):
        def __init__(self, d_in: int, d_out: int, k: int) -> None:
            super().__init__()
            self.linear = nn.Linear(d_in, d_out)
            self.r = nn.Parameter(torch.ones(k, d_in) + 0.05 * torch.randn(k, d_in))
            self.s = nn.Parameter(torch.ones(k, d_out) + 0.05 * torch.randn(k, d_out))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_mod = x * self.r.unsqueeze(0)
            out = self.linear(x_mod)
            return out * self.s.unsqueeze(0)

    class TabMNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = k_ensemble
            self.in_embed = PeriodicEmbedding(in_features, n_freq=6)
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "fc": BatchEnsembleLinear(hidden_dim, hidden_dim, k_ensemble),
                            "norm": nn.LayerNorm(hidden_dim),
                            "act": nn.SiLU(),
                            "drop": nn.Dropout(0.15),
                        }
                    )
                    for _ in range(n_blocks)
                ]
            )
            self.head_w = nn.Parameter(torch.randn(k_ensemble, hidden_dim) * (1.0 / math.sqrt(hidden_dim)))
            self.head_b = nn.Parameter(torch.zeros(k_ensemble))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h0 = self.in_embed(x)
            h = h0.unsqueeze(1).expand(-1, self.k, -1)
            for blk in self.blocks:
                residual = h
                h = blk["fc"](h)
                h = blk["norm"](h)
                h = blk["act"](h)
                h = blk["drop"](h)
                h = h + 0.5 * residual
            return (h * self.head_w.unsqueeze(0)).sum(dim=-1) + self.head_b.unsqueeze(0)

    return TabMNet()


def _fit_pytorch_tabm_single(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    device: str,
    seed: int = 42,
    epochs: int = 160,
    val_idx: np.ndarray | None = None,
) -> tuple[StandardScaler, float, float, Any]:
    """Train one community-grouped TabM fold with fold-only scaling, small-sample batch size, and pure MSE."""
    import torch
    import torch.nn as nn

    set_global_seed(seed)
    n = x_tr.shape[0]
    if val_idx is not None and 0 < val_idx.size < n - 12:
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_idx] = True
        tr_mask = ~val_mask
    elif n >= 50:
        n_val = max(16, int(0.2 * n))
        val_mask = np.zeros(n, dtype=bool)
        val_mask[-n_val:] = True
        tr_mask = ~val_mask
    else:
        tr_mask = np.ones(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)

    scaler = StandardScaler()
    z_train = scaler.fit_transform(x_tr[tr_mask]).astype(np.float32)
    y_mean = float(np.mean(y_tr[tr_mask]))
    y_std = max(float(np.std(y_tr[tr_mask])), 1e-3)
    y_train = ((y_tr[tr_mask] - y_mean) / y_std).astype(np.float32)
    z_val = scaler.transform(x_tr[val_mask]).astype(np.float32) if val_mask.any() else None
    y_val = ((y_tr[val_mask] - y_mean) / y_std).astype(np.float32) if val_mask.any() else None

    dev = torch.device(device)
    net = _build_pytorch_tabm(x_tr.shape[1], k_ensemble=16, hidden_dim=128, n_blocks=3).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, int(epochs)))

    x_t = torch.tensor(z_train, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y_train, dtype=torch.float32, device=dev)
    x_v = torch.tensor(z_val, dtype=torch.float32, device=dev) if z_val is not None else None
    y_v = torch.tensor(y_val, dtype=torch.float32, device=dev) if y_val is not None else None

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    # Dynamic small-sample batch size: ensures >= 12 gradient steps/epoch on small B1/B2 folds
    batch_size = min(32, max(16, len(z_train) // 12))

    for epoch in range(int(epochs)):
        net.train()
        perm = torch.randperm(x_t.shape[0], device=dev)
        for start in range(0, x_t.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            pred_k = net(x_t[idx])  # (B, K)
            target_k = y_t[idx].unsqueeze(1).expand_as(pred_k)
            loss = nn.functional.mse_loss(pred_k, target_k)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        if x_v is not None and y_v is not None and (epoch + 1) % 5 == 0:
            net.eval()
            with torch.no_grad():
                pv = net(x_v).mean(dim=1)
                vloss = float(nn.functional.mse_loss(pv, y_v).item())
            if vloss < best_loss - 1e-5:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 5
                if no_improve >= 35:
                    break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    net.cpu()  # Offload to CPU between fit and predict to keep Colab VRAM clean
    return scaler, y_mean, y_std, net


def probe_pytabkit_model(cls_name: str, device: str) -> tuple[bool, str]:
    try:
        import pytabkit  # type: ignore[import-not-found]

        cls = getattr(pytabkit, cls_name, None)
        if cls is None:
            return False, f"pytabkit does not expose {cls_name}"
        return True, "ok"
    except Exception as exc:
        return False, f"pytabkit unavailable ({type(exc).__name__}: {exc})"


class TabMPooledPredictor:
    """TabM (ICLR 2025) cross-species pooled direct predictor with community-grouped CV bagging."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 5,
        max_epochs: int = 160,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = int(seed)
        self.n_folds = int(n_folds)
        self.max_epochs = int(max_epochs)
        self.vary_env: tuple[str, ...] = ()
        self.backend_used: str = "uninitialized"
        self.models: dict[int, tuple[str, list[Any]]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def _fit_pytabkit_groupcv(
        self, x_tr: np.ndarray, y_tr: np.ndarray, folds: list[np.ndarray], h: int
    ) -> tuple[str, list[Any]]:
        from pytabkit import TabM_D_Regressor  # type: ignore[import-not-found]

        x32 = x_tr.astype(np.float32)
        y32 = y_tr.astype(np.float32)
        fit_sig = inspect.signature(TabM_D_Regressor.fit)
        accepts_val_idxs = "val_idxs" in fit_sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_sig.parameters.values()
        )
        if accepts_val_idxs and folds:
            fold_models: list[Any] = []
            for f_idx, val_idx in enumerate(folds):
                n_train_fold = int(x32.shape[0] - val_idx.size)
                dyn_bs = min(32, max(16, n_train_fold // 12))
                base_desired = {
                    "device": self.device,
                    "verbosity": 0,
                    "n_epochs": self.max_epochs,
                    "batch_size": dyn_bs,
                    "val_metric_name": "rmse",
                    "arch_type": "tabm-mini",
                    "num_emb_type": "pwl",
                    "n_cv": 1,
                    "random_state": self.seed + 31 * f_idx + h,
                }
                kw = _filter_init_kwargs(TabM_D_Regressor, base_desired)
                self.runtime_meta["num_emb_type"] = kw.get("num_emb_type", "default")
                model = TabM_D_Regressor(**kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(x32, y32, val_idxs=val_idx)
                fold_models.append(model)
            self.backend_used = f"pytabkit_TabM_D_groupcv{len(folds)}"
            return ("pytabkit_bag", fold_models)

        k = max(2, len(folds)) if folds else self.n_folds
        dyn_bs = min(32, max(16, int(0.8 * x32.shape[0]) // 12))
        kw = _filter_init_kwargs(
            TabM_D_Regressor,
            {
                "device": self.device,
                "verbosity": 0,
                "n_epochs": self.max_epochs,
                "batch_size": dyn_bs,
                "val_metric_name": "rmse",
                "arch_type": "tabm-mini",
                "num_emb_type": "pwl",
                "n_cv": k,
                "random_state": self.seed + h,
            },
        )
        self.runtime_meta["num_emb_type"] = kw.get("num_emb_type", "default")
        model = TabM_D_Regressor(**kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x32, y32)
        self.backend_used = f"pytabkit_TabM_D_ncv{k}"
        return ("pytabkit_bag", [model])

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays_with_groups(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True, future=future
        )
        can_pytabkit, _ = probe_pytabkit_model("TabM_D_Regressor", self.device)
        for h in self.horizons:
            x_tr, y_dir, _, groups = train_tables[h]
            if x_tr.shape[0] < 10:
                continue
            folds = make_group_val_folds(groups, n_folds=self.n_folds)
            fitted = None
            if can_pytabkit:
                try:
                    fitted = self._fit_pytabkit_groupcv(x_tr, y_dir, folds, h)
                except Exception as exc:
                    print(
                        f"    [WARN] pytabkit TabM_D_Regressor failed ({type(exc).__name__}: {exc}); "
                        "using PyTorch TabM fallback.",
                        flush=True,
                    )
                    can_pytabkit = False
                    fitted = None
            if fitted is None:
                use_folds: list[np.ndarray | None] = list(folds) if folds else [None]
                pt_models = [
                    _fit_pytorch_tabm_single(
                        x_tr,
                        y_dir,
                        device=self.device,
                        seed=self.seed + 37 * fi + h,
                        epochs=self.max_epochs,
                        val_idx=v_idx,
                    )
                    for fi, v_idx in enumerate(use_folds)
                ]
                self.backend_used = f"pytorch_tabm_batchensemble_groupcv{len(use_folds)}"
                fitted = ("pytorch_bag", pt_models)
            self.models[h] = fitted
        self.runtime_meta["backend_used"] = self.backend_used
        self.runtime_meta["n_folds"] = self.n_folds
        self.runtime_meta["max_epochs"] = self.max_epochs
        clear_accelerator_cache()

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        import torch

        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True
        )
        dev = torch.device(self.device)
        for hi, h in enumerate(self.horizons):
            entry = self.models.get(h)
            x_te, _, metas = test_tables[h]
            if entry is None or x_te.shape[0] == 0:
                continue
            kind, bag = entry
            if kind == "pytabkit_bag":
                x32 = x_te.astype(np.float32)
                y_hat = np.mean(
                    [np.asarray(m.predict(x32), dtype=np.float64).reshape(-1) for m in bag],
                    axis=0,
                )
            else:
                fold_preds = []
                for scaler, y_mean, y_std, net in bag:
                    z_te = scaler.transform(x_te).astype(np.float32)
                    net.to(dev)
                    net.eval()
                    with torch.no_grad():
                        pt = net(torch.tensor(z_te, dtype=torch.float32, device=dev)).mean(dim=1).cpu().numpy()
                    net.cpu()
                    fold_preds.append(y_mean + y_std * pt.astype(np.float64))
                y_hat = np.mean(fold_preds, axis=0)
            for k, (origin_i, sp_i) in enumerate(metas):
                if np.isfinite(y_hat[k]):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        clear_accelerator_cache()
        return enforce_zero_gating_batch(preds, batch, self.targets)


class RealMLPPooledPredictor:
    """RealMLP (pytabkit) cross-species pooled direct predictor with community-grouped CV bagging."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 5,
        max_epochs: int = 160,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = int(seed)
        self.n_folds = int(n_folds)
        self.max_epochs = int(max_epochs)
        self.vary_env: tuple[str, ...] = ()
        self.backend_used: str = "uninitialized"
        self.models: dict[int, list[Any]] = {}
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
        from pytabkit import RealMLP_TD_Regressor  # type: ignore[import-not-found]

        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays_with_groups(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True, future=future
        )
        fit_sig = inspect.signature(RealMLP_TD_Regressor.fit)
        accepts_val_idxs = "val_idxs" in fit_sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_sig.parameters.values()
        )

        for h in self.horizons:
            x_tr, y_dir, _, groups = train_tables[h]
            if x_tr.shape[0] < 10:
                continue
            x32 = x_tr.astype(np.float32)
            y32 = y_dir.astype(np.float32)
            folds = make_group_val_folds(groups, n_folds=self.n_folds)
            base_desired = {
                "device": self.device,
                "verbosity": 0,
                "val_metric_name": "rmse",
                "n_epochs": self.max_epochs,
            }
            if accepts_val_idxs and folds:
                try:
                    bag: list[Any] = []
                    for f_idx, val_idx in enumerate(folds):
                        kw = _filter_init_kwargs(
                            RealMLP_TD_Regressor,
                            {**base_desired, "n_cv": 1, "random_state": self.seed + 31 * f_idx + h},
                        )
                        model = RealMLP_TD_Regressor(**kw)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            model.fit(x32, y32, val_idxs=val_idx)
                        bag.append(model)
                    self.backend_used = f"pytabkit_RealMLP_TD_groupcv{len(folds)}"
                    self.models[h] = bag
                    continue
                except Exception:
                    pass

            k = max(2, len(folds)) if folds else self.n_folds
            kw = _filter_init_kwargs(
                RealMLP_TD_Regressor,
                {**base_desired, "n_cv": k, "random_state": self.seed + h},
            )
            try:
                model = RealMLP_TD_Regressor(**kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(x32, y32)
            except Exception:
                fallback_kw = _filter_init_kwargs(
                    RealMLP_TD_Regressor, {"random_state": self.seed + h, "verbosity": 0, "n_cv": k}
                )
                model = RealMLP_TD_Regressor(**fallback_kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(x32, y32)
            self.backend_used = f"pytabkit_RealMLP_TD_ncv{k}"
            self.models[h] = [model]

        self.runtime_meta["backend_used"] = self.backend_used
        self.runtime_meta["n_folds"] = self.n_folds
        clear_accelerator_cache()

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        test_tables = build_pooled_test_arrays(
            batch, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True
        )
        for hi, h in enumerate(self.horizons):
            bag = self.models.get(h)
            x_te, _, metas = test_tables[h]
            if not bag or x_te.shape[0] == 0:
                continue
            x32 = x_te.astype(np.float32)
            y_hat = np.mean(
                [np.asarray(m.predict(x32), dtype=np.float64).reshape(-1) for m in bag],
                axis=0,
            )
            for k, (origin_i, sp_i) in enumerate(metas):
                if np.isfinite(y_hat[k]):
                    preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        clear_accelerator_cache()
        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 3. Per-Well 12-Day Trajectory Extraction & Fold Baseline Weights (SciML)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class WellTrajectory:
    """One 12-day microcosm well trajectory with explicit observation & inoculation masks."""

    y: np.ndarray  # (12, S), NaN replaced by 0.0
    obs_mask: np.ndarray  # (12,), 1.0 if all species finite on day d, else 0.0 (e.g. Day 8 NaN)
    inoc: np.ndarray  # (S,), inoculation fractions
    active_mask: np.ndarray  # (S,), 1.0 if inoc > 0 else 0.0
    env: np.ndarray  # (E,), standardized env vector (fit-only stats)
    richness: float


def extract_fit_wells(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    vary_env: Sequence[str],
) -> tuple[list[WellTrajectory], np.ndarray, np.ndarray]:
    """Parse ``fit_df`` (strictly ``t < stage_start``) into complete 12-day wells."""
    steps = df_day_steps(fit_df)
    n = len(fit_df)
    n_sp = len(targets)
    n_env = len(vary_env)

    y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in targets])
    inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in targets])
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
    rich_arr = fit_df["richness"].to_numpy(dtype=np.float64)
    env_mat = (
        np.column_stack([fit_df[c].to_numpy(dtype=np.float64) for c in vary_env])
        if vary_env
        else np.zeros((n, 0), dtype=np.float64)
    )

    if n_env > 0:
        finite_rows = np.all(np.isfinite(env_mat), axis=1)
        env_mean = np.mean(env_mat[finite_rows], axis=0) if finite_rows.any() else np.zeros(n_env)
        env_std = np.std(env_mat[finite_rows], axis=0) if finite_rows.any() else np.ones(n_env)
        env_std = np.where(env_std > 1e-8, env_std, 1.0)
    else:
        env_mean = np.zeros(0, dtype=np.float64)
        env_std = np.ones(0, dtype=np.float64)

    segments: list[list[int]] = []
    cur_seg: list[int] = []
    for i in range(n):
        cd = cd_arr[i]
        if not np.isfinite(cd):
            if cur_seg:
                segments.append(cur_seg)
                cur_seg = []
            continue
        if cur_seg:
            prev_i = cur_seg[-1]
            if (steps[i] - steps[prev_i] != 1) or (cd <= cd_arr[prev_i]):
                segments.append(cur_seg)
                cur_seg = [i]
            else:
                cur_seg.append(i)
        else:
            cur_seg = [i]
    if cur_seg:
        segments.append(cur_seg)

    wells: list[WellTrajectory] = []
    for seg in segments:
        y_w = np.zeros((12, n_sp), dtype=np.float32)
        obs_w = np.zeros(12, dtype=np.float32)
        inoc_w = None
        env_w = None
        rich_w = 1.0

        for idx in seg:
            d = int(round(cd_arr[idx]))
            if not (1 <= d <= 12):
                continue
            if inoc_w is None and np.all(np.isfinite(inoc_mat[idx])):
                inoc_w = inoc_mat[idx].astype(np.float32)
            if env_w is None:
                if n_env > 0 and np.all(np.isfinite(env_mat[idx])):
                    env_w = ((env_mat[idx] - env_mean) / env_std).astype(np.float32)
                elif n_env == 0:
                    env_w = np.zeros(0, dtype=np.float32)
            if np.isfinite(rich_arr[idx]):
                rich_w = float(rich_arr[idx])
            if np.all(np.isfinite(y_mat[idx])):
                y_w[d - 1] = np.clip(y_mat[idx], TARGET_BOUNDS[0], TARGET_BOUNDS[1]).astype(np.float32)
                obs_w[d - 1] = 1.0

        if inoc_w is None or obs_w.sum() < 4:
            continue
        active = (inoc_w > 0.0).astype(np.float32)
        y_w = y_w * active[None, :]
        if env_w is None:
            env_w = np.zeros(n_env, dtype=np.float32)
        wells.append(
            WellTrajectory(
                y=y_w,
                obs_mask=obs_w,
                inoc=inoc_w,
                active_mask=active,
                env=env_w,
                richness=rich_w,
            )
        )
    return wells, env_mean, env_std


def extract_causal_well_prefix(
    batch: CausalBatch,
    origin_idx: int,
    targets: Sequence[str],
    vary_env: Sequence[str],
    env_mean: np.ndarray,
    env_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int] | None:
    """Extract strictly causal prefix ``days 1..d_cur`` of the current test well ending at ``origin_idx``.

    Never reads beyond ``origin_idx`` and never crosses the 3-day NaN barrier into an earlier well.
    """
    n_sp = len(targets)
    n_env = len(vary_env)
    inoc_cols = [inoc_col_for(t) for t in targets]
    cols = list(targets) + inoc_cols + ["culture_day", "richness"] + list(vary_env)
    steps, vals = batch.window_array(origin_idx, columns=cols, lookback=12)
    if vals.shape[0] == 0:
        return None

    cd_pos = 2 * n_sp
    rich_pos = 2 * n_sp + 1
    env_start = 2 * n_sp + 2

    d_cur_raw = vals[-1, cd_pos]
    if not np.isfinite(d_cur_raw):
        return None
    d_cur = int(round(float(d_cur_raw)))
    if not (1 <= d_cur <= 12):
        return None

    start_row = vals.shape[0] - 1
    while start_row > 0:
        cd_prev = vals[start_row - 1, cd_pos]
        cd_next = vals[start_row, cd_pos]
        if (
            np.isfinite(cd_prev)
            and (steps[start_row] - steps[start_row - 1] == 1)
            and (round(float(cd_next - cd_prev)) == 1)
        ):
            start_row -= 1
        else:
            break

    sub = vals[start_row:]
    y_pref = np.zeros((d_cur, n_sp), dtype=np.float32)
    obs_pref = np.zeros(d_cur, dtype=np.float32)

    inoc_w = sub[-1, n_sp : 2 * n_sp].astype(np.float32)
    active = np.where(np.isfinite(inoc_w) & (inoc_w > 0.0), 1.0, 0.0).astype(np.float32)
    inoc_w = np.where(np.isfinite(inoc_w), inoc_w, 0.0).astype(np.float32)
    rich_w = float(sub[-1, rich_pos]) if np.isfinite(sub[-1, rich_pos]) else float(active.sum())
    if n_env > 0:
        env_raw = sub[-1, env_start : env_start + n_env]
        env_w = np.where(np.isfinite(env_raw), (env_raw - env_mean) / env_std, 0.0).astype(np.float32)
    else:
        env_w = np.zeros(0, dtype=np.float32)

    for row in sub:
        d = int(round(float(row[cd_pos])))
        if 1 <= d <= d_cur:
            y_row = row[:n_sp]
            if np.all(np.isfinite(y_row)):
                y_pref[d - 1] = np.clip(y_row, TARGET_BOUNDS[0], TARGET_BOUNDS[1]).astype(np.float32) * active
                obs_pref[d - 1] = 1.0

    return y_pref, obs_pref, inoc_w, active, env_w, rich_w, d_cur


def _extract_causal_well_past_dilution(
    batch: CausalBatch,
    origin_idx: int,
    d_cur: int,
    *,
    pd0: np.ndarray | None = None,
    dsd0: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Extract strictly causal ``(past_dil_ev[1..d_cur], post_dil_cur, dsd_cur)`` for the current well."""
    past_days = np.arange(1, d_cur + 1, dtype=np.float32)
    default_dil = (past_days == 7.0).astype(np.float32)
    avail_cols = set(batch.columns)

    if "dilution_event" in avail_cols:
        steps, vals = batch.window_array(origin_idx, columns=["culture_day", "dilution_event"], lookback=12)
        past_dil = default_dil.copy()
        if vals.shape[0] > 0:
            start_row = vals.shape[0] - 1
            while start_row > 0:
                cd_prev = vals[start_row - 1, 0]
                cd_next = vals[start_row, 0]
                if (
                    np.isfinite(cd_prev)
                    and (steps[start_row] - steps[start_row - 1] == 1)
                    and (round(float(cd_next - cd_prev)) == 1)
                ):
                    start_row -= 1
                else:
                    break
            for row in vals[start_row:]:
                if np.isfinite(row[0]):
                    d = round(float(row[0]))
                    if 1 <= d <= d_cur and np.isfinite(row[1]):
                        past_dil[d - 1] = 1.0 if row[1] > 0.5 else 0.0
        in_post = False
        dsd_val = 0.0
        for d_i in range(d_cur):
            if past_dil[d_i] > 0.5:
                in_post = True
                dsd_val = 1.0
            elif in_post:
                dsd_val += 1.0
        return past_dil, (1.0 if in_post else 0.0), dsd_val

    past_dil = default_dil
    if pd0 is not None and dsd0 is not None:
        pd_raw = float(pd0[origin_idx])
        dsd_raw = float(dsd0[origin_idx])
        post_d = (1.0 if pd_raw > 0.5 else 0.0) if np.isfinite(pd_raw) else (1.0 if d_cur >= 7 else 0.0)
        dsd = max(0.0, dsd_raw) if np.isfinite(dsd_raw) else (max(0.0, float(d_cur - 6)) if post_d > 0.5 else 0.0)
        return past_dil, post_d, (dsd if post_d > 0.5 else 0.0)

    if "post_dilution" in avail_cols and "days_since_dilution" in avail_cols:
        pd_raw = float(batch.current("post_dilution")[origin_idx])
        dsd_raw = float(batch.current("days_since_dilution")[origin_idx])
        post_d = (1.0 if pd_raw > 0.5 else 0.0) if np.isfinite(pd_raw) else (1.0 if d_cur >= 7 else 0.0)
        dsd = max(0.0, dsd_raw) if np.isfinite(dsd_raw) else (max(0.0, float(d_cur - 6)) if post_d > 0.5 else 0.0)
        return past_dil, post_d, (dsd if post_d > 0.5 else 0.0)

    post_d = 1.0 if d_cur >= 7 else 0.0
    dsd = max(0.0, float(d_cur - 6)) if post_d > 0.5 else 0.0
    return past_dil, post_d, dsd


def _fit_well_y_scale(wells: Sequence[WellTrajectory]) -> float:
    """Fit-only robust positive density scale (95th percentile across active observed days)."""
    vals: list[np.ndarray] = []
    for w in wells:
        mask = (w.obs_mask[:, None] > 0.5) & (w.active_mask[None, :] > 0.5)
        if mask.any():
            vals.append(w.y[mask])
    if not vals:
        return 1.0
    cat = np.concatenate(vals)
    finite = cat[np.isfinite(cat)]
    if finite.size == 0:
        return 1.0
    return max(float(np.percentile(finite, 95)), 1.0)


def _compute_well_baseline_weights(
    wells_subset: Sequence[WellTrajectory],
    horizons: Sequence[int],
    *,
    floor: float = 0.15,
) -> np.ndarray:
    """Per-(species, horizon) inverse-variance weights strictly from fold training wells.

    Aligns multi-species multi-horizon pure MSE training directly with ``ecogym``'s
    equal-weighted per-(species, horizon) normalized RMSE skill (preventing low-variance
    species such as ``log_chlvu`` from being drowned out by higher-variance species).
    """
    if not wells_subset:
        return np.ones((1, len(horizons)), dtype=np.float32)
    n_sp = int(wells_subset[0].y.shape[1])
    n_h = len(horizons)
    sq_errs: list[list[list[float]]] = [[[] for _ in range(n_h)] for _ in range(n_sp)]
    for w in wells_subset:
        for d_idx in range(1, 9):  # culture days 2..9
            if w.obs_mask[d_idx] <= 0.5:
                continue
            for hi, h in enumerate(horizons):
                tgt_idx = d_idx + h
                if tgt_idx >= 12 or w.obs_mask[tgt_idx] <= 0.5:
                    continue
                for s in range(n_sp):
                    if w.active_mask[s] > 0.5:
                        diff = float(w.y[tgt_idx, s] - w.y[d_idx, s])
                        sq_errs[s][hi].append(diff * diff)
    rmse = np.ones((n_sp, n_h), dtype=np.float64)
    for s in range(n_sp):
        for hi in range(n_h):
            if sq_errs[s][hi]:
                rmse[s, hi] = max(math.sqrt(float(np.mean(sq_errs[s][hi]))), floor)
    inv_var = 1.0 / (rmse ** 2)
    inv_var /= max(float(np.mean(inv_var)), 1e-8)
    return inv_var.astype(np.float32)


def _well_community_folds(
    n_wells: int,
    max_folds: int = 5,
    *,
    wells: Sequence[WellTrajectory] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split wells into community-grouped CV folds (all env replicates of a community stay in the same fold)."""
    if wells is not None and len(wells) == n_wells:
        sig_to_gid: dict[tuple[float, ...], int] = {}
        gids: list[int] = []
        for w in wells:
            sig = tuple(round(float(v), 4) for v in w.inoc.reshape(-1))
            if sig not in sig_to_gid:
                sig_to_gid[sig] = len(sig_to_gid)
            gids.append(sig_to_gid[sig])
        pair_ids = np.asarray(gids, dtype=np.int64) if len(sig_to_gid) >= 2 else (np.arange(n_wells, dtype=np.int64) // 2)
    else:
        pair_ids = np.arange(n_wells, dtype=np.int64) // 2
    unique_pairs = np.unique(pair_ids)
    k = min(int(max_folds), int(unique_pairs.size))
    if k < 2:
        all_idx = np.arange(n_wells, dtype=np.int64)
        return [(all_idx, np.zeros(0, dtype=np.int64))]
    pair_to_fold = {int(p): idx % k for idx, p in enumerate(unique_pairs)}
    fold_of_well = np.array([pair_to_fold[int(p)] for p in pair_ids], dtype=np.int64)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k):
        val_idx = np.flatnonzero(fold_of_well == f)
        tr_idx = np.flatnonzero(fold_of_well != f)
        if tr_idx.size >= 2 and val_idx.size >= 1:
            out.append((tr_idx, val_idx))
    return out if out else [(np.arange(n_wells, dtype=np.int64), np.zeros(0, dtype=np.int64))]


# ---------------------------------------------------------------------------
# 4. Track II MiRNN_Masked: Zero-Gated Missingness-Aware Microbial RNN
# ---------------------------------------------------------------------------


def _build_mirnn_module(n_sp: int, n_env: int, hidden_dim: int = 20, y_scale: float = 1.0) -> Any:
    """Zero-gated microbial RNN with exact physical 25x dilution & preserved ``dt_obs``."""
    import torch
    import torch.nn as nn

    # Step input: y_norm(S) + obs_mask(1) + dt(1) + inoc(S) + active(S) + env(E) + rich(1) + protocol(4)
    in_dim = 3 * n_sp + n_env + 7

    class MiRNNCellModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_sp = n_sp
            self.hidden_dim = hidden_dim
            self.register_buffer("y_scale", torch.tensor(float(max(y_scale, 1.0)), dtype=torch.float32))
            self.init_h = nn.Sequential(
                nn.Linear(2 * n_sp + n_env + 1, hidden_dim),
                nn.Tanh(),
            )
            self.gru = nn.GRUCell(in_dim, hidden_dim)
            self.delta_head = nn.Sequential(
                nn.Linear(hidden_dim + n_sp + n_env + 4, hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, n_sp),
            )
            # Small learnable post-dilution 24h regrowth / sampling offset (exact -1.40 drop is analytical!)
            self.dil_regrowth = nn.Parameter(torch.zeros(n_sp))

        def step_protocol_tensor(
            self,
            day_t: torch.Tensor,
            dil_override: torch.Tensor | None = None,
            post_dil_override: torch.Tensor | None = None,
            dsd_override: torch.Tensor | None = None,
        ) -> torch.Tensor:
            d_norm = day_t / 12.0
            if post_dil_override is not None:
                post_d = (post_dil_override > 0.5).to(day_t.dtype)
            else:
                post_d = (day_t >= 6.5).to(day_t.dtype)
            if dil_override is not None:
                dil_next = (dil_override > 0.5).to(day_t.dtype)
            else:
                dil_next = (torch.abs(day_t - 6.0) < 0.25).to(day_t.dtype)
            if dsd_override is not None:
                dsd = (
                    torch.where(
                        post_d > 0.5,
                        torch.clamp(dsd_override.to(day_t.dtype), min=0.0),
                        torch.zeros_like(day_t),
                    )
                    / 6.0
                )
            elif post_dil_override is not None:
                dsd = (
                    torch.where(
                        post_d > 0.5,
                        torch.clamp(day_t - 6.0, min=0.0),
                        torch.zeros_like(day_t),
                    )
                    / 6.0
                )
            else:
                dsd = torch.clamp(day_t - 6.0, min=0.0) / 6.0
            return torch.cat([d_norm, post_d, dil_next, dsd], dim=-1)

        def forward_step(
            self,
            h: torch.Tensor,
            y_in: torch.Tensor,
            obs_flag: torch.Tensor,
            dt_obs: torch.Tensor,
            inoc: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
            day_1based: int | torch.Tensor,
            dil_override: torch.Tensor | None = None,
            post_dil_override: torch.Tensor | None = None,
            dsd_override: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = y_in.shape[0]
            if isinstance(day_1based, int):
                day_t = torch.full((bsz, 1), float(day_1based), dtype=y_in.dtype, device=y_in.device)
            else:
                day_t = day_1based
            proto = self.step_protocol_tensor(
                day_t,
                dil_override=dil_override,
                post_dil_override=post_dil_override,
                dsd_override=dsd_override,
            )
            y_norm = y_in / self.y_scale
            gru_in = torch.cat(
                [y_norm, obs_flag, dt_obs / 3.0, inoc, active, env, rich / float(max(self.n_sp, 1)), proto],
                dim=-1,
            )
            h_next = self.gru(gru_in, h)

            # Exact physical 25x dilution triggered by known-future dilution_event (or Day 6 -> 7 on v1)
            if dil_override is not None:
                is_dil = (dil_override > 0.5).to(y_in.dtype)
            else:
                is_dil = (torch.abs(day_t - 6.0) < 0.25).to(y_in.dtype)
            y_dil = _torch_physical_dilution(y_in) * active
            y_base = torch.where(is_dil > 0.5, y_dil, y_in)

            head_in = torch.cat([h_next, y_base / self.y_scale, env, proto], dim=-1)
            delta = self.delta_head(head_in) + is_dil * self.dil_regrowth.unsqueeze(0)
            y_next = torch.clamp(y_base + delta, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
            return h_next, y_next

        def initial_hidden(
            self, inoc: torch.Tensor, active: torch.Tensor, env: torch.Tensor, rich: torch.Tensor
        ) -> torch.Tensor:
            ctx = torch.cat([inoc, active, env, rich / float(max(self.n_sp, 1))], dim=-1)
            return self.init_h(ctx)

        def rollout_from_state(
            self,
            h: torch.Tensor,
            y_cur: torch.Tensor,
            dt_obs: torch.Tensor,
            obs_cur: torch.Tensor,
            inoc: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
            start_day_1based: int | torch.Tensor,
            max_h: int,
            *,
            dil_overrides: torch.Tensor | None = None,
            env_steps: torch.Tensor | None = None,
            init_post_dil: torch.Tensor | None = None,
            init_dsd: torch.Tensor | None = None,
        ) -> list[torch.Tensor]:
            # Assimilate current observation at start_day_1based preserving true dt_obs (e.g. 2.0 on Day 9),
            # then roll open-loop with obs_flag=0 and incrementing dt_roll.
            bsz = y_cur.shape[0]
            if isinstance(start_day_1based, int):
                day0_t = torch.full((bsz, 1), float(start_day_1based), dtype=y_cur.dtype, device=y_cur.device)
            else:
                day0_t = start_day_1based
            if init_post_dil is not None:
                post_d_roll = (init_post_dil > 0.5).to(day0_t.dtype)
            else:
                post_d_roll = (day0_t >= 6.5).to(day0_t.dtype)
            if init_dsd is not None:
                dsd_roll = torch.where(
                    post_d_roll > 0.5,
                    torch.clamp(init_dsd.to(day0_t.dtype), min=0.0),
                    torch.zeros_like(day0_t),
                )
            else:
                dsd_roll = torch.where(
                    post_d_roll > 0.5,
                    torch.clamp(day0_t - 6.0, min=0.0),
                    torch.zeros_like(day0_t),
                )
            preds: list[torch.Tensor] = []
            h_roll = h
            y_roll = y_cur
            dt_roll = dt_obs
            for step in range(max_h):
                cur_d = day0_t + float(step)
                if step == 0:
                    obs_f = obs_cur
                    dt_use = dt_roll
                else:
                    obs_f = torch.zeros_like(dt_roll)
                    dt_use = dt_roll
                dil_ov = dil_overrides[:, step : step + 1] if dil_overrides is not None else None
                env_step = env_steps[:, step, :] if env_steps is not None else env
                h_roll, y_roll = self.forward_step(
                    h_roll,
                    y_roll,
                    obs_f,
                    dt_use,
                    inoc,
                    active,
                    env_step,
                    rich,
                    cur_d,
                    dil_override=dil_ov,
                    post_dil_override=post_d_roll,
                    dsd_override=dsd_roll,
                )
                preds.append(y_roll)
                is_dil_step = (dil_ov > 0.5) if dil_ov is not None else (torch.abs(cur_d - 6.0) < 0.25)
                post_d_next = torch.where(is_dil_step, torch.ones_like(post_d_roll), post_d_roll)
                dsd_next = torch.where(
                    is_dil_step,
                    torch.ones_like(dsd_roll),
                    torch.where(post_d_roll > 0.5, dsd_roll + 1.0, torch.zeros_like(dsd_roll)),
                )
                post_d_roll = post_d_next
                dsd_roll = dsd_next
                if step == 0:
                    dt_roll = torch.where(obs_f > 0.5, torch.ones_like(dt_roll), dt_roll + 1.0)
                else:
                    dt_roll = dt_roll + 1.0
            return preds

    return MiRNNCellModel()


class MiRNNMaskedPredictor:
    """Zero-gated microbial RNN with exact 25x dilution, preserved ``dt_obs``, & baseline-weighted MSE."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 5,
        max_epochs: int = 350,
        patience: int = 45,
        hidden_dim: int = 20,
        force_gpu_sciml: bool = False,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.run_device = device
        self.seed = int(seed)
        self.n_folds = int(n_folds)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.hidden_dim = int(hidden_dim)
        self.force_gpu_sciml = bool(force_gpu_sciml)
        self.vary_env: tuple[str, ...] = ()
        self.env_mean: np.ndarray = np.zeros(0)
        self.env_std: np.ndarray = np.ones(0)
        self.models: list[Any] = []
        self.runtime_meta: dict[str, Any] = {}

    def _eval_subset_loss(
        self,
        net: Any,
        y_b: Any,
        obs_b: Any,
        inoc_b: Any,
        act_b: Any,
        env_b: Any,
        rich_b: Any,
        origin_days: list[int],
        max_h: int,
        sp_h_weight: Any,
        *,
        include_tf_1step: bool,
    ) -> Any:
        import torch

        dev = y_b.device
        bsz = y_b.shape[0]
        h = net.initial_hidden(inoc_b, act_b, env_b, rich_b)
        y_prev_hat = y_b[:, 0, :] * act_b
        dt_since = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)

        loss_sum = torch.tensor(0.0, device=dev)
        weight_sum = torch.tensor(0.0, device=dev)
        roll_h_list, roll_y_list, roll_dt_list, roll_obs_list = [], [], [], []
        tf_w = sp_h_weight[:, 0].unsqueeze(0)  # (1, S)

        for d_idx in range(11):
            day_num = d_idx + 1
            m_cur = obs_b[:, d_idx : d_idx + 1]
            y_in = torch.where(m_cur > 0.5, y_b[:, d_idx, :], y_prev_hat) * act_b
            # Preserve true elapsed time since last finite observation (e.g. 2.0 on Day 9 after Day 8 NaN!)
            dt_in = dt_since
            if 2 <= day_num <= 9:
                roll_h_list.append(h)
                roll_y_list.append(y_in)
                roll_dt_list.append(dt_in)
                roll_obs_list.append(m_cur)
            h, y_next_hat = net.forward_step(h, y_in, m_cur, dt_in, inoc_b, act_b, env_b, rich_b, day_num)
            if include_tf_1step:
                m_next = obs_b[:, d_idx + 1 : d_idx + 2] * act_b
                err1 = y_next_hat - y_b[:, d_idx + 1, :]
                w_eff = 0.5 * m_next * tf_w
                loss_sum = loss_sum + ((err1 ** 2) * w_eff).sum()
                weight_sum = weight_sum + w_eff.sum()
            y_prev_hat = y_next_hat.detach()
            dt_since = torch.where(m_cur > 0.5, torch.ones_like(dt_since), dt_since + 1.0)

        inoc_rep = inoc_b.repeat(len(origin_days), 1)
        act_rep = act_b.repeat(len(origin_days), 1)
        env_rep = env_b.repeat(len(origin_days), 1)
        rich_rep = rich_b.repeat(len(origin_days), 1)
        day0_rep = torch.cat(
            [torch.full((bsz, 1), float(d_idx + 1), dtype=torch.float32, device=dev) for d_idx in origin_days],
            dim=0,
        )
        roll_preds = net.rollout_from_state(
            torch.cat(roll_h_list, dim=0),
            torch.cat(roll_y_list, dim=0),
            torch.cat(roll_dt_list, dim=0),
            torch.cat(roll_obs_list, dim=0),
            inoc_rep,
            act_rep,
            env_rep,
            rich_rep,
            day0_rep,
            max_h,
        )
        for hi, h_step in enumerate(self.horizons):
            yt_list, mt_list = [], []
            for d_idx in origin_days:
                tgt_idx = d_idx + h_step
                m_cur_d = obs_b[:, d_idx : d_idx + 1]
                if tgt_idx < 12:
                    yt_list.append(y_b[:, tgt_idx, :])
                    mt_list.append(m_cur_d * obs_b[:, tgt_idx : tgt_idx + 1] * act_b)
                else:
                    yt_list.append(torch.zeros_like(y_b[:, 0, :]))
                    mt_list.append(torch.zeros_like(act_b))
            tgt_h = torch.cat(yt_list, dim=0)
            mask_h = torch.cat(mt_list, dim=0)
            pred_h = roll_preds[h_step - 1]
            err = pred_h - tgt_h
            w_eff = mask_h * sp_h_weight[:, hi].unsqueeze(0)
            loss_sum = loss_sum + ((err ** 2) * w_eff).sum()
            weight_sum = weight_sum + w_eff.sum()

        return loss_sum / torch.clamp(weight_sum, min=1.0)

    def fit(self, fit_df: pd.DataFrame) -> None:
        import torch

        self.vary_env = detect_varying_env_cols(fit_df)
        wells, self.env_mean, self.env_std = extract_fit_wells(fit_df, self.targets, self.vary_env)
        if len(wells) < 3:
            return

        self.run_device, dev_reason = _resolve_sciml_device(self.device, len(wells), self.force_gpu_sciml)
        dev = torch.device(self.run_device)
        n_sp = len(self.targets)
        n_env = len(self.vary_env)
        max_h = max(self.horizons)
        origin_days = list(range(1, 9))
        y_scale = _fit_well_y_scale(wells)

        y_all = torch.tensor(np.stack([w.y for w in wells]), dtype=torch.float32, device=dev)
        obs_all = torch.tensor(np.stack([w.obs_mask for w in wells]), dtype=torch.float32, device=dev)
        inoc_all = torch.tensor(np.stack([w.inoc for w in wells]), dtype=torch.float32, device=dev)
        act_all = torch.tensor(np.stack([w.active_mask for w in wells]), dtype=torch.float32, device=dev)
        env_all = torch.tensor(np.stack([w.env for w in wells]), dtype=torch.float32, device=dev)
        rich_all = torch.tensor([[w.richness] for w in wells], dtype=torch.float32, device=dev)

        folds = _well_community_folds(len(wells), max_folds=self.n_folds, wells=wells)
        self.models = []
        best_epochs: list[int] = []

        for f_idx, (tr_idx, val_idx) in enumerate(folds):
            set_global_seed(self.seed + 101 * f_idx)
            tr_t = torch.tensor(tr_idx, dtype=torch.long, device=dev)
            val_t = torch.tensor(val_idx, dtype=torch.long, device=dev) if val_idx.size > 0 else None

            # Fold-strict per-(species, horizon) baseline-RMSE weights (zero val leakage)
            fold_w_np = _compute_well_baseline_weights([wells[int(i)] for i in tr_idx], self.horizons, floor=0.15)
            sp_h_weight = torch.tensor(fold_w_np, dtype=torch.float32, device=dev)

            net = _build_mirnn_module(n_sp, n_env, hidden_dim=self.hidden_dim, y_scale=y_scale).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, self.max_epochs))

            best_val = float("inf")
            best_state = None
            best_ep = 0
            no_improve = 0

            for epoch in range(self.max_epochs):
                net.train()
                loss = self._eval_subset_loss(
                    net,
                    y_all[tr_t],
                    obs_all[tr_t],
                    inoc_all[tr_t],
                    act_all[tr_t],
                    env_all[tr_t],
                    rich_all[tr_t],
                    origin_days,
                    max_h,
                    sp_h_weight,
                    include_tf_1step=True,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

                if val_t is not None and (epoch + 1) % 5 == 0:
                    net.eval()
                    with torch.no_grad():
                        vloss = float(
                            self._eval_subset_loss(
                                net,
                                y_all[val_t],
                                obs_all[val_t],
                                inoc_all[val_t],
                                act_all[val_t],
                                env_all[val_t],
                                rich_all[val_t],
                                origin_days,
                                max_h,
                                sp_h_weight,
                                include_tf_1step=False,
                            ).item()
                        )
                    if vloss < best_val - 1e-5:
                        best_val = vloss
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        best_ep = epoch + 1
                        no_improve = 0
                    else:
                        no_improve += 5
                        if no_improve >= self.patience:
                            break

            if best_state is not None:
                net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            best_epochs.append(best_ep if best_ep > 0 else self.max_epochs)
            net.eval()
            self.models.append(net)

        self.runtime_meta["backend_used"] = f"pytorch_mirnn_masked_groupcv{len(folds)}"
        self.runtime_meta["sciml_device"] = self.run_device
        self.runtime_meta["sciml_device_reason"] = dev_reason
        self.runtime_meta["n_fit_wells"] = len(wells)
        self.runtime_meta["hidden_dim"] = self.hidden_dim
        self.runtime_meta["n_folds"] = len(folds)
        self.runtime_meta["y_scale"] = round(y_scale, 4)
        self.runtime_meta["mean_best_epoch"] = round(float(np.mean(best_epochs)), 1)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        import torch

        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        if not self.models:
            return preds

        dev = torch.device(self.run_device)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}
        has_fut_dil = batch.has_known_future and ("dilution_event" in set(batch.future_columns))
        fut_dil_all = (
            batch.future_trajectory(["dilution_event"], max_h=max_h)[:, :, 0]
            if has_fut_dil
            else None
        )
        n_env = len(self.vary_env)
        env_steps_all: np.ndarray | None = None
        if n_env > 0 and batch.has_known_future:
            raw_steps = np.stack(
                [extract_batch_env_matrix_for_horizon(batch, self.vary_env, step) for step in range(1, max_h + 1)],
                axis=1,
            )  # (N, max_h, E)
            env_steps_all = np.where(
                np.isfinite(raw_steps),
                (raw_steps - self.env_mean[None, None, :]) / self.env_std[None, None, :],
                0.0,
            ).astype(np.float32)

        avail_cols = set(batch.columns)
        pd0_arr = batch.current("post_dilution") if "post_dilution" in avail_cols else None
        dsd0_arr = batch.current("days_since_dilution") if "days_since_dilution" in avail_cols else None

        groups: dict[int, list[tuple[Any, ...]]] = {}
        for i in range(batch.n_origins):
            extracted = extract_causal_well_prefix(
                batch, i, self.targets, self.vary_env, self.env_mean, self.env_std
            )
            if extracted is None:
                continue
            y_pref, obs_pref, inoc_w, active, env_w, rich_w, d_cur = extracted
            past_dil, post_d_cur, dsd_cur = _extract_causal_well_past_dilution(
                batch, i, d_cur, pd0=pd0_arr, dsd0=dsd0_arr
            )
            groups.setdefault(d_cur, []).append(
                (i, y_pref, obs_pref, inoc_w, active, env_w, rich_w, past_dil, post_d_cur, dsd_cur)
            )

        with torch.no_grad():
            for d_cur, items in groups.items():
                n_g = len(items)
                y_t = torch.tensor(np.stack([it[1] for it in items]), dtype=torch.float32, device=dev)
                obs_t = torch.tensor(np.stack([it[2] for it in items]), dtype=torch.float32, device=dev)
                inoc_t = torch.tensor(np.stack([it[3] for it in items]), dtype=torch.float32, device=dev)
                act_t = torch.tensor(np.stack([it[4] for it in items]), dtype=torch.float32, device=dev)
                env_t = torch.tensor(np.stack([it[5] for it in items]), dtype=torch.float32, device=dev)
                rich_t = torch.tensor([[it[6]] for it in items], dtype=torch.float32, device=dev)
                past_dil_t = torch.tensor(np.stack([it[7] for it in items]), dtype=torch.float32, device=dev)
                init_post_dil_t = torch.tensor([[it[8]] for it in items], dtype=torch.float32, device=dev)
                init_dsd_t = torch.tensor([[it[9]] for it in items], dtype=torch.float32, device=dev)

                dil_ov_t: Any = None
                if fut_dil_all is not None:
                    dil_mat = np.zeros((n_g, max_h), dtype=np.float32)
                    for k, it in enumerate(items):
                        row_d = fut_dil_all[it[0]]
                        for st in range(max_h):
                            if np.isfinite(row_d[st]):
                                dil_mat[k, st] = 1.0 if row_d[st] > 0.5 else 0.0
                            else:
                                dil_mat[k, st] = 1.0 if (d_cur + st == 6) else 0.0
                    dil_ov_t = torch.tensor(dil_mat, dtype=torch.float32, device=dev)

                env_step_t: Any = None
                if env_steps_all is not None:
                    env_step_t = torch.tensor(
                        np.stack([env_steps_all[it[0]] for it in items], axis=0),
                        dtype=torch.float32,
                        device=dev,
                    )

                acc = np.zeros((n_g, len(self.targets), len(self.horizons)), dtype=np.float64)
                for net in self.models:
                    h = net.initial_hidden(inoc_t, act_t, env_t, rich_t)
                    y_hat_prev = y_t[:, 0, :] * act_t
                    dt_since = torch.zeros((n_g, 1), dtype=torch.float32, device=dev)
                    post_d_pref = (past_dil_t[:, 0:1] > 0.5).to(y_t.dtype)
                    dsd_pref = post_d_pref.clone()

                    for d_idx in range(d_cur - 1):
                        m_c = obs_t[:, d_idx : d_idx + 1]
                        y_in = torch.where(m_c > 0.5, y_t[:, d_idx, :], y_hat_prev) * act_t
                        dt_in = dt_since
                        dil_step = past_dil_t[:, d_idx + 1 : d_idx + 2]
                        h, y_hat_prev = net.forward_step(
                            h,
                            y_in,
                            m_c,
                            dt_in,
                            inoc_t,
                            act_t,
                            env_t,
                            rich_t,
                            d_idx + 1,
                            dil_override=dil_step,
                            post_dil_override=post_d_pref,
                            dsd_override=dsd_pref,
                        )
                        is_dil_pref = dil_step > 0.5
                        post_d_next = torch.where(is_dil_pref, torch.ones_like(post_d_pref), post_d_pref)
                        dsd_next = torch.where(
                            is_dil_pref,
                            torch.ones_like(dsd_pref),
                            torch.where(post_d_pref > 0.5, dsd_pref + 1.0, torch.zeros_like(dsd_pref)),
                        )
                        post_d_pref = post_d_next
                        dsd_pref = dsd_next
                        dt_since = torch.where(m_c > 0.5, torch.ones_like(dt_since), dt_since + 1.0)

                    m_now = obs_t[:, d_cur - 1 : d_cur]
                    y_now = torch.where(m_now > 0.5, y_t[:, d_cur - 1, :], y_hat_prev) * act_t
                    roll_out = net.rollout_from_state(
                        h,
                        y_now,
                        dt_since,
                        m_now,
                        inoc_t,
                        act_t,
                        env_t,
                        rich_t,
                        d_cur,
                        max_h,
                        dil_overrides=dil_ov_t,
                        env_steps=env_step_t,
                        init_post_dil=init_post_dil_t,
                        init_dsd=init_dsd_t,
                    )
                    for step, y_pred in enumerate(roll_out, start=1):
                        if step in h_to_idx:
                            acc[:, :, h_to_idx[step]] += y_pred.cpu().numpy().astype(np.float64)

                acc /= float(len(self.models))
                for k, it in enumerate(items):
                    orig_i = it[0]
                    for si, target in enumerate(self.targets):
                        preds[target][orig_i, :] = acc[k, si, :]

        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 5. Track II NSM_UDE_Pulse: Nonnegative-Mediator Neural Species Mediator / UDE
# ---------------------------------------------------------------------------


def _build_nsm_ude_module(n_sp: int, n_env: int, n_med: int = 3, y_scale: float = 1.0) -> Any:
    """Canonical nonnegative-mediator NSM / UDE (Thompson et al., PNAS 2026) with exact 25x dilution.

    Design principles:
    - Strictly nonnegative latent mediators (``m = softplus(...) >= 0``) with
      Monod-like saturating species response ``m / (1 + m)`` and positivity-preserving
      production minus consumption/decay dynamics.
    - Full causal well-prefix assimilation ``days 1..d_cur`` encoding initial state,
      current state, recent slope, and cumulative in-phase biomass integral (nutrient
      depletion proxy).
    - Exact instantaneous physical 25x dilution at ``t = 6+`` plus fresh-medium
      mediator replenishment, followed by clean continuous RK4 integration over
      ``t in [6.0, 7.0]`` (fixing v1's ``[6.5, 7.5]`` time-overlap bug).
    - Ultra-compact single-hidden-layer neural residual (width 16, < 400 params,
      capped ``0.5 * tanh``) regularized heavily toward the mechanistic gLV+mediator prior.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class NSMUDEPulseNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_sp = n_sp
            self.n_med = n_med
            self.register_buffer("y_scale", torch.tensor(float(max(y_scale, 1.0)), dtype=torch.float32))

            # Full causal prefix encoder: [y_now, y_init, dy1, y_phase_cum, env, phase_day, post_d, rich] -> m >= 0
            self.med_encoder = nn.Sequential(
                nn.Linear(4 * n_sp + n_env + 3, 20),
                nn.SiLU(),
                nn.Linear(20, n_med),
            )
            # Fresh medium nonnegative mediator replenishment at Day 6 -> 6+ transfer
            self.med_fresh = nn.Sequential(
                nn.Linear(n_env + 1, 12),
                nn.SiLU(),
                nn.Linear(12, n_med),
            )
            # Initialized near sigmoid(1.5) ~= 0.82 fresh medium replacement
            self.med_reset_logit = nn.Parameter(torch.full((n_med,), 1.5))

            # Mechanistic gLV + saturating mediator core in log-density space
            self.r0 = nn.Parameter(torch.full((n_sp,), 0.20))
            self.w_env = nn.Linear(max(n_env, 1), n_sp, bias=False)
            self.w_med = nn.Linear(n_med, n_sp, bias=False)
            self.k_self_raw = nn.Parameter(torch.full((n_sp,), -1.5))
            self.a_comp = nn.Parameter(torch.zeros(n_sp, n_sp))
            self.register_buffer("off_diag", 1.0 - torch.eye(n_sp))

            # Positivity-preserving mediator production & consumption/decay
            self.med_prod = nn.Linear(n_sp, n_med)
            self.med_consume = nn.Linear(n_sp, n_med)
            self.med_decay_raw = nn.Parameter(torch.full((n_med,), -1.0))

            # Ultra-compact neural UDE residual (< 400 params, single width-16 layer)
            self.f_neural_y = nn.Sequential(
                nn.Linear(n_sp + n_med + n_env + 2, 16),
                nn.SiLU(),
                nn.Linear(16, n_sp),
            )

            # Bounded post-dilution transfer/sampling offset (initialized at 0.0; exact -1.40 is analytical)
            self.dil_offset = nn.Parameter(torch.zeros(n_sp))

        def encode_mediator(
            self,
            y_now: torch.Tensor,
            y_init: torch.Tensor,
            dy1: torch.Tensor,
            y_phase_cum: torch.Tensor,
            env: torch.Tensor,
            day_t: torch.Tensor,
            rich: torch.Tensor,
            *,
            post_dil_t: torch.Tensor | None = None,
            dsd_t: torch.Tensor | None = None,
        ) -> torch.Tensor:
            post_d = (post_dil_t > 0.5).to(y_now.dtype) if post_dil_t is not None else (day_t >= 6.5).to(y_now.dtype)
            if dsd_t is not None:
                day_in_phase = torch.where(post_d > 0.5, torch.clamp(dsd_t.to(y_now.dtype), min=0.0), day_t) / 6.0
            else:
                day_in_phase = torch.where(post_d > 0.5, torch.clamp(day_t - 6.0, min=0.0), day_t) / 6.0
            inp = torch.cat(
                [
                    y_now / self.y_scale,
                    y_init / self.y_scale,
                    dy1 / self.y_scale,
                    y_phase_cum / self.y_scale,
                    env,
                    day_in_phase,
                    post_d,
                    rich / float(max(self.n_sp, 1)),
                ],
                dim=-1,
            )
            return F.softplus(self.med_encoder(inp))

        def ode_rhs(
            self,
            y: torch.Tensor,
            m: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            t_day_t: torch.Tensor,
            post_dil_t: torch.Tensor,
            dsd_t: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = y.shape[0]
            if dsd_t is not None:
                day_in_phase = torch.where(post_dil_t > 0.5, torch.clamp(dsd_t, min=0.0), t_day_t) / 6.0
            else:
                day_in_phase = torch.where(post_dil_t > 0.5, torch.clamp(t_day_t - 6.0, min=0.0), t_day_t) / 6.0
            t_feats = torch.cat([day_in_phase, post_dil_t], dim=-1)

            env_in = env if env.shape[1] > 0 else torch.zeros((bsz, 1), dtype=y.dtype, device=y.device)
            k_self = F.softplus(self.k_self_raw)
            a_off = self.a_comp * self.off_diag

            m_pos = torch.clamp(m, min=0.0)
            m_sat = m_pos / (1.0 + m_pos)  # Saturating Monod-like mediator response in [0, 1)

            dy_mech = (
                self.r0.unsqueeze(0)
                + self.w_env(env_in)
                + self.w_med(m_sat)
                - k_self.unsqueeze(0) * y
                - (y @ a_off.T)
            )
            y_norm = y / self.y_scale
            nn_in = torch.cat([y_norm, m_sat, env, t_feats], dim=-1)
            dy_nn = 0.5 * torch.tanh(self.f_neural_y(nn_in))
            dy = active * (dy_mech + dy_nn)

            # Positivity-preserving mediator ODE: dm/dt = P(y) - D(y) * m
            prod = F.softplus(self.med_prod(y_norm))
            loss_rate = F.softplus(self.med_decay_raw.unsqueeze(0) + self.med_consume(y_norm))
            dm = prod - loss_rate * m_pos
            return dy, dm

        def apply_dilution_jump(
            self,
            y: torch.Tensor,
            m: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Exact physical 25x serial-transfer dilution at t = 6+
            y_plus = _torch_physical_dilution(y) * active
            fresh_in = torch.cat([env, rich / float(max(self.n_sp, 1))], dim=-1)
            m_fresh = F.softplus(self.med_fresh(fresh_in))
            gate = torch.sigmoid(self.med_reset_logit).unsqueeze(0)
            m_plus = torch.clamp((1.0 - gate) * m + gate * m_fresh, min=0.0, max=10.0)
            return y_plus, m_plus

        def integrate_one_day(
            self,
            y: torch.Tensor,
            m: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
            from_day_t: torch.Tensor,
            substeps: int = 2,
            *,
            dil_override: torch.Tensor | None = None,
            post_dil_override: torch.Tensor | None = None,
            dsd_start_override: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            is_dil = (dil_override > 0.5) if dil_override is not None else (torch.abs(from_day_t - 6.0) < 0.25)
            y_j, m_j = self.apply_dilution_jump(y, m, active, env, rich)
            y = torch.where(is_dil, y_j, y)
            m = torch.where(is_dil, m_j, m)

            # Clean [from_day_t, from_day_t + 1.0] RK4 integration (NO +0.5 time-overlap shift!)
            # Post-transfer regrowth on [t_dil+, t_dil + 1.0] uses post_dil_t = 1.0 with dsd sweeping 0.0 -> 1.0.
            if post_dil_override is not None:
                post_dil_t = torch.where(
                    is_dil,
                    torch.ones_like(from_day_t),
                    (post_dil_override > 0.5).to(from_day_t.dtype),
                )
            else:
                post_dil_t = torch.where(
                    is_dil,
                    torch.ones_like(from_day_t),
                    (from_day_t >= 5.75).to(from_day_t.dtype),
                )
            if dsd_start_override is not None:
                dsd_base = torch.where(
                    is_dil,
                    torch.zeros_like(from_day_t),
                    torch.where(
                        post_dil_t > 0.5,
                        torch.clamp(dsd_start_override.to(from_day_t.dtype), min=0.0),
                        torch.zeros_like(from_day_t),
                    ),
                )
            else:
                dsd_base = torch.where(
                    is_dil,
                    torch.zeros_like(from_day_t),
                    torch.where(
                        post_dil_t > 0.5,
                        torch.clamp(from_day_t - 6.0, min=0.0),
                        torch.zeros_like(from_day_t),
                    ),
                )
            dt = 1.0 / float(substeps)
            for s in range(substeps):
                offset = s * dt
                ts = from_day_t + offset
                ds = dsd_base + offset
                k1_y, k1_m = self.ode_rhs(y, m, active, env, ts, post_dil_t, dsd_t=ds)
                y2 = torch.clamp(y + 0.5 * dt * k1_y, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m2 = torch.clamp(m + 0.5 * dt * k1_m, 0.0, 10.0)
                k2_y, k2_m = self.ode_rhs(y2, m2, active, env, ts + 0.5 * dt, post_dil_t, dsd_t=ds + 0.5 * dt)
                y3 = torch.clamp(y + 0.5 * dt * k2_y, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m3 = torch.clamp(m + 0.5 * dt * k2_m, 0.0, 10.0)
                k3_y, k3_m = self.ode_rhs(y3, m3, active, env, ts + 0.5 * dt, post_dil_t, dsd_t=ds + 0.5 * dt)
                y4 = torch.clamp(y + dt * k3_y, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m4 = torch.clamp(m + dt * k3_m, 0.0, 10.0)
                k4_y, k4_m = self.ode_rhs(y4, m4, active, env, ts + dt, post_dil_t, dsd_t=ds + dt)
                y = (
                    torch.clamp(
                        y + (dt / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y),
                        TARGET_BOUNDS[0],
                        TARGET_BOUNDS[1],
                    )
                    * active
                )
                m = torch.clamp(m + (dt / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m), 0.0, 10.0)

            # Bounded species-specific post-transfer calibration offset (handles B1 50uL/20uL sampling shift)
            y_corr = torch.clamp(
                y + is_dil.to(y.dtype) * (0.6 * torch.tanh(self.dil_offset)).unsqueeze(0),
                TARGET_BOUNDS[0],
                TARGET_BOUNDS[1],
            ) * active
            return y_corr, m

    return NSMUDEPulseNet()


def _causal_prefix_summary_np(
    y_pref: np.ndarray,
    obs_pref: np.ndarray,
    active: np.ndarray,
    d_cur: int,
    *,
    past_dil_pref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal ``(y_now, y_init, dy1, y_phase_cum)`` from ``days 1..d_cur``."""
    y_now = y_pref[d_cur - 1] * active
    # Initial finite observation in the well (Day 1 when available)
    obs_days = np.flatnonzero(obs_pref[:d_cur] > 0.5)
    y_init = (y_pref[int(obs_days[0])] * active) if obs_days.size > 0 else y_now

    if d_cur >= 2 and obs_pref[d_cur - 2] > 0.5:
        dy1 = (y_now - y_pref[d_cur - 2]) * active
    elif d_cur >= 3 and obs_pref[d_cur - 3] > 0.5:
        dy1 = (0.5 * (y_now - y_pref[d_cur - 3])) * active
    else:
        dy1 = np.zeros_like(y_now)

    # Cumulative observed biomass in the current growth phase up to d_cur
    if past_dil_pref is not None:
        dil_days = np.flatnonzero(past_dil_pref[:d_cur] > 0.5)
        p_start = int(dil_days[-1]) if dil_days.size > 0 else 0
    else:
        p_start = 6 if d_cur >= 7 else 0
    phase_obs = obs_pref[p_start:d_cur] > 0.5
    if np.any(phase_obs):
        y_phase_cum = (np.sum(y_pref[p_start:d_cur][phase_obs], axis=0) / 6.0).astype(np.float32) * active
    else:
        y_phase_cum = (y_now / 6.0).astype(np.float32)
    return y_now.astype(np.float32), y_init.astype(np.float32), dy1.astype(np.float32), y_phase_cum


class NSMUDEPulsePredictor:
    """Canonical nonnegative-mediator NSM / UDE predictor with exact 25x dilution & baseline-weighted MSE."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 5,
        max_epochs: int = 350,
        patience: int = 45,
        force_gpu_sciml: bool = False,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.run_device = device
        self.seed = int(seed)
        self.n_folds = int(n_folds)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.force_gpu_sciml = bool(force_gpu_sciml)
        self.vary_env: tuple[str, ...] = ()
        self.env_mean: np.ndarray = np.zeros(0)
        self.env_std: np.ndarray = np.ones(0)
        self.models: list[Any] = []
        self.runtime_meta: dict[str, Any] = {}

    def _pack_origins(
        self,
        wells_subset: Sequence[WellTrajectory],
        max_h: int,
        dev: Any,
    ) -> tuple[Any, ...]:
        import torch

        y0_list, yinit_list, dy1_list, ycum_list = [], [], [], []
        act_list, env_list, rich_list, day0_list = [], [], [], []
        y_tgt_by_step: dict[int, list[np.ndarray]] = {s: [] for s in range(1, max_h + 1)}
        m_tgt_by_step: dict[int, list[np.ndarray]] = {s: [] for s in range(1, max_h + 1)}

        for d_idx in range(1, 9):  # culture days 2..9
            d_cur = d_idx + 1
            for w in wells_subset:
                y_now, y_init, dy1, y_cum = _causal_prefix_summary_np(w.y[:d_cur], w.obs_mask[:d_cur], w.active_mask, d_cur)
                y0_list.append(y_now)
                yinit_list.append(y_init)
                dy1_list.append(dy1)
                ycum_list.append(y_cum)
                act_list.append(w.active_mask)
                env_list.append(w.env)
                rich_list.append([w.richness])
                day0_list.append([float(d_cur)])

                m_cur = float(w.obs_mask[d_idx])
                for step in range(1, max_h + 1):
                    tgt_idx = d_idx + step
                    if tgt_idx < 12:
                        y_tgt_by_step[step].append(w.y[tgt_idx])
                        m_tgt_by_step[step].append((m_cur * float(w.obs_mask[tgt_idx]) * w.active_mask).astype(np.float32))
                    else:
                        y_tgt_by_step[step].append(np.zeros_like(y_now))
                        m_tgt_by_step[step].append(np.zeros_like(w.active_mask))

        return (
            torch.tensor(np.stack(y0_list), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(yinit_list), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(dy1_list), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(ycum_list), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(act_list), dtype=torch.float32, device=dev),
            torch.tensor(np.stack(env_list), dtype=torch.float32, device=dev),
            torch.tensor(rich_list, dtype=torch.float32, device=dev),
            torch.tensor(day0_list, dtype=torch.float32, device=dev),
            {s: torch.tensor(np.stack(y_tgt_by_step[s]), dtype=torch.float32, device=dev) for s in range(1, max_h + 1)},
            {s: torch.tensor(np.stack(m_tgt_by_step[s]), dtype=torch.float32, device=dev) for s in range(1, max_h + 1)},
        )

    def _rollout_loss(self, net: Any, packed: tuple[Any, ...], max_h: int, sp_h_weight: Any) -> Any:
        import torch

        y0_all, yinit_all, dy1_all, ycum_all, act_all, env_all, rich_all, day0_all, y_tgt_t, m_tgt_t = packed
        dev = y0_all.device
        loss_sum = torch.tensor(0.0, device=dev)
        weight_sum = torch.tensor(0.0, device=dev)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        m_state = net.encode_mediator(y0_all, yinit_all, dy1_all, ycum_all, env_all, day0_all, rich_all)
        y_state = y0_all
        for step in range(1, max_h + 1):
            y_state, m_state = net.integrate_one_day(
                y_state, m_state, act_all, env_all, rich_all, day0_all + float(step - 1), substeps=2
            )
            if step in h_to_idx:
                hi = h_to_idx[step]
                mask = m_tgt_t[step]
                tgt = y_tgt_t[step]
                err = y_state - tgt
                w_eff = mask * sp_h_weight[:, hi].unsqueeze(0)
                loss_sum = loss_sum + ((err ** 2) * w_eff).sum()
                weight_sum = weight_sum + w_eff.sum()
        return loss_sum / torch.clamp(weight_sum, min=1.0)

    def fit(self, fit_df: pd.DataFrame) -> None:
        import torch

        self.vary_env = detect_varying_env_cols(fit_df)
        wells, self.env_mean, self.env_std = extract_fit_wells(fit_df, self.targets, self.vary_env)
        if len(wells) < 3:
            return

        self.run_device, dev_reason = _resolve_sciml_device(self.device, len(wells), self.force_gpu_sciml)
        dev = torch.device(self.run_device)
        n_sp = len(self.targets)
        n_env = len(self.vary_env)
        max_h = max(self.horizons)
        y_scale = _fit_well_y_scale(wells)

        folds = _well_community_folds(len(wells), max_folds=self.n_folds, wells=wells)
        self.models = []
        best_epochs: list[int] = []
        neural_param_count = 0

        for f_idx, (tr_idx, val_idx) in enumerate(folds):
            set_global_seed(self.seed + 211 * f_idx)
            tr_wells = [wells[int(i)] for i in tr_idx]
            val_wells = [wells[int(i)] for i in val_idx]
            packed_tr = self._pack_origins(tr_wells, max_h, dev)
            packed_val = self._pack_origins(val_wells, max_h, dev) if val_wells else None

            fold_w_np = _compute_well_baseline_weights(tr_wells, self.horizons, floor=0.15)
            sp_h_weight = torch.tensor(fold_w_np, dtype=torch.float32, device=dev)

            net = _build_nsm_ude_module(n_sp, n_env, n_med=3, y_scale=y_scale).to(dev)
            neural_params = list(net.f_neural_y.parameters())
            neural_ids = {id(p) for p in neural_params}
            mech_params = [p for p in net.parameters() if id(p) not in neural_ids]
            neural_param_count = sum(p.numel() for p in neural_params)

            opt = torch.optim.AdamW(
                [
                    {"params": mech_params, "lr": 4e-3, "weight_decay": 5e-3},
                    {"params": neural_params, "lr": 3e-3, "weight_decay": 3e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(10, self.max_epochs))

            best_val = float("inf")
            best_state = None
            best_ep = 0
            no_improve = 0

            for epoch in range(self.max_epochs):
                net.train()
                loss = self._rollout_loss(net, packed_tr, max_h, sp_h_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

                if packed_val is not None and (epoch + 1) % 5 == 0:
                    net.eval()
                    with torch.no_grad():
                        vloss = float(self._rollout_loss(net, packed_val, max_h, sp_h_weight).item())
                    if vloss < best_val - 1e-5:
                        best_val = vloss
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        best_ep = epoch + 1
                        no_improve = 0
                    else:
                        no_improve += 5
                        if no_improve >= self.patience:
                            break

            if best_state is not None:
                net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            best_epochs.append(best_ep if best_ep > 0 else self.max_epochs)
            net.eval()
            self.models.append(net)

        self.runtime_meta["backend_used"] = f"pytorch_nsm_ude_nonneg_rk4_pulse_groupcv{len(folds)}"
        self.runtime_meta["sciml_device"] = self.run_device
        self.runtime_meta["sciml_device_reason"] = dev_reason
        self.runtime_meta["n_fit_wells"] = len(wells)
        self.runtime_meta["n_folds"] = len(folds)
        self.runtime_meta["n_med"] = 3
        self.runtime_meta["neural_residual_params"] = int(neural_param_count)
        self.runtime_meta["y_scale"] = round(y_scale, 4)
        self.runtime_meta["mean_best_epoch"] = round(float(np.mean(best_epochs)), 1)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        import torch

        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        if not self.models:
            return preds

        dev = torch.device(self.run_device)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        avail_cols = set(batch.columns)
        pd0_arr = batch.current("post_dilution") if "post_dilution" in avail_cols else None
        dsd0_arr = batch.current("days_since_dilution") if "days_since_dilution" in avail_cols else None

        orig_idxs: list[int] = []
        y0_list, yinit_list, dy1_list, ycum_list = [], [], [], []
        act_list, env_list, rich_list, day0_list = [], [], [], []
        post0_list, dsd0_list = [], []
        for i in range(batch.n_origins):
            extracted = extract_causal_well_prefix(
                batch, i, self.targets, self.vary_env, self.env_mean, self.env_std
            )
            if extracted is None:
                continue
            y_pref, obs_pref, _inoc_w, active, env_w, rich_w, d_cur = extracted
            past_dil, post_d_cur, dsd_cur = _extract_causal_well_past_dilution(
                batch, i, d_cur, pd0=pd0_arr, dsd0=dsd0_arr
            )
            y_now, y_init, dy1, y_cum = _causal_prefix_summary_np(
                y_pref, obs_pref, active, d_cur, past_dil_pref=past_dil
            )
            orig_idxs.append(i)
            y0_list.append(y_now)
            yinit_list.append(y_init)
            dy1_list.append(dy1)
            ycum_list.append(y_cum)
            act_list.append(active)
            env_list.append(env_w)
            rich_list.append([rich_w])
            day0_list.append([float(d_cur)])
            post0_list.append([post_d_cur])
            dsd0_list.append([dsd_cur])

        if not orig_idxs:
            return preds

        y_t = torch.tensor(np.stack(y0_list), dtype=torch.float32, device=dev)
        yinit_t = torch.tensor(np.stack(yinit_list), dtype=torch.float32, device=dev)
        dy_t = torch.tensor(np.stack(dy1_list), dtype=torch.float32, device=dev)
        ycum_t = torch.tensor(np.stack(ycum_list), dtype=torch.float32, device=dev)
        act_t = torch.tensor(np.stack(act_list), dtype=torch.float32, device=dev)
        env_t = torch.tensor(np.stack(env_list), dtype=torch.float32, device=dev)
        rich_t = torch.tensor(rich_list, dtype=torch.float32, device=dev)
        day0_t = torch.tensor(day0_list, dtype=torch.float32, device=dev)
        init_post_t = torch.tensor(post0_list, dtype=torch.float32, device=dev)
        init_dsd_t = torch.tensor(dsd0_list, dtype=torch.float32, device=dev)

        has_fut_dil = batch.has_known_future and ("dilution_event" in set(batch.future_columns))
        fut_dil_all = (
            batch.future_trajectory(["dilution_event"], max_h=max_h)[:, :, 0]
            if has_fut_dil
            else None
        )
        dil_ov_steps: list[Any] = []
        if fut_dil_all is not None:
            for step in range(1, max_h + 1):
                d_vec = np.zeros((len(orig_idxs), 1), dtype=np.float32)
                for k, orig_i in enumerate(orig_idxs):
                    dv = fut_dil_all[orig_i, step - 1]
                    if np.isfinite(dv):
                        d_vec[k, 0] = 1.0 if dv > 0.5 else 0.0
                    else:
                        d_vec[k, 0] = 1.0 if abs((day0_list[k][0] + float(step - 1)) - 6.0) < 0.25 else 0.0
                dil_ov_steps.append(torch.tensor(d_vec, dtype=torch.float32, device=dev))

        env_step_tensors: list[Any] = []
        if len(self.vary_env) > 0 and batch.has_known_future:
            for step in range(1, max_h + 1):
                raw_e = extract_batch_env_matrix_for_horizon(batch, self.vary_env, step)[orig_idxs]
                std_e = np.where(
                    np.isfinite(raw_e),
                    (raw_e - self.env_mean[None, :]) / self.env_std[None, :],
                    0.0,
                ).astype(np.float32)
                env_step_tensors.append(torch.tensor(std_e, dtype=torch.float32, device=dev))

        acc = np.zeros((len(orig_idxs), len(self.targets), len(self.horizons)), dtype=np.float64)
        with torch.no_grad():
            for net in self.models:
                m_state = net.encode_mediator(
                    y_t,
                    yinit_t,
                    dy_t,
                    ycum_t,
                    env_t,
                    day0_t,
                    rich_t,
                    post_dil_t=init_post_t,
                    dsd_t=init_dsd_t,
                )
                y_state = y_t * act_t
                post_dil_state = init_post_t.clone()
                dsd_state = init_dsd_t.clone()
                for step in range(1, max_h + 1):
                    env_s = env_step_tensors[step - 1] if env_step_tensors else env_t
                    cur_d = day0_t + float(step - 1)
                    dil_s = dil_ov_steps[step - 1] if dil_ov_steps else None
                    is_dil_step = (dil_s > 0.5) if dil_s is not None else (torch.abs(cur_d - 6.0) < 0.25)
                    post_dil_next = torch.where(is_dil_step, torch.ones_like(post_dil_state), post_dil_state)
                    dsd_start = torch.where(is_dil_step, torch.zeros_like(dsd_state), dsd_state)
                    y_state, m_state = net.integrate_one_day(
                        y_state,
                        m_state,
                        act_t,
                        env_s,
                        rich_t,
                        cur_d,
                        substeps=2,
                        dil_override=dil_s,
                        post_dil_override=post_dil_next,
                        dsd_start_override=dsd_start,
                    )
                    post_dil_state = post_dil_next
                    dsd_state = torch.where(
                        is_dil_step,
                        torch.ones_like(dsd_state),
                        torch.where(post_dil_next > 0.5, dsd_state + 1.0, torch.zeros_like(dsd_state)),
                    )
                    if step in h_to_idx:
                        acc[:, :, h_to_idx[step]] += y_state.cpu().numpy().astype(np.float64)

        acc /= float(len(self.models))
        for k, orig_i in enumerate(orig_idxs):
            for si, target in enumerate(self.targets):
                preds[target][orig_i, :] = acc[k, si, :]

        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 6. Track I Diagnostic TSFM Control: Chronos-2 Short-Sequence Control
# ---------------------------------------------------------------------------

_CHRONOS2_CACHE: dict[tuple[str, str, str], Any] = {}
_CHRONOS_QUANTILE_LEVELS: list[float] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _load_chronos2_pipeline(device: str, model_id: str = "amazon/chronos-2") -> tuple[Any, str]:
    import torch
    from chronos import Chronos2Pipeline  # type: ignore[import-not-found]

    dtype_str = select_autocast_dtype(device)
    key = (model_id, device, dtype_str)
    if key in _CHRONOS2_CACHE:
        return _CHRONOS2_CACHE[key], dtype_str

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.float32)
    kwargs: dict[str, Any] = {"device_map": device}
    try:
        pipe = Chronos2Pipeline.from_pretrained(model_id, dtype=torch_dtype, **kwargs)
    except TypeError:
        pipe = Chronos2Pipeline.from_pretrained(model_id, torch_dtype=torch_dtype, **kwargs)
    _CHRONOS2_CACHE[key] = pipe
    return pipe, dtype_str


def _disable_cross_learning_kwargs(pipe: Any) -> dict[str, Any]:
    """Inspect predict_quantiles and predict signatures to explicitly disable cross-batch attention."""
    out: dict[str, Any] = {}
    for fn_name in ("predict_quantiles", "predict"):
        fn = getattr(pipe, fn_name, None)
        if fn is None:
            continue
        try:
            params = inspect.signature(fn).parameters
        except Exception:
            continue
        for key in ("cross_learning", "predict_batches_jointly"):
            if key in params:
                out[key] = False
    return out


class Chronos2ShortSeqControlPredictor:
    """Diagnostic TSFM control testing Chronos-2 on 12-day per-well causal prefixes.

    Uses T4-safe ``select_autocast_dtype``, RMSE-aligned mean point forecasts
    (direct ``mean`` or symmetric ``0.1..0.9`` quantile-grid mean), VRAM-safe
    ``run_batched_with_oom_backoff``, and ``core.verify_batch_independence``
    (shape-altering perturbation immune to RevIN cancellation).
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        model_id: str = "amazon/chronos-2",
        batch_size: int | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.model_id = model_id
        self.batch_size = (
            int(batch_size)
            if batch_size is not None
            else recommended_batch_size(device, base_l4=64, t4_cap=32, a100_cap=64)
        )
        self.vary_env: tuple[str, ...] = ()
        self.mode_used: str = "uninitialized"
        self.runtime_meta: dict[str, Any] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        _, dtype_str = _load_chronos2_pipeline(self.device, self.model_id)
        self.runtime_meta["autocast_dtype"] = dtype_str

    def _collect_well_items(
        self, batch: CausalBatch
    ) -> list[
        tuple[
            int,
            int,
            np.ndarray,
            int,
            dict[str, float],
            dict[str, np.ndarray],
            np.ndarray | None,
            np.ndarray | None,
        ]
    ]:
        """Collect strictly causal well prefixes (+ known-future env & past/future dilution vectors on v2)."""
        items: list[
            tuple[
                int,
                int,
                np.ndarray,
                int,
                dict[str, float],
                dict[str, np.ndarray],
                np.ndarray | None,
                np.ndarray | None,
            ]
        ] = []
        n_sp = len(self.targets)
        max_h = max(self.horizons)
        inoc_cols = [inoc_col_for(t) for t in self.targets]
        has_past_dil = "dilution_event" in set(batch.columns)
        cols = list(self.targets) + inoc_cols + ["culture_day"] + list(self.vary_env)
        if has_past_dil:
            cols.append("dilution_event")
        cd_pos = 2 * n_sp
        env_start = 2 * n_sp + 1
        dil_pos = env_start + len(self.vary_env) if has_past_dil else -1

        has_fut_dil = batch.has_known_future and ("dilution_event" in set(batch.future_columns))
        fut_dil_all = (
            batch.future_trajectory(["dilution_event"], max_h=max_h)[:, :, 0]
            if has_fut_dil
            else None
        )
        fut_env_by_col: dict[str, np.ndarray] = {}
        avail_fut = set(batch.future_columns)
        if batch.has_known_future:
            for c in self.vary_env:
                if c in avail_fut:
                    fut_env_by_col[c] = batch.future_trajectory([c], max_h=max_h)[:, :, 0]

        for i in range(batch.n_origins):
            steps, vals = batch.window_array(i, columns=cols, lookback=12)
            if vals.shape[0] == 0:
                continue
            d_cur_raw = vals[-1, cd_pos]
            if not np.isfinite(d_cur_raw):
                continue
            d_cur = int(round(float(d_cur_raw)))
            if not (2 <= d_cur <= 12):
                continue

            start_row = vals.shape[0] - 1
            while start_row > 0:
                cd_prev = vals[start_row - 1, cd_pos]
                cd_next = vals[start_row, cd_pos]
                if (
                    np.isfinite(cd_prev)
                    and (steps[start_row] - steps[start_row - 1] == 1)
                    and (round(float(cd_next - cd_prev)) == 1)
                ):
                    start_row -= 1
                else:
                    break

            sub = vals[start_row:]
            env_map = {
                c: (float(sub[-1, env_start + ei]) if np.isfinite(sub[-1, env_start + ei]) else 0.0)
                for ei, c in enumerate(self.vary_env)
            }
            fut_env_map: dict[str, np.ndarray] = {}
            for c, val in env_map.items():
                if c in fut_env_by_col:
                    fv = fut_env_by_col[c][i]
                    fut_env_map[c] = np.where(np.isfinite(fv), fv, float(val)).astype(np.float32)
                else:
                    fut_env_map[c] = np.full(max_h, float(val), dtype=np.float32)
            past_dil_vec: np.ndarray | None = None
            if has_past_dil:
                past_dil_vec = np.full(d_cur, np.nan, dtype=np.float32)
                for row in sub:
                    d = round(float(row[cd_pos]))
                    if 1 <= d <= d_cur and np.isfinite(row[dil_pos]):
                        past_dil_vec[d - 1] = 1.0 if row[dil_pos] > 0.5 else 0.0
            fut_dil_vec = fut_dil_all[i].copy() if fut_dil_all is not None else None
            for s in range(n_sp):
                inoc_s = sub[-1, n_sp + s]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                series = np.full(d_cur, np.nan, dtype=np.float32)
                for row in sub:
                    d = int(round(float(row[cd_pos])))
                    if 1 <= d <= d_cur and np.isfinite(row[s]):
                        series[d - 1] = float(np.clip(row[s], TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                items.append((i, s, series, d_cur, env_map, fut_env_map, fut_dil_vec, past_dil_vec))
        return items

    @staticmethod
    def _build_dict_input(
        series: np.ndarray,
        d_cur: int,
        env_map: dict[str, float],
        max_h: int,
        fut_env_map: dict[str, np.ndarray] | None = None,
        fut_dil_vec: np.ndarray | None = None,
        past_dil_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        past_days = np.arange(1, d_cur + 1, dtype=np.float32)
        fut_days = np.arange(d_cur + 1, d_cur + max_h + 1, dtype=np.float32)
        if past_dil_vec is not None and past_dil_vec.size >= d_cur:
            pv = np.asarray(past_dil_vec[:d_cur], dtype=np.float32)
            past_dil_ev = np.where(
                np.isfinite(pv),
                (pv > 0.5).astype(np.float32),
                (past_days == 7.0).astype(np.float32),
            ).astype(np.float32)
        else:
            past_dil_ev = (past_days == 7.0).astype(np.float32)
        if fut_dil_vec is not None and fut_dil_vec.size >= max_h:
            fv = np.asarray(fut_dil_vec[:max_h], dtype=np.float32)
            fut_dil_ev = np.where(
                np.isfinite(fv),
                (fv > 0.5).astype(np.float32),
                (fut_days == 7.0).astype(np.float32),
            ).astype(np.float32)
        else:
            fut_dil_ev = (fut_days == 7.0).astype(np.float32)

        all_dil_ev = np.concatenate([past_dil_ev, fut_dil_ev])
        all_post = np.zeros(d_cur + max_h, dtype=np.float32)
        all_dsd = np.zeros(d_cur + max_h, dtype=np.float32)
        in_post = False
        dsd_val = 0.0
        for idx_t in range(d_cur + max_h):
            if all_dil_ev[idx_t] > 0.5:
                in_post = True
                dsd_val = 1.0
            elif in_post:
                dsd_val += 1.0
            all_post[idx_t] = 1.0 if in_post else 0.0
            all_dsd[idx_t] = dsd_val

        past_post = all_post[:d_cur]
        fut_post = all_post[d_cur:]
        past_dsd = all_dsd[:d_cur]
        fut_dsd = all_dsd[d_cur:]

        past_cov: dict[str, np.ndarray] = {
            "culture_day": past_days,
            "dilution_event": past_dil_ev,
            "post_dilution": past_post,
            "days_since_dilution": past_dsd,
        }
        fut_cov: dict[str, np.ndarray] = {
            "culture_day": fut_days,
            "dilution_event": fut_dil_ev,
            "post_dilution": fut_post,
            "days_since_dilution": fut_dsd,
        }
        for col, val in env_map.items():
            past_cov[col] = np.full(d_cur, float(val), dtype=np.float32)
            if fut_env_map is not None and col in fut_env_map:
                fut_cov[col] = np.asarray(fut_env_map[col][:max_h], dtype=np.float32)
            else:
                fut_cov[col] = np.full(max_h, float(val), dtype=np.float32)
        return {
            "target": np.asarray(series, dtype=np.float32),
            "past_covariates": past_cov,
            "future_covariates": fut_cov,
        }

    @staticmethod
    def _extract_mean_point(q_tensor: Any, mean_tensor: Any, max_h: int) -> np.ndarray:
        """Extract RMSE-optimal mean forecast (preferring direct mean, falling back to symmetric quantile mean)."""
        if mean_tensor is not None:
            try:
                m_raw = (
                    mean_tensor.detach().cpu().float().numpy()
                    if hasattr(mean_tensor, "detach")
                    else np.asarray(mean_tensor, dtype=np.float64)
                )
                m_arr = np.asarray(m_raw, dtype=np.float64)
                if m_arr.ndim == 2:
                    m_arr = m_arr[0, :max_h]
                else:
                    m_arr = m_arr.reshape(-1)[:max_h]
                if m_arr.size >= max_h and np.all(np.isfinite(m_arr)):
                    return m_arr
            except Exception:
                pass

        q_raw = (
            q_tensor.detach().cpu().float().numpy()
            if hasattr(q_tensor, "detach")
            else np.asarray(q_tensor, dtype=np.float64)
        )
        arr = np.asarray(q_raw, dtype=np.float64)
        if arr.ndim == 3:
            # Expected shape: (num_variates=1, prediction_length=max_h, num_quantiles=9)
            arr = np.nanmean(arr[0, :max_h, :], axis=-1)
        elif arr.ndim == 2:
            if arr.shape[0] == max_h:
                arr = np.nanmean(arr, axis=-1)
            else:
                arr = arr[0, :max_h]
        else:
            arr = arr.reshape(-1)[:max_h]
        return arr

    def _run_predict_quantiles(
        self,
        pipe: Any,
        inputs: list[Any],
        max_h: int,
        extra_kwargs: dict[str, Any],
    ) -> list[np.ndarray]:
        quantiles, mean_preds = pipe.predict_quantiles(
            inputs,
            prediction_length=max_h,
            quantile_levels=_CHRONOS_QUANTILE_LEVELS,
            **extra_kwargs,
        )
        if mean_preds is None or len(mean_preds) != len(quantiles):
            mean_iter: list[Any] = [None] * len(quantiles)
            self.runtime_meta["point_extract_mode"] = "quantile_grid_mean_0.1_0.9"
        else:
            mean_iter = list(mean_preds)
            self.runtime_meta["point_extract_mode"] = "mean_from_predict_quantiles"
        return [
            self._extract_mean_point(q, m, max_h)
            for q, m in zip(quantiles, mean_iter, strict=True)
        ]

    def _predict_with_guard_and_backoff(
        self,
        pipe: Any,
        items: Sequence[tuple[Any, ...]],
        model_inputs: list[Any],
        max_h: int,
        extra_kwargs: dict[str, Any],
    ) -> dict[tuple[int, int], np.ndarray]:
        guard = verify_batch_independence(
            lambda sub: self._run_predict_quantiles(pipe, sub, max_h, extra_kwargs),
            model_inputs[:2],
            tol=1e-5,
        )
        passed = bool(guard["passed"])
        max_diff = float(guard["max_diff"])
        start_bs = self.batch_size if passed else 1
        print(
            f"    [LEAKAGE-GUARD] Chronos2_ShortSeq_Control: passed={passed}, "
            f"max_diff={max_diff:.2e}, start_batch_size={start_bs}",
            flush=True,
        )
        res_list, eff_bs = run_batched_with_oom_backoff(
            lambda chunk: self._run_predict_quantiles(pipe, chunk, max_h, extra_kwargs),
            model_inputs,
            batch_size=start_bs,
            min_batch_size=1,
        )
        self.runtime_meta["batch_independence_passed"] = passed
        self.runtime_meta["batch_independence_max_diff"] = max_diff
        self.runtime_meta["effective_batch_size"] = int(eff_bs)

        out: dict[tuple[int, int], np.ndarray] = {}
        for it, arr in zip(items, res_list, strict=True):
            if arr.size >= max_h:
                out[(it[0], it[1])] = arr[:max_h]
        return out

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        import torch

        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        items = self._collect_well_items(batch)
        if not items:
            return preds

        pipe, dtype_str = _load_chronos2_pipeline(self.device, self.model_id)
        extra_kwargs = _disable_cross_learning_kwargs(pipe)
        self.runtime_meta["autocast_dtype"] = dtype_str
        self.runtime_meta["cross_learning_kwargs"] = dict(extra_kwargs)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        dict_inputs = [
            self._build_dict_input(
                series,
                d_cur,
                env_map,
                max_h,
                fut_env_map=fut_env_map,
                fut_dil_vec=fut_dil_vec,
                past_dil_vec=past_dil_vec,
            )
            for (_orig_i, _sp_i, series, d_cur, env_map, fut_env_map, fut_dil_vec, past_dil_vec) in items
        ]
        try:
            mapped = self._predict_with_guard_and_backoff(pipe, items, dict_inputs, max_h, extra_kwargs)
            self.mode_used = "chronos2_dict_covariates"
        except Exception as exc:
            print(
                f"    [WARN] Chronos2 dict-list covariates failed ({type(exc).__name__}: {exc}); "
                "falling back to univariate short-seq control.",
                flush=True,
            )
            tensor_inputs = [torch.tensor(it[2], dtype=torch.float32) for it in items]
            mapped = self._predict_with_guard_and_backoff(pipe, items, tensor_inputs, max_h, extra_kwargs)
            self.mode_used = f"chronos2_univar_fallback:{type(exc).__name__}"

        self.runtime_meta["mode_used"] = self.mode_used
        for (orig_i, sp_i), arr in mapped.items():
            for h, hi in h_to_idx.items():
                val = arr[h - 1]
                if np.isfinite(val):
                    preds[self.targets[sp_i]][orig_i, hi] = float(val)

        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# Registry & Unified CLI
# ---------------------------------------------------------------------------


DEFAULT_GPU_METHODS: tuple[str, ...] = (
    "TabICLv2_Pooled",
    "TabPFNv2_Pooled",
    "TabPFN25_Pooled",
    "TabICLv2_Online",
    "TabM_Pooled",
    "RealMLP_Pooled",
    "MiRNN_Masked",
    "NSM_UDE_Pulse",
    "Chronos2_ShortSeq_Control",
)

SMOKE_GPU_METHODS: tuple[str, ...] = (
    "TabICLv2_Pooled",
    "TabPFNv2_Pooled",
    "TabICLv2_Online",
    "TabM_Pooled",
    "MiRNN_Masked",
    "NSM_UDE_Pulse",
    "Chronos2_ShortSeq_Control",
)

METHOD_SPECS: dict[str, dict[str, Any]] = {
    "TabICLv2_Pooled": {
        "regime": "R2_static",
        "track": TRACK_FOUNDATION,
        "meta": {"family": "tabfm", "backend": "tabicl.TabICLRegressor", "native_nan": True},
    },
    "TabPFNv2_Pooled": {
        "regime": "R2_static",
        "track": TRACK_FOUNDATION,
        "meta": {
            "family": "tabfm",
            "backend": "tabpfn.TabPFNRegressor(ModelVersion.V2)",
            "open_weights": True,
            "native_nan": True,
        },
    },
    "TabPFN25_Pooled": {
        "regime": "R2_static",
        "track": TRACK_FOUNDATION,
        "meta": {"family": "tabfm", "backend": "tabpfn.TabPFNRegressor", "native_nan": True},
    },
    "TabICLv2_Online": {
        "regime": "R3_online",
        "track": TRACK_R3_ONLINE,
        "meta": {"family": "online_tabfm", "backend": "tabicl.TabICLRegressor_online", "native_nan": True},
    },
    "TabM_Pooled": {
        "regime": "R2_static",
        "track": TRACK_R2_SCRATCH,
        "meta": {"family": "tabular_dl", "citation": "Gorishniy et al. (ICLR 2025)"},
    },
    "RealMLP_Pooled": {
        "regime": "R2_static",
        "track": TRACK_R2_SCRATCH,
        "meta": {"family": "tabular_dl", "citation": "Holzmuller et al. (NeurIPS 2024)"},
    },
    "MiRNN_Masked": {
        "regime": "R2_static",
        "track": TRACK_R2_SCRATCH,
        "meta": {"family": "sciml_rnn", "physics_dilution": True},
    },
    "NSM_UDE_Pulse": {
        "regime": "R2_static",
        "track": TRACK_R2_SCRATCH,
        "meta": {"family": "sciml_ude", "citation": "Thompson et al. (PNAS 2026)", "physics_dilution": True},
    },
    "Chronos2_ShortSeq_Control": {
        "regime": "R2_static",
        "track": TRACK_FOUNDATION,
        "meta": {"family": "tsfm", "backend": "amazon/chronos-2", "diagnostic_control": True},
    },
}


def _pkg_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GPU external baselines for microcosm algae datasets (model_selection ONLY)."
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
        help="Execution tier: smoke (fast sanity check on 1 ep/dataset), standard/full (complete suite).",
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
        help="Subset of GPU methods to run (space or comma separated).",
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
        "--max-epochs",
        type=int,
        default=None,
        help="Optional override for neural/SciML max epochs (default: 40 in smoke; 160 for TabDL & 350 for SciML in standard/full).",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="Number of community-grouped CV folds (default: 2 in smoke, 5 in standard/full).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Preferred compute device (default: auto -> CUDA -> MPS -> CPU).",
    )
    parser.add_argument(
        "--force-gpu-sciml",
        action="store_true",
        help="Force MiRNN_Masked and NSM_UDE_Pulse onto --device even for tiny well tensors (<= 64 wells).",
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
        help="List available GPU methods and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_methods:
        for m in DEFAULT_GPU_METHODS:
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

    if args.methods is not None:
        methods = _parse_csv_or_list(args.methods)
    elif args.mode == "smoke":
        methods = list(SMOKE_GPU_METHODS)
    else:
        methods = list(DEFAULT_GPU_METHODS)

    unknown = [m for m in methods if m not in METHOD_SPECS]
    if unknown:
        print(f"ERROR: unknown method(s): {unknown}. Available: {list(DEFAULT_GPU_METHODS)}", file=sys.stderr)
        return 2

    n_folds = int(args.n_folds) if args.n_folds is not None else (2 if args.mode == "smoke" else 5)
    tabdl_epochs = int(args.max_epochs) if args.max_epochs is not None else (40 if args.mode == "smoke" else 160)
    sciml_epochs = int(args.max_epochs) if args.max_epochs is not None else (40 if args.mode == "smoke" else 350)
    sciml_patience = 20 if args.mode == "smoke" else 45
    tabicl_n_est = 4 if args.mode == "smoke" else 8
    explicit_tasks = _parse_csv_or_list(args.tasks) if args.tasks else None
    seeds = _parse_seeds(args.seed, args.seeds)

    device = resolve_torch_device(args.device)
    hw = detect_hardware(device)
    print(
        f"[microcosm_gpu] protocol={protocol} | mode={args.mode} | Device={device} | Hardware={hw['label']} | "
        f"datasets={datasets} | methods={len(methods)} | n_folds={n_folds} | "
        f"tabdl_epochs={tabdl_epochs} | sciml_epochs={sciml_epochs} (patience={sciml_patience}) | "
        f"seeds={seeds} | results_dir={results_dir}",
        flush=True,
    )

    tabicl_ok = _pkg_available("tabicl")
    tabpfn_v2_ok, tabpfn_v2_reason = (
        probe_tabpfn_v2_availability(device) if "TabPFNv2_Pooled" in methods else (False, "not requested")
    )
    tabpfn_ok, tabpfn_reason = (
        probe_tabpfn_availability(device) if "TabPFN25_Pooled" in methods else (False, "not requested")
    )
    realmlp_ok, realmlp_reason = (
        probe_pytabkit_model("RealMLP_TD_Regressor", device) if "RealMLP_Pooled" in methods else (False, "not requested")
    )
    tabm_ptk_ok = probe_pytabkit_model("TabM_D_Regressor", device)[0] if "TabM_Pooled" in methods else False
    torch_ok = _has_torch()
    chronos_ok = _pkg_available("chronos")

    def _preflight(method: str) -> tuple[bool, str, dict[str, Any]]:
        if method in ("TabICLv2_Pooled", "TabICLv2_Online"):
            if not tabicl_ok:
                return False, "Optional package 'tabicl' is not installed.", {"missing_package": "tabicl"}
            return True, "ok", {"n_estimators": tabicl_n_est}
        if method == "TabPFNv2_Pooled":
            if not tabpfn_v2_ok:
                return False, tabpfn_v2_reason, {"missing_package": "tabpfn"}
            return True, "ok", {}
        if method == "TabPFN25_Pooled":
            if not tabpfn_ok:
                return False, tabpfn_reason, {"gated_or_unavailable": True}
            return True, "ok", {}
        if method == "TabM_Pooled":
            if not torch_ok:
                return False, "PyTorch is not installed.", {"missing_package": "torch"}
            return True, "ok", {"pytabkit_present": tabm_ptk_ok, "n_folds": n_folds, "max_epochs": tabdl_epochs}
        if method == "RealMLP_Pooled":
            if not realmlp_ok:
                return False, realmlp_reason, {"missing_package": "pytabkit"}
            return True, "ok", {"n_folds": n_folds, "max_epochs": tabdl_epochs}
        if method in ("MiRNN_Masked", "NSM_UDE_Pulse"):
            if not torch_ok:
                return False, "PyTorch is not installed.", {"missing_package": "torch"}
            return True, "ok", {
                "n_folds": n_folds,
                "max_epochs": sciml_epochs,
                "patience": sciml_patience,
                "force_gpu_sciml": args.force_gpu_sciml,
            }
        if method == "Chronos2_ShortSeq_Control":
            if not (torch_ok and chronos_ok):
                return (
                    False,
                    "Requires both 'torch' and 'chronos-forecasting>=2.2' ('chronos' module).",
                    {"missing_package": "chronos-forecasting"},
                )
            return True, "ok", {"autocast_dtype": select_autocast_dtype(device)}
        return False, f"Unknown method {method}", {}

    def _make_builder(method: str):
        if method == "TabICLv2_Pooled":
            return lambda spec, seed=42: TabICLv2PooledPredictor(
                spec, device=device, seed=int(seed), n_estimators=tabicl_n_est
            )
        if method == "TabPFNv2_Pooled":
            return lambda spec, seed=42: TabPFNv2PooledPredictor(spec, device=device, seed=int(seed))
        if method == "TabPFN25_Pooled":
            return lambda spec, seed=42: TabPFN25PooledPredictor(spec, device=device, seed=int(seed))
        if method == "TabICLv2_Online":
            return lambda spec, seed=42: TabICLv2OnlinePredictor(
                spec, device=device, seed=int(seed), n_estimators=tabicl_n_est
            )
        if method == "TabM_Pooled":
            return lambda spec, seed=42: TabMPooledPredictor(
                spec, device=device, seed=int(seed), n_folds=n_folds, max_epochs=tabdl_epochs
            )
        if method == "RealMLP_Pooled":
            return lambda spec, seed=42: RealMLPPooledPredictor(
                spec, device=device, seed=int(seed), n_folds=n_folds, max_epochs=tabdl_epochs
            )
        if method == "MiRNN_Masked":
            return lambda spec, seed=42: MiRNNMaskedPredictor(
                spec,
                device=device,
                seed=int(seed),
                n_folds=n_folds,
                max_epochs=sciml_epochs,
                patience=sciml_patience,
                hidden_dim=20,
                force_gpu_sciml=args.force_gpu_sciml,
            )
        if method == "NSM_UDE_Pulse":
            return lambda spec, seed=42: NSMUDEPulsePredictor(
                spec,
                device=device,
                seed=int(seed),
                n_folds=n_folds,
                max_epochs=sciml_epochs,
                patience=sciml_patience,
                force_gpu_sciml=args.force_gpu_sciml,
            )
        if method == "Chronos2_ShortSeq_Control":
            return lambda spec, seed=42: Chronos2ShortSeqControlPredictor(spec, device=device)
        raise KeyError(method)

    had_error = False
    for dataset in datasets:
        ds_tasks: Sequence[str] | None = explicit_tasks
        if ds_tasks is None and args.mode == "smoke":
            ds_tasks = [dataset_tasks(dataset, "train")[0]]
        print(
            f"\n=== Dataset: {dataset} (stage=model_selection, device={device}, "
            f"tasks={len(ds_tasks) if ds_tasks else 'all'}) ===",
            flush=True,
        )
        for method in methods:
            spec_entry = METHOD_SPECS[method]
            regime = spec_entry["regime"]
            track = spec_entry["track"]
            ok, reason, pre_meta = _preflight(method)
            meta = {
                "suite_script": "microcosm_gpu.py",
                "mode": args.mode,
                "torch_device": device,
                **dict(spec_entry.get("meta") or {}),
                **pre_meta,
            }
            if not ok:
                record_skipped_method(
                    dataset,
                    method=method,
                    regime=regime,
                    track=track,
                    reason=reason,
                    hardware=hw,
                    results_dir=results_dir,
                    protocol=protocol,
                    extra_meta=meta,
                )
                print(f"  [SKIP] {method:26s} ({regime:9s}, {track}) -> {reason}", flush=True)
                continue

            payload = evaluate_dataset(
                dataset,
                _make_builder(method),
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
                extra_meta=meta,
            )
            clear_accelerator_cache()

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
                f"  [{st.upper():4s}] {method:26s} ({regime:9s}) | "
                f"train={tr_s} holdout={ho_s} all={al_s}{probe_tag} | cov_min={cov:.3f} | {sec:.2f}s",
                flush=True,
            )
            if st != "ok" and payload.get("error"):
                print(f"         error: {str(payload['error'])[:300]}", flush=True)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
