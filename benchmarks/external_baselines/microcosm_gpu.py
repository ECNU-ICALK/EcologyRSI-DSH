#!/usr/bin/env python3
"""GPU external baseline suite for Microcosm algae datasets (B1 & B2).

Strictly evaluates ONLY on ``stage == "model_selection"`` via
``benchmarks.external_baselines.core`` (never touches ``validation`` or
``final_test``).

Model families covered:
1. Tabular Foundation Models (R2_static, pooled direct target + native NaN):
   - ``TabICLv2_Pooled`` (``tabicl``, BSD-3-Clause)
   - ``TabPFN25_Pooled`` (``tabpfn``, handles HF gated checkpoint gracefully)
2. Modern Tabular Deep Learning (R2_static, pooled direct target):
   - ``TabM_Pooled`` (``pytabkit`` TabM or faithful PyTorch BatchEnsemble MLP fallback)
   - ``RealMLP_Pooled`` (``pytabkit``, graceful skip if unavailable)
3. Microbial Sequence & Continuous-Time SciML (R2_static, per-well 12-day trajectories):
   - ``MiRNN_Masked`` (zero-gated microbial RNN with Day 8 NaN mask + dt)
   - ``NSM_UDE_Pulse`` (piecewise physical-constrained Neural Species Mediator / UDE
     with continuous integration Days 1-6, explicit Day 6->7 25x dilution jump,
     and continuous Days 7-12 integration skipping Day 8 NaN observations)
4. Diagnostic TSFM Control (R2_static, testing MicroCastBench short-trajectory finding):
   - ``Chronos2_ShortSeq_Control`` (12-day per-well causal prefix with known future
     dilution covariates; zero cross-well leakage)
"""

from __future__ import annotations

import argparse
import gc
import inspect
import math
import os
import random
import sys
import warnings
from collections.abc import Sequence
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
    DEFAULT_RESULTS_DIR,
    MICROCOSM_DATASETS,
    CausalBatch,
    detect_hardware,
    evaluate_dataset,
    record_skipped_method,
)
from benchmarks.external_baselines.microcosm_cpu import (
    TARGET_BOUNDS,
    build_pooled_test_arrays,
    build_pooled_train_arrays,
    default_persistence_matrix,
    detect_varying_env_cols,
    df_day_steps,
    enforce_zero_gating_batch,
    inoc_col_for,
    pooled_feature_names,
    safe_clip,
)

# ---------------------------------------------------------------------------
# Device & PyTorch utilities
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


def _clear_device_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _filter_init_kwargs(cls: Any, desired: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(cls.__init__)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(desired)
        return {k: v for k, v in desired.items() if k in params}
    except Exception:
        return dict(desired)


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


# ---------------------------------------------------------------------------
# 1. Tabular Foundation Models: TabICLv2 & TabPFN-2.5 (pooled direct + native NaN)
# ---------------------------------------------------------------------------


class TabICLv2PooledPredictor:
    """TabICLv2 (BSD-3-Clause) cross-species pooled direct predictor with native NaN."""

    def __init__(self, spec: dict[str, Any], *, device: str = "cuda", seed: int = 42) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = seed
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, Any] = {}

    def _make_model(self) -> Any:
        from tabicl import TabICLRegressor  # type: ignore[import-not-found]

        desired = {
            "device": self.device,
            "random_state": self.seed,
            "verbose": False,
        }
        kwargs = _filter_init_kwargs(TabICLRegressor, desired)
        try:
            return TabICLRegressor(**kwargs)
        except Exception:
            # Fallback to CPU if MPS/CUDA backend unsupported by installed tabicl version
            kwargs["device"] = "cpu"
            return TabICLRegressor(**_filter_init_kwargs(TabICLRegressor, kwargs))

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            model = self._make_model()
            model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
            self.models[h] = model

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
            y_hat = np.asarray(model.predict(x_te.astype(np.float32)), dtype=np.float64).reshape(-1)
            for k, (origin_i, sp_i) in enumerate(metas):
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
        _clear_device_cache()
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
        self.seed = seed
        self.vary_env: tuple[str, ...] = ()
        self.models: dict[int, Any] = {}
        if device == "mps":
            os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

    def _make_model(self) -> Any:
        from tabpfn import TabPFNRegressor  # type: ignore[import-not-found]

        desired = {"device": self.device, "random_state": self.seed}
        kwargs = _filter_init_kwargs(TabPFNRegressor, desired)
        try:
            return TabPFNRegressor(**kwargs)
        except Exception:
            kwargs["device"] = "cpu"
            return TabPFNRegressor(**_filter_init_kwargs(TabPFNRegressor, kwargs))

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = build_pooled_train_arrays(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=True, include_y_vec=True
        )
        for h in self.horizons:
            x_tr, y_dir, _ = train_tables[h]
            if x_tr.shape[0] < 8:
                continue
            model = self._make_model()
            model.fit(x_tr.astype(np.float32), y_dir.astype(np.float32))
            self.models[h] = model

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
            y_hat = np.asarray(model.predict(x_te.astype(np.float32)), dtype=np.float64).reshape(-1)
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 2. Modern Tabular Deep Learning: TabM & RealMLP (pooled direct target)
# ---------------------------------------------------------------------------


def _build_pytorch_tabm(in_features: int, k_ensemble: int = 16, hidden_dim: int = 128, n_blocks: int = 3) -> Any:
    """Faithful PyTorch TabM (Gorishniy et al., ICLR 2025): BatchEnsemble MLP with Fourier embeddings."""
    import torch
    import torch.nn as nn

    class PeriodicEmbedding(nn.Module):
        def __init__(self, d_in: int, n_freq: int = 8) -> None:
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
            # x: (B, K, D_in)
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
            # Returns (B, K) ensemble predictions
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


def _build_pooled_train_with_groups(
    fit_df: pd.DataFrame,
    targets: Sequence[str],
    horizons: Sequence[int],
    vary_env: Sequence[str],
    *,
    native_nan: bool = False,
    include_y_vec: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Same pooled training tables as ``build_pooled_train_arrays`` plus community-pair group IDs.

    Consecutive wells in ``fit_df`` pair the two environmental treatments of the same
    community (``slot 2k, 2k+1``), so ``group_id = well_id // 2`` keeps both replicates
    of a community together inside the same CV fold (zero same-well/community leakage).
    """
    from benchmarks.external_baselines.microcosm_cpu import dilution_col_for

    steps = df_day_steps(fit_df)
    n = len(fit_df)
    n_sp = len(targets)

    # Assign contiguous well_id (0..W-1) strictly inside fit_df
    cd_arr = fit_df["culture_day"].to_numpy(dtype=np.float64)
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

    base_tables = build_pooled_train_arrays(
        fit_df, targets, horizons, vary_env, native_nan=native_nan, include_y_vec=include_y_vec
    )

    # Reconstruct exact per-row group_id aligned 1-to-1 with build_pooled_train_arrays
    y_mat = np.column_stack([fit_df[t].to_numpy(dtype=np.float64) for t in targets])
    inoc_mat = np.column_stack([fit_df[inoc_col_for(t)].to_numpy(dtype=np.float64) for t in targets])
    tot_arr = fit_df["log_total_density"].to_numpy(dtype=np.float64)
    rich_arr = fit_df["richness"].to_numpy(dtype=np.float64)
    env_mat = (
        np.column_stack([fit_df[c].to_numpy(dtype=np.float64) for c in vary_env])
        if vary_env
        else np.zeros((n, 0), dtype=np.float64)
    )
    dil_arrays = {h: fit_df[dilution_col_for(h)].to_numpy(dtype=np.float64) for h in horizons}

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for h in horizons:
        x_tr, y_dir, y_anc = base_tables[h]
        dil_arr = dil_arrays[h]
        grp_list: list[int] = []
        for i in range(n):
            cd = cd_arr[i]
            if not np.isfinite(cd) or cd < 2.0 or i + h >= n:
                continue
            cd_fut = cd_arr[i + h]
            if not np.isfinite(cd_fut) or (steps[i + h] - steps[i] != h) or (cd_fut - cd != float(h)):
                continue
            if not np.all(np.isfinite(y_mat[i])):
                continue
            if not (np.isfinite(tot_arr[i]) and np.isfinite(rich_arr[i]) and np.isfinite(dil_arr[i])):
                continue
            if vary_env and not np.all(np.isfinite(env_mat[i])):
                continue
            gid = int(max(row_well[i], 0) // 2)
            for s in range(n_sp):
                inoc_s = inoc_mat[i, s]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                if not np.isfinite(y_mat[i + h, s]):
                    continue
                grp_list.append(gid)
        groups = np.asarray(grp_list, dtype=np.int64)
        if groups.shape[0] != x_tr.shape[0]:
            # Defensive fallback: contiguous chronological blocks
            groups = np.arange(x_tr.shape[0], dtype=np.int64) // max(1, x_tr.shape[0] // 5)
        out[h] = (x_tr, y_dir, y_anc, groups)
    return out


def _make_group_val_folds(groups: np.ndarray, n_folds: int = 5) -> list[np.ndarray]:
    """Deterministic community/well-grouped validation index splits (disjoint groups per fold)."""
    unique_g = np.unique(groups)
    k = min(n_folds, int(unique_g.size))
    if k < 2:
        return []
    g_to_fold = {int(g): idx % k for idx, g in enumerate(unique_g)}
    fold_ids = np.array([g_to_fold[int(g)] for g in groups], dtype=np.int64)
    folds = [np.flatnonzero(fold_ids == f) for f in range(k)]
    return [f for f in folds if f.size > 0 and f.size < groups.size]


def _fit_pytorch_tabm_single(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    device: str,
    seed: int = 42,
    epochs: int = 220,
    val_idx: np.ndarray | None = None,
) -> tuple[StandardScaler, float, float, Any]:
    import torch
    import torch.nn as nn

    _seed_everything(seed)
    n = x_tr.shape[0]
    if val_idx is not None and 0 < val_idx.size < n - 16:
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    x_t = torch.tensor(z_train, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y_train, dtype=torch.float32, device=dev)
    x_v = torch.tensor(z_val, dtype=torch.float32, device=dev) if z_val is not None else None
    y_v = torch.tensor(y_val, dtype=torch.float32, device=dev) if y_val is not None else None

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    batch_size = min(64, max(16, len(z_train) // 4))

    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(x_t.shape[0], device=dev)
        for start in range(0, x_t.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            pred_k = net(x_t[idx])  # (B, K)
            target_k = y_t[idx].unsqueeze(1).expand_as(pred_k)
            loss = 0.5 * loss_fn(pred_k, target_k) + 0.5 * nn.functional.mse_loss(pred_k, target_k)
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
        net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    net.eval()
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
    """TabM (ICLR 2025) cross-species pooled direct predictor with well-grouped CV bagging.

    Uses well-community-grouped 5-fold CV early stopping so correlated days from
    the same well/community never leak across train and early-stopping validation.
    Prefers ``pytabkit.TabM_D_Regressor`` (with explicit ``val_idxs``), falling
    back cleanly to faithful native PyTorch well-grouped BatchEnsemble TabM if
    pytabkit is unavailable, and records exact ``backend_used`` into ``runtime_meta``.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 5,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = seed
        self.n_folds = n_folds
        self.runtime_meta = runtime_meta if runtime_meta is not None else {}
        self.vary_env: tuple[str, ...] = ()
        self.backend_used: str = "uninitialized"
        self.models: dict[int, tuple[str, list[Any]]] = {}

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
        base_desired = {
            "device": self.device,
            "verbosity": 0,
            "n_epochs": 200,
            "batch_size": 64,
            "val_metric_name": "rmse",
            "arch_type": "tabm-mini",
        }
        if accepts_val_idxs and folds:
            fold_models: list[Any] = []
            for f_idx, val_idx in enumerate(folds):
                kw = _filter_init_kwargs(
                    TabM_D_Regressor,
                    {**base_desired, "n_cv": 1, "random_state": self.seed + 31 * f_idx + h},
                )
                model = TabM_D_Regressor(**kw)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(x32, y32, val_idxs=val_idx)
                fold_models.append(model)
            self.backend_used = f"pytabkit_TabM_D_groupcv{len(folds)}"
            return ("pytabkit_bag", fold_models)

        # Fallback if pytabkit version does not expose val_idxs: built-in n_cv=5 bagging
        k = max(2, len(folds)) if folds else self.n_folds
        kw = _filter_init_kwargs(
            TabM_D_Regressor,
            {**base_desired, "n_cv": k, "random_state": self.seed + h},
        )
        model = TabM_D_Regressor(**kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x32, y32)
        self.backend_used = f"pytabkit_TabM_D_ncv{k}"
        return ("pytabkit_bag", [model])

    def fit(self, fit_df: pd.DataFrame) -> None:
        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = _build_pooled_train_with_groups(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True
        )
        can_pytabkit, _ = probe_pytabkit_model("TabM_D_Regressor", self.device)
        for h in self.horizons:
            x_tr, y_dir, _, groups = train_tables[h]
            if x_tr.shape[0] < 10:
                continue
            folds = _make_group_val_folds(groups, n_folds=self.n_folds)
            fitted = None
            if can_pytabkit:
                try:
                    fitted = self._fit_pytabkit_groupcv(x_tr, y_dir, folds, h)
                except Exception as exc:
                    print(f"    [WARN] pytabkit TabM_D_Regressor failed ({type(exc).__name__}: {exc}); using PyTorch TabM.", flush=True)
                    can_pytabkit = False
                    fitted = None
            if fitted is None:
                use_folds = folds if folds else [None]
                pt_models = [
                    _fit_pytorch_tabm_single(
                        x_tr, y_dir, device=self.device, seed=self.seed + 37 * fi + h, val_idx=v_idx
                    )
                    for fi, v_idx in enumerate(use_folds)
                ]
                self.backend_used = f"pytorch_tabm_batchensemble_groupcv{len(use_folds)}"
                fitted = ("pytorch_bag", pt_models)
            self.models[h] = fitted
        self.runtime_meta["backend"] = self.backend_used
        self.runtime_meta["backend_used"] = self.backend_used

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
                    net.eval()
                    with torch.no_grad():
                        pt = net(torch.tensor(z_te, dtype=torch.float32, device=dev)).mean(dim=1).cpu().numpy()
                    fold_preds.append(y_mean + y_std * pt.astype(np.float64))
                y_hat = np.mean(fold_preds, axis=0)
            for k, (origin_i, sp_i) in enumerate(metas):
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


class RealMLPPooledPredictor:
    """RealMLP (pytabkit) cross-species pooled direct predictor with well-grouped CV bagging."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 5,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = seed
        self.n_folds = n_folds
        self.runtime_meta = runtime_meta if runtime_meta is not None else {}
        self.vary_env: tuple[str, ...] = ()
        self.backend_used: str = "uninitialized"
        self.models: dict[int, list[Any]] = {}

    def fit(self, fit_df: pd.DataFrame) -> None:
        from pytabkit import RealMLP_TD_Regressor  # type: ignore[import-not-found]

        self.vary_env = detect_varying_env_cols(fit_df)
        train_tables = _build_pooled_train_with_groups(
            fit_df, self.targets, self.horizons, self.vary_env, native_nan=False, include_y_vec=True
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
            folds = _make_group_val_folds(groups, n_folds=self.n_folds)
            base_desired = {
                "device": self.device,
                "verbosity": 0,
                "val_metric_name": "rmse",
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

        self.runtime_meta["backend"] = self.backend_used
        self.runtime_meta["backend_used"] = self.backend_used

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
                preds[self.targets[sp_i]][origin_i, hi] = float(y_hat[k])
        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 3. Per-Well 12-Day Trajectory Extraction (Zero-Leakage for SciML / Sequence)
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

    # Fit-only standardization stats for varying env columns
    if n_env > 0:
        finite_rows = np.all(np.isfinite(env_mat), axis=1)
        env_mean = np.mean(env_mat[finite_rows], axis=0) if finite_rows.any() else np.zeros(n_env)
        env_std = np.std(env_mat[finite_rows], axis=0) if finite_rows.any() else np.ones(n_env)
        env_std = np.where(env_std > 1e-8, env_std, 1.0)
    else:
        env_mean = np.zeros(0, dtype=np.float64)
        env_std = np.ones(0, dtype=np.float64)

    # Segment contiguous well runs (separated by 3-day NaN barriers)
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

    # Walk backward strictly within the same well (step diff == 1 and culture_day diff == 1)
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


# ---------------------------------------------------------------------------
# 4. MiRNN_Masked: Zero-Gated Missingness-Aware Microbial RNN
# ---------------------------------------------------------------------------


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


def _well_community_folds(n_wells: int, max_folds: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split wells into community-pair-grouped CV folds (both env replicates stay in same fold)."""
    pair_ids = np.arange(n_wells, dtype=np.int64) // 2
    unique_pairs = np.unique(pair_ids)
    k = min(max_folds, int(unique_pairs.size))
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


def _build_mirnn_module(n_sp: int, n_env: int, hidden_dim: int = 20, y_scale: float = 1.0) -> Any:
    import torch
    import torch.nn as nn

    # Step input: y_scaled(S) + obs_mask(1) + dt(1) + inoc(S) + active(S) + env(E) + rich(1) + protocol(4)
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
            # Species-specific learnable baseline dilution shift initialized near -1.40 (25x)
            self.dil_shift = nn.Parameter(torch.full((n_sp,), -1.35))

        def step_protocol_tensor(self, day_t: torch.Tensor) -> torch.Tensor:
            # day_t: (B, 1) float32 1-based culture day
            d_norm = day_t / 12.0
            post_d = (day_t >= 6.5).to(day_t.dtype)
            dil_next = (torch.abs(day_t - 6.0) < 0.25).to(day_t.dtype)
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
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = y_in.shape[0]
            if isinstance(day_1based, int):
                day_t = torch.full((bsz, 1), float(day_1based), dtype=y_in.dtype, device=y_in.device)
            else:
                day_t = day_1based
            proto = self.step_protocol_tensor(day_t)
            y_norm = y_in / self.y_scale
            gru_in = torch.cat(
                [y_norm, obs_flag, dt_obs / 3.0, inoc, active, env, rich / float(max(self.n_sp, 1)), proto],
                dim=-1,
            )
            h_next = self.gru(gru_in, h)
            head_in = torch.cat([h_next, y_norm, env, proto], dim=-1)
            delta = self.delta_head(head_in)
            is_day6 = (torch.abs(day_t - 6.0) < 0.25).to(y_in.dtype)
            delta = delta + is_day6 * self.dil_shift.unsqueeze(0)
            y_next = torch.clamp(y_in + delta, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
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
            inoc: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
            start_day_1based: int | torch.Tensor,
            max_h: int,
        ) -> list[torch.Tensor]:
            # First assimilate current observation at start_day_1based, then roll open-loop
            bsz = y_cur.shape[0]
            if isinstance(start_day_1based, int):
                day0_t = torch.full((bsz, 1), float(start_day_1based), dtype=y_cur.dtype, device=y_cur.device)
            else:
                day0_t = start_day_1based
            preds: list[torch.Tensor] = []
            h_roll = h
            y_roll = y_cur
            dt_roll = dt_obs
            for step in range(max_h):
                cur_d = day0_t + float(step)
                obs_f = torch.ones_like(dt_roll) if step == 0 else torch.zeros_like(dt_roll)
                dt_use = torch.zeros_like(dt_roll) if step == 0 else dt_roll
                h_roll, y_roll = self.forward_step(h_roll, y_roll, obs_f, dt_use, inoc, active, env, rich, cur_d)
                preds.append(y_roll)
                dt_roll = dt_use + 1.0
            return preds

    return MiRNNCellModel()


class MiRNNMaskedPredictor:
    """Zero-gated microbial RNN with community-grouped K-fold early stopping & Day 8 NaN masks."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 4,
        hidden_dim: int = 20,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = seed
        self.n_folds = n_folds
        self.hidden_dim = hidden_dim
        self.runtime_meta = runtime_meta if runtime_meta is not None else {}
        self.vary_env: tuple[str, ...] = ()
        self.env_mean: np.ndarray = np.zeros(0)
        self.env_std: np.ndarray = np.ones(0)
        self.models: list[Any] = []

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
        *,
        include_tf_1step: bool,
    ) -> Any:
        import torch
        import torch.nn as nn

        dev = y_b.device
        bsz = y_b.shape[0]
        h = net.initial_hidden(inoc_b, act_b, env_b, rich_b)
        y_prev_hat = y_b[:, 0, :] * act_b
        dt_since = torch.zeros((bsz, 1), dtype=torch.float32, device=dev)

        loss_sum = torch.tensor(0.0, device=dev)
        weight_sum = torch.tensor(0.0, device=dev)
        roll_h_list, roll_y_list, roll_dt_list = [], [], []

        for d_idx in range(11):
            day_num = d_idx + 1
            m_cur = obs_b[:, d_idx : d_idx + 1]
            y_in = torch.where(m_cur > 0.5, y_b[:, d_idx, :], y_prev_hat) * act_b
            dt_in = torch.where(m_cur > 0.5, torch.zeros_like(dt_since), dt_since)
            if 2 <= day_num <= 9:
                roll_h_list.append(h)
                roll_y_list.append(y_in)
                roll_dt_list.append(dt_in)
            h, y_next_hat = net.forward_step(h, y_in, m_cur, dt_in, inoc_b, act_b, env_b, rich_b, day_num)
            if include_tf_1step:
                m_next = obs_b[:, d_idx + 1 : d_idx + 2] * act_b
                err1 = y_next_hat - y_b[:, d_idx + 1, :]
                loss_sum = loss_sum + 0.5 * ((err1 ** 2) * m_next).sum()
                weight_sum = weight_sum + 0.5 * m_next.sum()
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
            inoc_rep,
            act_rep,
            env_rep,
            rich_rep,
            day0_rep,
            max_h,
        )
        for h_step in self.horizons:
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
            sq = 0.6 * (err ** 2) + 0.4 * nn.functional.smooth_l1_loss(pred_h, tgt_h, beta=0.5, reduction="none")
            loss_sum = loss_sum + (sq * mask_h).sum()
            weight_sum = weight_sum + mask_h.sum()

        return loss_sum / torch.clamp(weight_sum, min=1.0)

    def fit(self, fit_df: pd.DataFrame) -> None:
        import torch

        self.vary_env = detect_varying_env_cols(fit_df)
        wells, self.env_mean, self.env_std = extract_fit_wells(fit_df, self.targets, self.vary_env)
        if len(wells) < 3:
            return

        dev = torch.device(self.device)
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

        folds = _well_community_folds(len(wells), max_folds=self.n_folds)
        self.models = []
        best_epochs: list[int] = []

        for f_idx, (tr_idx, val_idx) in enumerate(folds):
            _seed_everything(self.seed + 101 * f_idx)
            tr_t = torch.tensor(tr_idx, dtype=torch.long, device=dev)
            val_t = torch.tensor(val_idx, dtype=torch.long, device=dev) if val_idx.size > 0 else None

            net = _build_mirnn_module(n_sp, n_env, hidden_dim=self.hidden_dim, y_scale=y_scale).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)

            best_val = float("inf")
            best_state = None
            best_ep = 0
            no_improve = 0

            for epoch in range(200):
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
                        if no_improve >= 30:
                            break

            if best_state is not None:
                net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            best_epochs.append(best_ep if best_ep > 0 else 200)
            net.eval()
            self.models.append(net)

        self.runtime_meta["hidden_dim"] = self.hidden_dim
        self.runtime_meta["n_folds"] = len(folds)
        self.runtime_meta["y_scale"] = round(y_scale, 4)
        self.runtime_meta["mean_best_epoch"] = round(float(np.mean(best_epochs)), 1)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        import torch

        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        if not self.models:
            return preds

        dev = torch.device(self.device)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        # Group strictly causal prefixes by d_cur for batched GPU inference (zero cross-origin leakage)
        groups: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
        for i in range(batch.n_origins):
            extracted = extract_causal_well_prefix(
                batch, i, self.targets, self.vary_env, self.env_mean, self.env_std
            )
            if extracted is None:
                continue
            y_pref, obs_pref, inoc_w, active, env_w, rich_w, d_cur = extracted
            groups.setdefault(d_cur, []).append((i, y_pref, obs_pref, inoc_w, active, env_w, rich_w))

        with torch.no_grad():
            for d_cur, items in groups.items():
                n_g = len(items)
                y_t = torch.tensor(np.stack([it[1] for it in items]), dtype=torch.float32, device=dev)
                obs_t = torch.tensor(np.stack([it[2] for it in items]), dtype=torch.float32, device=dev)
                inoc_t = torch.tensor(np.stack([it[3] for it in items]), dtype=torch.float32, device=dev)
                act_t = torch.tensor(np.stack([it[4] for it in items]), dtype=torch.float32, device=dev)
                env_t = torch.tensor(np.stack([it[5] for it in items]), dtype=torch.float32, device=dev)
                rich_t = torch.tensor([[it[6]] for it in items], dtype=torch.float32, device=dev)

                acc = np.zeros((n_g, len(self.targets), len(self.horizons)), dtype=np.float64)
                for net in self.models:
                    h = net.initial_hidden(inoc_t, act_t, env_t, rich_t)
                    y_hat_prev = y_t[:, 0, :] * act_t
                    dt_since = torch.zeros((n_g, 1), dtype=torch.float32, device=dev)

                    for d_idx in range(d_cur - 1):
                        m_c = obs_t[:, d_idx : d_idx + 1]
                        y_in = torch.where(m_c > 0.5, y_t[:, d_idx, :], y_hat_prev) * act_t
                        dt_in = torch.where(m_c > 0.5, torch.zeros_like(dt_since), dt_since)
                        h, y_hat_prev = net.forward_step(
                            h, y_in, m_c, dt_in, inoc_t, act_t, env_t, rich_t, d_idx + 1
                        )
                        dt_since = torch.where(m_c > 0.5, torch.ones_like(dt_since), dt_since + 1.0)

                    y_now = torch.where(obs_t[:, d_cur - 1 : d_cur] > 0.5, y_t[:, d_cur - 1, :], y_hat_prev) * act_t
                    roll_out = net.rollout_from_state(
                        h, y_now, torch.zeros_like(dt_since), inoc_t, act_t, env_t, rich_t, d_cur, max_h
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
# 5. NSM_UDE_Pulse: Piecewise Physical-Constrained Neural Species Mediator / UDE
# ---------------------------------------------------------------------------


def _build_nsm_ude_module(n_sp: int, n_env: int, n_med: int = 4, y_scale: float = 1.0) -> Any:
    """Piecewise physical-constrained Neural Species Mediator / UDE (Thompson et al., PNAS 2026).

    - Continuous RK4 ODE integration on Days 1..6 and Days 7..12.
    - Explicit multiplicative/additive pulse dilution jump at Day 6 -> Day 6+
      followed by 24h continuous post-transfer regrowth to Day 7.
    - Structural inoculation zero gating on all species derivatives and jumps.
    - Naturally skips Day 8 NaN observations by integrating continuously across gaps.
    - Compact regularized residual (width 24, Dropout 0.15, capped 0.8*tanh) with
      fit-only input scaling so the mechanistic gLV+pulse prior dominates on small wells.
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

            # Causal encoder mapping scaled current state + recent growth + env -> initial latent mediator m(t)
            self.med_encoder = nn.Sequential(
                nn.Linear(2 * n_sp + n_env + 3, 24),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(24, n_med),
                nn.Tanh(),
            )
            # Fresh medium mediator state (used at Day 6->7 dilution reset)
            self.med_fresh = nn.Sequential(
                nn.Linear(n_env + 1, 16),
                nn.SiLU(),
                nn.Linear(16, n_med),
                nn.Tanh(),
            )
            self.med_reset_logit = nn.Parameter(torch.zeros(n_med))

            # Mechanistic gLV-like growth & interaction parameters in log-density space
            self.r0 = nn.Parameter(torch.full((n_sp,), 0.25))
            self.w_env = nn.Linear(max(n_env, 1), n_sp, bias=False)
            self.w_med = nn.Linear(n_med, n_sp, bias=False)
            self.k_self_raw = nn.Parameter(torch.full((n_sp,), -1.5))
            self.a_comp = nn.Parameter(torch.zeros(n_sp, n_sp))
            self.register_buffer("off_diag", 1.0 - torch.eye(n_sp))

            # Compact bounded neural UDE residual vector field (0.8*tanh keeps gLV prior dominant)
            self.f_neural_y = nn.Sequential(
                nn.Linear(n_sp + n_med + n_env + 3, 24),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(24, 24),
                nn.SiLU(),
                nn.Linear(24, n_sp),
            )
            self.g_med = nn.Sequential(
                nn.Linear(n_sp + n_med + n_env + 2, 20),
                nn.SiLU(),
                nn.Linear(20, n_med),
            )
            self.med_decay_raw = nn.Parameter(torch.full((n_med,), -1.0))

            # Explicit Day 6->7 25x dilution jump: y(6+) = active * clamp(alpha * y(6-) - delta + h_jump)
            self.dil_alpha = nn.Parameter(torch.ones(n_sp))
            self.dil_delta_raw = nn.Parameter(torch.full((n_sp,), 1.1))  # softplus(1.1) ~= 1.39
            self.dil_jump_net = nn.Sequential(
                nn.Linear(n_sp + n_env + n_sp, 16),
                nn.SiLU(),
                nn.Linear(16, n_sp),
            )

        def encode_mediator(
            self,
            y0: torch.Tensor,
            dy1: torch.Tensor,
            env: torch.Tensor,
            day_t: torch.Tensor,
            rich: torch.Tensor,
        ) -> torch.Tensor:
            post_d = (day_t >= 6.5).to(y0.dtype)
            proto = torch.cat([day_t / 12.0, post_d], dim=-1)
            inp = torch.cat([y0 / self.y_scale, dy1 / self.y_scale, env, proto, rich / float(max(self.n_sp, 1))], dim=-1)
            return self.med_encoder(inp)

        def ode_rhs(
            self,
            y: torch.Tensor,
            m: torch.Tensor,
            active: torch.Tensor,
            env: torch.Tensor,
            t_day_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bsz = y.shape[0]
            post_d = (t_day_t >= 6.5).to(y.dtype)
            t_feats = torch.cat([t_day_t / 12.0, post_d], dim=-1)

            env_in = env if env.shape[1] > 0 else torch.zeros((bsz, 1), dtype=y.dtype, device=y.device)
            k_self = F.softplus(self.k_self_raw)
            a_off = self.a_comp * self.off_diag
            dy_mech = (
                self.r0.unsqueeze(0)
                + self.w_env(env_in)
                + self.w_med(m)
                - k_self.unsqueeze(0) * y
                - (y @ a_off.T)
            )
            ln10 = math.log(10.0)
            masked_y_ln = torch.where(active > 0.5, torch.clamp(y, 0.0, 8.0) * ln10, torch.full_like(y, -30.0))
            tot_log = torch.clamp(torch.logsumexp(masked_y_ln, dim=-1, keepdim=True) / ln10, min=0.0)
            y_norm = y / self.y_scale
            nn_in = torch.cat([y_norm, m, env, t_feats, tot_log / self.y_scale], dim=-1)
            dy_nn = 0.8 * torch.tanh(self.f_neural_y(nn_in))
            dy = active * (dy_mech + dy_nn)

            m_in = torch.cat([y_norm, m, env, t_feats], dim=-1)
            dm = torch.tanh(self.g_med(m_in)) - F.softplus(self.med_decay_raw).unsqueeze(0) * m
            return dy, dm

        def apply_dilution_jump(
            self,
            y: torch.Tensor,
            m: torch.Tensor,
            active: torch.Tensor,
            inoc: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            delta = F.softplus(self.dil_delta_raw).unsqueeze(0)
            jump_corr = 0.4 * torch.tanh(self.dil_jump_net(torch.cat([y / self.y_scale, env, inoc], dim=-1)))
            y_plus = torch.clamp(self.dil_alpha.unsqueeze(0) * y - delta + jump_corr, TARGET_BOUNDS[0], TARGET_BOUNDS[1])
            y_plus = y_plus * active

            fresh_in = torch.cat([env, rich / float(max(self.n_sp, 1))], dim=-1)
            m_fresh = self.med_fresh(fresh_in)
            gate = torch.sigmoid(self.med_reset_logit).unsqueeze(0)
            m_plus = (1.0 - gate) * m + gate * m_fresh
            return y_plus, m_plus

        def integrate_one_day(
            self,
            y: torch.Tensor,
            m: torch.Tensor,
            active: torch.Tensor,
            inoc: torch.Tensor,
            env: torch.Tensor,
            rich: torch.Tensor,
            from_day_t: torch.Tensor,
            substeps: int = 2,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            is_dil = torch.abs(from_day_t - 6.0) < 0.25
            y_j, m_j = self.apply_dilution_jump(y, m, active, inoc, env, rich)
            y = torch.where(is_dil, y_j, y)
            m = torch.where(is_dil, m_j, m)
            dt = 1.0 / float(substeps)
            t0 = from_day_t + is_dil.to(from_day_t.dtype) * 0.5
            for s in range(substeps):
                ts = t0 + (s * dt)
                k1_y, k1_m = self.ode_rhs(y, m, active, env, ts)
                y2 = torch.clamp(y + 0.5 * dt * k1_y, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m2 = m + 0.5 * dt * k1_m
                k2_y, k2_m = self.ode_rhs(y2, m2, active, env, ts + 0.5 * dt)
                y3 = torch.clamp(y + 0.5 * dt * k2_y, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m3 = m + 0.5 * dt * k2_m
                k3_y, k3_m = self.ode_rhs(y3, m3, active, env, ts + 0.5 * dt)
                y4 = torch.clamp(y + dt * k3_y, TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m4 = m + dt * k3_m
                k4_y, k4_m = self.ode_rhs(y4, m4, active, env, ts + dt)
                y = torch.clamp(y + (dt / 6.0) * (k1_y + 2.0 * k2_y + 2.0 * k3_y + k4_y), TARGET_BOUNDS[0], TARGET_BOUNDS[1]) * active
                m = m + (dt / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)
            return y, m

    return NSMUDEPulseNet()


class NSMUDEPulsePredictor:
    """Piecewise physical-constrained NSM / UDE predictor with community-grouped K-fold early stopping."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        seed: int = 42,
        n_folds: int = 4,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.seed = seed
        self.n_folds = n_folds
        self.runtime_meta = runtime_meta if runtime_meta is not None else {}
        self.vary_env: tuple[str, ...] = ()
        self.env_mean: np.ndarray = np.zeros(0)
        self.env_std: np.ndarray = np.ones(0)
        self.models: list[Any] = []

    def _pack_origins(
        self,
        y_b: Any,
        obs_b: Any,
        inoc_b: Any,
        act_b: Any,
        env_b: Any,
        rich_b: Any,
        max_h: int,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, dict[int, Any], dict[int, Any]]:
        import torch

        dev = y_b.device
        n_w = y_b.shape[0]
        y0_list, dy1_list, day0_list = [], [], []
        y_tgt_by_step: dict[int, list[torch.Tensor]] = {s: [] for s in range(1, max_h + 1)}
        m_tgt_by_step: dict[int, list[torch.Tensor]] = {s: [] for s in range(1, max_h + 1)}

        for d_idx in range(1, 9):  # days 2..9
            day_num = d_idx + 1
            m_cur = obs_b[:, d_idx : d_idx + 1]
            m_prev = obs_b[:, d_idx - 1 : d_idx]
            m_prev2 = obs_b[:, d_idx - 2 : d_idx - 1] if d_idx >= 2 else torch.zeros_like(m_cur)

            y_cur = y_b[:, d_idx, :] * act_b
            dy_prev = y_b[:, d_idx, :] - y_b[:, d_idx - 1, :]
            dy_prev2 = 0.5 * (y_b[:, d_idx, :] - y_b[:, d_idx - 2, :]) if d_idx >= 2 else torch.zeros_like(y_cur)
            dy1 = torch.where(m_prev > 0.5, dy_prev, torch.where(m_prev2 > 0.5, dy_prev2, torch.zeros_like(y_cur)))
            dy1 = dy1 * act_b

            y0_list.append(y_cur)
            dy1_list.append(dy1)
            day0_list.append(torch.full((n_w, 1), float(day_num), dtype=torch.float32, device=dev))

            for step in range(1, max_h + 1):
                tgt_idx = d_idx + step
                if tgt_idx < 12:
                    y_tgt_by_step[step].append(y_b[:, tgt_idx, :])
                    m_tgt_by_step[step].append(m_cur * obs_b[:, tgt_idx : tgt_idx + 1] * act_b)
                else:
                    y_tgt_by_step[step].append(torch.zeros_like(y_cur))
                    m_tgt_by_step[step].append(torch.zeros_like(act_b))

        return (
            torch.cat(y0_list, dim=0),
            torch.cat(dy1_list, dim=0),
            torch.cat(day0_list, dim=0),
            inoc_b.repeat(8, 1),
            act_b.repeat(8, 1),
            env_b.repeat(8, 1),
            rich_b.repeat(8, 1),
            {s: torch.cat(y_tgt_by_step[s], dim=0) for s in range(1, max_h + 1)},
            {s: torch.cat(m_tgt_by_step[s], dim=0) for s in range(1, max_h + 1)},
        )

    def _rollout_loss(self, net: Any, packed: tuple[Any, ...], max_h: int) -> Any:
        import torch
        import torch.nn as nn

        y0_all, dy1_all, day0_all, inoc_all, act_all, env_all, rich_all, y_tgt_t, m_tgt_t = packed
        dev = y0_all.device
        loss_sum = torch.tensor(0.0, device=dev)
        weight_sum = torch.tensor(0.0, device=dev)

        m_state = net.encode_mediator(y0_all, dy1_all, env_all, day0_all, rich_all)
        y_state = y0_all
        for step in range(1, max_h + 1):
            y_state, m_state = net.integrate_one_day(
                y_state, m_state, act_all, inoc_all, env_all, rich_all, day0_all + float(step - 1), substeps=2
            )
            if step in self.horizons:
                mask = m_tgt_t[step]
                tgt = y_tgt_t[step]
                err = y_state - tgt
                sq = 0.6 * (err ** 2) + 0.4 * nn.functional.smooth_l1_loss(y_state, tgt, beta=0.5, reduction="none")
                loss_sum = loss_sum + (sq * mask).sum()
                weight_sum = weight_sum + mask.sum()
        return loss_sum / torch.clamp(weight_sum, min=1.0)

    def fit(self, fit_df: pd.DataFrame) -> None:
        import torch

        self.vary_env = detect_varying_env_cols(fit_df)
        wells, self.env_mean, self.env_std = extract_fit_wells(fit_df, self.targets, self.vary_env)
        if len(wells) < 3:
            return

        dev = torch.device(self.device)
        n_sp = len(self.targets)
        n_env = len(self.vary_env)
        max_h = max(self.horizons)
        y_scale = _fit_well_y_scale(wells)

        y_all = torch.tensor(np.stack([w.y for w in wells]), dtype=torch.float32, device=dev)
        obs_all = torch.tensor(np.stack([w.obs_mask for w in wells]), dtype=torch.float32, device=dev)
        inoc_all = torch.tensor(np.stack([w.inoc for w in wells]), dtype=torch.float32, device=dev)
        act_all = torch.tensor(np.stack([w.active_mask for w in wells]), dtype=torch.float32, device=dev)
        env_all = torch.tensor(np.stack([w.env for w in wells]), dtype=torch.float32, device=dev)
        rich_all = torch.tensor([[w.richness] for w in wells], dtype=torch.float32, device=dev)

        folds = _well_community_folds(len(wells), max_folds=self.n_folds)
        self.models = []
        best_epochs: list[int] = []

        for f_idx, (tr_idx, val_idx) in enumerate(folds):
            _seed_everything(self.seed + 211 * f_idx)
            tr_t = torch.tensor(tr_idx, dtype=torch.long, device=dev)
            packed_tr = self._pack_origins(
                y_all[tr_t], obs_all[tr_t], inoc_all[tr_t], act_all[tr_t], env_all[tr_t], rich_all[tr_t], max_h
            )
            packed_val = None
            if val_idx.size > 0:
                val_t = torch.tensor(val_idx, dtype=torch.long, device=dev)
                packed_val = self._pack_origins(
                    y_all[val_t], obs_all[val_t], inoc_all[val_t], act_all[val_t], env_all[val_t], rich_all[val_t], max_h
                )

            net = _build_nsm_ude_module(n_sp, n_env, n_med=4, y_scale=y_scale).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180)

            best_val = float("inf")
            best_state = None
            best_ep = 0
            no_improve = 0

            for epoch in range(180):
                net.train()
                loss = self._rollout_loss(net, packed_tr, max_h)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

                if packed_val is not None and (epoch + 1) % 5 == 0:
                    net.eval()
                    with torch.no_grad():
                        vloss = float(self._rollout_loss(net, packed_val, max_h).item())
                    if vloss < best_val - 1e-5:
                        best_val = vloss
                        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        best_ep = epoch + 1
                        no_improve = 0
                    else:
                        no_improve += 5
                        if no_improve >= 30:
                            break

            if best_state is not None:
                net.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            best_epochs.append(best_ep if best_ep > 0 else 180)
            net.eval()
            self.models.append(net)

        self.runtime_meta["n_folds"] = len(folds)
        self.runtime_meta["y_scale"] = round(y_scale, 4)
        self.runtime_meta["mean_best_epoch"] = round(float(np.mean(best_epochs)), 1)

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        import torch

        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        if not self.models:
            return preds

        dev = torch.device(self.device)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        # Extract strictly causal per-origin states and batch GPU integration (zero cross-origin ops)
        orig_idxs: list[int] = []
        y0_list, dy1_list, inoc_list, act_list, env_list, rich_list, day0_list = [], [], [], [], [], [], []
        for i in range(batch.n_origins):
            extracted = extract_causal_well_prefix(
                batch, i, self.targets, self.vary_env, self.env_mean, self.env_std
            )
            if extracted is None:
                continue
            y_pref, obs_pref, inoc_w, active, env_w, rich_w, d_cur = extracted
            y0 = y_pref[d_cur - 1]
            if d_cur >= 2 and obs_pref[d_cur - 2] > 0.5:
                dy1 = y0 - y_pref[d_cur - 2]
            elif d_cur >= 3 and obs_pref[d_cur - 3] > 0.5:
                dy1 = 0.5 * (y0 - y_pref[d_cur - 3])
            else:
                dy1 = np.zeros_like(y0)
            orig_idxs.append(i)
            y0_list.append(y0)
            dy1_list.append(dy1)
            inoc_list.append(inoc_w)
            act_list.append(active)
            env_list.append(env_w)
            rich_list.append([rich_w])
            day0_list.append([float(d_cur)])

        if not orig_idxs:
            return preds

        y_t = torch.tensor(np.stack(y0_list), dtype=torch.float32, device=dev)
        dy_t = torch.tensor(np.stack(dy1_list), dtype=torch.float32, device=dev)
        inoc_t = torch.tensor(np.stack(inoc_list), dtype=torch.float32, device=dev)
        act_t = torch.tensor(np.stack(act_list), dtype=torch.float32, device=dev)
        env_t = torch.tensor(np.stack(env_list), dtype=torch.float32, device=dev)
        rich_t = torch.tensor(rich_list, dtype=torch.float32, device=dev)
        day0_t = torch.tensor(day0_list, dtype=torch.float32, device=dev)

        acc = np.zeros((len(orig_idxs), len(self.targets), len(self.horizons)), dtype=np.float64)
        with torch.no_grad():
            for net in self.models:
                m_state = net.encode_mediator(y_t, dy_t, env_t, day0_t, rich_t)
                y_state = y_t * act_t
                for step in range(1, max_h + 1):
                    y_state, m_state = net.integrate_one_day(
                        y_state, m_state, act_t, inoc_t, env_t, rich_t, day0_t + float(step - 1), substeps=2
                    )
                    if step in h_to_idx:
                        acc[:, :, h_to_idx[step]] += y_state.cpu().numpy().astype(np.float64)

        acc /= float(len(self.models))
        for k, orig_i in enumerate(orig_idxs):
            for si, target in enumerate(self.targets):
                preds[target][orig_i, :] = acc[k, si, :]

        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# 6. Diagnostic TSFM Control: Chronos-2 Short-Sequence Control
# ---------------------------------------------------------------------------

_CHRONOS2_CACHE: dict[tuple[str, str], Any] = {}


def _load_chronos2_pipeline(device: str, model_id: str = "amazon/chronos-2") -> Any:
    key = (model_id, device)
    if key in _CHRONOS2_CACHE:
        return _CHRONOS2_CACHE[key]

    import torch
    from chronos import Chronos2Pipeline  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    kwargs: dict[str, Any] = {"device_map": device}
    # Support both dtype (newer transformers) and torch_dtype (older transformers)
    try:
        pipe = Chronos2Pipeline.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        pipe = Chronos2Pipeline.from_pretrained(model_id, torch_dtype=dtype, **kwargs)
    _CHRONOS2_CACHE[key] = pipe
    return pipe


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

    Each active (origin, species) receives ONLY its strictly causal within-well
    trajectory ``days 1..d_cur`` (length 2..9, never crossing the 3-day NaN well
    barriers) plus known future deterministic dilution/protocol covariates via
    Chronos-2's native dict-list ``predict_quantiles(..., cross_learning=False)``
    API (supporting ``d_cur == 2`` cleanly without ``predict_df``'s ``len >= 3``
    constraint) and a runtime 2-item batch-independence guard.
    """

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str = "cuda",
        model_id: str = "amazon/chronos-2",
        batch_size: int = 64,
        runtime_meta: dict[str, Any] | None = None,
    ) -> None:
        self.targets: tuple[str, ...] = tuple(spec["targets"])
        self.horizons: tuple[int, ...] = tuple(spec["horizons"])
        self.device = device
        self.model_id = model_id
        self.batch_size = batch_size
        self.runtime_meta = runtime_meta if runtime_meta is not None else {}
        self.vary_env: tuple[str, ...] = ()
        self.mode_used: str = "uninitialized"

    def fit(self, fit_df: pd.DataFrame) -> None:
        # Zero-shot foundation model; only inspect varying env columns from fit_df
        self.vary_env = detect_varying_env_cols(fit_df)
        _load_chronos2_pipeline(self.device, self.model_id)

    def _collect_well_items(
        self, batch: CausalBatch
    ) -> list[tuple[int, int, np.ndarray, int, dict[str, float]]]:
        """Collect strictly causal well prefixes for every active inoculated (origin, species)."""
        items: list[tuple[int, int, np.ndarray, int, dict[str, float]]] = []
        n_sp = len(self.targets)
        inoc_cols = [inoc_col_for(t) for t in self.targets]
        cols = list(self.targets) + inoc_cols + ["culture_day"] + list(self.vary_env)
        cd_pos = 2 * n_sp
        env_start = 2 * n_sp + 1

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
            for s in range(n_sp):
                inoc_s = sub[-1, n_sp + s]
                if not np.isfinite(inoc_s) or inoc_s <= 0.0:
                    continue
                # Preserve native NaN (e.g. B2 Day 8 failed capture) inside well prefix
                series = np.full(d_cur, np.nan, dtype=np.float32)
                for row in sub:
                    d = int(round(float(row[cd_pos])))
                    if 1 <= d <= d_cur and np.isfinite(row[s]):
                        series[d - 1] = float(np.clip(row[s], TARGET_BOUNDS[0], TARGET_BOUNDS[1]))
                items.append((i, s, series, d_cur, env_map))
        return items

    @staticmethod
    def _build_dict_input(
        series: np.ndarray, d_cur: int, env_map: dict[str, float], max_h: int
    ) -> dict[str, Any]:
        past_days = np.arange(1, d_cur + 1, dtype=np.float32)
        fut_days = np.arange(d_cur + 1, d_cur + max_h + 1, dtype=np.float32)
        past_cov: dict[str, np.ndarray] = {
            "culture_day": past_days,
            "post_dilution": (past_days >= 7.0).astype(np.float32),
            "dilution_next_1d": (past_days == 6.0).astype(np.float32),
            "days_since_dilution": np.maximum(0.0, past_days - 6.0).astype(np.float32),
        }
        fut_cov: dict[str, np.ndarray] = {
            "culture_day": fut_days,
            "post_dilution": (fut_days >= 7.0).astype(np.float32),
            "dilution_next_1d": (fut_days == 6.0).astype(np.float32),
            "days_since_dilution": np.maximum(0.0, fut_days - 6.0).astype(np.float32),
        }
        for col, val in env_map.items():
            past_cov[col] = np.full(d_cur, float(val), dtype=np.float32)
            fut_cov[col] = np.full(max_h, float(val), dtype=np.float32)
        return {
            "target": np.asarray(series, dtype=np.float32),
            "past_covariates": past_cov,
            "future_covariates": fut_cov,
        }

    @staticmethod
    def _extract_q50(q_tensor: Any, max_h: int) -> np.ndarray:
        arr = np.asarray(q_tensor.detach().cpu().float().numpy(), dtype=np.float64)
        if arr.ndim == 3:
            # Expected shape (num_variates=1, prediction_length=max_h, num_quantiles=1)
            arr = arr[0, :max_h, 0]
        elif arr.ndim == 2:
            arr = arr[0, :max_h] if arr.shape[1] >= max_h else arr[:max_h, 0]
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
        quantiles, _mean = pipe.predict_quantiles(
            inputs,
            prediction_length=max_h,
            quantile_levels=[0.5],
            **extra_kwargs,
        )
        return [self._extract_q50(q, max_h) for q in quantiles]

    def _verify_batch_independence(
        self,
        pipe: Any,
        sample_inputs: list[Any],
        max_h: int,
        extra_kwargs: dict[str, Any],
        tol: float = 1e-5,
    ) -> tuple[int, float]:
        """2-item adversarial batch-perturbation guard: force batch_size=1 if any coupling exists."""
        if len(sample_inputs) < 2:
            return self.batch_size, 0.0
        a, b = sample_inputs[0], sample_inputs[1]
        if isinstance(b, dict):
            b_pert = {
                "target": np.where(np.isfinite(b["target"]), b["target"] + 500.0, b["target"]).astype(np.float32),
                "past_covariates": {k: (v + 50.0).astype(np.float32) for k, v in b["past_covariates"].items()},
                "future_covariates": {k: (v + 50.0).astype(np.float32) for k, v in b["future_covariates"].items()},
            }
        else:
            import torch

            b_pert = torch.where(torch.isfinite(b), b + 500.0, b)

        p1 = self._run_predict_quantiles(pipe, [a, b], max_h, extra_kwargs)[0]
        p2 = self._run_predict_quantiles(pipe, [a, b_pert], max_h, extra_kwargs)[0]
        max_diff = float(np.nanmax(np.abs(p1 - p2))) if p1.size and p2.size else 0.0
        eff_bs = self.batch_size if max_diff <= tol else 1
        print(
            f"    [LEAKAGE-GUARD] Chronos2_ShortSeq_Control: max_diff={max_diff:.2e}, effective_batch_size={eff_bs}",
            flush=True,
        )
        return eff_bs, max_diff

    def _predict_dict_covariates(
        self,
        pipe: Any,
        items: list[tuple[int, int, np.ndarray, int, dict[str, float]]],
        max_h: int,
        extra_kwargs: dict[str, Any],
    ) -> dict[tuple[int, int], np.ndarray]:
        dict_inputs = [
            self._build_dict_input(series, d_cur, env_map, max_h)
            for (_orig_i, _sp_i, series, d_cur, env_map) in items
        ]
        eff_bs, max_diff = self._verify_batch_independence(pipe, dict_inputs[:2], max_h, extra_kwargs)
        self.runtime_meta["batch_independence_max_diff"] = max_diff
        self.runtime_meta["effective_batch_size"] = eff_bs

        out: dict[tuple[int, int], np.ndarray] = {}
        chunk = max(1, eff_bs)
        start = 0
        while start < len(items):
            sub_items = items[start : start + chunk]
            sub_in = dict_inputs[start : start + chunk]
            try:
                res_list = self._run_predict_quantiles(pipe, sub_in, max_h, extra_kwargs)
                for it, arr in zip(sub_items, res_list, strict=True):
                    if arr.size >= max_h:
                        out[(it[0], it[1])] = arr[:max_h]
                start += len(sub_items)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and chunk > 1:
                    chunk = max(1, chunk // 2)
                    _clear_device_cache()
                    continue
                raise
        return out

    def _predict_univar_fallback(
        self,
        pipe: Any,
        items: list[tuple[int, int, np.ndarray, int, dict[str, float]]],
        max_h: int,
        extra_kwargs: dict[str, Any],
    ) -> dict[tuple[int, int], np.ndarray]:
        import torch

        tensor_inputs = [torch.tensor(it[2], dtype=torch.float32) for it in items]
        eff_bs, max_diff = self._verify_batch_independence(pipe, tensor_inputs[:2], max_h, extra_kwargs)
        self.runtime_meta["batch_independence_max_diff"] = max_diff
        self.runtime_meta["effective_batch_size"] = eff_bs

        out: dict[tuple[int, int], np.ndarray] = {}
        chunk = max(1, eff_bs)
        start = 0
        while start < len(items):
            sub_items = items[start : start + chunk]
            sub_in = tensor_inputs[start : start + chunk]
            try:
                res_list = self._run_predict_quantiles(pipe, sub_in, max_h, extra_kwargs)
                for it, arr in zip(sub_items, res_list, strict=True):
                    if arr.size >= max_h:
                        out[(it[0], it[1])] = arr[:max_h]
                start += len(sub_items)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and chunk > 1:
                    chunk = max(1, chunk // 2)
                    _clear_device_cache()
                    continue
                raise
        return out

    def predict_causal(self, batch: CausalBatch) -> dict[str, np.ndarray]:
        preds = default_persistence_matrix(batch, self.targets, self.horizons)
        items = self._collect_well_items(batch)
        if not items:
            return preds

        pipe = _load_chronos2_pipeline(self.device, self.model_id)
        extra_kwargs = _disable_cross_learning_kwargs(pipe)
        self.runtime_meta["cross_learning_kwargs"] = dict(extra_kwargs)
        max_h = max(self.horizons)
        h_to_idx = {h: hi for hi, h in enumerate(self.horizons)}

        mapped: dict[tuple[int, int], np.ndarray] = {}
        try:
            mapped = self._predict_dict_covariates(pipe, items, max_h, extra_kwargs)
            self.mode_used = "chronos2_dict_covariates"
        except Exception as exc:
            print(
                f"    [WARN] Chronos2 dict-list covariates failed ({type(exc).__name__}: {exc}); "
                "falling back to univariate short-seq control.",
                flush=True,
            )
            mapped = self._predict_univar_fallback(pipe, items, max_h, extra_kwargs)
            self.mode_used = f"chronos2_univar_fallback:{type(exc).__name__}"

        self.runtime_meta["mode_used"] = self.mode_used
        for (orig_i, sp_i), arr in mapped.items():
            for h, hi in h_to_idx.items():
                val = arr[h - 1]
                if np.isfinite(val):
                    preds[self.targets[sp_i]][orig_i, hi] = float(val)

        return enforce_zero_gating_batch(preds, batch, self.targets)


# ---------------------------------------------------------------------------
# Registry & CLI
# ---------------------------------------------------------------------------


DEFAULT_GPU_METHODS: tuple[str, ...] = (
    "TabICLv2_Pooled",
    "TabPFN25_Pooled",
    "TabM_Pooled",
    "RealMLP_Pooled",
    "MiRNN_Masked",
    "NSM_UDE_Pulse",
    "Chronos2_ShortSeq_Control",
)


def _pkg_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GPU external baselines for microcosm_algae_b1_2026 and microcosm_algae_b2_2026 (model_selection ONLY)."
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
        default=list(DEFAULT_GPU_METHODS),
        choices=list(DEFAULT_GPU_METHODS),
        help="Subset of GPU methods to run (default: full GPU suite).",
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
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Preferred compute device (default: auto -> CUDA -> MPS -> CPU).",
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
        help="Base random seed.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = resolve_torch_device(args.device)
    hw = detect_hardware(device)
    print(f"[microcosm_gpu] Device={device} | Hardware: {hw['label']} | results_dir={args.results_dir}", flush=True)

    # Probe gated/optional packages once up front so skips are fast and transparent
    tabicl_ok = _pkg_available("tabicl")
    tabpfn_ok, tabpfn_reason = (
        probe_tabpfn_availability(device) if "TabPFN25_Pooled" in args.methods else (False, "not requested")
    )
    realmlp_ok, realmlp_reason = (
        probe_pytabkit_model("RealMLP_TD_Regressor", device)
        if "RealMLP_Pooled" in args.methods
        else (False, "not requested")
    )
    torch_ok = _has_torch()
    chronos_ok = _pkg_available("chronos")

    def _preflight(method: str) -> tuple[bool, str, dict[str, Any]]:
        if method == "TabICLv2_Pooled":
            if not tabicl_ok:
                return False, "Optional package 'tabicl' is not installed.", {"missing_package": "tabicl"}
            return True, "ok", {"backend": "tabicl.TabICLRegressor"}
        if method == "TabPFN25_Pooled":
            if not tabpfn_ok:
                return False, tabpfn_reason, {"gated_or_unavailable": True}
            return True, "ok", {"backend": "tabpfn.TabPFNRegressor"}
        if method == "TabM_Pooled":
            if not torch_ok:
                return False, "PyTorch is not installed.", {"missing_package": "torch"}
            has_ptk, _ = probe_pytabkit_model("TabM_D_Regressor", device)
            return True, "ok", {"backend": "pytabkit_TabM_D_groupcv" if has_ptk else "pytorch_tabm_groupcv", "pytabkit_present": has_ptk}
        if method == "RealMLP_Pooled":
            if not realmlp_ok:
                return False, realmlp_reason, {"missing_package": "pytabkit"}
            return True, "ok", {"backend": "pytabkit_RealMLP_TD_groupcv"}
        if method == "MiRNN_Masked":
            if not torch_ok:
                return False, "PyTorch is not installed.", {"missing_package": "torch"}
            return True, "ok", {"backend": "pytorch_mirnn_masked_groupcv4", "n_folds": 4}
        if method == "NSM_UDE_Pulse":
            if not torch_ok:
                return False, "PyTorch is not installed.", {"missing_package": "torch"}
            return True, "ok", {"backend": "pytorch_nsm_ude_rk4_pulse_groupcv4", "n_folds": 4}
        if method == "Chronos2_ShortSeq_Control":
            if not (torch_ok and chronos_ok):
                return (
                    False,
                    "Requires both 'torch' and 'chronos-forecasting>=2.2' ('chronos' module).",
                    {"missing_package": "chronos-forecasting"},
                )
            return True, "ok", {"backend": "amazon/chronos-2", "diagnostic_control": True}
        return False, f"Unknown method {method}", {}

    def _make_builder(method: str, runtime_meta: dict[str, Any]):
        if method == "TabICLv2_Pooled":
            return lambda spec: TabICLv2PooledPredictor(spec, device=device, seed=args.seed)
        if method == "TabPFN25_Pooled":
            return lambda spec: TabPFN25PooledPredictor(spec, device=device, seed=args.seed)
        if method == "TabM_Pooled":
            return lambda spec: TabMPooledPredictor(spec, device=device, seed=args.seed, n_folds=5, runtime_meta=runtime_meta)
        if method == "RealMLP_Pooled":
            return lambda spec: RealMLPPooledPredictor(spec, device=device, seed=args.seed, n_folds=5, runtime_meta=runtime_meta)
        if method == "MiRNN_Masked":
            return lambda spec: MiRNNMaskedPredictor(spec, device=device, seed=args.seed, n_folds=4, hidden_dim=20, runtime_meta=runtime_meta)
        if method == "NSM_UDE_Pulse":
            return lambda spec: NSMUDEPulsePredictor(spec, device=device, seed=args.seed, n_folds=4, runtime_meta=runtime_meta)
        if method == "Chronos2_ShortSeq_Control":
            return lambda spec: Chronos2ShortSeqControlPredictor(spec, device=device, runtime_meta=runtime_meta)
        raise KeyError(method)

    for dataset in args.datasets:
        print(f"\n=== Dataset: {dataset} (stage=model_selection, device={device}) ===", flush=True)
        for method in args.methods:
            ok, reason, meta = _preflight(method)
            meta = {"suite_script": "microcosm_gpu.py", "torch_device": device, **meta}
            if not ok:
                record_skipped_method(
                    dataset,
                    method=method,
                    regime="R2_static",
                    reason=reason,
                    hardware=hw,
                    results_dir=args.results_dir,
                    extra_meta=meta,
                )
                print(f"  [SKIP] {method:26s} (R2_static) -> {reason}", flush=True)
                continue

            payload = evaluate_dataset(
                dataset,
                _make_builder(method, meta),
                method=method,
                regime="R2_static",
                hardware=hw,
                results_dir=args.results_dir,
                data_root=args.data_root,
                force=args.force,
                seed=args.seed,
                extra_meta=meta,
            )
            _clear_device_cache()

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
                f"  [{st.upper():4s}] {method:26s} (R2_static) | "
                f"train={tr_s} holdout={ho_s} all={al_s} | cov_min={cov:.3f} | {sec:.2f}s",
                flush=True,
            )
            if st != "ok" and payload.get("error"):
                print(f"         error: {payload['error'][:300]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
