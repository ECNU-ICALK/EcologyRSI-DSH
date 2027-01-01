"""V46 WS-2 comprehensive regression & adversarial tests for RC-4 and RC-5.

1. RC-4: First-class per-target ``mask_future_columns: Sequence[str] | Mapping[str, Sequence[str]]``
   across ``client_shim.py`` -> ``broker.py`` -> ``worker_main.py``:
   - 100% backward compatibility for ``None``, ``str``, ``Sequence[str]``, and ``mask_future_roles``.
   - Per-target masking with optional ``"*"`` wildcard default & ``mask_future_roles`` union,
     canonical intersection into globally droppable columns, permutation-invariant cache keys,
     and strict isolation across distinct per-target masks (zero stage warmup cache collisions).
   - End-to-end neutrality & own-action responsiveness across Chronos-3 ``chronos3_cov``,
     TimesFM 2.5 ``timesfm25``, and TiRex-2 ``tirex2`` (automatic ``per_target_cov`` fallback on
     heterogeneous per-target masks), zero cross-origin coupling (``INV-1``), and zero-guard parity.
   - Single-call ``forecast_tsfm`` (judge ``raw_history`` + subprocess-local ``_TSFM_STAGE_DENSE_CACHE``
     + array/HTTP mode), batched ``forecast_tsfm_batch`` (judge + HTTP + single/batch cache parity),
     cached stage warmup, counterfactual probe inference, and coalescing isolation.

2. RC-5: GPU Relay Slot Fairness & Warmup-Wait Time Separation in ``broker.py``:
   - Priority & headroom-aware ``_FairSlotQueue``: bounded ``bulk`` stage-warmup concurrency
     (reserving a fast-path headroom slot when ``capacity >= 2``) so short ``fast`` probes /
     interactive inference execute immediately without starvation behind cold stage warmups.
   - Independent per-class SFQ virtual clocks (a session's completed bulk warmup never penalizes its
     subsequent fast probe) + bounded anti-starvation aging on ``capacity == 1`` + 3-tuple backward compat.
   - Full G2 relay contention replay (3 candidates x 4 cold tasks on ``capacity=2`` GPU): zero
     ``_ComputeSlotWaitTimeoutError`` failures, single-flight ``_warmup_key_lock`` preserved,
     nested ``_session_scope`` wait preservation, and clean separation of ``warmup_wait_seconds``
     (``warmup_lock_wait_seconds`` + ``gpu_slot_wait_seconds``) from ``gpu_compute_seconds`` in
     warmup dicts, judge/HTTP RPC responses, and ``broker.gpu_timing_stats()``.
   - Remaining-deadline guard before ``worker.call`` protects warm resident GPU workers and keeps
     ``WarmupCircuitBreakerOpen`` strictly exempt from queue/lock wait timeouts.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import governor as gov_mod
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    ModelBroker,
    _ComputeSlotWaitTimeoutError,
    _FairSlotQueue,
    _resolve_tsfm_future_mask_spec,
    _resolve_tsfm_masked_future_columns,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.evolution.antipatch import analyze_patch_smells


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.float64)

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeDataFrame:
    """Minimal pandas-like DataFrame stub for client_shim tests without pandas dependency."""

    def __init__(
        self,
        data: dict[str, Any],
        *,
        segment_id: Any = None,
    ) -> None:
        self._cols = list(data.keys())
        self._data = {str(k): np.asarray(v, dtype=np.float64) for k, v in data.items()}
        self.attrs: dict[str, Any] = {}
        if segment_id is not None:
            self.attrs["segment_id"] = np.asarray(segment_id, dtype=np.int64)

    @property
    def columns(self) -> list[str]:
        return list(self._cols)

    def __len__(self) -> int:
        if not self._cols:
            return 0
        return int(self._data[self._cols[0]].shape[0])

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({str(c): self._data[str(c)] for c in key}, segment_id=self.attrs.get("segment_id"))
        return self._data[str(key)]

    def to_numpy(self, dtype: Any = np.float64, na_value: Any = None, copy: bool = False) -> np.ndarray:
        del na_value
        if not self._cols:
            return np.zeros((0, 0), dtype=dtype)
        mat = np.column_stack([self._data[c] for c in self._cols]).astype(dtype, copy=False)
        return mat.copy() if copy else mat


def _load_shim_module(name: str = "ecogym_models_v46_ws2_test") -> types.ModuleType:
    mod = types.ModuleType(name)
    exec(compile(shim_mod.generate_client_shim_source(), f"<{name}>", "exec"), mod.__dict__)
    return mod


def _make_multi_target_spec() -> dict[str, Any]:
    return {
        "targets": ["y0", "y1", "y2"],
        "horizons": [1, 2],
        "season_steps": 24,
        "columns": [
            {"name": "y0", "role": "target"},
            {"name": "y1", "role": "target"},
            {"name": "y2", "role": "target"},
            {"name": "u_a", "role": "action"},
            {"name": "u_b", "role": "action"},
            {"name": "u_c", "role": "action"},
            {"name": "env_x", "role": "environment"},
        ],
        "known_future_columns": ["u_a", "u_b", "u_c", "env_x"],
        "known_future_specs": [
            {"name": "u_a", "role": "action"},
            {"name": "u_b", "role": "action"},
            {"name": "u_c", "role": "action"},
            {"name": "env_x", "role": "environment"},
        ],
        "future_pairings": {
            "u_a": "u_a",
            "u_b": "u_b",
            "u_c": "u_c",
            "env_x": "env_x",
        },
    }


class _LinearSensitiveChronosPipe:
    """Deterministic Chronos-2/3 mock sensitive to every supplied future covariate."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def predict_quantiles(
        self,
        inputs: list[dict[str, Any]],
        *,
        prediction_length: int,
        quantile_levels: list[float],
        batch_size: int = 32,
        cross_learning: bool = False,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        assert cross_learning is False
        del batch_size
        # Enforce Chronos identical-key contract across items in each batch
        ref_p = tuple(sorted((inputs[0].get("past_covariates") or {}).keys()))
        ref_f = tuple(sorted((inputs[0].get("future_covariates") or {}).keys()))
        for entry in inputs[1:]:
            if tuple(sorted((entry.get("past_covariates") or {}).keys())) != ref_p:
                raise ValueError("past_covariates key mismatch")
            if tuple(sorted((entry.get("future_covariates") or {}).keys())) != ref_f:
                raise ValueError("future_covariates key mismatch")
        self.calls.append(list(inputs))
        q_out: list[np.ndarray] = []
        m_out: list[np.ndarray] = []
        n_q = len(quantile_levels)
        for entry in inputs:
            tgt = np.asarray(entry["target"], dtype=np.float64)
            fin = tgt[np.isfinite(tgt)]
            base = float(fin[-1]) if fin.size else 0.0
            f_cov = entry.get("future_covariates") or {}
            fut_sum = 0.0
            for k in sorted(f_cov):
                if k.startswith("clk_"):
                    continue
                arr_f = np.asarray(f_cov[k], dtype=np.float64)
                fin_f = arr_f[np.isfinite(arr_f)]
                if fin_f.size:
                    fut_sum += 0.5 * float(np.mean(fin_f))
            vals = np.array([base + fut_sum + 0.1 * (h + 1) for h in range(prediction_length)], dtype=np.float64)
            q_out.append(np.broadcast_to(vals[None, :, None], (1, prediction_length, n_q)).copy())
            m_out.append(vals[None, :].copy())
        return q_out, m_out


class _LinearSensitiveTimesFmModel:
    """Deterministic TimesFM 2.5 mock supporting both forecast() and forecast_with_covariates()."""

    def forecast(self, horizon: int, inputs: list[np.ndarray]) -> np.ndarray:
        rows = []
        for arr in inputs:
            fin = arr[np.isfinite(arr)]
            base = float(fin[-1]) if fin.size else 0.0
            rows.append([base + 0.1 * (h + 1) for h in range(horizon)])
        return np.asarray(rows, dtype=np.float64)

    def forecast_with_covariates(
        self,
        *,
        inputs: list[np.ndarray],
        dynamic_numerical_covariates: dict[str, list[np.ndarray]],
        horizon: int = 1,
        **_kw: Any,
    ) -> np.ndarray:
        rows = []
        cov_keys = sorted(dynamic_numerical_covariates.keys())
        for i, arr in enumerate(inputs):
            fin = arr[np.isfinite(arr)]
            base = float(fin[-1]) if fin.size else 0.0
            fut_sum = 0.0
            for k in cov_keys:
                seq = np.asarray(dynamic_numerical_covariates[k][i], dtype=np.float64)
                fut_part = seq[-horizon:]
                fut_sum += 0.5 * float(np.nanmean(fut_part))
            rows.append([base + fut_sum + 0.1 * (h + 1) for h in range(horizon)])
        return np.asarray(rows, dtype=np.float64)


class _LinearSensitiveTiRexModel:
    """Deterministic TiRex-2 mock sensitive to all supplied future covariates."""

    def forecast(self, ts_items: list[Any], prediction_length: int = 2, **_kw: Any) -> list[np.ndarray]:
        outs = []
        for it in ts_items:
            t_arr = it.target.numpy()  # (C_t, L)
            c_t = int(t_arr.shape[0])
            fut_bonus = 0.0
            if it.future_covariates is not None:
                f_arr = it.future_covariates.numpy()  # (C_f, L + H)
                fut_bonus = 0.5 * float(np.nanmean(f_arr[:, -prediction_length:])) * float(f_arr.shape[0])
            item_out = np.empty((c_t, 3, prediction_length), dtype=np.float64)
            for ci in range(c_t):
                base = float(t_arr[ci, -1]) + fut_bonus
                for h in range(prediction_length):
                    item_out[ci, :, h] = base + 0.1 * (h + 1)
            outs.append(item_out)
        return outs


class _FakeTiRexTS:
    def __init__(self, target: Any, past_covariates: Any = None, future_covariates: Any = None) -> None:
        self.target = target
        self.past_covariates = past_covariates
        self.future_covariates = future_covariates


class TestV46RC4PerTargetTsfmMasking(unittest.TestCase):
    """RC-4: Per-target mask_future_columns across worker_main, broker, and client_shim."""

    def test_mask_spec_resolution_backward_compat_wildcard_roles_and_intersection(self) -> None:
        spec = _make_multi_target_spec()
        shim = _load_shim_module("_v46_shim_resolve")
        fcols = ["u_a", "u_b", "u_c", "env_x"]

        # 1) Backward compat: None / str / Sequence[str] / mask_future_roles
        self.assertEqual(_resolve_tsfm_future_mask_spec({}, spec, fcols), ([], {}))
        self.assertEqual(_resolve_tsfm_future_mask_spec({"mask_future_columns": "u_a"}, spec, fcols), (["u_a"], {}))
        self.assertEqual(
            _resolve_tsfm_future_mask_spec({"mask_future_columns": ["u_b", "u_a", "u_b"]}, spec, fcols),
            (["u_a", "u_b"], {}),
        )
        self.assertEqual(
            _resolve_tsfm_masked_future_columns({"mask_future_roles": ["action"]}, spec, fcols),
            ["u_a", "u_b", "u_c"],
        )

        # 2) Per-target mapping with "*" wildcard + role union
        g, pt = _resolve_tsfm_future_mask_spec(
            {
                "mask_future_columns": {"*": ["u_c"], "y0": ["u_b"], "y1": ["u_a"]},
                "mask_future_roles": ["environment"],
            },
            spec,
            fcols,
        )
        self.assertEqual(g, ["env_x", "u_c"])
        self.assertEqual(pt, {"y0": ["u_b"], "y1": ["u_a"]})

        # 3) Client shim helper agrees identically with broker helper
        sg, spt = shim._resolve_masked_future_columns_spec(
            spec,
            {"*": ["u_c"], "y0": ["u_b"], "y1": ["u_a"]},
            ["environment"],
            candidate_future_cols=fcols,
        )
        self.assertEqual((sg, spt), (g, pt))

        # 4) Uniform per-target mapping across all targets collapses canonically to global mask!
        g_uni, pt_uni = _resolve_tsfm_future_mask_spec(
            {"mask_future_columns": {"y0": ["u_b", "u_a"], "y1": ["u_a"], "y2": ["u_a", "u_c"]}},
            spec,
            fcols,
        )
        self.assertEqual(g_uni, ["u_a"])
        self.assertEqual(pt_uni, {"y0": ["u_b"], "y2": ["u_c"]})

        g_all_same, pt_all_same = _resolve_tsfm_future_mask_spec(
            {"mask_future_columns": {"y0": ["u_a"], "y1": ["u_a"], "y2": ["u_a"]}},
            spec,
            fcols,
        )
        self.assertEqual(g_all_same, ["u_a"])
        self.assertEqual(pt_all_same, {})

        # 5) Without spec["targets"], wildcard is global and per-target entries stay preserved
        g_notgt, pt_notgt = _resolve_tsfm_future_mask_spec(
            {"mask_future_columns": {"*": ["u_c"], "y0": ["u_b"]}},
            {},
            fcols,
        )
        self.assertEqual(g_notgt, ["u_c"])
        self.assertEqual(pt_notgt, {"y0": ["u_b"]})

    def test_worker_main_per_target_mask_neutrality_responsiveness_and_inv1_across_tsfm_families(self) -> None:
        spec = _make_multi_target_spec()
        rng = np.random.default_rng(4601)
        n_items, seq_len, n_cols = 2, 20, 7
        windows = np.zeros((n_items, seq_len, n_cols), dtype=np.float64)
        for i in range(n_items):
            for c in range(n_cols):
                windows[i, :, c] = 10.0 * (i + 1) + c + np.linspace(0.0, 2.0, seq_len) + 0.05 * rng.normal(size=seq_len)
        base_fut = np.zeros((n_items, 2, 4), dtype=np.float64)
        for i in range(n_items):
            base_fut[i, :, 0] = [1.0 + i, 1.5 + i]  # u_a
            base_fut[i, :, 1] = [2.0 + i, 2.5 + i]  # u_b
            base_fut[i, :, 2] = [3.0 + i, 3.5 + i]  # u_c
            base_fut[i, :, 3] = [4.0 + i, 4.5 + i]  # env_x
        f2p = np.array([3, 4, 5, 6], dtype=np.int32)

        # Per-target mask:
        #   y0 masks u_b (keeps u_a, env_x)
        #   y1 masks u_a (keeps u_b, env_x)
        #   y2 masks u_a and u_b (keeps env_x only)
        #   "*" masks u_c for all targets
        pt_mask = {"*": ["u_c"], "y0": ["u_b"], "y1": ["u_a"], "y2": ["u_a", "u_b"]}
        params = {
            "batch_size": 4,
            "history_columns": ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"],
            "future_columns": ["u_a", "u_b", "u_c", "env_x"],
            "masked_future_columns": pt_mask,
        }

        fut_pert_ub = base_fut.copy()
        fut_pert_ub[:, :, 1] += 100.0  # Perturb u_b
        fut_pert_ua = base_fut.copy()
        fut_pert_ua[:, :, 0] += 100.0  # Perturb u_a
        fut_pert_uc = base_fut.copy()
        fut_pert_uc[:, :, 2] += 100.0  # Perturb u_c (wildcard masked for ALL targets)
        fut_pert_env = base_fut.copy()
        fut_pert_env[:, :, 3] += 100.0  # Perturb env_x (unmasked for ALL targets)

        fake_torch = types.SimpleNamespace(from_numpy=lambda a: _FakeTensor(a))

        model_setups: list[tuple[str, Any]] = [
            (
                "chronos3_cov",
                mock.patch.object(wm_mod, "_load_chronos", return_value=_LinearSensitiveChronosPipe()),
            ),
            (
                "timesfm25",
                mock.patch.object(wm_mod, "_load_timesfm", return_value=_LinearSensitiveTimesFmModel()),
            ),
            (
                "tirex2",
                mock.patch.object(
                    wm_mod, "_load_tirex2", return_value=(_LinearSensitiveTiRexModel(), _FakeTiRexTS)
                ),
            ),
        ]

        for model_id, patch_cm in model_setups:
            with (
                mock.patch.dict(sys.modules, {"torch": fake_torch}),
                patch_cm,
            ):
                fc_base, g_base = wm_mod._run_tsfm_batch(
                    model_id,
                    windows,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=base_fut,
                    future_to_past_col_map=f2p,
                )
                self.assertEqual(g_base["cross_batch_max_diff"], 0.0, model_id)
                if model_id == "tirex2":
                    self.assertEqual(g_base.get("tirex2_mode"), "per_target_cov")

                fc_ub, _ = wm_mod._run_tsfm_batch(
                    model_id,
                    windows,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut_pert_ub,
                    future_to_past_col_map=f2p,
                )
                fc_ua, _ = wm_mod._run_tsfm_batch(
                    model_id,
                    windows,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut_pert_ua,
                    future_to_past_col_map=f2p,
                )
                fc_uc, _ = wm_mod._run_tsfm_batch(
                    model_id,
                    windows,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut_pert_uc,
                    future_to_past_col_map=f2p,
                )
                fc_env, _ = wm_mod._run_tsfm_batch(
                    model_id,
                    windows,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut_pert_env,
                    future_to_past_col_map=f2p,
                )

                # Perturbing u_b: y0 & y2 strictly invariant (0.0 diff), y1 responds strongly!
                np.testing.assert_allclose(
                    fc_ub[:, 0, :], fc_base[:, 0, :], atol=1e-12, err_msg=f"{model_id} y0 leaked u_b"
                )
                np.testing.assert_allclose(
                    fc_ub[:, 2, :], fc_base[:, 2, :], atol=1e-12, err_msg=f"{model_id} y2 leaked u_b"
                )
                self.assertGreater(float(np.min(np.abs(fc_ub[:, 1, :] - fc_base[:, 1, :]))), 10.0, model_id)

                # Perturbing u_a: y1 & y2 strictly invariant, y0 responds strongly!
                np.testing.assert_allclose(
                    fc_ua[:, 1, :], fc_base[:, 1, :], atol=1e-12, err_msg=f"{model_id} y1 leaked u_a"
                )
                np.testing.assert_allclose(
                    fc_ua[:, 2, :], fc_base[:, 2, :], atol=1e-12, err_msg=f"{model_id} y2 leaked u_a"
                )
                self.assertGreater(float(np.min(np.abs(fc_ua[:, 0, :] - fc_base[:, 0, :]))), 10.0, model_id)

                # Perturbing "*"-masked u_c: ALL targets strictly invariant!
                np.testing.assert_allclose(fc_uc, fc_base, atol=1e-12, err_msg=f"{model_id} leaked wildcard u_c")

                # Perturbing unmasked env_x: ALL targets respond strongly!
                for ti in range(3):
                    self.assertGreater(
                        float(np.min(np.abs(fc_env[:, ti, :] - fc_base[:, ti, :]))), 10.0, f"{model_id} ti={ti}"
                    )

                # INV-1 zero cross-origin coupling: wildly mutating origin 1 never alters origin 0!
                win_pert = windows.copy()
                win_pert[1] += 500.0
                fut_pert_o1 = base_fut.copy()
                fut_pert_o1[1] += 500.0
                fc_o1, _ = wm_mod._run_tsfm_batch(
                    model_id,
                    win_pert,
                    spec,
                    device="cpu",
                    params=params,
                    future_covariates=fut_pert_o1,
                    future_to_past_col_map=f2p,
                )
                np.testing.assert_allclose(fc_o1[0], fc_base[0], atol=1e-12, err_msg=f"{model_id} INV-1 coupling")

        # Non-negative zero-guard respects per-target mask_future_columns:
        # y0 masks u_b (so activating u_b must KEEP y0 clamped to 0.0; activating u_a lifts clamp on y0!)
        zero_win = np.zeros((1, 24, 7), dtype=np.float64)
        fut_only_ub = np.zeros((1, 2, 4), dtype=np.float64)
        fut_only_ub[0, :, 1] = 10.0  # u_b activated
        preds_ub = np.full((1, 3, 2), 0.75, dtype=np.float64)
        wm_mod._apply_tsfm_nonneg_zero_guard(
            preds_ub,
            zero_win,
            spec,
            ["y0", "y1", "y2"],
            fit_min=np.zeros(7, dtype=np.float64),
            future_covariates=fut_only_ub,
            future_to_past_col_map=f2p,
            params=params,
        )
        np.testing.assert_array_equal(preds_ub[0, 0], [0.0, 0.0])  # y0 masks u_b -> stays clamped to 0.0
        np.testing.assert_allclose(preds_ub[0, 1], [0.75, 0.75])  # y1 sees u_b -> clamp lifted!
        np.testing.assert_array_equal(preds_ub[0, 2], [0.0, 0.0])  # y2 masks u_b -> stays clamped to 0.0

    def test_stage_warmup_cache_keys_canonicalization_isolation_and_degenerate_coalescing(self) -> None:
        spec = _make_multi_target_spec()
        n_fit, n_stage = 24, 20
        cols = ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"]
        fcols = ["u_a", "u_b", "u_c", "env_x"]
        rng = np.random.default_rng(4602)
        fit_v = rng.normal(10.0, 1.0, size=(n_fit, len(cols)))
        stg_v = rng.normal(10.0, 1.0, size=(n_stage, len(cols)))
        stg_fut = rng.normal(2.0, 0.5, size=(n_stage, 2, len(fcols)))
        fit_t = np.arange(0, n_fit, dtype=np.int64)
        stg_t = np.arange(n_fit, n_fit + n_stage, dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            worker_calls: list[dict[str, Any]] = []
            pipe = _LinearSensitiveChronosPipe()

            def _inproc_worker(op: str, meta: Any, in_arrays: Any = None, **_kw: Any):
                assert op == "forecast_tsfm" and in_arrays is not None
                fut_shape = (
                    tuple(in_arrays["future_covariates"].shape)
                    if "future_covariates" in in_arrays
                    else None
                )
                worker_calls.append({
                    "params": dict(meta.get("params") or {}),
                    "fut_shape": fut_shape,
                })
                windows = (
                    in_arrays["batch_windows"]
                    if "batch_windows" in in_arrays
                    else in_arrays["history"][None, :, :]
                )
                with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
                    fc, ginfo = wm_mod._run_tsfm_batch(
                        str(meta["model_id"]),
                        windows,
                        meta["spec"],
                        device="cpu",
                        params=meta["params"],
                        future_covariates=in_arrays.get("future_covariates"),
                        future_to_past_col_map=in_arrays.get("future_to_past_col_map"),
                        valid_lengths=in_arrays.get("valid_lengths"),
                    )
                return {"device_used": "cpu", "guard": ginfo}, {"forecasts": fc}

            common = {
                "stage": "calibration_uq",
                "columns": cols,
                "fit_time": fit_t,
                "fit_values": fit_v,
                "stage_time": stg_t,
                "stage_values": stg_v,
                "stage_future": stg_fut,
                "future_columns": fcols,
                "step": "1h",
                "spec": spec,
                "context_length": 16,
            }
            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inproc_worker):
                    # 1) Canonical key equivalence regardless of dict key order / duplicates / tuple vs list
                    r1 = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns={"y1": ["u_a"], "y0": ("u_b", "u_c", "u_b")},
                        **common,
                    )
                    r2 = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns={"y0": ["u_c", "u_b"], "y1": ("u_a",), "y2": []},
                        **common,
                    )
                    self.assertFalse(r1["cache_hit"])
                    self.assertTrue(r2["cache_hit"])
                    self.assertEqual(r1["stage_key"], r2["stage_key"])
                    self.assertEqual(len(worker_calls), 1)
                    self.assertEqual(
                        worker_calls[0]["params"].get("masked_future_columns"),
                        {"y0": ["u_b", "u_c"], "y1": ["u_a"]},
                    )

                    # 2) Distinct per-target mask NEVER collides in warmup cache
                    r3 = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns={"y0": ["u_a"], "y1": ["u_b"]},
                        **common,
                    )
                    self.assertFalse(r3["cache_hit"])
                    self.assertNotEqual(r3["stage_key"], r1["stage_key"])
                    self.assertEqual(len(worker_calls), 2)

                    # 3) Unmasked warmup NEVER collides with per-target mask
                    r_unmasked = broker.warmup_stage_tsfm("chronos3_cov", **common)
                    self.assertFalse(r_unmasked["cache_hit"])
                    self.assertNotEqual(r_unmasked["stage_key"], r1["stage_key"])
                    self.assertEqual(len(worker_calls), 3)

                    # 4) Degenerate per-target mask with identical cols across all targets coalesces
                    #    onto exact same stage_key as global Sequence[str]!
                    r_glob = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns=["u_c"],
                        **common,
                    )
                    r_same_map = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns={"y0": ["u_c"], "y1": ["u_c"], "y2": ["u_c"]},
                        **common,
                    )
                    self.assertFalse(r_glob["cache_hit"])
                    self.assertTrue(r_same_map["cache_hit"])
                    self.assertEqual(r_glob["stage_key"], r_same_map["stage_key"])
                    self.assertEqual(len(worker_calls), 4)

                    # 5) Ghost/nonexistent column in per-target mask coalesces with unmasked warmup!
                    r_ghost = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns={"y0": ["nonexistent_col"]},
                        **common,
                    )
                    self.assertTrue(r_ghost["cache_hit"])
                    self.assertEqual(r_ghost["stage_key"], r_unmasked["stage_key"])
                    self.assertEqual(len(worker_calls), 4)

                    # 6) "*" wildcard drops u_c globally BEFORE hashing stage_future, so perturbing u_c
                    #    hits the EXACT SAME cache key with 0 GPU work!
                    r_star = broker.warmup_stage_tsfm(
                        "chronos3_cov",
                        masked_future_columns={"*": ["u_c"], "y0": ["u_b"]},
                        **common,
                    )
                    self.assertFalse(r_star["cache_hit"])
                    self.assertEqual(len(worker_calls), 5)
                    self.assertEqual(worker_calls[-1]["fut_shape"], (n_stage, 2, 3))  # u_c dropped globally!
                    stg_fut_uc = stg_fut.copy()
                    stg_fut_uc[:, :, 2] += 999.0
                    r_star_probe = broker.warmup_probe_tsfm(
                        "chronos3_cov",
                        probe_positions=[2, 8],
                        masked_future_columns={"*": ["u_c"], "y0": ["u_b"]},
                        **{**common, "stage_future": stg_fut_uc},
                    )
                    self.assertTrue(r_star_probe["cache_hit"])
                    self.assertEqual(len(worker_calls), 5)
            finally:
                broker.close()

    def test_client_shim_judge_raw_history_local_cache_probe_batch_http_and_coalesce_isolation(self) -> None:
        spec = _make_multi_target_spec()
        shim = _load_shim_module("_v46_shim_e2e")
        shim._clear_tsfm_stage_dense_cache()
        cols = ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"]
        fcols = ["u_a", "u_b", "u_c", "env_x"]
        n_fit, n_stage = 24, 20
        rng = np.random.default_rng(4603)
        fit_v = rng.normal(15.0, 1.0, size=(n_fit, len(cols)))
        stg_v = rng.normal(15.0, 1.0, size=(n_stage, len(cols)))
        full_v = np.vstack([fit_v, stg_v])
        stg_fut = np.zeros((n_stage, 2, len(fcols)), dtype=np.float64)
        for p in range(n_stage):
            stg_fut[p, :, 0] = 1.0 + 0.05 * p  # u_a
            stg_fut[p, :, 1] = 2.0 + 0.05 * p  # u_b
            stg_fut[p, :, 2] = 3.0 + 0.05 * p  # u_c
            stg_fut[p, :, 3] = 4.0 + 0.05 * p  # env_x

        pipe = _LinearSensitiveChronosPipe()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            cache = ModelCache(root / "cache")
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_device="cpu",
                    enabled_models=("chronos3_cov",),
                ),
                broker=broker,
                cache=cache,
                artifacts=arts,
            )
            worker_calls: list[dict[str, Any]] = []

            def _inproc_worker(op: str, meta: Any, in_arrays: Any = None, **_kw: Any):
                assert op == "forecast_tsfm" and in_arrays is not None
                is_batch = "batch_windows" in in_arrays
                windows = in_arrays["batch_windows"] if is_batch else in_arrays["history"][None, :, :]
                worker_calls.append({
                    "is_batch": is_batch,
                    "batch_n": int(windows.shape[0]),
                    "mask": meta.get("params", {}).get("masked_future_columns"),
                })
                with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
                    fc, ginfo = wm_mod._run_tsfm_batch(
                        str(meta["model_id"]),
                        windows,
                        meta["spec"],
                        device="cpu",
                        params=meta["params"],
                        future_covariates=in_arrays.get("future_covariates"),
                        future_to_past_col_map=in_arrays.get("future_to_past_col_map"),
                        valid_lengths=in_arrays.get("valid_lengths"),
                    )
                return {"device_used": "cpu", "guard": ginfo}, {"forecasts": fc if is_batch else fc[0]}

            rpc_state: dict[str, Any] = {
                "pos": 0,
                "rpc_calls": 0,
                "stage_fut": stg_fut,
                "probe_positions": None,
            }

            class _JudgeBridge:
                @staticmethod
                def call(method: str, payload: dict[str, Any]) -> dict[str, Any]:
                    rpc_state["rpc_calls"] += 1
                    return broker.handle_judge_call(
                        method,
                        payload,
                        session_id="v46-judge-pt",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=np.arange(0, n_fit, dtype=np.int64),
                        fit_values=fit_v,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=rpc_state["pos"],
                        stage_future=rpc_state["stage_fut"],
                        future_columns=fcols,
                        probe_positions=rpc_state["probe_positions"],
                        context=ctx,
                    )

            pt_mask = {"*": ["u_c"], "y0": ["u_b"], "y1": ["u_a"]}
            alt_pt_mask = {"*": ["u_c"], "y0": ["u_a"], "y1": ["u_b"]}
            try:
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inproc_worker),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _JudgeBridge}),
                    mock.patch.dict(
                        os.environ,
                        {"ECOGYM_JUDGE_MODEL_RPC": "1", "ECOGYM_JUDGE_IPC_DIR": str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    # A) Judge raw_history mode: 1 cold warmup + subprocess-local O(1) hits!
                    base_outs: dict[int, dict[str, list[float]]] = {}
                    for p in range(n_stage):
                        rpc_state["pos"] = p
                        hist_df = _FakeDataFrame({c: full_v[: n_fit + p + 1, ci] for ci, c in enumerate(cols)})
                        fut_df = _FakeDataFrame({c: stg_fut[p, :, fi] for fi, c in enumerate(fcols)})
                        base_outs[p] = shim.forecast_tsfm(
                            "chronos3_cov",
                            hist_df,
                            spec,
                            future=fut_df,
                            mask_future_columns=pt_mask,
                            context_length=16,
                        )
                    self.assertEqual(len(worker_calls), 1)
                    self.assertEqual(worker_calls[0]["batch_n"], n_stage)
                    # Subprocess-local cache served origins 2..19 with ZERO extra RPCs!
                    self.assertLessEqual(rpc_state["rpc_calls"], 3)
                    self.assertGreaterEqual(shim._tsfm_stage_dense_cache_stats()["local_tsfm_cache_hits"], n_stage - 3)

                    # B) Counterfactual probe on u_b: misses base local cache, runs sparse warmup_probe_tsfm,
                    #    keeps y0 strictly invariant while y1 & y2 respond!
                    probe_fut_ub = stg_fut.copy()
                    probe_fut_ub[:, :, 1] += 80.0
                    rpc_state["stage_fut"] = probe_fut_ub
                    rpc_state["probe_positions"] = np.array([4, 12], dtype=np.int64)
                    for p in (4, 12):
                        rpc_state["pos"] = p
                        hist_df = _FakeDataFrame({c: full_v[: n_fit + p + 1, ci] for ci, c in enumerate(cols)})
                        fut_df = _FakeDataFrame({c: probe_fut_ub[p, :, fi] for fi, c in enumerate(fcols)})
                        fc_p = shim.forecast_tsfm(
                            "chronos3_cov",
                            hist_df,
                            spec,
                            future=fut_df,
                            mask_future_columns=pt_mask,
                            context_length=16,
                        )
                        np.testing.assert_allclose(fc_p["y0"], base_outs[p]["y0"], atol=1e-12)
                        self.assertGreater(abs(fc_p["y1"][0] - base_outs[p]["y1"][0]), 10.0)
                        self.assertGreater(abs(fc_p["y2"][0] - base_outs[p]["y2"][0]), 10.0)
                    self.assertEqual(len(worker_calls), 2)
                    self.assertEqual(worker_calls[1]["batch_n"], 2)  # Sparse probe batch of 2!

                    # C) Counterfactual probe on "*"-masked u_c hits local cache with 0 RPC and 0 GPU!
                    rpc_before_uc = rpc_state["rpc_calls"]
                    probe_fut_uc = stg_fut.copy()
                    probe_fut_uc[:, :, 2] += 500.0
                    rpc_state["stage_fut"] = probe_fut_uc
                    rpc_state["pos"] = 4
                    hist_df4 = _FakeDataFrame({c: full_v[: n_fit + 5, ci] for ci, c in enumerate(cols)})
                    fut_df4_uc = _FakeDataFrame({c: probe_fut_uc[4, :, fi] for fi, c in enumerate(fcols)})
                    fc_uc_hit = shim.forecast_tsfm(
                        "chronos3_cov",
                        hist_df4,
                        spec,
                        future=fut_df4_uc,
                        mask_future_columns=pt_mask,
                        context_length=16,
                    )
                    np.testing.assert_allclose(fc_uc_hit["y0"], base_outs[4]["y0"], atol=1e-12)
                    np.testing.assert_allclose(fc_uc_hit["y1"], base_outs[4]["y1"], atol=1e-12)
                    self.assertEqual(rpc_state["rpc_calls"], rpc_before_uc)  # O(1) local cache hit!

                    # D) Different per-target mask on exact same origin does NOT hit previous local cache!
                    rpc_state["stage_fut"] = stg_fut
                    rpc_state["probe_positions"] = None
                    rpc_state["pos"] = 4
                    fut_df4 = _FakeDataFrame({c: stg_fut[4, :, fi] for fi, c in enumerate(fcols)})
                    fc_alt = shim.forecast_tsfm(
                        "chronos3_cov",
                        hist_df4,
                        spec,
                        future=fut_df4,
                        mask_future_columns=alt_pt_mask,
                        context_length=16,
                    )
                    self.assertEqual(len(worker_calls), 3)
                    self.assertNotAlmostEqual(fc_alt["y0"][0], base_outs[4]["y0"][0], places=3)

                    # E) forecast_tsfm_batch (Judge RPC) + single-origin array cache interoperability!
                    rpc_state["pos"] = -1
                    full_df = _FakeDataFrame({c: full_v[:, ci] for ci, c in enumerate(cols)})
                    batch_fut_dict = {
                        c: np.vstack([np.ones((n_fit, 2)) * (fi + 1), stg_fut[:, :, fi]])
                        for fi, c in enumerate(fcols)
                    }
                    b_origins = [10, 18, 25]
                    wc_before_batch = len(worker_calls)
                    b_res = shim.forecast_tsfm_batch(
                        "chronos3_cov",
                        full_df,
                        spec,
                        b_origins,
                        future=batch_fut_dict,
                        mask_future_columns=pt_mask,
                        context_length=16,
                    )
                    self.assertEqual(len(b_res), 3)
                    self.assertEqual(len(worker_calls), wc_before_batch + 1)

                    # Mutating u_b in batch future keeps y0 invariant, shifts y1!
                    batch_fut_ub = {k: v.copy() for k, v in batch_fut_dict.items()}
                    batch_fut_ub["u_b"] += 60.0
                    b_res_ub = shim.forecast_tsfm_batch(
                        "chronos3_cov",
                        full_df,
                        spec,
                        b_origins,
                        future=batch_fut_ub,
                        mask_future_columns=pt_mask,
                        context_length=16,
                    )
                    for r0, r1 in zip(b_res, b_res_ub, strict=True):
                        np.testing.assert_allclose(r0["y0"], r1["y0"], atol=1e-12)
                        self.assertGreater(abs(r1["y1"][0] - r0["y1"][0]), 10.0)

                    # Single-origin array forecast_tsfm hits the exact per-origin cache written by batch!
                    wc_before_single = len(worker_calls)
                    s_df = _FakeDataFrame({c: full_v[:19, ci] for ci, c in enumerate(cols)})
                    s_fut = _FakeDataFrame({c: batch_fut_dict[c][18] for c in fcols})
                    s_res = shim.forecast_tsfm(
                        "chronos3_cov",
                        s_df,
                        spec,
                        future=s_fut,
                        use_raw_history=False,
                        mask_future_columns=pt_mask,
                        context_length=16,
                    )
                    self.assertEqual(len(worker_calls), wc_before_single)  # 0 worker calls -> cache hit!
                    np.testing.assert_allclose(s_res["y0"], b_res[1]["y0"], atol=1e-12)
                    np.testing.assert_allclose(s_res["y1"], b_res[1]["y1"], atol=1e-12)

                # F) Loopback HTTP broker parity for both forecast_tsfm and forecast_tsfm_batch
                http_info = broker.register_http_session(context=ctx)
                try:
                    with (
                        mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inproc_worker),
                        mock.patch.dict(
                            os.environ,
                            {
                                "ECOGYM_JUDGE_MODEL_RPC": "0",
                                "ECOGYM_MODEL_BROKER_URL": http_info["url"],
                                "ECOGYM_MODEL_BROKER_API_TOKEN": http_info["token"],
                            },
                            clear=False,
                        ),
                    ):
                        wc_http_0 = len(worker_calls)
                        http_b = shim.forecast_tsfm_batch(
                            "chronos3_cov",
                            full_df,
                            spec,
                            b_origins,
                            future=batch_fut_dict,
                            mask_future_columns=pt_mask,
                            context_length=16,
                        )
                        self.assertEqual(len(worker_calls), wc_http_0)  # Exact cache parity with Judge RPC!
                        self.assertEqual(http_b, b_res)
                finally:
                    broker.unregister_http_session(http_info["token"])

                # G) Coalescing isolation: concurrent misses with distinct per-target masks NEVER merge!
                coalesce_calls: list[tuple[int, Any]] = []
                c_lock = threading.Lock()
                hold_started = threading.Event()
                release_hold = threading.Event()

                def _coal_worker(op: str, meta: Any, in_arrays: Any = None, **kw: Any):
                    with c_lock:
                        bn = int(in_arrays["batch_windows"].shape[0]) if "batch_windows" in in_arrays else 1
                        coalesce_calls.append((bn, meta.get("params", {}).get("masked_future_columns")))
                    return _inproc_worker(op, meta, in_arrays, **kw)

                gov1 = ComputeGovernor(limit=1)
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov1),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_coal_worker),
                ):
                    def _hold() -> None:
                        with broker._fair_gpu_slot("hold"):
                            hold_started.set()
                            release_hold.wait(timeout=5.0)

                    t_h = threading.Thread(target=_hold, daemon=True)
                    t_h.start()
                    self.assertTrue(hold_started.wait(timeout=5.0))
                    outs_c: dict[str, dict[str, list[float]]] = {}
                    errs_c: list[BaseException] = []

                    def _fire(tag: str, m_arg: dict[str, list[str]]) -> None:
                        try:
                            fc_c, _ = broker.forecast_tsfm(
                                "chronos3_cov",
                                fit_v[:14],
                                spec,
                                future_covariates=stg_fut[0],
                                future_to_past_col_map=[3, 4, 5, 6],
                                context_length=16,
                                params={"future_columns": fcols, "mask_future_columns": m_arg},
                                session_id=tag,
                            )
                            outs_c[tag] = fc_c
                        except BaseException as exc:
                            errs_c.append(exc)

                    t1 = threading.Thread(target=_fire, args=("m1", {"y0": ["u_b"]}))
                    t2 = threading.Thread(target=_fire, args=("m2", {"y1": ["u_a"]}))
                    t1.start()
                    t2.start()
                    time.sleep(0.06)
                    release_hold.set()
                    t_h.join(timeout=2.0)
                    t1.join(timeout=5.0)
                    t2.join(timeout=5.0)
                    self.assertEqual(errs_c, [])
                    self.assertEqual(len(coalesce_calls), 2)
                    self.assertEqual(sorted(c[0] for c in coalesce_calls), [1, 1])
                    self.assertNotEqual(outs_c["m1"]["y0"], outs_c["m2"]["y0"])
            finally:
                release_hold.set()
                broker.close()


class TestV46RC5GpuFairnessAndWarmupWaitSeparation(unittest.TestCase):
    """RC-5: Priority/headroom GPU slot scheduling, relay replay, and wait-vs-compute separation."""

    def test_fair_slot_queue_reserves_fast_headroom_on_cap_ge_2_and_prioritizes_fast_on_cap_1(self) -> None:
        # 1) capacity=2: bulk warmups capped at 1 concurrent slot; fast probes acquire slot 2 immediately!
        q2 = _FairSlotQueue("gpu", lambda: 2)
        bulk_in_flight = 0
        max_bulk_in_flight = 0
        b_lock = threading.Lock()
        first_bulk_holding = threading.Event()
        release_bulks = threading.Event()
        bulk_done = []

        def _bulk_worker(idx: int) -> None:
            nonlocal bulk_in_flight, max_bulk_in_flight
            s, tag, acq = q2.acquire(f"bulk_{idx}", timeout=5.0, priority="bulk")
            try:
                with b_lock:
                    bulk_in_flight += 1
                    max_bulk_in_flight = max(max_bulk_in_flight, bulk_in_flight)
                    first_bulk_holding.set()
                release_bulks.wait(timeout=5.0)
                time.sleep(0.01)
                bulk_done.append(idx)
            finally:
                with b_lock:
                    bulk_in_flight -= 1
                q2.release(s, tag, acq)

        bulks = [threading.Thread(target=_bulk_worker, args=(i,)) for i in range(4)]
        for t in bulks:
            t.start()
        try:
            self.assertTrue(first_bulk_holding.wait(timeout=5.0))
            time.sleep(0.05)  # Give remaining 3 bulk threads time to queue up
            snap = q2.queue_snapshot()
            self.assertEqual(snap["in_use_by_priority"]["bulk"], 1)
            self.assertEqual(snap["waiting_by_priority"]["bulk"], 3)

            # Fast probes acquire headroom slot #2 immediately while bulk #1 STILL holds slot #1!
            probe_waits: list[float] = []
            for pi in range(3):
                t0 = time.monotonic()
                sp, tagp, acqp = q2.acquire(f"probe_{pi}", timeout=1.0, priority="fast")
                probe_waits.append(time.monotonic() - t0)
                try:
                    time.sleep(0.005)
                finally:
                    q2.release(sp, tagp, acqp)
            self.assertTrue(all(w < 0.08 for w in probe_waits), f"probes starved on cap=2: {probe_waits}")
        finally:
            release_bulks.set()
            for t in bulks:
                t.join(timeout=5.0)
        self.assertEqual(max_bulk_in_flight, 1)
        self.assertEqual(len(bulk_done), 4)

        # 2) capacity=4: up to 3 bulk warmups run concurrently while 1 headroom slot stays open for fast!
        q4 = _FairSlotQueue("gpu", lambda: 4)
        b4_count = 0
        max_b4 = 0
        b4_lock = threading.Lock()
        b4_all3 = threading.Event()
        rel4 = threading.Event()

        def _b4(i: int) -> None:
            nonlocal b4_count, max_b4
            s, tag, acq = q4.acquire(f"b4_{i}", timeout=5.0, priority="bulk")
            try:
                with b4_lock:
                    b4_count += 1
                    max_b4 = max(max_b4, b4_count)
                    if b4_count >= 3:
                        b4_all3.set()
                rel4.wait(timeout=5.0)
            finally:
                with b4_lock:
                    b4_count -= 1
                q4.release(s, tag, acq)

        t4s = [threading.Thread(target=_b4, args=(i,)) for i in range(4)]
        for t in t4s:
            t.start()
        try:
            self.assertTrue(b4_all3.wait(timeout=5.0))
            time.sleep(0.03)
            t0 = time.monotonic()
            sf, tagf, acqf = q4.acquire("fast_on_4", timeout=1.0, priority="fast")
            fast_wait = time.monotonic() - t0
            q4.release(sf, tagf, acqf)
            self.assertLess(fast_wait, 0.08)
        finally:
            rel4.set()
            for t in t4s:
                t.join(timeout=5.0)
        self.assertEqual(max_b4, 3)

        # 3) capacity=1: session A completes a heavy bulk warmup, then immediately submits a fast probe
        #    while bulk B/C/D are queued -> A's fast probe MUST jump ahead of B/C/D (independent vclock)!
        q1 = _FairSlotQueue("gpu", lambda: 1, anti_starvation_streak=4, anti_starvation_seconds=10.0)
        # Build heavy bulk vclock on session A
        sa, taga, acqa = q1.acquire("sess_A", timeout=2.0, priority="bulk")
        time.sleep(0.08)
        q1.release(sa, taga, acqa)

        # Now hold slot 1 with holder while B, C, D (bulk) and A (fast probe!) queue up
        sh, tagh, acqh = q1.acquire("holder", timeout=2.0, priority="bulk")
        order: list[str] = []
        o_lock = threading.Lock()
        errs: list[BaseException] = []

        def _waiter(label: str, sid: str, prio: str) -> None:
            try:
                s, tag, acq = q1.acquire(sid, timeout=3.0, priority=prio)
                try:
                    with o_lock:
                        order.append(label)
                    time.sleep(0.01)
                finally:
                    q1.release(s, tag, acq)
            except BaseException as exc:
                errs.append(exc)

        t_b = threading.Thread(target=_waiter, args=("bulk_B", "sess_B", "bulk"))
        t_c = threading.Thread(target=_waiter, args=("bulk_C", "sess_C", "bulk"))
        t_b.start()
        t_c.start()
        time.sleep(0.03)
        # Session A (same sid that already ran heavy bulk!) arrives late as a fast probe
        t_ap = threading.Thread(target=_waiter, args=("probe_A", "sess_A", "fast"))
        t_ap.start()
        time.sleep(0.03)
        q1.release(sh, tagh, acqh)
        for t in (t_b, t_c, t_ap):
            t.join(timeout=5.0)
        self.assertEqual(errs, [])
        self.assertEqual(order[0], "probe_A", f"fast probe for heavy-bulk session A was starved: {order}")

        # 4) Anti-starvation aging on capacity=1 prevents indefinite bulk starvation under continuous fast stream
        q_age = _FairSlotQueue("gpu", lambda: 1, anti_starvation_streak=2, anti_starvation_seconds=0.04)
        sh2, tagh2, acqh2 = q_age.acquire("init", timeout=2.0, priority="fast")
        bulk_acquired = threading.Event()
        stop_fast = threading.Event()
        fast_grants = {"n": 0}

        def _waiting_bulk() -> None:
            sb, tagb, acqb = q_age.acquire("aged_bulk", timeout=3.0, priority="bulk")
            bulk_acquired.set()
            q_age.release(sb, tagb, acqb)

        def _fast_flood(idx: int) -> None:
            while not stop_fast.is_set():
                try:
                    sf, tagf, acqf = q_age.acquire(f"ff_{idx}", timeout=0.5, priority="fast")
                    fast_grants["n"] += 1
                    time.sleep(0.015)
                    q_age.release(sf, tagf, acqf)
                except _ComputeSlotWaitTimeoutError:
                    break

        tb_age = threading.Thread(target=_waiting_bulk)
        tb_age.start()
        time.sleep(0.02)
        flooders = [threading.Thread(target=_fast_flood, args=(i,), daemon=True) for i in range(3)]
        for tf in flooders:
            tf.start()
        time.sleep(0.02)
        q_age.release(sh2, tagh2, acqh2)
        try:
            self.assertTrue(bulk_acquired.wait(timeout=1.5), "aged bulk waiter starved indefinitely")
        finally:
            stop_fast.set()
            tb_age.join(timeout=2.0)
            for tf in flooders:
                tf.join(timeout=2.0)

    def test_relay_3x4_cold_tasks_cap2_zero_probe_timeouts_and_wait_vs_compute_separation(self) -> None:
        """Replay gh1_b_pjlab #394/#410: 3 candidates x 4 cold tasks on capacity=2 GPU -> 0 probe timeouts."""

        spec = {
            "targets": ["y0"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "u_a", "role": "action"},
            ],
            "known_future_columns": ["u_a"],
        }
        gov2 = ComputeGovernor(limit=2)
        n_fit, n_stage = 20, 40
        cols = ["y0", "u_a"]
        fcols = ["u_a"]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_device="cpu",
                    enabled_models=("chronos3_cov",),
                ),
                broker=broker,
                cache=broker.cache,
                artifacts=broker.artifacts,
            )

            stage_worker_calls = 0
            probe_worker_calls = 0
            w_lock = threading.Lock()
            probe_exec_durations: list[float] = []

            def _simulated_gpu_worker(op: str, meta: Any, in_arrays: Any = None, **kw: Any):
                nonlocal stage_worker_calls, probe_worker_calls
                assert op == "forecast_tsfm" and in_arrays is not None
                bw = in_arrays["batch_windows"]
                bs = int(bw.shape[0])
                is_probe = bs < n_stage
                # Exercise the real _fair_gpu_slot priority + headroom queue!
                prio = broker_mod._current_broker_gpu_priority()
                with broker._fair_gpu_slot(timeout=kw.get("timeout"), cancel=kw.get("cancel"), priority=prio):
                    t_c0 = time.monotonic()
                    if is_probe:
                        time.sleep(0.025)
                        with w_lock:
                            probe_worker_calls += 1
                    else:
                        time.sleep(0.18)
                        with w_lock:
                            stage_worker_calls += 1
                    comp_s = time.monotonic() - t_c0
                    broker._record_gpu_timing(compute=comp_s)
                    if is_probe:
                        probe_exec_durations.append(comp_s)
                fut = in_arrays.get("future_covariates")
                out = np.zeros((bs, 1, 2), dtype=np.float64)
                for i in range(bs):
                    f_val = float(np.nanmean(fut[i])) if fut is not None else 0.0
                    out[i, 0, :] = float(bw[i, -1, 0]) + f_val
                return {"device_used": "cuda", "guard": {}}, {"forecasts": out}

            # Build 4 distinct cold tasks
            tasks_data = []
            for tid in range(4):
                fit_v = np.column_stack([
                    np.full(n_fit, 10.0 + tid),
                    np.full(n_fit, 1.0 + 0.1 * tid),
                ])
                stg_v = np.column_stack([
                    np.full(n_stage, 20.0 + tid),
                    np.full(n_stage, 2.0 + 0.1 * tid),
                ])
                stg_fut = np.full((n_stage, 2, 1), 1.0 + tid, dtype=np.float64)
                probe_fut = stg_fut + 5.0
                tasks_data.append((tid, fit_v, stg_v, stg_fut, probe_fut))

            stage_resps: list[tuple[int, int, dict[str, Any]]] = []
            probe_resps: list[tuple[int, int, dict[str, Any]]] = []
            errors: list[tuple[int, int, str, BaseException]] = []
            r_lock = threading.Lock()
            start_barrier = threading.Barrier(12)

            def _candidate_task(cand_id: int, task_tuple: Any) -> None:
                tid, fit_v, stg_v, stg_fut, probe_fut = task_tuple
                sid = f"relay_c{cand_id}_t{tid}"
                try:
                    start_barrier.wait(timeout=10.0)
                    # Phase 1: Main stage warmup via handle_judge_call (3 candidates share 1 single-flight key!)
                    resp_s = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "spec": spec,
                        },
                        session_id=sid,
                        ipc_dir=ipc_dir,
                        stage="model_selection",
                        columns=cols,
                        fit_time=np.arange(0, n_fit, dtype=np.int64),
                        fit_values=fit_v,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=0,
                        stage_future=stg_fut,
                        future_columns=fcols,
                        context=ctx,
                        timeout=10.0,
                    )
                    with r_lock:
                        stage_resps.append((cand_id, tid, resp_s))

                    # Phase 2: Short counterfactual probe sub-call with tight 0.35s timeout
                    # (smaller than 2x0.18s bulk warmups if starved, but plenty on headroom slot #2!)
                    probe_pos = np.array([2, 10, 20, 30], dtype=np.int64)
                    resp_p = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "spec": spec,
                        },
                        session_id=sid,
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=np.arange(0, n_fit, dtype=np.int64),
                        fit_values=fit_v,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=2,
                        stage_future=probe_fut,
                        future_columns=fcols,
                        probe_positions=probe_pos,
                        context=ctx,
                        timeout=0.35,
                    )
                    with r_lock:
                        probe_resps.append((cand_id, tid, resp_p))
                except BaseException as exc:
                    with r_lock:
                        errors.append((cand_id, tid, "exc", exc))

            try:
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov2),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_simulated_gpu_worker),
                ):
                    threads = [
                        threading.Thread(target=_candidate_task, args=(cid, td))
                        for cid in range(3)
                        for td in tasks_data
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=20.0)

                self.assertEqual(errors, [])
                self.assertEqual(len(stage_resps), 12)
                self.assertEqual(len(probe_resps), 12)
                # ZERO failures across all 12 stage + 12 probe calls!
                self.assertTrue(all(r["ok"] for _, _, r in stage_resps), [r for _, _, r in stage_resps if not r["ok"]])
                self.assertTrue(all(r["ok"] for _, _, r in probe_resps), [r for _, _, r in probe_resps if not r["ok"]])

                # Single-flight preserved: 4 cold tasks ran ONCE each (4 misses + 8 cache hits)
                self.assertEqual(stage_worker_calls, 4)
                stage_misses = [r for _, _, r in stage_resps if r["cache_hit"] is False]
                stage_hits = [r for _, _, r in stage_resps if r["cache_hit"] is True]
                self.assertEqual(len(stage_misses), 4)
                self.assertEqual(len(stage_hits), 8)

                # Wait-vs-compute separation on handle_judge_call (proving nested _session_scope bug is fixed!):
                # 1) Leaders (cache_hit=False) billed active gpu_compute_seconds (~0.18s each)
                for r in stage_misses:
                    self.assertGreaterEqual(r["gpu_compute_seconds"], 0.14)
                # 2) Waiters (cache_hit=True) billed 0.0 gpu_compute_seconds, while waiting candidates recorded
                #    strictly positive warmup_wait_seconds (from _warmup_key_lock)!
                for r in stage_hits:
                    self.assertEqual(r["gpu_compute_seconds"], 0.0)
                self.assertTrue(
                    any(
                        r.get("warmup_lock_wait_seconds", 0.0) > 0.05 and r["warmup_wait_seconds"] > 0.05
                        for r in stage_hits
                    ),
                    f"expected single-flight lock waiters to record warmup_wait_seconds: {stage_hits}",
                )
                # 3) At least one queued bulk leader waited on GPU slot and preserved gpu_slot_wait_seconds!
                self.assertTrue(
                    any(
                        r.get("gpu_slot_wait_seconds", 0.0) > 0.10 and r["warmup_wait_seconds"] > 0.10
                        for r in stage_misses
                    ),
                    f"expected queued bulk leaders to report gpu_slot_wait_seconds: {stage_misses}",
                )

                # 4) Broker-level cumulative accounting cleanly separates wait from active GPU compute!
                tstats = broker.gpu_timing_stats()
                self.assertGreater(tstats["gpu_compute_seconds"], 0.6)
                self.assertGreater(tstats["warmup_lock_wait_seconds"], 0.2)
                self.assertGreater(tstats["gpu_slot_wait_seconds"], 0.2)
                self.assertAlmostEqual(
                    tstats["warmup_wait_seconds"],
                    tstats["warmup_lock_wait_seconds"] + tstats["gpu_slot_wait_seconds"],
                    places=3,
                )
                # Active GPU compute is NOT inflated 3x by the 8 single-flight waiters!
                self.assertLess(tstats["gpu_compute_seconds"], 1.4)
            finally:
                broker.close()

    def test_remaining_deadline_guard_preserves_warm_worker_and_exempts_circuit_breaker(self) -> None:
        """If queue wait exhausts budget below min exec floor, raise _ComputeSlotWaitTimeoutError before worker.call."""

        gov1 = ComputeGovernor(limit=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            worker_called = {"n": 0}

            class _SentinelWorker:
                resolved_device = "cuda"
                python_exe = Path(sys.executable)

                def call(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
                    worker_called["n"] += 1
                    return {"device_used": "cuda"}

                def try_call_nonblocking(self, *_a: Any, **_kw: Any) -> None:
                    return None

                def is_alive(self) -> bool:
                    return True

                def stop(self) -> None:
                    return None

            hold_started = threading.Event()
            release_hold = threading.Event()

            def _hold_slot() -> None:
                with broker._fair_gpu_slot("blocker", priority="bulk"):
                    hold_started.set()
                    release_hold.wait(timeout=5.0)

            try:
                broker._gpu_pool.set_primary_worker(_SentinelWorker())  # type: ignore[arg-type]
                with (
                    mock.patch.object(gov_mod, "gpu_governor", return_value=gov1),
                    mock.patch.object(broker_mod, "_MIN_GPU_EXEC_BUDGET_AFTER_WAIT_SECONDS", 4.6),
                ):
                    th = threading.Thread(target=_hold_slot, daemon=True)
                    th.start()
                    self.assertTrue(hold_started.wait(timeout=3.0))

                    # Release blocker after 0.6s while caller has timeout=5.0s -> rem_exec ~4.4s < 4.6s floor!
                    def _delayed_release() -> None:
                        time.sleep(0.6)
                        release_hold.set()

                    threading.Thread(target=_delayed_release, daemon=True).start()
                    with self.assertRaises(_ComputeSlotWaitTimeoutError) as ctx_exc:
                        broker._worker_call_with_arrays(
                            "forecast_tsfm",
                            {"model_id": "chronos3_cov", "spec": {"targets": ["y"], "horizons": [1]}, "params": {}},
                            {"history": np.ones((4, 1), dtype=np.float64)},
                            timeout=5.0,
                        )
                    th.join(timeout=2.0)
                    # Worker.call was NEVER invoked -> warm resident GPU worker stayed alive!
                    self.assertEqual(worker_called["n"], 0)
                    self.assertIn("remaining compute budget", str(ctx_exc.exception))

                    # Circuit breaker remains strictly exempt from contention timeouts!
                    with (
                        mock.patch.object(broker, "_worker_call_with_arrays", side_effect=ctx_exc.exception),
                        self.assertRaises(_ComputeSlotWaitTimeoutError),
                    ):
                        broker.warmup_stage_tsfm(
                            "chronos3_cov",
                            stage="model_selection",
                            columns=["y"],
                            fit_time=np.arange(0, 8, dtype=np.int64),
                            fit_values=np.ones((8, 1)),
                            stage_time=np.arange(8, 12, dtype=np.int64),
                            stage_values=np.ones((4, 1)),
                            step="1h",
                            spec={"targets": ["y"], "horizons": [1]},
                            context_length=4,
                            timeout=300.0,
                        )
                    self.assertEqual(broker.warmup_circuit_breaker_status(), [])
            finally:
                release_hold.set()
                broker.close()

    def test_auto_nan_future_composes_cleanly_with_per_target_mask_in_judge_mode(self) -> None:
        """Auto-NaN global future column masking composes cleanly with per-target mask_future_columns."""

        spec = _make_multi_target_spec()
        cols = ["y0", "y1", "y2", "u_a", "u_b", "u_c", "env_x"]
        fcols = ["u_a", "u_b", "u_c", "env_x"]
        n_fit, n_stage = 16, 12
        rng_nan = np.random.default_rng(4609)
        fit_v = 5.0 + rng_nan.normal(0.0, 1.0, size=(n_fit, len(cols)))
        stg_v = 5.0 + rng_nan.normal(0.0, 1.0, size=(n_stage, len(cols)))
        stg_fut = np.ones((n_stage, 2, len(fcols)), dtype=np.float64)
        stg_fut[:, :, 0] = 2.0
        stg_fut[:, :, 1] = 4.0
        stg_fut[:, :, 2] = 6.0
        stg_fut[:, :, 3] = 8.0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            pipe = _LinearSensitiveChronosPipe()
            seen_params: list[dict[str, Any]] = []

            def _inproc_worker(op: str, meta: Any, in_arrays: Any = None, **_kw: Any):
                assert op == "forecast_tsfm" and in_arrays is not None
                seen_params.append(dict(meta.get("params") or {}))
                with mock.patch.object(wm_mod, "_load_chronos", return_value=pipe):
                    fc, ginfo = wm_mod._run_tsfm_batch(
                        str(meta["model_id"]),
                        in_arrays["batch_windows"],
                        meta["spec"],
                        device="cpu",
                        params=meta["params"],
                        future_covariates=in_arrays.get("future_covariates"),
                        future_to_past_col_map=in_arrays.get("future_to_past_col_map"),
                        valid_lengths=in_arrays.get("valid_lengths"),
                    )
                return {"device_used": "cpu", "guard": ginfo}, {"forecasts": fc}

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_inproc_worker):
                    # Caller sets u_c to NaN AND passes per-target mask_future_columns={"y0": ["u_b"]}
                    sub_fut = stg_fut[0].copy()
                    sub_fut[:, 2] = np.nan
                    np.savez(ipc_dir / "nan_pt.npz", future_covariates=sub_fut)
                    resp = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 12,
                            "spec": spec,
                            "params": {
                                "future_columns": fcols,
                                "masked_future_columns": {"y0": ["u_b"]},
                            },
                            "ipc_file": "nan_pt.npz",
                        },
                        session_id="sess-nan-pt",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=np.arange(0, n_fit, dtype=np.int64),
                        fit_values=fit_v,
                        stage_time=np.arange(n_fit, n_fit + n_stage, dtype=np.int64),
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=0,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertTrue(resp["ok"], resp.get("error"))
                    self.assertEqual(len(seen_params), 1)
                    # u_c was globally dropped via auto-NaN AND y0 kept its per-target mask on u_b!
                    self.assertEqual(seen_params[0].get("future_columns"), ["u_a", "u_b", "env_x"])
                    self.assertEqual(seen_params[0].get("masked_future_columns"), {"y0": ["u_b"]})
            finally:
                broker.close()

    def test_warmup_key_lock_recovers_cache_hit_on_deadline_boundary_and_reports_lock_wait(self) -> None:
        """A waiter arriving at _warmup_key_lock records warmup_lock_wait_seconds and gets 0 GPU compute."""

        spec = {"targets": ["y0"], "horizons": [1]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            leader_in = threading.Event()
            release_leader = threading.Event()

            def _slow_leader(_op: str, _meta: Any, in_arrays: Any = None, **_kw: Any):
                leader_in.set()
                release_leader.wait(timeout=5.0)
                n_b = int(in_arrays["batch_windows"].shape[0])
                return {"device_used": "cuda", "guard": {}}, {"forecasts": np.full((n_b, 1, 1), 7.5)}

            common = {
                "stage": "model_selection",
                "columns": ["y0"],
                "fit_time": np.arange(0, 8, dtype=np.int64),
                "fit_values": np.ones((8, 1)),
                "stage_time": np.arange(8, 12, dtype=np.int64),
                "stage_values": np.ones((4, 1)),
                "step": "1h",
                "spec": spec,
                "context_length": 4,
            }
            out_leader: list[dict[str, Any]] = []
            out_waiter: list[dict[str, Any]] = []
            errs: list[BaseException] = []

            def _run_leader() -> None:
                try:
                    out_leader.append(broker.warmup_stage_tsfm("chronos3_cov", timeout=5.0, **common))
                except BaseException as exc:
                    errs.append(exc)

            def _run_waiter() -> None:
                try:
                    out_waiter.append(broker.warmup_stage_tsfm("chronos3_cov", timeout=5.0, **common))
                except BaseException as exc:
                    errs.append(exc)

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_slow_leader):
                    tl = threading.Thread(target=_run_leader)
                    tl.start()
                    self.assertTrue(leader_in.wait(timeout=3.0))
                    tw = threading.Thread(target=_run_waiter)
                    tw.start()
                    time.sleep(0.15)
                    release_leader.set()
                    tl.join(timeout=5.0)
                    tw.join(timeout=5.0)
                self.assertEqual(errs, [])
                self.assertEqual(len(out_leader), 1)
                self.assertEqual(len(out_waiter), 1)
                self.assertFalse(out_leader[0]["cache_hit"])
                self.assertGreaterEqual(out_leader[0]["gpu_compute_seconds"], 0.10)
                self.assertTrue(out_waiter[0]["cache_hit"])
                self.assertEqual(out_waiter[0]["gpu_compute_seconds"], 0.0)
                self.assertGreaterEqual(out_waiter[0]["warmup_lock_wait_seconds"], 0.10)
                self.assertGreaterEqual(out_waiter[0]["warmup_wait_seconds"], 0.10)
            finally:
                release_leader.set()
                broker.close()

    def test_touched_model_files_maintain_strict_core_purity_and_zero_domain_smells(self) -> None:
        base = Path(__file__).resolve().parents[1] / "src" / "ecogym" / "episodes" / "models"
        for fname in ("client_shim.py", "broker.py", "worker_main.py"):
            src = (base / fname).read_text(encoding="utf-8")
            smells = analyze_patch_smells(src, path=fname)
            hard = [s for s in smells if s.kind in ("schema_fingerprint", "domain_token")]
            self.assertEqual(hard, [], f"unexpected domain smells in {fname}: {hard}")


if __name__ == "__main__":
    unittest.main()
