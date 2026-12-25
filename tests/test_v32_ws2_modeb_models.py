"""V32 WS-2 regression tests for Mode B model layer (worker_main, broker, client_shim).

Covers all 9 WS-2 root-cause fixes: M1, M2, M3, M4, M5, M6, M7, M8, M10.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import tabular_features as tf_mod
from ecogym.episodes.models import worker_main as wm


def _load_installed_shim(tmp_dir: Path, mod_name: str = "_v32_ws2_shim") -> Any:
    shim_path = shim_mod.install_judge_shim(tmp_dir)
    spec = importlib.util.spec_from_file_location(mod_name, shim_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _register_sandbox_py_artifact(
    store: artifacts_mod.ArtifactStore,
    model_def_src: str,
    *,
    spec: dict[str, Any],
) -> str:
    reg = store.save(
        name="v32_ws2_sandbox_py",
        kind="sequence_custom",
        trainer="custom_py",
        weights={"dummy": np.array([1.0], dtype=np.float64)},
        config={"targets": list(spec.get("targets") or ()), "horizons": list(spec.get("horizons") or (1,))},
        feature_schema={},
        model_def=model_def_src,
        inference_track="sandbox_py",
        device_used="cpu",
    )
    return str(reg["digest"])


class TestV32WS2ModeBModels(unittest.TestCase):
    """Executable proofs for WS-2 fixes M1, M2, M3, M4, M5, M6, M7, M8, M10."""

    # ------------------------------------------------------------------ M1
    def test_m1_tsfm_nonneg_zero_guard_diurnal_and_active_future_controls(self) -> None:
        # 1) Diurnal 48h window (season_steps=24, daytime 450-500, 9h night tail = 0.0):
        #    must preserve sunrise forecasts matching apply_physical_postprocess!
        spec_diurnal = {
            "targets": ["y"],
            "horizons": [1, 2, 3, 4],
            "season_steps": 24,
            "bounds": {"y": [0.0, 2000.0]},
            "columns": [{"name": "y", "role": "target"}],
        }
        win = np.zeros((1, 48, 1), dtype=np.float64)
        win[0, 10:22, 0] = 480.0
        win[0, 34:39, 0] = 460.0
        # 9-hour nighttime zero tail: win[0, 39:48, 0] == 0.0
        sunrise = np.array([[[50.0, 200.0, 400.0, 500.0]]], dtype=np.float64)
        preds_guard = sunrise.copy()
        wm._apply_tsfm_nonneg_zero_guard(preds_guard, win, spec_diurnal, ["y"])
        post = tf_mod.apply_physical_postprocess({"y": [50.0, 200.0, 400.0, 500.0]}, win[0], spec=spec_diurnal)
        np.testing.assert_allclose(preds_guard[0, 0], [50.0, 200.0, 400.0, 500.0], atol=1e-12)
        np.testing.assert_allclose(preds_guard[0, 0], post["y"], atol=1e-12)

        # 2) True constant-zero 48h window with no active non-zero future control -> clamped to 0.0
        win_zero = np.zeros((1, 48, 1), dtype=np.float64)
        preds_drift = np.array([[[1.5, 2.5, 3.5, 4.5]]], dtype=np.float64)
        wm._apply_tsfm_nonneg_zero_guard(preds_drift, win_zero, spec_diurnal, ["y"])
        np.testing.assert_allclose(preds_drift[0, 0], [0.0, 0.0, 0.0, 0.0], atol=1e-12)

        # 3) Counterfactual active future control turning ON from zero-history segment -> NOT clamped;
        #    masked/blinded future control -> STILL clamped (zero invariance leak)!
        spec_ctrl = {
            "targets": ["y"],
            "horizons": [1, 2, 3, 4],
            "season_steps": 24,
            "bounds": {"y": [0.0, 2000.0]},
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "u_act", "role": "action"},
            ],
            "known_future_columns": ["u_act"],
        }
        win_ctrl = np.zeros((1, 48, 2), dtype=np.float64)
        fut_on = np.ones((1, 4, 1), dtype=np.float64)
        fut_off = np.zeros((1, 4, 1), dtype=np.float64)

        preds_on = np.array([[[12.0, 24.0, 36.0, 48.0]]], dtype=np.float64)
        wm._apply_tsfm_nonneg_zero_guard(preds_on, win_ctrl, spec_ctrl, ["y"], future_covariates=fut_on)
        np.testing.assert_allclose(preds_on[0, 0], [12.0, 24.0, 36.0, 48.0], atol=1e-12)

        preds_off = np.array([[[12.0, 24.0, 36.0, 48.0]]], dtype=np.float64)
        wm._apply_tsfm_nonneg_zero_guard(preds_off, win_ctrl, spec_ctrl, ["y"], future_covariates=fut_off)
        np.testing.assert_allclose(preds_off[0, 0], [0.0, 0.0, 0.0, 0.0], atol=1e-12)

        # Already-active past control throughout zero-target tail -> STILL clamped to 0.0
        win_already_on = win_ctrl.copy()
        win_already_on[0, :, 1] = 20.0
        preds_already_on = np.array([[[12.0, 24.0, 36.0, 48.0]]], dtype=np.float64)
        wm._apply_tsfm_nonneg_zero_guard(
            preds_already_on,
            win_already_on,
            spec_ctrl,
            ["y"],
            future_covariates=fut_on,
            future_to_past_col_map=[1],
        )
        np.testing.assert_allclose(preds_already_on[0, 0], [0.0, 0.0, 0.0, 0.0], atol=1e-12)

        for mask_params in (
            {"control_blind": True},
            {"control_mask": {"y": []}},
            {"mask_future_columns": ["u_act"]},
        ):
            preds_masked = np.array([[[12.0, 24.0, 36.0, 48.0]]], dtype=np.float64)
            wm._apply_tsfm_nonneg_zero_guard(
                preds_masked, win_ctrl, spec_ctrl, ["y"], future_covariates=fut_on, params=mask_params
            )
            np.testing.assert_allclose(preds_masked[0, 0], [0.0, 0.0, 0.0, 0.0], atol=1e-12)

    # ------------------------------------------------------------------ M6
    def test_m6_extract_chronos_point_median_quantile_and_h_equals_q(self) -> None:
        # 1) (B=2, Q=9, H=4): must pick median quantile q=4 (0.5), NOT q=0 (0.1)
        q_2_9_4 = np.empty((2, 9, 4), dtype=np.float64)
        for qk in range(9):
            q_2_9_4[:, qk, :] = 0.1 * (qk + 1)
        out_4 = wm._extract_chronos_point(q_2_9_4, None, n_items=2, pred_len=4)
        np.testing.assert_allclose(out_4, np.full((2, 4), 0.5), atol=1e-12)

        # 2) (B=2, Q=9, H=9): must pick median quantile q=4 across all 9 horizons (NOT slice quantiles!)
        q_2_9_9 = np.empty((2, 9, 9), dtype=np.float64)
        for b in range(2):
            for qk in range(9):
                for h in range(9):
                    q_2_9_9[b, qk, h] = b * 1000.0 + qk * 100.0 + h
        out_9 = wm._extract_chronos_point(q_2_9_9, None, n_items=2, pred_len=9)
        np.testing.assert_allclose(out_9[0], [400.0 + h for h in range(9)], atol=1e-12)
        np.testing.assert_allclose(out_9[1], [1400.0 + h for h in range(9)], atol=1e-12)

        # 3) Explicit predict_quantiles layout (B=2, H=9, Q=9) with quantile_axis=-1
        q_bhq = np.transpose(q_2_9_9, (0, 2, 1))
        out_bhq = wm._extract_chronos_point(q_bhq, None, n_items=2, pred_len=9, quantile_axis=-1)
        np.testing.assert_allclose(out_bhq[0], [400.0 + h for h in range(9)], atol=1e-12)
        np.testing.assert_allclose(out_bhq[1], [1400.0 + h for h in range(9)], atol=1e-12)

        # 4) List-of-tensors predict() fallback with (1, 9, 4) and (9, 4) items
        list_3d = [q_2_9_4[0][None, :, :], q_2_9_4[1][None, :, :]]
        out_l3 = wm._extract_chronos_point(list_3d, None, n_items=2, pred_len=4, quantile_axis=-2)
        np.testing.assert_allclose(out_l3, np.full((2, 4), 0.5), atol=1e-12)
        list_2d = [q_2_9_4[0], q_2_9_4[1]]
        out_l2 = wm._extract_chronos_point(list_2d, None, n_items=2, pred_len=4, quantile_axis=-2)
        np.testing.assert_allclose(out_l2, np.full((2, 4), 0.5), atol=1e-12)

    # ------------------------------------------------------------------ M2 (cov TSFMs)
    def test_m2_cov_tsfm_action_masking_chronos2_chronos3_tirex2(self) -> None:
        spec = {
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "season_steps": 24,
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "y1", "role": "target"},
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
                {"name": "temp", "role": "environment"},
            ],
            "known_future_columns": ["u0", "u1", "temp"],
        }
        rng = np.random.default_rng(11)
        # Base and perturbed windows / future covariates (perturb u0 & u1 separately)
        base_win = rng.normal(10.0, 1.0, size=(2, 24, 5)).astype(np.float64)
        base_fut = np.array(
            [
                [[1.0, 2.0, 20.0], [1.5, 2.5, 21.0]],
                [[2.0, 3.0, 22.0], [2.5, 3.5, 23.0]],
            ],
            dtype=np.float64,
        )
        f2p = np.array([2, 3, 4], dtype=np.int32)

        pert_u1_win = base_win.copy()
        pert_u1_win[:, :, 3] += 500.0
        pert_u1_fut = base_fut.copy()
        pert_u1_fut[:, :, 1] += 500.0

        pert_u0_win = base_win.copy()
        pert_u0_win[:, :, 2] += 500.0
        pert_u0_fut = base_fut.copy()
        pert_u0_fut[:, :, 0] += 500.0

        class _FakeChronosCovPipe:
            def predict_quantiles(self, inputs, prediction_length=2, quantile_levels=None, **_kw):
                means = []
                for item in inputs:
                    val = float(np.nanmean(item["target"]))
                    for pv in (item.get("past_covariates") or {}).values():
                        arr = np.asarray(pv, dtype=np.float64)
                        if np.any(np.isfinite(arr)):
                            val += 0.1 * float(np.nanmean(arr))
                    for fv in (item.get("future_covariates") or {}).values():
                        arr = np.asarray(fv, dtype=np.float64)
                        if np.any(np.isfinite(arr)):
                            val += 1.0 * float(np.nanmean(arr))
                    means.append(np.full((1, prediction_length), val, dtype=np.float64))
                return means, means

        # Verify chronos2_cov and chronos3_cov under control_mask, control_blind, mask_future_columns, action_policy
        with mock.patch.object(wm, "_load_chronos", return_value=_FakeChronosCovPipe()):
            for mid in ("chronos2_cov", "chronos3_cov"):
                cm_params = {"control_mask": {"y0": ["u0"], "y1": []}, "batch_size": 2}
                fc_base, _ = wm._run_tsfm_batch(
                    mid, base_win, spec, device="cpu", params=cm_params,
                    future_covariates=base_fut, future_to_past_col_map=f2p,
                )
                fc_u1, _ = wm._run_tsfm_batch(
                    mid, pert_u1_win, spec, device="cpu", params=cm_params,
                    future_covariates=pert_u1_fut, future_to_past_col_map=f2p,
                )
                fc_u0, _ = wm._run_tsfm_batch(
                    mid, pert_u0_win, spec, device="cpu", params=cm_params,
                    future_covariates=pert_u0_fut, future_to_past_col_map=f2p,
                )
                # u1 is masked for BOTH y0 and y1 (past & future) -> zero response!
                np.testing.assert_allclose(fc_base, fc_u1, atol=1e-10)
                # u0 is allowed for y0 (responds!), masked for y1 (zero response!)
                self.assertGreater(float(np.max(np.abs(fc_u0[:, 0, :] - fc_base[:, 0, :]))), 10.0)
                np.testing.assert_allclose(fc_base[:, 1, :], fc_u0[:, 1, :], atol=1e-10)

                # control_blind=True blocks BOTH u0 and u1 for all targets
                cb_params = {"control_blind": True, "batch_size": 2}
                fc_cb0, _ = wm._run_tsfm_batch(
                    mid, base_win, spec, device="cpu", params=cb_params,
                    future_covariates=base_fut, future_to_past_col_map=f2p,
                )
                fc_cb_u0, _ = wm._run_tsfm_batch(
                    mid, pert_u0_win, spec, device="cpu", params=cb_params,
                    future_covariates=pert_u0_fut, future_to_past_col_map=f2p,
                )
                fc_cb_u1, _ = wm._run_tsfm_batch(
                    mid, pert_u1_win, spec, device="cpu", params=cb_params,
                    future_covariates=pert_u1_fut, future_to_past_col_map=f2p,
                )
                np.testing.assert_allclose(fc_cb0, fc_cb_u0, atol=1e-10)
                np.testing.assert_allclose(fc_cb0, fc_cb_u1, atol=1e-10)

                # mask_future_columns=["u0"] blocks future u0 perturbation
                mf_params = {"mask_future_columns": ["u0"], "batch_size": 2}
                fc_mf0, _ = wm._run_tsfm_batch(
                    mid, base_win, spec, device="cpu", params=mf_params,
                    future_covariates=base_fut, future_to_past_col_map=f2p,
                )
                fc_mf_fut, _ = wm._run_tsfm_batch(
                    mid, base_win, spec, device="cpu", params=mf_params,
                    future_covariates=pert_u0_fut, future_to_past_col_map=f2p,
                )
                np.testing.assert_allclose(fc_mf0, fc_mf_fut, atol=1e-10)

                # action_policy={"y0": {"u1": "masked"}} + spec["probes"] expected_sign=0.0 on (y1, u0)
                spec_probe = {
                    **spec,
                    "probes": [{"target": "y1", "column": "u0", "expected_sign": 0.0}],
                }
                ap_params = {"action_policy": {"y0": {"u1": "masked"}}, "batch_size": 2}
                fc_ap0, _ = wm._run_tsfm_batch(
                    mid, base_win, spec_probe, device="cpu", params=ap_params,
                    future_covariates=base_fut, future_to_past_col_map=f2p,
                )
                fc_ap_u1, _ = wm._run_tsfm_batch(
                    mid, pert_u1_win, spec_probe, device="cpu", params=ap_params,
                    future_covariates=pert_u1_fut, future_to_past_col_map=f2p,
                )
                fc_ap_u0, _ = wm._run_tsfm_batch(
                    mid, pert_u0_win, spec_probe, device="cpu", params=ap_params,
                    future_covariates=pert_u0_fut, future_to_past_col_map=f2p,
                )
                np.testing.assert_allclose(fc_ap0[:, 0, :], fc_ap_u1[:, 0, :], atol=1e-10)
                np.testing.assert_allclose(fc_ap0[:, 1, :], fc_ap_u0[:, 1, :], atol=1e-10)

        # Verify tirex2 enforces the exact same per-target control_mask / control_blind filtering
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

        fake_torch = types.SimpleNamespace(from_numpy=lambda a: _FakeTensor(a))

        class _FakeTS:
            def __init__(self, target, past_covariates=None, future_covariates=None) -> None:
                self.target = target
                self.past_covariates = past_covariates
                self.future_covariates = future_covariates

        class _FakeTiRexModel:
            def forecast(self, ts_items, prediction_length=2, **_kw):
                outs = []
                for it in ts_items:
                    val = float(np.nanmean(it.target.numpy()))
                    if it.past_covariates is not None:
                        val += 0.1 * float(np.nanmean(it.past_covariates.numpy()))
                    if it.future_covariates is not None:
                        val += 1.0 * float(np.nanmean(it.future_covariates.numpy()))
                    outs.append(np.full((1, 1, prediction_length), val, dtype=np.float64))
                return outs

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm, "_load_tirex2", return_value=(_FakeTiRexModel(), _FakeTS)),
        ):
            cm_params = {"control_mask": {"y0": ["u0"], "y1": []}, "batch_size": 2}
            tx_base, _ = wm._run_tsfm_batch(
                "tirex2", base_win, spec, device="cpu", params=cm_params,
                future_covariates=base_fut, future_to_past_col_map=f2p,
            )
            tx_u1, _ = wm._run_tsfm_batch(
                "tirex2", pert_u1_win, spec, device="cpu", params=cm_params,
                future_covariates=pert_u1_fut, future_to_past_col_map=f2p,
            )
            tx_u0, _ = wm._run_tsfm_batch(
                "tirex2", pert_u0_win, spec, device="cpu", params=cm_params,
                future_covariates=pert_u0_fut, future_to_past_col_map=f2p,
            )
            np.testing.assert_allclose(tx_base, tx_u1, atol=1e-10)
            self.assertGreater(float(np.max(np.abs(tx_u0[:, 0, :] - tx_base[:, 0, :]))), 10.0)
            np.testing.assert_allclose(tx_base[:, 1, :], tx_u0[:, 1, :], atol=1e-10)

    # ------------------------------------------------------------------ M2 (ONNX)
    def test_m2_onnx_control_mask_fanout_and_fail_closed(self) -> None:
        spec = {
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "y1", "role": "target"},
            ],
            "known_future_columns": ["u0", "u1", "temp"],
            "known_future_specs": [
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
                {"name": "temp", "role": "environment"},
            ],
        }
        run_calls: list[np.ndarray] = []

        class _FakeOnnxSession:
            def run(self, _outs, feed):
                fut = np.asarray(feed["future"], dtype=np.float64)
                run_calls.append(fut.copy())
                # Output (1, 2, 2) where both targets depend on u0, u1, temp
                f0 = fut[0, :, 0]
                f1 = fut[0, :, 1]
                ft = fut[0, :, 2]
                y0_pred = 10.0 * f0 + 100.0 * f1 + ft
                y1_pred = 20.0 * f0 + 200.0 * f1 + 2.0 * ft
                return [np.stack([y0_pred, y1_pred], axis=0)[None, :, :]]

        fake_loaded = {
            "kind": "onnx",
            "device_used": "cpu",
            "session": _FakeOnnxSession(),
            "inputs": [
                ("history", "tensor(float)", [1, 4, 2]),
                ("future", "tensor(float)", [1, 2, 3]),
            ],
            "outputs": ["forecasts"],
            "trained_targets": ["y0", "y1"],
            "trained_horizons": [1, 2],
            "output_kind": "forecasts",
            "output_layout": "targets_first",
            "manifest_kind": "sequence_onnx",
        }
        hist = np.ones((4, 2), dtype=np.float64)
        fut_base = np.array([[1.0, 2.0, 5.0], [1.0, 2.0, 6.0]], dtype=np.float64)
        fut_pert_u1 = np.array([[1.0, 50.0, 5.0], [1.0, 50.0, 6.0]], dtype=np.float64)
        fut_pert_u0 = np.array([[50.0, 2.0, 5.0], [50.0, 2.0, 6.0]], dtype=np.float64)

        with mock.patch.object(wm, "_load_artifact_model_cached", return_value=fake_loaded):
            cm = {"y0": ["u0"], "y1": ["u1"]}
            out_base, _ = wm._predict_from_artifact(
                Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_base},
                device="cpu", spec=spec, future_columns=["u0", "u1", "temp"], control_mask=cm,
            )
            self.assertEqual(len(run_calls), 2)
            out_u1, _ = wm._predict_from_artifact(
                Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_pert_u1},
                device="cpu", spec=spec, future_columns=["u0", "u1", "temp"], control_mask=cm,
            )
            out_u0, _ = wm._predict_from_artifact(
                Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_pert_u0},
                device="cpu", spec=spec, future_columns=["u0", "u1", "temp"], control_mask=cm,
            )
            # y0 sees ONLY u0 + temp -> invariant to u1, sensitive to u0!
            np.testing.assert_allclose(out_base["forecasts"][0], [15.0, 16.0], atol=1e-9)
            np.testing.assert_allclose(out_u1["forecasts"][0], out_base["forecasts"][0], atol=1e-9)
            self.assertGreater(float(np.max(np.abs(out_u0["forecasts"][0] - out_base["forecasts"][0]))), 100.0)
            # y1 sees ONLY u1 + temp -> invariant to u0, sensitive to u1!
            np.testing.assert_allclose(out_base["forecasts"][1], [410.0, 412.0], atol=1e-9)
            np.testing.assert_allclose(out_u0["forecasts"][1], out_base["forecasts"][1], atol=1e-9)
            self.assertGreater(float(np.max(np.abs(out_u1["forecasts"][1] - out_base["forecasts"][1]))), 1000.0)

            # Name-mapped stitching when len(spec["targets"]) > len(onnx_output_targets)
            spec_superset = {**spec, "targets": ["y_missing", "y0", "y1"]}
            cm_sup = {"y_missing": [], "y0": ["u0"], "y1": ["u1"]}
            out_sup_base, meta_sup = wm._predict_from_artifact(
                Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_base},
                device="cpu", spec=spec_superset, future_columns=["u0", "u1", "temp"], control_mask=cm_sup,
            )
            out_sup_u1, _ = wm._predict_from_artifact(
                Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_pert_u1},
                device="cpu", spec=spec_superset, future_columns=["u0", "u1", "temp"], control_mask=cm_sup,
            )
            out_sup_u0, _ = wm._predict_from_artifact(
                Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_pert_u0},
                device="cpu", spec=spec_superset, future_columns=["u0", "u1", "temp"], control_mask=cm_sup,
            )
            self.assertEqual(meta_sup["targets"], ["y0", "y1"])
            np.testing.assert_allclose(out_sup_base["forecasts"][0], [15.0, 16.0], atol=1e-9)
            np.testing.assert_allclose(out_sup_u1["forecasts"][0], out_sup_base["forecasts"][0], atol=1e-9)
            np.testing.assert_allclose(out_sup_base["forecasts"][1], [410.0, 412.0], atol=1e-9)
            np.testing.assert_allclose(out_sup_u0["forecasts"][1], out_sup_base["forecasts"][1], atol=1e-9)

            # Fail closed when future_columns is missing for named allowed control_mask
            with self.assertRaises(ValueError):
                wm._predict_from_artifact(
                    Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_base},
                    device="cpu", spec={"targets": ["y0", "y1"], "horizons": [1, 2]},
                    control_mask={"y0": ["u0"]},
                )

            # Fail closed when non-forecast array output receives heterogeneous multi-target control_mask
            fake_arr_loaded = {**fake_loaded, "output_kind": "array", "manifest_kind": "tabular_onnx"}
            with (
                mock.patch.object(wm, "_load_artifact_model_cached", return_value=fake_arr_loaded),
                self.assertRaises(ValueError),
            ):
                wm._predict_from_artifact(
                    Path("fake.onnx"), {}, {"history_tail": hist, "future": fut_base},
                    device="cpu", spec=spec, future_columns=["u0", "u1", "temp"],
                    control_mask={"y0": ["u0"], "y1": []},
                )

    # ------------------------------------------------------------------ M2 & M3 (sandbox_py)
    def test_m2_and_m3_sandbox_py_dict_spec_columns_and_control_mask_all_4_paths(self) -> None:
        model_def_src = """
import numpy as np

def load_model(weights_path, manifest):
    return {"ok": True}

def predict(model, payload, spec):
    hist = np.asarray(payload["history_tail"], dtype=np.float64)
    fut = np.asarray(payload.get("future", np.zeros((2, 3), dtype=np.float64)), dtype=np.float64)
    # Deliberately index spec["columns"] positions: col 0 = y0, col 1 = y1, col 2 = exog
    last = hist[-1]
    y0_base = float(last[0]) + 0.1 * float(last[2])
    y1_base = float(last[1]) + 0.2 * float(last[2])
    y0 = [y0_base + 10.0 * float(fut[h, 0]) + 100.0 * float(fut[h, 1]) + float(fut[h, 2]) for h in range(2)]
    y1 = [y1_base + 20.0 * float(fut[h, 0]) + 200.0 * float(fut[h, 1]) + 2.0 * float(fut[h, 2]) for h in range(2)]
    return {"y0": y0, "y1": y1}
"""
        spec = {
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "columns": [
                {"name": "y0", "role": "target", "unit": "u"},
                {"name": "y1", "role": "target", "unit": "u"},
                {"name": "exog", "role": "environment", "unit": "u"},
            ],
            "known_future_columns": ["u0", "u1", "temp"],
            "known_future_specs": [
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
                {"name": "temp", "role": "environment"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            dig = _register_sandbox_py_artifact(store, model_def_src, spec=spec)
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=store)
            try:
                # Caller provides columns in REVERSED order vs dict-formatted spec["columns"] (M3!)
                rev_cols = ["exog", "y1", "y0"]
                fcols = ["u0", "u1", "temp"]
                fit_vals = np.array(
                    [[100.0, 20.0, 1.0], [110.0, 22.0, 2.0], [120.0, 24.0, 3.0]],
                    dtype=np.float64,
                )
                stg_vals = np.array(
                    [[130.0, 26.0, 4.0], [140.0, 28.0, 5.0]],
                    dtype=np.float64,
                )
                stg_fut = np.array(
                    [
                        [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]],
                        [[2.0, 5.0, 7.0], [3.0, 6.0, 8.0]],
                    ],
                    dtype=np.float64,
                )
                stg_fut_pert = stg_fut.copy()
                stg_fut_pert[:, :, 1] += 50.0  # perturb u1 (masked for y0 & y1)

                # M3: warmup_artifact_stage must reorder reversed columns identically to predict_artifact
                single_0, _ = broker.predict_artifact(
                    dig,
                    np.vstack([fit_vals, stg_vals[:1]]),
                    future=stg_fut[0],
                    columns=rev_cols,
                    future_columns=fcols,
                    spec=spec,
                )
                warmed_unmasked = broker.warmup_artifact_stage(
                    dig,
                    stage="validation",
                    columns=rev_cols,
                    fit_values=fit_vals,
                    stage_values=stg_vals,
                    spec=spec,
                    stage_future=stg_fut,
                    future_columns=fcols,
                )
                # At stage origin 0: y0=4.0, y1=26.0, exog=130.0 -> y0_base = 4.0 + 13.0 = 17.0
                np.testing.assert_allclose(warmed_unmasked["forecasts"][0, 0], single_0["y0"], atol=1e-12)
                np.testing.assert_allclose(warmed_unmasked["forecasts"][0, 1], single_0["y1"], atol=1e-12)

                # M2: control_mask={"y0": ["u0"], "y1": []} across ALL 4 sandbox_py paths
                cm = {"y0": ["u0"], "y1": []}
                full_h = np.vstack([fit_vals, stg_vals])
                all_fut = np.concatenate([np.zeros((3, 2, 3), dtype=np.float64), stg_fut], axis=0)
                all_fut_pert = np.concatenate([np.zeros((3, 2, 3), dtype=np.float64), stg_fut_pert], axis=0)

                # Path 1: predict_artifact
                p1_base, _ = broker.predict_artifact(
                    dig, full_h[:4], future=stg_fut[0], columns=rev_cols,
                    future_columns=fcols, spec=spec, control_mask=cm,
                )
                p1_pert, _ = broker.predict_artifact(
                    dig, full_h[:4], future=stg_fut_pert[0], columns=rev_cols,
                    future_columns=fcols, spec=spec, control_mask=cm,
                )
                # Expected at stage 0: y0_base=17.0 + 10*u0 + temp = [17+10+5=32, 17+20+6=43]
                #                      y1_base=26+26=52.0 + 2*temp = [52+10=62, 52+12=64]
                np.testing.assert_allclose(p1_base["y0"], [32.0, 43.0], atol=1e-12)
                np.testing.assert_allclose(p1_base["y1"], [62.0, 64.0], atol=1e-12)
                np.testing.assert_allclose(p1_pert["y0"], p1_base["y0"], atol=1e-12)
                np.testing.assert_allclose(p1_pert["y1"], p1_base["y1"], atol=1e-12)

                # Path 2: predict_artifact_prefix_oof
                p2_base, _ = broker.predict_artifact_prefix_oof(
                    dig, full_h, [3, 4], future=all_fut, columns=rev_cols,
                    future_columns=fcols, spec=spec, control_mask=cm,
                )
                p2_pert, _ = broker.predict_artifact_prefix_oof(
                    dig, full_h, [3, 4], future=all_fut_pert, columns=rev_cols,
                    future_columns=fcols, spec=spec, control_mask=cm,
                )
                np.testing.assert_allclose(p2_base[0]["y0"], p1_base["y0"], atol=1e-12)
                np.testing.assert_allclose(p2_base[0]["y1"], p1_base["y1"], atol=1e-12)
                np.testing.assert_allclose(p2_pert[0]["y0"], p2_base[0]["y0"], atol=1e-12)
                np.testing.assert_allclose(p2_pert[0]["y1"], p2_base[0]["y1"], atol=1e-12)

                # Path 3: predict_artifact_batch
                batch_base = [
                    {
                        "arrays": {"history_tail": full_h[:4], "future": stg_fut[0]},
                        "history_columns": rev_cols,
                        "future_columns": fcols,
                    },
                    {
                        "arrays": {"history_tail": full_h[:5], "future": stg_fut[1]},
                        "history_columns": rev_cols,
                        "future_columns": fcols,
                    },
                ]
                batch_pert = [
                    {
                        "arrays": {"history_tail": full_h[:4], "future": stg_fut_pert[0]},
                        "history_columns": rev_cols,
                        "future_columns": fcols,
                    },
                    {
                        "arrays": {"history_tail": full_h[:5], "future": stg_fut_pert[1]},
                        "history_columns": rev_cols,
                        "future_columns": fcols,
                    },
                ]
                p3_base, _ = broker.predict_artifact_batch(dig, batch_base, spec=spec, control_mask=cm)
                p3_pert, _ = broker.predict_artifact_batch(dig, batch_pert, spec=spec, control_mask=cm)
                np.testing.assert_allclose(p3_base[0]["y0"], p1_base["y0"], atol=1e-12)
                np.testing.assert_allclose(p3_base[0]["y1"], p1_base["y1"], atol=1e-12)
                np.testing.assert_allclose(p3_pert[0]["y0"], p3_base[0]["y0"], atol=1e-12)
                np.testing.assert_allclose(p3_pert[1]["y1"], p3_base[1]["y1"], atol=1e-12)

                # Path 4: warmup_artifact_stage
                p4_base = broker.warmup_artifact_stage(
                    dig, stage="validation", columns=rev_cols, fit_values=fit_vals,
                    stage_values=stg_vals, spec=spec, stage_future=stg_fut,
                    future_columns=fcols, control_mask=cm,
                )
                p4_pert = broker.warmup_artifact_stage(
                    dig, stage="validation", columns=rev_cols, fit_values=fit_vals,
                    stage_values=stg_vals, spec=spec, stage_future=stg_fut_pert,
                    future_columns=fcols, control_mask=cm,
                )
                np.testing.assert_allclose(p4_base["forecasts"][0, 0], p1_base["y0"], atol=1e-12)
                np.testing.assert_allclose(p4_base["forecasts"][0, 1], p1_base["y1"], atol=1e-12)
                np.testing.assert_allclose(p4_pert["forecasts"], p4_base["forecasts"], atol=1e-12)

                # Fail-closed when future_columns unavailable for named control_mask
                with self.assertRaises(ValueError):
                    broker.predict_artifact(
                        dig, full_h[:4], future=stg_fut[0], columns=rev_cols,
                        spec={"targets": ["y0", "y1"], "horizons": [1, 2]},
                        control_mask={"y0": ["u0"]},
                    )
            finally:
                broker.close()

    # ------------------------------------------------------------------ M4
    def test_m4_stage_dense_items_dense_nonfeaturized_and_chunked_prefix_oof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)

            # 1) Non-featurized builtin_ridge_mlp (feature_schema == {})
            x_tr = rng.normal(size=(80, 2))
            y_tr = 2.0 * x_tr[:, 0] - 3.0 * x_tr[:, 1] + 5.0
            tab_dir = root / "tab_unfeat"
            tab_res = wm._save_standalone_artifact(
                "builtin_ridge_mlp", "tabular_regressor",
                {"X_train": x_tr, "y_train": y_tr}, tab_dir,
                device="cpu", config={"steps": 0, "l2": 1e-4}, seed=0,
            )
            tab_wpath = Path(tab_res["weights_path"])
            tab_manifest = {
                "kind": "tabular_regressor",
                "trainer": "builtin_ridge_mlp",
                "config": tab_res["config"],
                "feature_schema": {},
            }
            hist_tab = np.column_stack([np.arange(20, dtype=np.float64), np.arange(20, dtype=np.float64) * 0.5])
            origins = np.array([5, 10, 15], dtype=np.int64)
            req_ipc = root / "req_tab.npz"
            resp_ipc = root / "resp_tab.npz"
            wm._save_npz(req_ipc, {"history": hist_tab, "origin_indices": origins})
            wm._handle_request(
                {
                    "op": "predict_artifact_batch",
                    "mode": "stage_dense",
                    "weights_path": str(tab_wpath),
                    "manifest": tab_manifest,
                    "spec": {"targets": ["y"], "horizons": [1]},
                    "max_tail": 10,
                    "req_ipc": str(req_ipc),
                    "resp_ipc": str(resp_ipc),
                },
                "cpu",
            )
            fc_tab = wm._load_npz(resp_ipc)["forecasts"]
            self.assertEqual(fc_tab.shape, (3, 1, 1))
            for idx_o, o_pos in enumerate(origins.tolist()):
                single_a, _ = wm._predict_from_artifact(
                    tab_wpath, tab_manifest, {"X_test": hist_tab[o_pos : o_pos + 1]}, device="cpu"
                )
                np.testing.assert_allclose(fc_tab[idx_o, 0, 0], float(single_a["predictions"][0]), atol=1e-10)

            # 2) Non-featurized builtin_seq (feature_schema == {}): zero crash + exact parity!
            seq_hist = np.column_stack([
                np.sin(np.linspace(0.0, 12.0, 120)) + 2.0,
                np.cos(np.linspace(0.0, 12.0, 120)),
            ])
            seq_spec = {"targets": ["y"], "horizons": [1, 2]}
            seq_dir = root / "seq_unfeat"
            seq_res = wm._save_standalone_artifact(
                "builtin_ridge_mlp", "sequence_forecaster",
                {"history": seq_hist}, seq_dir,
                device="cpu", config={"lookback": 8}, seed=0, spec=seq_spec,
            )
            seq_wpath = Path(seq_res["weights_path"])
            seq_manifest = {
                "kind": "sequence_forecaster",
                "trainer": "builtin_ridge_mlp",
                "config": seq_res["config"],
                "feature_schema": {},
            }
            req_seq = root / "req_seq.npz"
            resp_seq = root / "resp_seq.npz"
            wm._save_npz(req_seq, {"history": seq_hist, "origin_indices": np.array([20, 50, 90], dtype=np.int64)})
            wm._handle_request(
                {
                    "op": "predict_artifact_batch",
                    "mode": "stage_dense",
                    "weights_path": str(seq_wpath),
                    "manifest": seq_manifest,
                    "spec": seq_spec,
                    "max_tail": 24,
                    "req_ipc": str(req_seq),
                    "resp_ipc": str(resp_seq),
                },
                "cpu",
            )
            fc_seq = wm._load_npz(resp_seq)["forecasts"]
            self.assertEqual(fc_seq.shape, (3, 1, 2))
            for idx_o, o_pos in enumerate((20, 50, 90)):
                start_o = max(0, o_pos + 1 - 24)
                single_s, _ = wm._predict_from_artifact(
                    seq_wpath, seq_manifest, {"history_tail": seq_hist[start_o : o_pos + 1]},
                    device="cpu", spec=seq_spec,
                )
                np.testing.assert_allclose(fc_seq[idx_o], single_s["forecasts"], atol=1e-10)

            # items_dense on non-featurized builtin_seq also works without crashing!
            h3d = np.full((2, 24, 2), np.nan, dtype=np.float64)
            h3d[0, -12:] = seq_hist[9:21]
            h3d[1, -20:] = seq_hist[31:51]
            req_id = root / "req_id.npz"
            resp_id = root / "resp_id.npz"
            wm._save_npz(req_id, {"history_tail": h3d, "origin_valid_lengths": np.array([12, 20], dtype=np.int64)})
            wm._handle_request(
                {
                    "op": "predict_artifact_batch",
                    "mode": "items_dense",
                    "weights_path": str(seq_wpath),
                    "manifest": seq_manifest,
                    "spec": seq_spec,
                    "req_ipc": str(req_id),
                    "resp_ipc": str(resp_id),
                },
                "cpu",
            )
            out_id = wm._load_npz(resp_id)
            ref0, _ = wm._predict_from_artifact(
                seq_wpath, seq_manifest, {"history_tail": seq_hist[9:21]}, device="cpu", spec=seq_spec
            )
            ref1, _ = wm._predict_from_artifact(
                seq_wpath, seq_manifest, {"history_tail": seq_hist[31:51]}, device="cpu", spec=seq_spec
            )
            np.testing.assert_allclose(out_id["pred_0"], ref0["forecasts"], atol=1e-10)
            np.testing.assert_allclose(out_id["pred_1"], ref1["forecasts"], atol=1e-10)

            # 3) predict_artifact_prefix_oof chunks at 512 origins (600 origins -> 2 RPCs: 512 + 88)
            store = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            reg = store.save(
                name="v32_ws2_seq_unfeat",
                kind="sequence_forecaster",
                trainer="builtin_ridge_mlp",
                weights=seq_wpath,
                config=seq_res["config"],
                feature_schema={},
                device_used="cpu",
            )
            dig = str(reg["digest"])
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=store)
            try:
                long_hist = np.column_stack([
                    np.sin(np.linspace(0.0, 40.0, 650)) + 2.0,
                    np.cos(np.linspace(0.0, 40.0, 650)),
                ])
                many_origins = np.arange(30, 630, dtype=np.int64)  # 600 origins > 512
                chunk_sizes: list[int] = []
                orig_call = broker._worker_call_with_arrays

                def _spy_call(op, meta, arrays, **kw):
                    if op == "predict_artifact_batch" and meta.get("mode") == "stage_dense":
                        chunk_sizes.append(int(np.asarray(arrays["origin_indices"]).size))
                    return orig_call(op, meta, arrays, **kw)

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_spy_call):
                    outs, hit = broker.predict_artifact_prefix_oof(dig, long_hist, many_origins, spec=seq_spec)
                self.assertFalse(hit)
                self.assertEqual(len(outs), 600)
                self.assertEqual(chunk_sizes, [512, 88])
                # Verify parity across chunk boundary (origin index 511 vs 512)
                for pick in (0, 511, 512, 599):
                    o_val = int(many_origins[pick])
                    ref_s, _ = broker.predict_artifact(dig, long_hist[: o_val + 1], spec=seq_spec)
                    np.testing.assert_allclose(outs[pick]["y"], ref_s["y"], atol=1e-10)
            finally:
                broker.close()

    # ------------------------------------------------------------------ M5
    def test_m5_estimate_causal_action_monotonicity_staggered_sparse_targets(self) -> None:
        rng = np.random.default_rng(77)
        n = 200
        u_pos = rng.normal(size=n)
        u_neg = rng.normal(size=n)
        y0 = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            y0[i] = 0.5 * y0[i - 1] + 5.0 * u_pos[i] - 4.0 * u_neg[i] + rng.normal(0.0, 0.1)
        # y1 is sparse: finite only every 3rd step -> 2/3 rows have NaN in y1!
        y1 = np.full(n, np.nan, dtype=np.float64)
        y1[::3] = rng.normal(size=len(y1[::3]))
        hist = np.column_stack([y0, y1])
        fut = np.column_stack([u_pos, u_neg])

        est = wm.estimate_causal_action_monotonicity(
            [hist], futures=[fut], n_targets=2, horizons=[1, 2], action_indices=[0, 1]
        )
        self.assertIsNotNone(est)
        assert est is not None
        self.assertEqual(est[0][0], 1)
        self.assertEqual(est[1][0], -1)

        # Strictly staggered targets (ZERO rows where both y0 and y1 are finite simultaneously!)
        y0_even = np.full(n, np.nan, dtype=np.float64)
        y1_odd = np.full(n, np.nan, dtype=np.float64)
        y0_even[0] = 0.0
        y1_odd[1] = 0.0
        for i in range(2, n, 2):
            y0_even[i] = y0_even[i - 2] + 3.0 * u_pos[i] + rng.normal(0.0, 0.1)
        for i in range(3, n, 2):
            y1_odd[i] = y1_odd[i - 2] - 3.0 * u_pos[i] + rng.normal(0.0, 0.1)
        est_stag = wm.estimate_causal_action_monotonicity(
            [np.column_stack([y0_even, y1_odd])],
            futures=[u_pos[:, None]],
            n_targets=2,
            horizons=[2],
            action_indices=[0],
        )
        self.assertEqual(est_stag, [[1, -1]])

    # ------------------------------------------------------------------ M7
    def test_m7_stage_dense_cache_guards_time_extra_keys_and_exact_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shim = _load_installed_shim(root, "_v32_m7_shim")
            shim._clear_stage_dense_cache()
            spec = {"targets": ["y"], "horizons": [1]}
            hist_10 = np.arange(10, dtype=np.float64)[:, None]
            time_10 = np.arange(10, dtype=np.int64)
            fp_no_time = shim._origin_fingerprint(hist_10, None, None)
            fp_with_time = shim._origin_fingerprint(hist_10, None, None, time_10)

            ctx_no_time = shim._stage_cache_context_sig("dig_m7", spec, ["y"], [], [], {}, False, False, False)
            ctx_with_time = shim._stage_cache_context_sig("dig_m7", spec, ["y"], [], [], {}, False, False, True)
            shim._STAGE_DENSE_CACHE["k_notime"] = {
                "ctx_sig": ctx_no_time,
                "fp_len": 10,
                "exact_tail": True,
                "has_time": False,
                "targets": ["y"],
                "lookup": {fp_no_time: np.array([[99.0]], dtype=np.float64)},
            }
            shim._STAGE_DENSE_CACHE["k_withtime"] = {
                "ctx_sig": ctx_with_time,
                "fp_len": 10,
                "exact_tail": True,
                "has_time": True,
                "targets": ["y"],
                "lookup": {fp_with_time: np.array([[88.0]], dtype=np.float64)},
            }

            rpc_calls: list[dict[str, Any]] = []

            class _FakeRpc:
                @staticmethod
                def call(method, payload):
                    rpc_calls.append({"method": method, "payload": dict(payload)})
                    return {"ok": True, "result": {"output_kind": "forecasts", "forecasts": {"y": [7.0]}}}

            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            with (
                mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _FakeRpc}),
                mock.patch.dict(
                    os.environ,
                    {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)},
                    clear=False,
                ),
            ):
                # 1) Exact match (no time) -> cache hit (0 RPCs)
                out_hit = shim.predict_artifact("dig_m7", hist_10, history_columns=["y"], spec=spec)
                self.assertEqual(out_hit, {"y": [99.0]})
                self.assertEqual(len(rpc_calls), 0)

                # 2) Exact match (matching time=0..9) -> cache hit (0 RPCs)
                out_thit = shim.predict_artifact(
                    "dig_m7", {"history_tail": hist_10, "time": time_10}, history_columns=["y"], spec=spec
                )
                self.assertEqual(out_thit, {"y": [88.0]})
                self.assertEqual(len(rpc_calls), 0)

                # 3) Modified time (999000..999009) -> MUST miss & invoke RPC!
                out_mod_t = shim.predict_artifact(
                    "dig_m7",
                    {"history_tail": hist_10, "time": np.arange(999000, 999010, dtype=np.int64)},
                    history_columns=["y"],
                    spec=spec,
                )
                self.assertEqual(out_mod_t, {"y": [7.0]})
                self.assertEqual(len(rpc_calls), 1)

                # 4) Extra custom payload array -> MUST miss & invoke RPC!
                out_extra = shim.predict_artifact(
                    "dig_m7",
                    {"history_tail": hist_10, "custom_feature": np.ones((10, 4), dtype=np.float64)},
                    history_columns=["y"],
                    spec=spec,
                )
                self.assertEqual(out_extra, {"y": [7.0]})
                self.assertEqual(len(rpc_calls), 2)

                # 5) 25-row history (prefix -777.0 + matching 10-row suffix) with exact_tail=True -> MUST miss!
                hist_25 = np.vstack([np.full((15, 1), -777.0, dtype=np.float64), hist_10])
                out_long = shim.predict_artifact("dig_m7", hist_25, history_columns=["y"], spec=spec)
                self.assertEqual(out_long, {"y": [7.0]})
                self.assertEqual(len(rpc_calls), 3)

            # 6) End-to-end broker -> client_shim stage_dense_cache bundle populates exact_tail & has_time
            sb_src = """
import numpy as np

def load_model(weights_path, manifest):
    return {}

def predict(model, payload, spec):
    hist = np.asarray(payload["history_tail"], dtype=np.float64)
    t_arr = np.asarray(payload.get("time", np.arange(hist.shape[0])), dtype=np.int64)
    extra = float(np.sum(payload["custom_feature"])) if "custom_feature" in payload else 0.0
    return {"y": [float(np.mean(hist[:, 0])) + 0.001 * float(t_arr[-1]) + extra]}
"""
            sb_spec = {"targets": ["y"], "horizons": [1], "columns": [{"name": "y", "role": "target"}]}
            store = artifacts_mod.ArtifactStore(root / "arts_m7")
            cache = cache_mod.ModelCache(root / "cache_m7")
            sb_dig = _register_sandbox_py_artifact(store, sb_src, spec=sb_spec)
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=store)
            try:
                shim._clear_stage_dense_cache()
                fit_v = np.arange(10, dtype=np.float64)[:, None]
                stg_v = np.arange(10, 15, dtype=np.float64)[:, None]
                fit_t = np.arange(10, dtype=np.int64)
                stg_t = np.arange(10, 15, dtype=np.int64)
                e2e_rpcs: list[int] = []
                cur_p = [0]

                class _E2ERpc:
                    @staticmethod
                    def call(method, payload):
                        e2e_rpcs.append(1)
                        return broker.handle_judge_call(
                            method,
                            payload,
                            session_id="m7_e2e",
                            ipc_dir=ipc_dir,
                            stage="validation",
                            columns=["y"],
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=stg_t,
                            stage_values=stg_v,
                            step="1h",
                            spec=sb_spec,
                            position=cur_p[0],
                        )

                full_v = np.vstack([fit_v, stg_v])
                full_t = np.concatenate([fit_t, stg_t])
                with (
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _E2ERpc}),
                    mock.patch.dict(
                        os.environ,
                        {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    # Origin 0 with 5-row tail & matching time -> loads bundle (exact_tail=True, has_time=True)
                    cur_p[0] = 0
                    r0 = shim.predict_artifact(
                        sb_dig, {"history_tail": full_v[6:11], "time": full_t[6:11]},
                        history_columns=["y"], spec=sb_spec,
                    )
                    self.assertEqual(len(e2e_rpcs), 1)
                    # Origin 1 with 5-row tail & matching time -> O(1) cache hit (0 extra RPCs)!
                    cur_p[0] = 1
                    r1 = shim.predict_artifact(
                        sb_dig, {"history_tail": full_v[7:12], "time": full_t[7:12]},
                        history_columns=["y"], spec=sb_spec,
                    )
                    self.assertEqual(len(e2e_rpcs), 1)
                    self.assertAlmostEqual(r1["y"][0], float(np.mean(full_v[7:12])) + 0.001 * 11.0, places=9)
                    # Origin 1 with modified time -> bypasses cache and reflects modified time!
                    r1_t = shim.predict_artifact(
                        sb_dig, {"history_tail": full_v[7:12], "time": full_t[7:12] + 5000},
                        history_columns=["y"], spec=sb_spec,
                    )
                    self.assertEqual(len(e2e_rpcs), 2)
                    self.assertGreater(abs(r1_t["y"][0] - r1["y"][0]), 4.0)
                    # Origin 1 with 12-row tail (longer than fp_len=5!) -> bypasses exact_tail cache!
                    r1_long = shim.predict_artifact(
                        sb_dig, {"history_tail": full_v[:12], "time": full_t[:12]},
                        history_columns=["y"], spec=sb_spec,
                    )
                    self.assertEqual(len(e2e_rpcs), 3)
                    self.assertAlmostEqual(r1_long["y"][0], float(np.mean(full_v[:12])) + 0.001 * 11.0, places=9)
                    self.assertAlmostEqual(r0["y"][0], float(np.mean(full_v[6:11])) + 0.001 * 10.0, places=9)
            finally:
                broker.close()

    # ------------------------------------------------------------------ M8
    def test_m8_judge_forecast_tsfm_raw_history_slicing_modified_and_explicit_future(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shim = _load_installed_shim(root, "_v32_m8_shim")
            broker = broker_mod.ModelBroker(
                device="cpu",
                cache=cache_mod.ModelCache(root / "cache"),
                artifacts=artifacts_mod.ArtifactStore(root / "arts"),
            )
            try:
                ipc_dir = root / "ipc"
                ipc_dir.mkdir()
                fit_vals = np.arange(10, dtype=np.float64)[:, None]
                stg_vals = np.arange(10, 14, dtype=np.float64)[:, None]
                fit_fut = np.arange(10, dtype=np.float64).reshape(10, 1, 1) * 10.0
                spec = {"targets": ["y"], "horizons": [1], "columns": [{"name": "y", "role": "target"}]}

                seen_single: list[tuple[np.ndarray, np.ndarray | None]] = []
                seen_warmup: list[int] = []

                def _fake_forecast_tsfm(
                    _mid, hist, _spec, *, future_covariates=None, **_kw
                ):
                    h_arr = np.asarray(hist, dtype=np.float64)
                    f_arr = (
                        None
                        if future_covariates is None
                        else np.asarray(future_covariates, dtype=np.float64).copy()
                    )
                    seen_single.append((h_arr.copy(), f_arr))
                    val = float(h_arr[-1, 0]) + (float(f_arr[0, 0]) if (f_arr is not None and f_arr.size) else 0.0)
                    return {"y": [val]}, False

                def _fake_warmup(*_a, **_kw):
                    seen_warmup.append(1)
                    return {
                        "forecasts": np.array([[[100.0]], [[101.0]], [[102.0]], [[103.0]]], dtype=np.float64),
                        "cache_hit": True,
                        "device_used": "cpu",
                    }

                cur_pos: list[int | None] = [-1]
                cur_fit_fut: list[np.ndarray | None] = [fit_fut]

                class _JudgeRpc:
                    @staticmethod
                    def call(method, payload):
                        return broker.handle_judge_call(
                            method,
                            payload,
                            session_id="m8_sess",
                            ipc_dir=ipc_dir,
                            stage="validation",
                            columns=["y"],
                            fit_time=np.arange(10, dtype=np.int64),
                            fit_values=fit_vals,
                            stage_time=np.arange(10, 14, dtype=np.int64),
                            stage_values=stg_vals,
                            step="1h",
                            spec=spec,
                            position=cur_pos[0],
                            fit_future=cur_fit_fut[0],
                            stage_future=None,
                            future_columns=("u",),
                        )

                with (
                    mock.patch.object(broker, "forecast_tsfm", side_effect=_fake_forecast_tsfm),
                    mock.patch.object(broker, "warmup_stage_tsfm", side_effect=_fake_warmup),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _JudgeRpc}),
                    mock.patch.dict(
                        os.environ,
                        {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)},
                        clear=False,
                    ),
                ):
                    # 1) fit() slicing: fit_vals[:4] MUST see only 0..3 (last=3.0) + fit_future[3]=30.0 (zero leakage!)
                    cur_pos[0] = -1
                    cur_fit_fut[0] = fit_fut
                    out_slice = shim.forecast_tsfm("chronos2_cov", fit_vals[:4], spec, use_raw_history=True)
                    self.assertEqual(seen_single[-1][0].shape, (4, 1))
                    self.assertEqual(float(seen_single[-1][0][-1, 0]), 3.0)
                    self.assertIsNotNone(seen_single[-1][1])
                    assert seen_single[-1][1] is not None
                    np.testing.assert_allclose(seen_single[-1][1], [[30.0]], atol=1e-12)
                    self.assertAlmostEqual(out_slice["y"][0], 33.0)

                    # 2) Explicit future= when fit_future=stage_future=None MUST NOT be dropped!
                    cur_pos[0] = -1
                    cur_fit_fut[0] = None
                    out_expl = shim.forecast_tsfm(
                        "chronos2_cov",
                        fit_vals[:5],
                        spec,
                        future=np.array([[7.0]], dtype=np.float64),
                        use_raw_history=True,
                    )
                    self.assertEqual(seen_single[-1][0].shape, (5, 1))
                    self.assertIsNotNone(seen_single[-1][1])
                    assert seen_single[-1][1] is not None
                    np.testing.assert_allclose(seen_single[-1][1], [[7.0]], atol=1e-12)
                    self.assertAlmostEqual(out_expl["y"][0], 11.0)

                    # 3) predict() (position=2) with unmodified history -> hits fast warmup_stage_tsfm!
                    cur_pos[0] = 2
                    full_pos2 = np.vstack([fit_vals, stg_vals[:3]])
                    out_raw = shim.forecast_tsfm("chronos2_univar", full_pos2, spec, use_raw_history=True)
                    self.assertEqual(len(seen_warmup), 1)
                    self.assertAlmostEqual(out_raw["y"][0], 102.0)

                    # 4) predict() (position=2) with TRANSFORMED history and default use_raw_history=True ->
                    #    detects fingerprint mismatch and falls back to source="array" with transformed values!
                    transformed = full_pos2 * 2.0 + 50.0
                    out_trans = shim.forecast_tsfm("chronos2_univar", transformed, spec, use_raw_history=True)
                    self.assertEqual(len(seen_warmup), 1)  # did NOT serve stale warmup!
                    self.assertAlmostEqual(float(seen_single[-1][0][-1, 0]), float(transformed[-1, 0]))
                    self.assertAlmostEqual(out_trans["y"][0], float(transformed[-1, 0]))
            finally:
                broker.close()

    # ------------------------------------------------------------------ M10
    def test_m10_chunked_sequence_validation_and_vram_flush(self) -> None:
        # 1) _release_model_cache(keep_key=...) evicts GPU torch artifacts from _ARTIFACT_MODEL_LRU
        #    while preserving CPU artifacts, and flushes accelerator cache.
        saved_mc = dict(wm._MODEL_CACHE)
        saved_mdu = dict(wm._MODEL_DEVICE_USED)
        saved_lru = dict(wm._ARTIFACT_MODEL_LRU)
        try:
            wm._MODEL_CACHE.clear()
            wm._MODEL_DEVICE_USED.clear()
            wm._ARTIFACT_MODEL_LRU.clear()
            wm._MODEL_CACHE["chronos::old::cuda"] = object()
            wm._ARTIFACT_MODEL_LRU[("gpu_art", "cuda")] = {"kind": "torch_seq", "uses_torch": True}
            wm._ARTIFACT_MODEL_LRU[("cpu_art", "cpu")] = {"kind": "lgb", "uses_torch": False}
            flush_calls: list[int] = []
            with mock.patch.object(wm, "_clear_accelerator_cache", side_effect=lambda: flush_calls.append(1)):
                wm._release_model_cache(keep_key="chronos::new::cuda")
            self.assertNotIn(("gpu_art", "cuda"), wm._ARTIFACT_MODEL_LRU)
            self.assertIn(("cpu_art", "cpu"), wm._ARTIFACT_MODEL_LRU)
            self.assertEqual(len(flush_calls), 1)

            # 2) GPU train_standalone flushes _MODEL_CACHE & GPU _ARTIFACT_MODEL_LRU before training
            #    and calls _clear_accelerator_cache() in finally.
            wm._MODEL_CACHE["timesfm25::cuda::512::32"] = object()
            wm._ARTIFACT_MODEL_LRU[("gpu_art2", "cuda")] = {"kind": "pytorch_tabm", "uses_torch": True}
            pre_state: dict[str, int] = {}

            def _fake_save(*_a, **_kw):
                pre_state["model_cache_len"] = len(wm._MODEL_CACHE)
                pre_state["lru_len"] = len(wm._ARTIFACT_MODEL_LRU)
                return {
                    "weights_path": "w.safetensors",
                    "weights_filename": "w.safetensors",
                    "config": {},
                    "metrics": {},
                }

            with tempfile.TemporaryDirectory() as tmp:
                req_ipc = Path(tmp) / "tr.npz"
                wm._save_npz(req_ipc, {"history": np.ones((10, 2), dtype=np.float64)})
                flush_calls.clear()
                with (
                    mock.patch.object(wm, "_resolve_device", return_value="cuda"),
                    mock.patch.object(wm, "_save_standalone_artifact", side_effect=_fake_save),
                    mock.patch.object(wm, "_clear_accelerator_cache", side_effect=lambda: flush_calls.append(1)),
                ):
                    wm._handle_request(
                        {
                            "op": "train_standalone",
                            "trainer": "dlinear_revin",
                            "kind": "sequence_forecaster",
                            "req_ipc": str(req_ipc),
                            "output_dir": str(Path(tmp) / "out"),
                            "device": "cuda",
                        },
                        "cuda",
                    )
            self.assertEqual(pre_state["model_cache_len"], 0)
            self.assertEqual(pre_state["lru_len"], 0)
            self.assertGreaterEqual(len(flush_calls), 2)
        finally:
            wm._MODEL_CACHE.clear()
            wm._MODEL_CACHE.update(saved_mc)
            wm._MODEL_DEVICE_USED.clear()
            wm._MODEL_DEVICE_USED.update(saved_mdu)
            wm._ARTIFACT_MODEL_LRU.clear()
            wm._ARTIFACT_MODEL_LRU.update(saved_lru)

        # 3) _fit_sequence_estimator chunks validation forward passes by bs so OOM backoff shrinks
        #    validation too and computes exact weighted masked val_norm_mse (runs even without torch).
        class _MiniTensor:
            def __init__(self, arr: Any) -> None:
                self._arr = np.asarray(arr, dtype=np.float64)
                self.shape = self._arr.shape

            def __getitem__(self, idx: Any) -> _MiniTensor:
                return _MiniTensor(self._arr[idx])

            def __sub__(self, other: Any) -> _MiniTensor:
                o = other._arr if isinstance(other, _MiniTensor) else other
                return _MiniTensor(self._arr - o)

            def __truediv__(self, other: Any) -> _MiniTensor:
                o = other._arr if isinstance(other, _MiniTensor) else other
                return _MiniTensor(self._arr / o)

            def __mul__(self, other: Any) -> _MiniTensor:
                o = other._arr if isinstance(other, _MiniTensor) else other
                return _MiniTensor(self._arr * o)

            def __add__(self, other: Any) -> _MiniTensor:
                o = other._arr if isinstance(other, _MiniTensor) else other
                return _MiniTensor(self._arr + o)

            def sum(self) -> _MiniTensor:
                return _MiniTensor(np.sum(self._arr))

            def numel(self) -> int:
                return int(self._arr.size)

            def item(self) -> float:
                return float(self._arr.reshape(-1)[0])

            def detach(self) -> _MiniTensor:
                return self

            def cpu(self) -> _MiniTensor:
                return self

            def clone(self) -> _MiniTensor:
                return _MiniTensor(self._arr.copy())

            def to(self, _dev: Any) -> _MiniTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr.copy()

            def backward(self) -> None:
                return None

            def requires_grad_(self, _flag: bool) -> _MiniTensor:
                return self

        class _FakeOptim:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                pass

            def zero_grad(self, **_kw: Any) -> None:
                pass

            def step(self) -> None:
                pass

        import contextlib as _cl

        fake_torch_seq = types.SimpleNamespace(
            float32=np.float32,
            device=lambda d: types.SimpleNamespace(type=str(d).split(":")[0]),
            tensor=lambda a, **_kw: _MiniTensor(a),
            randperm=lambda n, **_kw: np.arange(int(n), dtype=np.int64),
            mean=lambda t: _MiniTensor(np.mean(t._arr)),
            clamp=lambda t, min=None: _MiniTensor(np.maximum(t._arr, min) if min is not None else t._arr),
            no_grad=_cl.nullcontext,
            manual_seed=lambda _s: None,
            cuda=types.SimpleNamespace(is_available=lambda: False),
            optim=types.SimpleNamespace(AdamW=_FakeOptim),
            nn=types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda *_a, **_kw: None)),
        )

        observed_eval_batch_sizes: list[int] = []
        observed_val_preds: list[tuple[np.ndarray, int]] = []

        class _FakeSeqNet:
            def __init__(self, n_targets: int, n_h: int) -> None:
                self.n_targets = n_targets
                self.n_h = n_h
                self.training = True
                self._w = _MiniTensor(np.array([1.0], dtype=np.float64))

            def to(self, _dev: Any) -> _FakeSeqNet:
                return self

            def train(self) -> None:
                self.training = True

            def eval(self) -> None:
                self.training = False

            def named_parameters(self):
                return [("w", self._w)]

            def parameters(self):
                return [self._w]

            def state_dict(self) -> dict[str, _MiniTensor]:
                return {"w": self._w}

            def load_state_dict(self, st: dict[str, _MiniTensor]) -> None:
                self._w = st["w"].clone()

            def __call__(self, y_w: _MiniTensor, _e_w: _MiniTensor, _f_w: Any = None) -> _MiniTensor:
                b_sz = int(y_w.shape[0])
                if not self.training:
                    observed_eval_batch_sizes.append(b_sz)
                    if b_sz > 8:
                        raise RuntimeError("CUDA out of memory during validation")
                pred = np.zeros((b_sz, self.n_h, self.n_targets), dtype=np.float64)
                if not self.training:
                    observed_val_preds.append((pred, b_sz))
                return _MiniTensor(pred)

        rng = np.random.default_rng(123)
        hist = rng.normal(size=(180, 2)).astype(np.float64)
        hist[5::7, 0] = np.nan  # sparse mask so masked validation weighting is exercised too!
        spec = {"targets": ["y"], "horizons": [1, 2]}
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch_seq}),
            mock.patch.object(
                wm,
                "_build_torch_sequence_net",
                side_effect=lambda _t, _lb, nt, _ne, nh, _c, **_kw: _FakeSeqNet(nt, nh),
            ),
        ):
            entry = wm._fit_sequence_estimator(
                "dlinear_revin",
                hist,
                spec,
                device="cuda",
                config={"lookback": 8, "epochs": 8, "batch_size": 16, "refit_full": False},
                seed=0,
            )
            # Compare exact weighted masked val_norm_mse against single-chunk validation (bs=1024, no OOM)
            class _NoOomSeqNet(_FakeSeqNet):
                def __call__(self, y_w: _MiniTensor, _e_w: _MiniTensor, _f_w: Any = None) -> _MiniTensor:
                    b_sz = int(y_w.shape[0])
                    return _MiniTensor(np.zeros((b_sz, self.n_h, self.n_targets), dtype=np.float64))

            with mock.patch.object(
                wm,
                "_build_torch_sequence_net",
                side_effect=lambda _t, _lb, nt, _ne, nh, _c, **_kw: _NoOomSeqNet(nt, nh),
            ):
                entry_ref = wm._fit_sequence_estimator(
                    "dlinear_revin",
                    hist,
                    spec,
                    device="cuda",
                    config={"lookback": 8, "epochs": 8, "batch_size": 1024, "refit_full": False},
                    seed=0,
                )
        self.assertTrue(observed_eval_batch_sizes, "validation forward pass must execute")
        # First attempt chunks val at bs=16 (NOT full n_val ~26), OOMs at 16, backs off to bs=8 and succeeds on cuda!
        self.assertEqual(max(observed_eval_batch_sizes), 16)
        self.assertIn(8, observed_eval_batch_sizes)
        self.assertEqual(float(entry["metrics"]["batch_size"]), 8.0)
        self.assertEqual(entry["device"], "cuda")
        self.assertNotIn("oom_fallback_cpu", entry["metrics"])
        self.assertAlmostEqual(
            float(entry["metrics"]["val_norm_mse"]),
            float(entry_ref["metrics"]["val_norm_mse"]),
            places=10,
        )


if __name__ == "__main__":
    unittest.main()
