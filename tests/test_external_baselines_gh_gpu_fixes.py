"""Unit tests for confirmed bug fixes in ``benchmarks/external_baselines/greenhouse_gpu.py``.

Covers:
1. Diurnal anchor-aligned known-future deltas (zero diurnal wave error on seasonal horizons
   ``h=6, 24``, exact persistence alignment on ``h=1``, strict zero future leakage, and
   safe handling of ``lookback < season_steps`` and ``max_h > season_steps``).
2. ``TimeXerRevINNet`` learnable variable-identity & modality embeddings distinguishing
   channel permutations across both known-future actuators and past exogenous channels,
   routine zero-delta neutrality, and actuator-specific learned responses.
3. ``DLinear_RevIN_Exog`` wiring past exogenous covariates (``uses_exog=True``), compact
   horizon-aligned future fusion head (replacing flattened ``max_h * n_fut``), and
   well-conditioned finite actuator perturbation responses invariant to target window volatility.
4. ``Online_Chronos2_Future_BiasCal`` transparent ``_CHRONOS_RAW_CACHE`` reuse timing
   metadata, probe cache-key isolation on future/history fingerprints, and point-in-time
   causal ``predict_probe_causal`` (zero end-of-stage bias leakage).
"""

from __future__ import annotations

import hashlib
import importlib.util
import unittest
from collections.abc import Mapping, Sequence
from typing import Any
from unittest.mock import patch

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_ML_DEPS = HAS_TORCH and HAS_PANDAS and HAS_SKLEARN

if HAS_ML_DEPS:
    import pandas as pd
    import torch
    from benchmarks.external_baselines import greenhouse_gpu as gh_gpu
    from benchmarks.external_baselines.greenhouse_cpu import _FitCausalSource


def _make_greenhouse_spec(
    *,
    horizons: Sequence[int] = (1, 6, 24),
    season_steps: int = 24,
    all_seasonal: bool = False,
) -> dict[str, Any]:
    targets = ["air_temperature", "vpd_kpa", "co2_concentration"]
    baselines: dict[str, str] = {}
    for t in targets:
        for h in horizons:
            if all_seasonal or int(h) in (6, 24):
                baselines[f"{t}@{int(h)}"] = "seasonal"
            else:
                baselines[f"{t}@{int(h)}"] = "persistence"
    return {
        "targets": targets,
        "horizons": [int(h) for h in horizons],
        "season_steps": int(season_steps),
        "baselines": baselines,
        "known_future_columns": [
            "heating_setpoint",
            "ventilation_setpoint",
            "co2_setpoint_effective",
            "nwp_outside_radiation",
        ],
        "future_pairings": {
            "nwp_outside_radiation": "outside_radiation",
        },
    }


def _make_synthetic_greenhouse_data(
    n_hours: int = 360,
    *,
    max_h: int = 24,
    pure_periodic: bool = False,
    seed: int = 7,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Build a synthetic hourly greenhouse DataFrame + aligned known-future dict."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-08-01 00:00:00", periods=n_hours, freq="1h")
    t = np.arange(n_hours, dtype=np.float64)
    diurnal = np.sin(2.0 * np.pi * t / 24.0)
    diurnal_cos = np.cos(2.0 * np.pi * t / 24.0)

    if pure_periodic:
        heat_sp = 20.0 + 3.0 * diurnal
        vent_sp = 23.0 + 2.5 * diurnal
        co2_sp = 600.0 + 150.0 * np.maximum(diurnal, 0.0)
        out_rad = 300.0 * np.maximum(diurnal, 0.0)
        out_temp = 15.0 + 5.0 * diurnal_cos
        pipe_temp = 35.0 + 4.0 * diurnal
        air_temp = 21.0 + 2.8 * diurnal
        vpd = 0.8 + 0.3 * np.maximum(diurnal, 0.0)
        co2 = 620.0 + 130.0 * np.maximum(diurnal, 0.0)
    else:
        # Realistic diurnal cycle + independent multi-hour overrides so models can learn actuator effects
        def _ar_override(scale: float, rho: float = 0.85) -> np.ndarray:
            arr = np.zeros(n_hours, dtype=np.float64)
            eps = rng.normal(0.0, scale, size=n_hours)
            for i in range(1, n_hours):
                arr[i] = rho * arr[i - 1] + eps[i]
            return arr

        heat_ov = _ar_override(0.7, rho=0.85)
        vent_ov = _ar_override(0.5, rho=0.85)
        co2_ov = _ar_override(65.0, rho=0.85)
        rad_ov = _ar_override(40.0, rho=0.75)

        heat_sp = 20.0 + 2.5 * diurnal + heat_ov
        vent_sp = 23.0 + 2.0 * diurnal + vent_ov
        co2_sp = 650.0 + 120.0 * np.maximum(diurnal, 0.0) + co2_ov
        out_rad = np.maximum(0.0, 280.0 * np.maximum(diurnal, 0.0) + rad_ov)
        out_temp = 16.0 + 4.0 * diurnal_cos + _ar_override(0.6, rho=0.9)
        pipe_temp = 36.0 + 3.5 * diurnal + 1.5 * heat_ov + rng.normal(0.0, 0.3, size=n_hours)

        # Actuator-specific causal physics:
        # - air_temperature driven strongly by heating_setpoint + ventilation_setpoint + radiation, NOT co2_sp
        # - vpd_kpa driven by heating_setpoint + radiation
        # - co2_concentration driven strongly by co2_setpoint_effective, NOT heating_setpoint
        air_temp = (
            20.5
            + 2.2 * diurnal
            + 0.75 * heat_ov
            + 0.25 * vent_ov
            + 0.004 * rad_ov
            + rng.normal(0.0, 0.12, size=n_hours)
        )
        vpd = np.clip(
            0.75 + 0.25 * np.maximum(diurnal, 0.0) + 0.08 * heat_ov + rng.normal(0.0, 0.02, size=n_hours),
            0.05,
            3.5,
        )
        co2 = np.clip(
            640.0 + 110.0 * np.maximum(diurnal, 0.0) + 0.85 * co2_ov + rng.normal(0.0, 10.0, size=n_hours),
            350.0,
            2500.0,
        )

    df = pd.DataFrame(
        {
            "air_temperature": air_temp,
            "vpd_kpa": vpd,
            "co2_concentration": co2,
            "heating_setpoint": heat_sp,
            "ventilation_setpoint": vent_sp,
            "co2_setpoint_effective": co2_sp,
            "outside_radiation": out_rad,
            "outside_temperature": out_temp,
            "pipe_temperature": pipe_temp,
        },
        index=idx,
    )

    # Exact causal future trajectory tables (T, max_h)
    src_map = {
        "heating_setpoint": heat_sp,
        "ventilation_setpoint": vent_sp,
        "co2_setpoint_effective": co2_sp,
        "nwp_outside_radiation": out_rad,
    }
    future: dict[str, np.ndarray] = {}
    for fcol, vals in src_map.items():
        mat = np.full((n_hours, max_h), np.nan, dtype=np.float64)
        for h in range(1, max_h + 1):
            mat[: n_hours - h, h - 1] = vals[h:]
        future[fcol] = mat
    return df, future


class _FakeCausalBatch:
    """Lightweight strictly causal batch double compatible with ``greenhouse_gpu`` predictors."""

    def __init__(
        self,
        df: Any,
        origin_indices: np.ndarray,
        future_dict: Mapping[str, np.ndarray] | None = None,
        future_pairings: Mapping[str, str] | None = None,
        *,
        task_ref: str = "greenhouse.test.unit@1",
        history_fingerprint: str | None = None,
    ) -> None:
        self._src = _FitCausalSource(
            df,
            np.asarray(origin_indices, dtype=np.int64),
            future_dict=future_dict,
            future_pairings=future_pairings,
        )
        self.task_ref = task_ref
        self.columns: tuple[str, ...] = tuple(str(c) for c in df.columns)
        self.col_index: dict[str, int] = {c: i for i, c in enumerate(self.columns)}
        self.origin_steps: np.ndarray = self._src.origin_steps.copy()
        self.origin_unix_steps: np.ndarray = self._src.origin_unix_steps.copy()
        self.n_origins: int = self._src.n_origins
        self.future_columns: tuple[str, ...] = self._src.future_columns
        self.has_known_future: bool = self._src.has_known_future
        self.max_horizon: int = self._src.max_horizon

        if self.has_known_future and self.n_origins > 0:
            ft = self._src.future_trajectory(self.future_columns, max_h=self.max_horizon)
            fp_arr = np.where(np.isfinite(ft), ft, -9.87654321e15)
            self.future_fingerprint: str = hashlib.sha256(fp_arr.tobytes()).hexdigest()[:16]
        else:
            self.future_fingerprint = "none"

        if history_fingerprint is not None:
            self.history_fingerprint = str(history_fingerprint)
        else:
            vals = df.to_numpy(dtype=np.float64, copy=False)
            h_arr = np.where(np.isfinite(vals), vals, -9.87654321e15)
            self.history_fingerprint = hashlib.sha256(h_arr.tobytes()).hexdigest()[:16]

    def lag(self, column: str, k: int) -> np.ndarray:
        return self._src.lag(column, k)

    def current(self, column: str) -> np.ndarray:
        return self._src.current(column)

    def window_matrix(self, columns: Sequence[str], lookback: int) -> np.ndarray:
        return self._src.window_matrix(columns, lookback)

    def future_trajectory(
        self,
        columns: Sequence[str] | None = None,
        max_h: int | None = None,
    ) -> np.ndarray:
        return self._src.future_trajectory(columns, max_h=max_h)


@unittest.skipUnless(HAS_ML_DEPS, "requires torch, pandas, and scikit-learn")
class TestGreenhouseGpuFixes(unittest.TestCase):
    def test_diurnal_anchor_delta_alignment_and_zero_leakage(self) -> None:
        spec = _make_greenhouse_spec(horizons=(1, 6, 24), season_steps=24)
        df, future = _make_synthetic_greenhouse_data(n_hours=240, max_h=24, pure_periodic=True)
        known_cols = list(spec["known_future_columns"])
        fut_stats = gh_gpu._fit_future_stats(df, future, known_cols, spec["future_pairings"])

        origins = np.arange(96, 180, dtype=np.int64)
        batch = _FakeCausalBatch(df, origins, future_dict=future, future_pairings=spec["future_pairings"])

        for arch in ("TimeXer_RevIN_Future", "DLinear_RevIN_Exog"):
            # Also verify short lookback (< season_steps=24) still aligns seasonal refs cleanly.
            for lb in (96, 12):
                pred = gh_gpu.DeepRevINTimeSeriesPredictor(spec, arch=arch, lookback=lb, device="cpu")
                meds = np.array([21.0, 0.8, 620.0], dtype=np.float64)
                _y, _anc, _e, _c, fut_win = pred._build_tensors(
                    batch,
                    meds,
                    live_exog=[],
                    exog_stats=None,
                    known_future_cols=known_cols,
                    fut_stats=fut_stats,
                )
                self.assertEqual(fut_win.shape, (len(origins), 24, len(known_cols)))
                # Pure 24h-periodic diurnal cycle -> zero diurnal wave error on seasonal steps (2..24, esp. h=6 & h=24)
                np.testing.assert_allclose(fut_win[:, 5, :], 0.0, atol=1e-5)  # h=6
                np.testing.assert_allclose(fut_win[:, 23, :], 0.0, atol=1e-5)  # h=24
                np.testing.assert_allclose(fut_win[:, 1:, :], 0.0, atol=1e-5)  # all seasonal steps 2..24

                # Persistence-anchored h=1 matches exact 1-hour step p(t+1) - p(t), NOT zero!
                kf_past, kf_fut = gh_gpu._extract_past_and_future_series(
                    batch, max(lb, 24), 24, known_cols, spec["future_pairings"], fut_stats, standardize=True
                )
                expected_h1 = (kf_fut[:, 0, :] - kf_past[:, -1, :]).astype(np.float32)
                np.testing.assert_allclose(fut_win[:, 0, :], expected_h1, atol=1e-5)
                self.assertGreater(float(np.max(np.abs(fut_win[:, 0, :]))), 0.1)

        # Future override shift test: +2.0 on heating_setpoint shifts fut_win by exact +2.0 / std
        fut_pert = {k: v.copy() for k, v in future.items()}
        fut_pert["heating_setpoint"] = fut_pert["heating_setpoint"] + 2.0
        batch_pert = _FakeCausalBatch(df, origins, future_dict=fut_pert, future_pairings=spec["future_pairings"])
        pred = gh_gpu.DeepRevINTimeSeriesPredictor(spec, arch="TimeXer_RevIN_Future", lookback=96, device="cpu")
        meds = np.array([21.0, 0.8, 620.0], dtype=np.float64)
        _, _, _, _, fw_base = pred._build_tensors(batch, meds, [], None, known_cols, fut_stats)
        _, _, _, _, fw_pert = pred._build_tensors(batch_pert, meds, [], None, known_cols, fut_stats)
        heat_idx = known_cols.index("heating_setpoint")
        expected_shift = float(2.0 / fut_stats[4][heat_idx])
        np.testing.assert_allclose(fw_pert[:, :, heat_idx] - fw_base[:, :, heat_idx], expected_shift, atol=1e-4)
        # Other channels remain bit-for-bit untouched
        for ci in range(len(known_cols)):
            if ci != heat_idx:
                np.testing.assert_array_equal(fw_pert[:, :, ci], fw_base[:, :, ci])

        # Strict zero future leakage: corrupting df rows strictly after origin t_0 must NOT alter tensors at t_0
        t0_idx = np.array([120], dtype=np.int64)
        df_corrupt = df.copy()
        df_corrupt.iloc[121:] = 9999.0
        b_clean = _FakeCausalBatch(df, t0_idx, future_dict=future, future_pairings=spec["future_pairings"])
        b_corrupt = _FakeCausalBatch(df_corrupt, t0_idx, future_dict=future, future_pairings=spec["future_pairings"])
        exog_cols = ["outside_temperature", "pipe_temperature"]
        exog_stats = gh_gpu._fit_exog_stats(df.iloc[:121], exog_cols)
        t_clean = pred._build_tensors(b_clean, meds, exog_cols, exog_stats, known_cols, fut_stats)
        t_corrupt = pred._build_tensors(b_corrupt, meds, exog_cols, exog_stats, known_cols, fut_stats)
        for arr_a, arr_b in zip(t_clean, t_corrupt, strict=True):
            np.testing.assert_array_equal(arr_a, arr_b)

        # Horizons > season_steps fallback must stay strictly causal (lag 0, never negative lag)
        spec_long = _make_greenhouse_spec(horizons=(1, 6, 36), season_steps=24)
        kf_p = np.arange(24, dtype=np.float64).reshape(1, 24, 1)
        kf_f = np.full((1, 36, 1), 100.0, dtype=np.float64)
        deltas_long = gh_gpu._compute_anchor_aligned_future_deltas(
            kf_p, kf_f, spec=spec_long, targets=spec_long["targets"], horizons=spec_long["horizons"]
        )
        self.assertEqual(deltas_long.shape, (1, 36, 1))
        # Steps s=25..36 (> season=24) subtract p(t) == 23.0
        np.testing.assert_allclose(deltas_long[0, 24:, 0], 100.0 - 23.0, atol=1e-5)

    def test_timexer_variable_embeddings_distinguish_channel_permutations(self) -> None:
        torch.manual_seed(42)
        nets = gh_gpu._build_revin_modules()
        net = nets["TimeXer_RevIN_Future"](
            seq_len=48,
            n_targets=3,
            n_exog=4,
            n_clock=4,
            n_horizons=3,
            n_fut=4,
            max_h=24,
            target_scales=[2.0, 0.3, 120.0],
        )
        net.eval()

        # Verify dedicated variable-identity and modality embeddings exist
        self.assertIsNotNone(net.target_var_emb)
        self.assertIsNotNone(net.exog_var_emb)
        self.assertIsNotNone(net.clock_var_emb)
        self.assertIsNotNone(net.fut_var_emb)
        self.assertIsNotNone(net.modality_emb)

        b = 4
        rng = np.random.default_rng(123)
        y_hist = torch.tensor(rng.normal(20.0, 2.0, size=(b, 48, 3)), dtype=torch.float32)
        anchor = torch.tensor(rng.normal(20.0, 1.0, size=(b, 3, 3)), dtype=torch.float32)
        exog_hist = torch.tensor(rng.normal(0.0, 1.0, size=(b, 48, 4)), dtype=torch.float32)
        clock_hist = torch.tensor(rng.uniform(-1.0, 1.0, size=(b, 48, 4)), dtype=torch.float32)
        fut_traj = torch.tensor(rng.normal(0.0, 1.0, size=(b, 24, 4)), dtype=torch.float32)

        with torch.no_grad():
            out_base = net(y_hist, anchor, exog_hist, clock_hist, fut_traj)
            out_fut_perm = net(y_hist, anchor, exog_hist, clock_hist, fut_traj[:, :, [1, 0, 2, 3]])
            out_exog_perm = net(y_hist, anchor, exog_hist[:, :, [1, 0, 2, 3]], clock_hist, fut_traj)

        fut_diff = float(torch.max(torch.abs(out_base - out_fut_perm)).item())
        exog_diff = float(torch.max(torch.abs(out_base - out_exog_perm)).item())
        self.assertGreater(fut_diff, 1e-4, "TimeXer must distinguish permuted known-future actuator channels")
        self.assertGreater(exog_diff, 1e-4, "TimeXer must distinguish permuted past exogenous channels")

        # Verify end-to-end training of TimeXer_RevIN_Future learns actuator-specific responses
        spec = _make_greenhouse_spec()
        df, future = _make_synthetic_greenhouse_data(n_hours=480, max_h=24, pure_periodic=False, seed=11)
        fit_df = df.iloc[:380]
        fit_fut = {k: v[:380].copy() for k, v in future.items()}
        pred = gh_gpu.DeepRevINTimeSeriesPredictor(
            spec,
            arch="TimeXer_RevIN_Future",
            lookback=48,
            device="cpu",
            batch_size=16,
            max_epochs=28,
            seed=0,
        )
        pred.fit(fit_df, future=fit_fut)
        self.assertGreater(pred.runtime_meta["n_exog_used"], 0)
        self.assertTrue(pred.runtime_meta["anchor_aligned_future"])

        eval_idx = np.arange(390, 440, dtype=np.int64)
        b_base = _FakeCausalBatch(df, eval_idx, future_dict=future, future_pairings=spec["future_pairings"])
        fut_heat = {k: v.copy() for k, v in future.items()}
        fut_heat["heating_setpoint"] = fut_heat["heating_setpoint"] + 2.0
        b_heat = _FakeCausalBatch(df, eval_idx, future_dict=fut_heat, future_pairings=spec["future_pairings"])

        fut_co2 = {k: v.copy() for k, v in future.items()}
        fut_co2["co2_setpoint_effective"] = fut_co2["co2_setpoint_effective"] + 200.0
        b_co2 = _FakeCausalBatch(df, eval_idx, future_dict=fut_co2, future_pairings=spec["future_pairings"])

        p_base = pred.predict_causal(b_base)
        p_heat = pred.predict_causal(b_heat)
        p_co2 = pred.predict_causal(b_co2)
        for d_map in (p_base, p_heat, p_co2):
            for arr in d_map.values():
                self.assertTrue(np.all(np.isfinite(arr)))

        d_temp_heat = float(np.mean(p_heat["air_temperature"] - p_base["air_temperature"]))
        d_temp_co2 = float(np.mean(p_co2["air_temperature"] - p_base["air_temperature"]))
        d_co2_co2 = float(np.mean(p_co2["co2_concentration"] - p_base["co2_concentration"]))
        self.assertGreater(d_temp_heat, 0.08, "heating_setpoint +2.0 should warm air_temperature")
        self.assertGreater(d_co2_co2, 10.0, "co2_setpoint_effective +200 should raise co2_concentration")
        self.assertLess(
            abs(d_temp_co2),
            0.25,
            "co2_setpoint_effective +200 should stay near-neutral on air_temperature",
        )
        pred.close()

        # Verify TimeXer_RevIN (v1, n_fut=0) also runs cleanly with variable embeddings
        pred_v1 = gh_gpu.DeepRevINTimeSeriesPredictor(
            spec, arch="TimeXer_RevIN", lookback=48, device="cpu", batch_size=32, max_epochs=5, seed=0
        )
        pred_v1.fit(fit_df.iloc[:200], future=None)
        p_v1 = pred_v1.predict_causal(b_base)
        for arr in p_v1.values():
            self.assertTrue(np.all(np.isfinite(arr)))
        pred_v1.close()

    def test_dlinear_revin_exog_wires_past_exog_and_well_conditioned_responses(self) -> None:
        spec = _make_greenhouse_spec()
        df, future = _make_synthetic_greenhouse_data(n_hours=480, max_h=24, pure_periodic=False, seed=19)
        fit_df = df.iloc[:380]
        fit_fut = {k: v[:380].copy() for k, v in future.items()}

        pred = gh_gpu.DeepRevINTimeSeriesPredictor(
            spec,
            arch="DLinear_RevIN_Exog",
            lookback=48,
            device="cpu",
            batch_size=16,
            max_epochs=28,
            seed=0,
        )
        self.assertTrue(pred.uses_exog, "DLinear_RevIN_Exog must wire past exog (uses_exog=True)")
        self.assertTrue(pred.uses_known_future)

        pred.fit(fit_df, future=fit_fut)
        self.assertGreater(len(pred.live_exog_), 0)
        self.assertEqual(pred.runtime_meta["n_exog_used"], len(pred.live_exog_))
        self.assertGreater(pred.runtime_meta["n_exog_used"], 0)
        self.assertTrue(pred.runtime_meta["anchor_aligned_future"])
        self.assertLessEqual(pred.runtime_meta["refit_epochs"], pred.runtime_meta["refit_epoch_cap"])
        self.assertGreaterEqual(pred.runtime_meta["refit_epochs"], 2)

        # Verify compact horizon-aligned fusion head (2 * n_fut per horizon, NOT max_h * n_fut)
        model = pred.model_
        self.assertIsNotNone(model)
        n_fut = len(pred.known_future_cols_)
        self.assertEqual(model.fut_heads[0][0].in_features, 2 * n_fut)
        self.assertGreater(model.exog_feat_dim, 0)

        # Verify past exog actually affects model predictions (not ignored)
        eval_idx = np.arange(390, 440, dtype=np.int64)
        b_base = _FakeCausalBatch(df, eval_idx, future_dict=future, future_pairings=spec["future_pairings"])
        y_w, anc_w, e_w, c_w, f_w = pred._build_tensors(
            b_base,
            pred.target_medians_,
            pred.live_exog_,
            pred.exog_stats_,
            pred.known_future_cols_,
            pred.fut_stats_,
        )
        self.assertEqual(e_w.shape[2], len(pred.live_exog_))
        e_pert = e_w.copy()
        e_pert[:, -1, :] = e_pert[:, -1, :] + 10.0
        with torch.no_grad():
            o_base = model(
                torch.from_numpy(y_w),
                torch.from_numpy(anc_w),
                torch.from_numpy(e_w),
                torch.from_numpy(c_w),
                torch.from_numpy(f_w),
            )
            o_exog = model(
                torch.from_numpy(y_w),
                torch.from_numpy(anc_w),
                torch.from_numpy(e_pert),
                torch.from_numpy(c_w),
                torch.from_numpy(f_w),
            )
        self.assertGreater(float(torch.max(torch.abs(o_exog - o_base)).item()), 1e-4)

        # Verify finite, physically positive actuator perturbation responses
        fut_heat = {k: v.copy() for k, v in future.items()}
        fut_heat["heating_setpoint"] = fut_heat["heating_setpoint"] + 2.0
        b_heat = _FakeCausalBatch(df, eval_idx, future_dict=fut_heat, future_pairings=spec["future_pairings"])

        fut_co2 = {k: v.copy() for k, v in future.items()}
        fut_co2["co2_setpoint_effective"] = fut_co2["co2_setpoint_effective"] + 200.0
        b_co2 = _FakeCausalBatch(df, eval_idx, future_dict=fut_co2, future_pairings=spec["future_pairings"])

        p_base = pred.predict_causal(b_base)
        p_heat = pred.predict_causal(b_heat)
        p_co2 = pred.predict_causal(b_co2)
        for d_map in (p_base, p_heat, p_co2):
            for arr in d_map.values():
                self.assertTrue(np.all(np.isfinite(arr)))

        d_temp_heat = float(np.mean(p_heat["air_temperature"] - p_base["air_temperature"]))
        d_temp_co2 = float(np.mean(p_co2["air_temperature"] - p_base["air_temperature"]))
        d_co2_co2 = float(np.mean(p_co2["co2_concentration"] - p_base["co2_concentration"]))
        self.assertGreater(d_temp_heat, 0.15, "heating_setpoint +2.0 should warm air_temperature")
        self.assertGreater(d_co2_co2, 20.0, "co2_setpoint_effective +200 should raise co2_concentration")
        self.assertLess(
            abs(d_temp_co2),
            0.25,
            "co2_setpoint_effective +200 should stay near-neutral on air_temperature",
        )

        # Conditioning check: actuator perturbation delta must NOT explode with 10x volatile target window std!
        y_calm = y_w[:4].copy()
        y_vol = y_calm.mean(axis=1, keepdims=True) + 10.0 * (y_calm - y_calm.mean(axis=1, keepdims=True))
        f_plus = f_w[:4].copy()
        f_plus[:, :, pred.known_future_cols_.index("heating_setpoint")] += 2.0
        with torch.no_grad():
            d_calm = (
                model(
                    torch.from_numpy(y_calm),
                    torch.from_numpy(anc_w[:4]),
                    torch.from_numpy(e_w[:4]),
                    torch.from_numpy(c_w[:4]),
                    torch.from_numpy(f_plus),
                )
                - model(
                    torch.from_numpy(y_calm),
                    torch.from_numpy(anc_w[:4]),
                    torch.from_numpy(e_w[:4]),
                    torch.from_numpy(c_w[:4]),
                    torch.from_numpy(f_w[:4]),
                )
            )
            d_vol = (
                model(
                    torch.from_numpy(y_vol),
                    torch.from_numpy(anc_w[:4]),
                    torch.from_numpy(e_w[:4]),
                    torch.from_numpy(c_w[:4]),
                    torch.from_numpy(f_plus),
                )
                - model(
                    torch.from_numpy(y_vol),
                    torch.from_numpy(anc_w[:4]),
                    torch.from_numpy(e_w[:4]),
                    torch.from_numpy(c_w[:4]),
                    torch.from_numpy(f_w[:4]),
                )
            )
        np.testing.assert_allclose(d_calm.numpy(), d_vol.numpy(), rtol=1e-4, atol=1e-3)

        # Extreme spike resilience: +500 sigma future spike remains finite and smoothly bounded
        f_spike = f_w[:4].copy()
        f_spike[:, :, 0] = 500.0
        with torch.no_grad():
            o_spike = model(
                torch.from_numpy(y_w[:4]),
                torch.from_numpy(anc_w[:4]),
                torch.from_numpy(e_w[:4]),
                torch.from_numpy(c_w[:4]),
                torch.from_numpy(f_spike),
            ).numpy()
        self.assertTrue(np.all(np.isfinite(o_spike)))
        self.assertLess(float(np.max(np.abs(o_spike - anc_w[:4]))), 5000.0)
        pred.close()

    def test_online_chronos2_cache_metadata_and_point_in_time_probes(self) -> None:
        spec = _make_greenhouse_spec()
        df, future = _make_synthetic_greenhouse_data(n_hours=240, max_h=24, pure_periodic=False, seed=29)
        fit_df = df.iloc[:120]
        fit_fut = {k: v[:120].copy() for k, v in future.items()}
        eval_idx = np.arange(120, 210, dtype=np.int64)
        full_batch = _FakeCausalBatch(df, eval_idx, future_dict=future, future_pairings=spec["future_pairings"])

        call_counter = {"n": 0}

        def _fake_predict_chunk(
            self_pred: Any,
            pipe: Any,
            chunk: Sequence[dict[str, Any]],
            bs: int,
            is_bolt: bool,
        ) -> tuple[np.ndarray, dict[str, Any], str]:
            del pipe, bs, is_bolt
            call_counter["n"] += 1
            # Deterministic batch-independent frozen base with a deliberate -4.0 systematic bias
            # plus mild sensitivity to future_covariates so cache-miss perturbations differ.
            rows = []
            for it in chunk:
                last_y = float(it["target"][-1])
                fut_cov = it.get("future_covariates") or {}
                heat_bias = 0.0
                if "heating_setpoint" in fut_cov:
                    heat_bias = 0.1 * float(np.nanmean(fut_cov["heating_setpoint"]) - 20.0)
                rows.append(np.full(self_pred.max_h, last_y - 4.0 + heat_bias, dtype=np.float64))
            return np.vstack(rows), {"cross_learning": False}, "quantile_grid_mean_9"

        saved_cache = dict(gh_gpu._CHRONOS_RAW_CACHE)
        gh_gpu._CHRONOS_RAW_CACHE.clear()
        try:
            with (
                patch.object(gh_gpu, "_load_chronos_pipeline", return_value=(object(), "fp32")),
                patch.object(gh_gpu.ChronosTSFMPredictor, "_predict_chunk", _fake_predict_chunk),
            ):
                # 1. Fresh upstream Chronos2_FutureCov populates _CHRONOS_RAW_CACHE
                base_pred = gh_gpu.ChronosTSFMPredictor(
                    spec,
                    model_id="amazon/chronos-2",
                    use_covariates=True,
                    use_future_covariates=True,
                    context_length=48,
                    device="cpu",
                    batch_size=32,
                )
                base_pred.fit(fit_df, future=fit_fut)
                base_out = base_pred.predict_causal(full_batch)
                self.assertFalse(base_pred.runtime_meta["chronos_raw_cache_hit"])
                self.assertFalse(base_pred.runtime_meta["upstream_base_cache_reused"])
                self.assertEqual(base_pred.runtime_meta["chronos_raw_cache_misses"], 1)
                self.assertEqual(base_pred.runtime_meta["chronos_raw_cache_hits"], 0)
                self.assertEqual(base_pred.runtime_meta["runtime_mode"], "fresh_chronos_raw_future_cov")
                self.assertEqual(base_pred.runtime_meta["wall_time_scope"], "end_to_end_inference")
                upstream_s = base_pred.runtime_meta["upstream_base_inference_seconds"]
                self.assertIsInstance(upstream_s, float)
                self.assertGreaterEqual(upstream_s, 0.0)
                calls_after_base = call_counter["n"]
                self.assertGreater(calls_after_base, 0)

                # Repeated sub-batch (e.g., counterfactual probe base call) hitting _CHRONOS_RAW_CACHE
                # on a fresh upstream ChronosTSFMPredictor must NOT flip upstream_base_cache_reused to True.
                probe_sub = _FakeCausalBatch(
                    df, eval_idx[:4], future_dict=future, future_pairings=spec["future_pairings"]
                )
                _ = base_pred.predict_causal(probe_sub)  # cache miss on new 4-origin subset
                _ = base_pred.predict_causal(probe_sub)  # cache hit on repeated 4-origin subset
                self.assertFalse(base_pred.runtime_meta["chronos_raw_cache_hit"])
                self.assertFalse(base_pred.runtime_meta["upstream_base_cache_reused"])
                self.assertEqual(base_pred.runtime_meta["chronos_raw_cache_hits"], 1)
                self.assertEqual(base_pred.runtime_meta["chronos_raw_cache_misses"], 2)
                self.assertEqual(base_pred.runtime_meta["runtime_mode"], "fresh_chronos_raw_future_cov")
                self.assertEqual(base_pred.runtime_meta["wall_time_scope"], "end_to_end_inference")
                self.assertEqual(base_pred.runtime_meta["upstream_base_inference_seconds"], upstream_s)

                # 2. Online_Chronos2_Future_BiasCal immediately hits _CHRONOS_RAW_CACHE with transparent metadata
                online_pred = gh_gpu.OnlineChronos2BiasCalPredictor(
                    spec,
                    model_id="amazon/chronos-2",
                    use_covariates=True,
                    use_future_covariates=True,
                    context_length=48,
                    device="cpu",
                    batch_size=32,
                    alpha_bias=0.1,
                    shrink_k=2.0,
                    min_eff_blocks=2.0,
                )
                self.assertTrue(online_pred.point_in_time_probes)
                online_pred.fit(fit_df, future=fit_fut)
                # Pre-online probe call must work cleanly with zero adjustment
                early_batch = _FakeCausalBatch(
                    df, eval_idx[:3], future_dict=future, future_pairings=spec["future_pairings"]
                )
                pre_probe = online_pred.predict_probe_causal(early_batch)
                for tname in spec["targets"]:
                    np.testing.assert_allclose(pre_probe[tname], base_out[tname][:3], atol=1e-9)

                # Reset cache-hit counter via fit() and run online pass on full_batch -> hits cache!
                online_pred.fit(fit_df, future=fit_fut)
                calls_before_online = call_counter["n"]
                online_out = online_pred.predict_online_causal(full_batch)
                self.assertEqual(call_counter["n"], calls_before_online, "Online pass should reuse _CHRONOS_RAW_CACHE")

                meta = online_pred.runtime_meta
                self.assertTrue(meta["chronos_raw_cache_hit"])
                self.assertTrue(meta["upstream_base_cache_reused"])
                self.assertEqual(meta["upstream_base_inference_seconds"], upstream_s)
                self.assertIsNotNone(meta["estimated_unamortized_wall_seconds"])
                self.assertGreaterEqual(meta["estimated_unamortized_wall_seconds"], upstream_s)
                self.assertEqual(meta["runtime_mode"], "cached_frozen_base_causal_ewma")
                self.assertEqual(meta["wall_time_scope"], "incremental_calibration_only_cache_hit")
                self.assertTrue(meta["point_in_time_probes"])
                self.assertIn("_CHRONOS_RAW_CACHE", meta["timing_note"])

                # 3. Point-in-time causal probe evaluation: early origins must NOT receive end-of-stage final_adj_!
                self.assertEqual(online_pred.origin_adj_steps_.shape, (len(eval_idx),))
                np.testing.assert_allclose(online_pred.origin_adj_["air_temperature"][0], 0.0, atol=1e-12)
                self.assertGreater(
                    float(abs(online_pred.final_adj_["air_temperature"][0])),
                    0.5,
                    "Expected substantial end-of-stage bias calibration after 90 biased steps",
                )

                probe_early = online_pred.predict_probe_causal(early_batch)
                for tname in spec["targets"]:
                    # Exact parity with causal online predictions at early origins (zero end-of-stage leakage!)
                    np.testing.assert_allclose(probe_early[tname], online_out[tname][:3], atol=1e-9)
                    # Strictly different from end-of-stage final_adj_ shifted predictions on horizon 1
                    end_stage_wrong = base_out[tname][:3, 0] + online_pred.final_adj_[tname][0]
                    if abs(online_pred.final_adj_[tname][0]) > 0.2:
                        self.assertGreater(
                            float(np.max(np.abs(probe_early[tname][:, 0] - end_stage_wrong))),
                            0.2,
                        )

                # Full-batch unperturbed probe must match predict_online_causal bit-for-bit
                probe_full = online_pred.predict_probe_causal(full_batch)
                for tname in spec["targets"]:
                    np.testing.assert_allclose(probe_full[tname], online_out[tname], atol=1e-12)

                # 4. Perturbed future or perturbed history MUST miss _CHRONOS_RAW_CACHE
                calls_before_pert = call_counter["n"]
                fut_pert = {k: v.copy() for k, v in future.items()}
                fut_pert["heating_setpoint"] = fut_pert["heating_setpoint"] + 5.0
                pert_fut_batch = _FakeCausalBatch(
                    df, eval_idx, future_dict=fut_pert, future_pairings=spec["future_pairings"]
                )
                pert_fut_out = online_pred.predict_probe_causal(pert_fut_batch)
                self.assertGreater(call_counter["n"], calls_before_pert, "Perturbed future must bypass cache")
                self.assertGreater(
                    float(np.max(np.abs(pert_fut_out["air_temperature"] - online_out["air_temperature"]))),
                    0.1,
                )

                calls_before_hist = call_counter["n"]
                pert_hist_batch = _FakeCausalBatch(
                    df,
                    eval_idx,
                    future_dict=future,
                    future_pairings=spec["future_pairings"],
                    history_fingerprint="perturbed_history_fp",
                )
                _ = online_pred.predict_probe_causal(pert_hist_batch)
                self.assertGreater(
                    call_counter["n"],
                    calls_before_hist,
                    "Perturbed history_fingerprint must bypass cache",
                )

                # 5. Standalone Online_Chronos2_Future_BiasCal (cold cache) reports fresh end-to-end scope
                gh_gpu._CHRONOS_RAW_CACHE.clear()
                cold_online = gh_gpu.OnlineChronos2BiasCalPredictor(
                    spec,
                    model_id="amazon/chronos-2",
                    use_covariates=True,
                    use_future_covariates=True,
                    context_length=48,
                    device="cpu",
                    batch_size=32,
                )
                cold_online.fit(fit_df, future=fit_fut)
                _ = cold_online.predict_online_causal(full_batch)
                self.assertFalse(cold_online.runtime_meta["chronos_raw_cache_hit"])
                self.assertFalse(cold_online.runtime_meta["upstream_base_cache_reused"])
                self.assertEqual(cold_online.runtime_meta["runtime_mode"], "fresh_frozen_base_causal_ewma")
                self.assertEqual(cold_online.runtime_meta["wall_time_scope"], "end_to_end_base_plus_calibration")
        finally:
            gh_gpu._CHRONOS_RAW_CACHE.clear()
            gh_gpu._CHRONOS_RAW_CACHE.update(saved_cache)


if __name__ == "__main__":
    unittest.main()
