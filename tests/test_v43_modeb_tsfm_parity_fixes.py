"""V43 regression & adversarial tests for all 6 Mode B TSFM parity & correctness fixes:

1. Covariate cap (10 -> 32), live peer-target priority, dead-peer exclusion, permutation invariance.
2. 9-quantile grid mean (0.1..0.9) over q50 pipeline mean for Chronos-2/3 & Chronos-Bolt.
3. Wide robust spike guard (trimmed std, IQR==0 rare binary, 1e6 fit glitch, heavy-tailed) + separate
   ``fit_min`` non-negativity zero-guard so negative ``fit_lo`` never disables zero-clamping.
4. Strictly causal per-origin imputation of paired past & future covariates + 100%-NaN omission
   (preserving low-fit-cov actions & counterfactual probe perturbations, zero cross-batch coupling).
5. Domain-agnostic, segment-barrier-aware drift/sawtooth filter (drops clocks/counters/midnight
   sawtooth while preserving segmented panel ``culture_day``, seasonal hydro/lake trends, actions).
6. T4 ``is_bf16_supported(including_emulation=False)`` + TiRex-2 quantile mean, fit-only covariate
   standardization, safe joint multivariate + heterogeneous ``control_mask`` fallback.
7. Cache versioning (``tsfm_prep_version`` 7/8/9) across warmup, single-origin, and batched TSFM.
"""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes.models import catalog as catalog_mod
from ecogym.episodes.models import worker_main as wm
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    DEFAULT_MAX_TSFM_COVARIATES,
    ModelBroker,
    _fit_tsfm_stats,
    _select_tsfm_covariates,
)
from ecogym.episodes.models.cache import ModelCache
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


class TestV43Fix1CovariateCapAndPeerPriority(unittest.TestCase):
    def test_catalog_and_broker_default_max_covariates_is_32(self) -> None:
        self.assertEqual(DEFAULT_MAX_TSFM_COVARIATES, 32)
        for mid in ("chronos3_cov", "chronos2_cov", "tirex2"):
            dparams = dict(catalog_mod.MODEL_CATALOG[mid].default_params)
            self.assertEqual(dparams.get("max_covariates"), 32, mid)

    def test_live_peer_targets_prioritized_dead_peers_excluded_and_permutation_invariant(self) -> None:
        rng = np.random.default_rng(4301)
        n = 120
        # 3 targets: y0, y1 (live, weakly correlated with y0), y2 (all-NaN dead!)
        # + 5 exog columns strongly correlated with y0
        z = rng.normal(size=n)
        y0 = z + 0.1 * rng.normal(size=n)
        y1 = 0.25 * z + rng.normal(size=n)
        y2_dead = np.full(n, np.nan)
        exogs = [0.85 * z + (0.2 + 0.05 * j) * rng.normal(size=n) for j in range(5)]
        fit_vals = np.column_stack([y0, y1, y2_dead, *exogs])
        cols = ["y0", "y1", "y2", "e0", "e1", "e2", "e3", "e4"]
        spec = {
            "targets": ["y0", "y1", "y2"],
            "columns": [{"name": c, "role": "state"} for c in cols],
        }
        stats = _fit_tsfm_stats(fit_vals, n_targets=3, columns=cols, spec=spec)

        # At small k=2: live peer y1 (idx 1) MUST be reserved ahead of stronger exogs; dead y2 (idx 2) excluded!
        sel2 = _select_tsfm_covariates(
            fit_vals, n_targets=3, live_mask=stats["live_exog_mask"], max_covariates=2, columns=cols, spec=spec
        )
        assert sel2 is not None
        self.assertIn(1, sel2[0].tolist())
        self.assertNotIn(2, sel2[0].tolist())

        # Even when k >= n_cols (len(cands) <= k), dead peer y2 MUST still be excluded!
        sel32 = _select_tsfm_covariates(
            fit_vals, n_targets=3, live_mask=stats["live_exog_mask"], max_covariates=32, columns=cols, spec=spec
        )
        assert sel32 is not None
        self.assertIn(1, sel32[0].tolist())
        self.assertNotIn(2, sel32[0].tolist())

        # worker_main single-window fallback also prioritizes live peer y1 and skips dead y2
        resolved = wm._resolve_target_cov_indices(
            0,
            fit_vals.shape[1],
            fit_vals[None, :, :],
            live_exog_mask=stats["live_exog_mask"],
            selected_cov_indices=None,
            max_covariates=2,
            n_targets=3,
        )
        self.assertIn(1, resolved)
        self.assertNotIn(2, resolved)

        # Column-permutation invariance: permuting exogenous columns selects the exact same physical column names!
        perm_exog = [4, 1, 3, 0, 2]
        perm_order = [0, 1, 2, *[3 + p for p in perm_exog]]
        fit_perm = fit_vals[:, perm_order]
        cols_perm = [cols[i] for i in perm_order]
        spec_perm = {
            "targets": ["y0", "y1", "y2"],
            "columns": [{"name": c, "role": "state"} for c in cols_perm],
        }
        stats_p = _fit_tsfm_stats(fit_perm, n_targets=3, columns=cols_perm, spec=spec_perm)
        sel_orig = _select_tsfm_covariates(
            fit_vals, n_targets=3, live_mask=stats["live_exog_mask"], max_covariates=3, columns=cols, spec=spec
        )
        sel_perm = _select_tsfm_covariates(
            fit_perm,
            n_targets=3,
            live_mask=stats_p["live_exog_mask"],
            max_covariates=3,
            columns=cols_perm,
            spec=spec_perm,
        )
        assert sel_orig is not None and sel_perm is not None
        names_orig = {cols[c] for c in sel_orig[0].tolist() if c >= 0}
        names_perm = {cols_perm[c] for c in sel_perm[0].tolist() if c >= 0}
        self.assertEqual(names_orig, names_perm)


class TestV43Fix2NineQuantileGridMean(unittest.TestCase):
    def test_chronos_23_and_bolt_request_9_quantiles_and_return_mean_not_q50_median(self) -> None:
        # Skewed 9-quantile grid: q50 = 2.0, exact mean = (1+1+1+1+2+10+20+30+40)/9 = 106/9
        skew_q = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float64)
        expected_mean = float(np.mean(skew_q))
        seen_q_levels: list[list[float]] = []

        class _SkewedChronos2Pipe:
            def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size=1, cross_learning=False):
                del batch_size, cross_learning
                seen_q_levels.append(list(quantile_levels))
                q_list = []
                m_list = []
                for it in inputs:
                    base = float(np.nanmean(it["target"]))
                    # Real Chronos2Pipeline returns list of (1, H, Q) quantiles and (1, H) q50 "mean"!
                    q_shape = (1, prediction_length, len(quantile_levels))
                    q_item = np.broadcast_to(base + skew_q[None, None, :], q_shape).copy()
                    m_item = np.full((1, prediction_length), base + 2.0, dtype=np.float64)
                    q_list.append(q_item)
                    m_list.append(m_item)
                return q_list, m_list

        class _SkewedBoltPipe:
            def predict_quantiles(self, *, context, prediction_length, quantile_levels):
                seen_q_levels.append(list(quantile_levels))
                b = len(context)
                # (B, H, Q) quantiles + (B, H) q50 mean
                q = np.broadcast_to(skew_q[None, None, :], (b, prediction_length, len(quantile_levels))).copy()
                m = np.full((b, prediction_length), 2.0, dtype=np.float64)
                return q, m

        windows = np.array(
            [[[10.0], [10.0], [10.0], [10.0]], [[20.0], [20.0], [20.0], [20.0]]],
            dtype=np.float64,
        )
        spec = {"targets": ["y"], "horizons": [1, 2]}

        for mid in ("chronos3_cov", "chronos2_cov", "chronos3_univar"):
            seen_q_levels.clear()
            with mock.patch.object(wm, "_load_chronos", return_value=_SkewedChronos2Pipe()):
                fc, ginfo = wm._run_tsfm_batch(mid, windows, spec, device="cpu", params={"batch_size": 4})
            self.assertEqual(seen_q_levels[0], list(wm._CHRONOS_QUANTILE_GRID))
            self.assertEqual(ginfo.get("point_extract_mode"), "quantile_grid_mean_9")
            # Must equal base + 106/9 (~11.778), NOT base + 2.0 (q50)!
            np.testing.assert_allclose(fc[0, 0], [10.0 + expected_mean] * 2, atol=1e-6)
            np.testing.assert_allclose(fc[1, 0], [20.0 + expected_mean] * 2, atol=1e-6)

        seen_q_levels.clear()
        with mock.patch.object(wm, "_load_chronos", return_value=_SkewedBoltPipe()):
            fc_b, ginfo_b = wm._run_tsfm_batch("chronos_bolt", windows, spec, device="cpu", params={"batch_size": 4})
        self.assertEqual(seen_q_levels[0], list(wm._CHRONOS_QUANTILE_GRID))
        self.assertEqual(ginfo_b.get("point_extract_mode"), "quantile_grid_mean_9")
        np.testing.assert_allclose(fc_b[:, 0, :], expected_mean, atol=1e-6)

    def test_extract_chronos_point_h_equals_q_and_fallback_to_mean_when_quantiles_nan(self) -> None:
        # H == Q == 9 with asymmetric quantiles: verify quantile_axis=-1 vs -2 disambiguation!
        skew_q = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 10.0, 20.0, 54.0], dtype=np.float64)  # mean = 10.0, q50 = 1.0
        q_bhq = np.empty((2, 9, 9), dtype=np.float64)
        for h in range(9):
            q_bhq[:, h, :] = skew_q[None, :] + float(h)
        out_bhq = wm._extract_chronos_point(q_bhq, None, n_items=2, pred_len=9, quantile_axis=-1)
        np.testing.assert_allclose(out_bhq[0], [10.0 + h for h in range(9)], atol=1e-12)

        q_bqh = np.transpose(q_bhq, (0, 2, 1))
        out_bqh = wm._extract_chronos_point(q_bqh, None, n_items=2, pred_len=9, quantile_axis=-2)
        np.testing.assert_allclose(out_bqh[0], [10.0 + h for h in range(9)], atol=1e-12)

        # Fallback to mean when quantiles is all-NaN
        nan_q = np.full((2, 4, 9), np.nan, dtype=np.float64)
        mean_arr = np.full((2, 4), 7.25, dtype=np.float64)
        out_fb = wm._extract_chronos_point(nan_q, mean_arr, n_items=2, pred_len=4, quantile_axis=-1)
        np.testing.assert_allclose(out_fb, 7.25, atol=1e-12)


class TestV43Fix3SpikeGuardAndFitMinZeroGuard(unittest.TestCase):
    def test_wide_spike_guard_handles_binary_iqr0_fit_glitch_and_heavy_tail(self) -> None:
        rng = np.random.default_rng(4303)
        n = 200
        y = np.abs(rng.normal(5.0, 1.0, size=n))
        # col 1: normal continuous sensor (seasonal shift preserved, 1e6 glitch clipped)
        normal_col = 20.0 + rng.normal(0.0, 2.0, size=n)
        # col 2: rare binary {0, 1} with p_one=0.005 (1 one out of 200 -> IQR==0, p01==p99==0)
        rare_bin = np.zeros(n, dtype=np.float64)
        rare_bin[10] = 1.0
        # col 3: continuous sensor containing ONE 1e6 glitch inside fit!
        glitched_fit = 5.0 + rng.normal(0.0, 1.0, size=n)
        glitched_fit[0] = 1e6
        # col 4: heavy-tailed lognormal hydrology discharge
        hydro_q = np.exp(rng.normal(2.0, 1.2, size=n))

        fit = np.column_stack([y, normal_col, rare_bin, glitched_fit, hydro_q])
        stats = _fit_tsfm_stats(fit, n_targets=1)

        # Normal sensor preserves seasonal shift (+10) while catching 1e6 glitch
        self.assertLess(stats["fit_lo"][1], 10.0)
        self.assertGreater(stats["fit_hi"][1], 30.0)
        self.assertLess(stats["fit_hi"][1], 100.0)

        # Rare binary {0, 1} NEVER collapsed!
        self.assertLessEqual(stats["fit_lo"][2], 0.0)
        self.assertGreaterEqual(stats["fit_hi"][2], 1.0)
        self.assertLess(stats["fit_hi"][2], 10.0)

        # Glitched fit STILL catches 1e5 stage glitch (trimmed std is not exploded by single 1e6 point!)
        self.assertLess(stats["fit_hi"][3], 1e5)

        # Heavy-tailed hydrology catches 1e5 glitch while preserving normal high flows (> p99)
        self.assertGreater(stats["fit_hi"][4], float(np.quantile(hydro_q, 0.99)))
        self.assertLess(stats["fit_hi"][4], 1e5)

    def test_fit_min_preserves_nonneg_zero_guard_when_wide_fit_lo_is_negative(self) -> None:
        # Target y0 is non-negative [0.5 .. 10.0] with NO explicit spec["bounds"].
        # Wide spike guard sets fit_lo[0] < 0, which previously would disable zero-guard!
        # Target y1 takes genuinely negative values [-5.0 .. 5.0] and must NOT be zero-clamped.
        rng = np.random.default_rng(4304)
        fit = np.column_stack([
            np.abs(rng.normal(3.0, 1.5, size=100)) + 0.1,
            rng.normal(0.0, 2.0, size=100),
        ])
        stats = _fit_tsfm_stats(fit, n_targets=2)
        self.assertLess(float(stats["fit_lo"][0]), 0.0)  # wide spike bound goes negative!
        self.assertGreaterEqual(float(stats["fit_min"][0]), 0.0)  # raw fit min is >= 0!
        self.assertLess(float(stats["fit_min"][1]), -1.0)  # y1 is genuinely signed!

        windows = np.zeros((1, 24, 2), dtype=np.float64)  # both targets identically 0.0 in window
        preds = np.array([[[0.4, 0.8], [0.4, 0.8]]], dtype=np.float64)
        spec = {"targets": ["biomass", "signed_flux"], "horizons": [1, 2]}
        wm._apply_tsfm_nonneg_zero_guard(
            preds,
            windows,
            spec,
            ["biomass", "signed_flux"],
            fit_lo=stats["fit_lo"],
            fit_min=stats["fit_min"],
        )
        # Non-negative y0 MUST be clamped to 0.0 via fit_min even though fit_lo[0] < 0!
        np.testing.assert_array_equal(preds[0, 0], [0.0, 0.0])
        # Signed y1 MUST NOT be clamped!
        np.testing.assert_allclose(preds[0, 1], [0.4, 0.8])


class TestV43Fix4CausalFutureImputationAndNanOmission(unittest.TestCase):
    def test_chronos_omits_100pct_nan_activates_on_probe_imputes_intermittent_and_zero_cross_batch(self) -> None:
        # Columns: 0=y, 1=dead_action (100% NaN in fit & past), 2=intermittent_action (NaNs in past & future)
        n_fit = 40
        fit = np.column_stack([
            np.linspace(20.0, 22.0, n_fit),
            np.full(n_fit, np.nan),  # 100%-NaN in fit (AiCU heating_setpoint pattern)
            np.where(np.arange(n_fit) % 2 == 0, 18.0, np.nan),  # intermittent in fit
        ])
        spec = {
            "targets": ["y"],
            "horizons": [1, 2, 3],
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "dead_act", "role": "action"},
                {"name": "live_act", "role": "action"},
            ],
            "known_future_columns": ["dead_act", "live_act"],
        }
        stats = _fit_tsfm_stats(fit, n_targets=1, columns=["y", "dead_act", "live_act"], spec=spec)
        self.assertTrue(np.isnan(stats["fit_min"][1]))
        self.assertEqual(float(stats["fit_medians"][1]), 0.0)

        # Two origins:
        # Origin 0: dead_act is 100%-NaN in past & future -> MUST be omitted!
        #           live_act has leading NaN, 19.5 at t-2, NaN at t-1, NaN at h=1, 21.0 at h=2, NaN at h=3
        # Origin 1: dead_act receives a counterfactual probe (+25.0) in future -> MUST activate!
        windows = np.full((2, 6, 3), np.nan, dtype=np.float64)
        windows[:, :, 0] = 20.0
        windows[0, :, 2] = [np.nan, 17.0, np.nan, 19.5, np.nan, np.nan]  # causal imp -> [18, 17, 17, 19.5, 19.5, 19.5]
        windows[1, :, 2] = [22.0, 22.0, 22.0, 22.0, 22.0, 22.0]
        fut_cov = np.full((2, 3, 2), np.nan, dtype=np.float64)
        fut_cov[0, :, 1] = [np.nan, 21.0, np.nan]  # causal ffill from last_past=19.5 -> [19.5, 21.0, 21.0]
        fut_cov[1, :, 0] = [25.0, 25.0, 25.0]  # counterfactual probe on dead_act!
        fut_cov[1, :, 1] = [24.0, 24.0, 24.0]
        f2p = np.array([1, 2], dtype=np.int32)

        captured_items: list[dict[str, Any]] = []

        class _CapturingChronosPipe:
            def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size=1, cross_learning=False):
                del batch_size, cross_learning
                # Capture full batch call (len==2) after 2-item independence check
                captured_items.append(list(inputs))
                q_list = []
                for it in inputs:
                    val = float(np.nanmean(it["target"]))
                    for fv in (it.get("future_covariates") or {}).values():
                        val += float(np.nanmean(fv))
                    q_list.append(np.full((1, prediction_length, len(quantile_levels)), val, dtype=np.float64))
                return q_list, None

        # Explicitly include col_2 in selected_cov_indices to prove paired past_cov["col_2"] is STILL imputed!
        sel_cov = np.array([[1, 2]], dtype=np.int32)
        with mock.patch.object(wm, "_load_chronos", return_value=_CapturingChronosPipe()):
            fc_base, ginfo = wm._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params={"batch_size": 4},
                future_covariates=fut_cov,
                future_to_past_col_map=f2p,
                fit_medians=stats["fit_medians"],
                fit_min=stats["fit_min"],
                fit_lo=stats["fit_lo"],
                fit_hi=stats["fit_hi"],
                live_exog_mask=stats["live_exog_mask"],
                selected_cov_indices=sel_cov,
            )

        self.assertEqual(ginfo["cross_batch_max_diff"], 0.0)
        # PF-1: heterogeneous per-origin covariate key sets split cleanly into homogeneous Chronos groups
        self.assertEqual(ginfo.get("covariate_key_groups"), 2)
        self.assertEqual(len(captured_items), 2)
        for grp in captured_items:
            p_sigs = {tuple(sorted((it.get("past_covariates") or {}).keys())) for it in grp}
            f_sigs = {tuple(sorted((it.get("future_covariates") or {}).keys())) for it in grp}
            self.assertEqual(len(p_sigs), 1)
            self.assertEqual(len(f_sigs), 1)
        flat_items = [it for grp in captured_items for it in grp]
        self.assertEqual(len(flat_items), 2)
        item0, item1 = flat_items[0], flat_items[1]
        # Origin 0: 100%-NaN col_1 cleanly omitted from BOTH past & future!
        self.assertNotIn("col_1", item0["past_covariates"])
        self.assertNotIn("col_1", item0.get("future_covariates") or {})
        # Origin 0: paired col_2 causally imputed (leading NaN -> fit_med=18.0, trailing NaNs -> 19.5)
        np.testing.assert_allclose(item0["past_covariates"]["col_2"], [18.0, 17.0, 17.0, 19.5, 19.5, 19.5], atol=1e-5)
        np.testing.assert_allclose(item0["future_covariates"]["col_2"], [19.5, 21.0, 21.0], atol=1e-5)
        # Origin 1: probe on dead_act (col_1) activated cleanly!
        self.assertIn("col_1", item1["future_covariates"])
        np.testing.assert_allclose(item1["future_covariates"]["col_1"], [25.0, 25.0, 25.0], atol=1e-5)

        # Counterfactual delta (+2.0 on finite future step h=2) preserved bit-for-bit!
        fut_probe = fut_cov.copy()
        fut_probe[0, 1, 1] += 2.0
        with mock.patch.object(wm, "_load_chronos", return_value=_CapturingChronosPipe()):
            fc_pert, _ = wm._run_tsfm_batch(
                "chronos3_cov",
                windows,
                spec,
                device="cpu",
                params={"batch_size": 4},
                future_covariates=fut_probe,
                future_to_past_col_map=f2p,
                fit_medians=stats["fit_medians"],
                fit_min=stats["fit_min"],
                fit_lo=stats["fit_lo"],
                fit_hi=stats["fit_hi"],
                live_exog_mask=stats["live_exog_mask"],
                selected_cov_indices=sel_cov,
            )
        # h=2 and ffilled h=3 both rose by +2.0 -> mean rose by +4/3
        self.assertGreater(float(fc_pert[0, 0, 1] - fc_base[0, 0, 1]), 1.0)


class TestV43Fix5DriftAndSawtoothFilter(unittest.TestCase):
    def test_drops_clocks_counters_and_midnight_sawtooth_keeps_panel_culture_day_seasonal_and_actions(self) -> None:
        rng = np.random.default_rng(4305)
        n = 240  # 10 days hourly, or 20 segments of 12 steps
        t = np.arange(n, dtype=np.float64)
        y = np.sin(t / 12.0) + 0.1 * rng.normal(size=n)
        # Degenerate cols to DROP:
        linear_clock = t.copy()
        cum_counter = np.cumsum(np.maximum(0.05, rng.normal(0.5, 0.2, size=n)))
        midnight_saw = np.tile(np.arange(24, dtype=np.float64) * 1.2, 10)  # resets to 0 every 24h!
        # Legitimate cols to KEEP:
        # 1) 0-indexed panel culture_day across segment boundaries (even with NO NaN barriers!)
        seg_id = np.repeat(np.arange(20, dtype=np.int64), 12)
        culture_day_0 = np.tile(np.arange(12, dtype=np.float64), 20)
        # 2) Noisy seasonal spring lake warming (r ~ 0.97, dir ~ 0.6)
        lake_warm = 4.0 + 18.0 * np.sin(0.5 * np.pi * t / n) + rng.normal(0.0, 0.7, size=n)
        # 3) Noisy reservoir drawdown (r ~ -0.99, dir ~ 0.85)
        res_draw = 500.0 - 1.5 * t + np.cumsum(rng.normal(0.0, 1.8, size=n))
        # 4) Monotonic declared action (MUST stay protected!)
        monotone_action = np.linspace(18.0, 24.0, n)

        cols = [
            "y",
            "linear_clock",
            "cum_counter",
            "midnight_saw",
            "culture_day_0",
            "lake_warm",
            "res_draw",
            "monotone_action",
        ]
        fit = np.column_stack([
            y,
            linear_clock,
            cum_counter,
            midnight_saw,
            culture_day_0,
            lake_warm,
            res_draw,
            monotone_action,
        ])
        spec = {
            "targets": ["y"],
            "columns": [
                {"name": "y", "role": "target"},
                {"name": "linear_clock", "role": "state"},
                {"name": "cum_counter", "role": "state"},
                {"name": "midnight_saw", "role": "resource"},
                {"name": "culture_day_0", "role": "community_state"},
                {"name": "lake_warm", "role": "environment"},
                {"name": "res_draw", "role": "state"},
                {"name": "monotone_action", "role": "action"},
            ],
        }
        # 1) Continuous series (no segment boundaries): catches linear_clock, cum_counter, AND midnight_saw!
        stats_cont = _fit_tsfm_stats(fit, n_targets=1, columns=cols, spec=spec)
        mask_c = stats_cont["live_exog_mask"].tolist()
        self.assertEqual(mask_c[0], 1)  # target
        self.assertEqual(mask_c[1], 0)  # linear_clock dropped
        self.assertEqual(mask_c[2], 0)  # cum_counter dropped
        self.assertEqual(mask_c[3], 0)  # midnight_saw dropped on continuous series!
        self.assertEqual(mask_c[5], 1)  # lake_warm KEPT
        self.assertEqual(mask_c[6], 1)  # res_draw KEPT
        self.assertEqual(mask_c[7], 1)  # monotone_action KEPT

        # 2) Segmented panel (12-step segments, NO NaN barriers): culture_day_0 KEPT (resets align with segments!)
        # while linear_clock and cum_counter are STILL dropped and within-segment sawtooth (period 6) IS dropped!
        intra_seg_saw = np.tile(np.arange(6, dtype=np.float64), 40)  # resets mid-segment every 6 steps
        fit_seg_mat = np.column_stack([
            y,
            linear_clock,
            cum_counter,
            intra_seg_saw,
            culture_day_0,
            lake_warm,
            res_draw,
            monotone_action,
        ])
        stats_seg = _fit_tsfm_stats(fit_seg_mat, n_targets=1, columns=cols, spec=spec, fit_segment_id=seg_id)
        mask = stats_seg["live_exog_mask"].tolist()
        self.assertEqual(mask[0], 1)  # target
        self.assertEqual(mask[1], 0)  # linear_clock dropped
        self.assertEqual(mask[2], 0)  # cum_counter dropped
        self.assertEqual(mask[3], 0)  # intra-segment sawtooth dropped
        self.assertEqual(mask[4], 1)  # culture_day_0 KEPT (inter-segment resets ignored!)
        self.assertEqual(mask[5], 1)  # lake_warm KEPT
        self.assertEqual(mask[6], 1)  # res_draw KEPT
        self.assertEqual(mask[7], 1)  # monotone_action KEPT

        # Also test with NaN barriers (Microcosm @2 pattern) WITHOUT passing fit_segment_id:
        blocks = []
        for _ in range(15):
            blocks.append(np.arange(12, dtype=np.float64))
            blocks.append(np.full(3, np.nan))
        cday_nan = np.concatenate(blocks)
        y_nan = np.where(np.isfinite(cday_nan), np.sin(cday_nan), np.nan)
        stats_nan = _fit_tsfm_stats(np.column_stack([y_nan, cday_nan]), n_targets=1)
        self.assertEqual(int(stats_nan["live_exog_mask"][1]), 1)

    def test_modified_model_files_have_zero_domain_patch_smells(self) -> None:
        base = Path(__file__).resolve().parents[1] / "src" / "ecogym" / "episodes" / "models"
        for fname in ("catalog.py", "broker.py", "worker_main.py"):
            src_text = (base / fname).read_text(encoding="utf-8")
            smells = analyze_patch_smells(src_text, path=fname)
            hard_smells = [s for s in smells if s.kind in ("schema_fingerprint", "domain_token")]
            self.assertEqual(hard_smells, [], f"unexpected domain smells in {fname}: {hard_smells}")


class TestV43Fix6Bf16EmulationAndTirex2Upgrade(unittest.TestCase):
    def test_resolve_cuda_dtype_rejects_emulated_bf16_on_t4_pytorch23_and_legacy_0arg(self) -> None:
        # 1) PyTorch >= 2.3 on T4 (sm_75): is_bf16_supported() == True (emulated),
        #    is_bf16_supported(including_emulation=False) == False -> MUST pick float16!
        t_t4_pt23 = types.ModuleType("torch")
        t_t4_pt23.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
        t_t4_pt23.float16 = "torch.float16"  # type: ignore[attr-defined]
        t_t4_pt23.float32 = "torch.float32"  # type: ignore[attr-defined]
        t_t4_pt23.cuda = SimpleNamespace(  # type: ignore[attr-defined]
            is_bf16_supported=lambda including_emulation=True: bool(including_emulation),
            get_device_capability=lambda _idx=0: (7, 5),
        )
        self.assertEqual(wm._resolve_cuda_inference_dtype(t_t4_pt23, "cuda"), ("torch.float16", "float16"))

        # 2) Legacy 0-arg is_bf16_supported returning True on T4 (sm_75) -> cap < (8,0) MUST pick float16!
        t_t4_0arg = types.ModuleType("torch")
        t_t4_0arg.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
        t_t4_0arg.float16 = "torch.float16"  # type: ignore[attr-defined]
        t_t4_0arg.float32 = "torch.float32"  # type: ignore[attr-defined]
        t_t4_0arg.cuda = SimpleNamespace(  # type: ignore[attr-defined]
            is_bf16_supported=lambda: True,
            get_device_capability=lambda _idx=0: (7, 5),
        )
        self.assertEqual(wm._resolve_cuda_inference_dtype(t_t4_0arg, "cuda"), ("torch.float16", "float16"))

        # 3) Ada L4 (sm_89) with native bf16 -> MUST pick bfloat16!
        t_l4 = types.ModuleType("torch")
        t_l4.bfloat16 = "torch.bfloat16"  # type: ignore[attr-defined]
        t_l4.float16 = "torch.float16"  # type: ignore[attr-defined]
        t_l4.float32 = "torch.float32"  # type: ignore[attr-defined]
        t_l4.cuda = SimpleNamespace(  # type: ignore[attr-defined]
            is_bf16_supported=lambda including_emulation=True: True,
            get_device_capability=lambda _idx=0: (8, 9),
        )
        self.assertEqual(wm._resolve_cuda_inference_dtype(t_l4, "cuda"), ("torch.bfloat16", "bfloat16"))

    def test_tirex2_joint_multivar_standardized_quantile_mean_and_mask_fallback(self) -> None:
        rng = np.random.default_rng(4306)
        spec = {
            "targets": ["y0", "y1"],
            "horizons": [1, 2],
            "season_steps": 24,
            "columns": [
                {"name": "y0", "role": "target"},
                {"name": "y1", "role": "target"},
                {"name": "u0", "role": "action"},
                {"name": "env_x", "role": "environment"},
            ],
            "known_future_columns": ["u0"],
        }
        fit_vals = np.column_stack([
            20.0 + rng.normal(0.0, 1.0, 60),
            50.0 + rng.normal(0.0, 5.0, 60),
            100.0 + rng.normal(0.0, 10.0, 60),  # u0: mean ~100, std ~10
            1000.0 + rng.normal(0.0, 50.0, 60),  # env_x: mean ~1000, std ~50
        ])
        stats = _fit_tsfm_stats(fit_vals, n_targets=2, columns=["y0", "y1", "u0", "env_x"], spec=spec)
        windows = np.zeros((2, 16, 4), dtype=np.float64)
        windows[:, :, 0] = 21.0
        windows[:, :, 1] = 52.0
        windows[:, :, 2] = 110.0  # ~ +1.0 std above fit mean
        windows[:, :, 3] = 1050.0  # ~ +1.0 std above fit mean
        fut_cov = np.full((2, 2, 1), 120.0, dtype=np.float64)  # ~ +2.0 std above fit mean
        f2p = np.array([2], dtype=np.int32)

        skew_q = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 5.0, 10.0, 20.0, 54.0], dtype=np.float64)  # mean=10, med=1
        seen_ts: list[dict[str, Any]] = []

        class _FakeTS:
            def __init__(self, target, past_covariates=None, future_covariates=None) -> None:
                self.target = target
                self.past_covariates = past_covariates
                self.future_covariates = future_covariates
                seen_ts.append({
                    "target": target.numpy(),
                    "past": past_covariates.numpy() if past_covariates is not None else None,
                    "future": future_covariates.numpy() if future_covariates is not None else None,
                })

        class _JointTiRexModel:
            def forecast(self, ts_items, prediction_length=2, **_kw):
                outs = []
                for it in ts_items:
                    t_arr = it.target.numpy()  # (C_t, L)
                    c_t = t_arr.shape[0]
                    f_bonus = (
                        float(np.nanmean(it.future_covariates.numpy()))
                        if it.future_covariates is not None
                        else 0.0
                    )
                    item_out = np.empty((c_t, len(skew_q), prediction_length), dtype=np.float64)
                    for ci in range(c_t):
                        base = float(np.nanmean(t_arr[ci])) + f_bonus
                        item_out[ci] = base + skew_q[:, None]
                    outs.append(item_out)
                return outs

        fake_torch = types.SimpleNamespace(from_numpy=lambda a: _FakeTensor(a))
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm, "_load_tirex2", return_value=(_JointTiRexModel(), _FakeTS)),
        ):
            fc_joint, g_joint = wm._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params={"batch_size": 4},
                origin_steps=np.array([100, 101], dtype=np.int64),
                future_covariates=fut_cov,
                future_to_past_col_map=f2p,
                fit_medians=stats["fit_medians"],
                fit_means=stats["fit_means"],
                fit_stds=stats["fit_stds"],
                fit_min=stats["fit_min"],
                fit_lo=stats["fit_lo"],
                fit_hi=stats["fit_hi"],
                live_exog_mask=stats["live_exog_mask"],
            )
            self.assertEqual(g_joint.get("tirex2_mode"), "joint_multivar")
            self.assertEqual(g_joint.get("point_extract_mode"), "quantile_mean")
            self.assertEqual(g_joint.get("cross_batch_max_diff"), 0.0)
            # Last captured item has joint target (2, 16) in native scale, standardized past (~1.0),
            # 4 unstandardized clock harmonics + 1 standardized future channel (~1..2)!
            last_ts = seen_ts[-1]
            self.assertEqual(last_ts["target"].shape, (2, 16))
            np.testing.assert_allclose(last_ts["target"][0], 21.0, atol=1e-4)
            np.testing.assert_allclose(last_ts["target"][1], 52.0, atol=1e-4)
            self.assertLess(float(np.max(np.abs(last_ts["past"]))), 5.0)  # fit-standardized (NOT 1050.0!)
            self.assertEqual(last_ts["future"].shape, (5, 18))  # 4 clock + 1 paired action
            self.assertLess(float(np.max(np.abs(last_ts["future"][4]))), 5.0)  # fit-standardized (NOT 120.0!)
            # Quantile mean (+10.0) was used instead of median (+1.0)!
            self.assertGreater(float(fc_joint[0, 0, 0]), 28.0)

            # Heterogeneous control_mask MUST disable joint mode and isolate y1 from u0!
            seen_ts.clear()
            cm_params = {"control_mask": {"y0": ["u0"], "y1": []}, "batch_size": 4}
            fc_cm0, g_cm = wm._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=cm_params,
                future_covariates=fut_cov,
                future_to_past_col_map=f2p,
                fit_medians=stats["fit_medians"],
                fit_means=stats["fit_means"],
                fit_stds=stats["fit_stds"],
                fit_min=stats["fit_min"],
            )
            fut_pert = fut_cov + 500.0
            fc_cm1, _ = wm._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params=cm_params,
                future_covariates=fut_pert,
                future_to_past_col_map=f2p,
                fit_medians=stats["fit_medians"],
                fit_means=stats["fit_means"],
                fit_stds=stats["fit_stds"],
                fit_min=stats["fit_min"],
            )
            self.assertEqual(g_cm.get("tirex2_mode"), "per_target_cov")
            self.assertGreater(float(np.max(np.abs(fc_cm1[:, 0, :] - fc_cm0[:, 0, :]))), 1.0)
            np.testing.assert_allclose(fc_cm1[:, 1, :], fc_cm0[:, 1, :], atol=1e-10)

        # Fallback when TiRex mock only returns univariate (1, 1, H) shape for n_targets=2!
        class _UniOnlyTiRexModel:
            def forecast(self, ts_items, prediction_length=2, **_kw):
                return [np.full((1, 1, prediction_length), 42.0, dtype=np.float64) for _ in ts_items]

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm, "_load_tirex2", return_value=(_UniOnlyTiRexModel(), _FakeTS)),
        ):
            fc_fb, g_fb = wm._run_tsfm_batch(
                "tirex2",
                windows,
                spec,
                device="cpu",
                params={"batch_size": 4},
                fit_medians=stats["fit_medians"],
            )
            self.assertEqual(g_fb.get("tirex2_mode"), "per_target_cov")
            self.assertIn("tirex2_joint_fallback_reason", g_fb)
            np.testing.assert_allclose(fc_fb, 42.0, atol=1e-6)

        # Signature-grouped batching in TiRex-2 when origin 0 omits 100%-NaN action while origin 1 activates via probe!
        win_het = windows.copy()
        win_het[:, :, 2] = np.nan  # u0 all-NaN in past for both origins
        fut_het = np.full((2, 2, 1), np.nan, dtype=np.float64)
        fut_het[1, :, 0] = 130.0  # probe activates u0 ONLY on origin 1!
        fit_min_het = stats["fit_min"].copy()
        fit_min_het[2] = np.nan  # u0 100%-NaN in fit too!
        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch.object(wm, "_load_tirex2", return_value=(_JointTiRexModel(), _FakeTS)),
        ):
            fc_het, g_het = wm._run_tsfm_batch(
                "tirex2",
                win_het,
                spec,
                device="cpu",
                params={"batch_size": 4},
                origin_steps=np.array([100, 101], dtype=np.int64),
                future_covariates=fut_het,
                future_to_past_col_map=f2p,
                fit_medians=stats["fit_medians"],
                fit_means=stats["fit_means"],
                fit_stds=stats["fit_stds"],
                fit_min=fit_min_het,
                fit_lo=stats["fit_lo"],
                fit_hi=stats["fit_hi"],
                live_exog_mask=stats["live_exog_mask"],
            )
            self.assertEqual(g_het.get("tirex2_mode"), "joint_multivar")
            self.assertEqual(fc_het.shape, (2, 2, 2))
            self.assertTrue(np.all(np.isfinite(fc_het)))
            # Origin 1 saw active u0 (+3 std), origin 0 omitted 100%-NaN u0 -> distinct predictions!
            self.assertGreater(float(fc_het[1, 0, 0] - fc_het[0, 0, 0]), 0.1)


class TestV43Fix7CacheVersioning(unittest.TestCase):
    def test_tsfm_prep_version_bumped_and_interoperable_between_single_and_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            worker_calls = 0

            def _fake_worker(op, meta, in_arrays=None, **_kw):
                nonlocal worker_calls
                del op, meta
                worker_calls += 1
                assert in_arrays is not None
                if "batch_windows" in in_arrays:
                    n_b = int(in_arrays["batch_windows"].shape[0])
                    return {"device_used": "cpu"}, {"forecasts": np.full((n_b, 1, 2), 12.5, dtype=np.float64)}
                return {"device_used": "cpu"}, {"forecasts": np.full((1, 2), 12.5, dtype=np.float64)}

            try:
                hist = np.linspace(10.0, 20.0, 30)[:, None]
                spec = {"targets": ["y"], "horizons": [1, 2]}
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    # 1) forecast_tsfm_batch populates per-origin cache with bumped tsfm_prep_version=10
                    b_out, b_hit = broker.forecast_tsfm_batch("chronos3_univar", hist, spec, origins=[15, 29])
                    self.assertFalse(b_hit)
                    self.assertEqual(worker_calls, 1)
                    self.assertEqual(len(b_out), 2)

                    # 2) forecast_tsfm at exact same history tail hits the SAME bumped cache key!
                    s_out, s_hit = broker.forecast_tsfm("chronos3_univar", hist[:16], spec)
                    self.assertTrue(s_hit)
                    self.assertEqual(worker_calls, 1)
                    np.testing.assert_allclose(s_out["y"], b_out[0]["y"])
                    eff_p, _, _ = broker._prepare_tsfm_params("chronos3_univar", 512, None)
                    self.assertEqual(eff_p.get("tsfm_prep_version"), 10)

                    # 3) warmup_stage_tsfm writes tsfm_prep_version=10 (no fut) and 11 (with fut)
                    res_w = broker.warmup_stage_tsfm(
                        "chronos3_univar",
                        stage="model_selection",
                        columns=["y"],
                        fit_time=np.arange(10, dtype=np.int64),
                        fit_values=hist[:10],
                        stage_time=np.arange(10, 15, dtype=np.int64),
                        stage_values=hist[10:15],
                        step="1h",
                        spec=spec,
                        context_length=16,
                    )
                    cached_w = cache.get("infer", res_w["stage_key"])
                    assert cached_w is not None
                    self.assertEqual(cached_w[1].get("tsfm_prep_version"), 10)
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
