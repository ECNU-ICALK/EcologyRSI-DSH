"""Regression tests for microcosm_gpu, microcosm_cpu, and greenhouse_cpu baseline fixes.

Runs cleanly in BOTH:
- minimal repo ``.venv`` (numpy-only, ``unittest discover``): cleanly skips ML-stack tests.
- full ML stack (numpy + pandas + scipy + scikit-learn + torch, ``pytest`` or ``unittest``):
  executes all regression tests for the 5 baseline fixes.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_PANDAS:
    import pandas as pd


# ---------------------------------------------------------------------------
# Lightweight causal batch helpers for deterministic offline unit tests
# ---------------------------------------------------------------------------


class _FakeMicrocosmBatch:
    """Minimal CausalBatch-compatible test double for microcosm predictors."""

    def __init__(
        self,
        df: Any,
        origin_positions: list[int],
        *,
        future_columns: tuple[str, ...] = (),
        origin_future: np.ndarray | None = None,
    ) -> None:
        self._df = df.reset_index(drop=True)
        self.columns: tuple[str, ...] = tuple(str(c) for c in self._df.columns)
        self._col_idx: dict[str, int] = {c: i for i, c in enumerate(self.columns)}
        self._vals = self._df.to_numpy(dtype=np.float64)
        self._steps = np.arange(len(self._df), dtype=np.int64)
        self._origin_pos = np.asarray(origin_positions, dtype=np.int64)
        self.n_origins = int(self._origin_pos.size)
        self.origin_steps = self._steps[self._origin_pos]
        self.future_columns: tuple[str, ...] = tuple(future_columns)
        self._fut_idx: dict[str, int] = {c: i for i, c in enumerate(self.future_columns)}
        self._origin_future = origin_future
        self.has_known_future = bool(self.future_columns and origin_future is not None)
        self.max_horizon = int(origin_future.shape[1]) if origin_future is not None else 0

    def current(self, column: str) -> np.ndarray:
        return self._vals[self._origin_pos, self._col_idx[column]].copy()

    def lag(self, column: str, steps: int) -> np.ndarray:
        ci = self._col_idx[column]
        out = np.full(self.n_origins, np.nan, dtype=np.float64)
        for i, pos in enumerate(self._origin_pos):
            idx = int(pos) - int(steps)
            if 0 <= idx < len(self._vals) and (self._steps[pos] - self._steps[idx] == int(steps)):
                out[i] = self._vals[idx, ci]
        return out

    def window_array(self, origin_idx: int, columns: list[str], lookback: int) -> tuple[np.ndarray, np.ndarray]:
        end = int(self._origin_pos[origin_idx]) + 1
        start = max(0, end - int(lookback))
        idxs = [self._col_idx[c] for c in columns]
        return self._steps[start:end].copy(), self._vals[start:end, idxs].copy()

    def window_matrix(self, columns: list[str], lookback: int) -> np.ndarray:
        out = np.full((self.n_origins, int(lookback), len(columns)), np.nan, dtype=np.float64)
        idxs = [self._col_idx[c] for c in columns]
        for i, pos in enumerate(self._origin_pos):
            end = int(pos) + 1
            start = max(0, end - int(lookback))
            chunk = self._vals[start:end, idxs]
            out[i, int(lookback) - chunk.shape[0] :, :] = chunk
        return out

    def future_known(self, column: str, h: int) -> np.ndarray:
        assert self._origin_future is not None
        return self._origin_future[:, int(h) - 1, self._fut_idx[column]].copy()

    def future_trajectory(self, columns: list[str], max_h: int | None = None) -> np.ndarray:
        assert self._origin_future is not None
        h_eff = self.max_horizon if max_h is None else int(max_h)
        idxs = [self._fut_idx[c] for c in columns]
        return self._origin_future[:, :h_eff, idxs].copy()


def _make_microcosm_fit_df(
    n_wells: int = 8,
    *,
    vary_temp: bool = True,
    with_v2_dilution: bool = True,
    custom_dil_day: int = 7,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Build synthetic multi-well 12-day microcosm panel with 3-day NaN barriers."""
    from benchmarks.external_baselines import microcosm_cpu

    rng = np.random.default_rng(123)
    targets = ("log_synwsp", "log_chlre")
    rows: list[dict[str, float]] = []
    fut_dil_rows: list[list[float]] = []
    fut_temp_rows: list[list[float]] = []
    times: list[Any] = []
    cur_t = pd.Timestamp("2025-01-01")

    for w in range(n_wells):
        if w % 4 == 0:
            inoc = (1.0, 0.0)
        elif w % 4 == 1:
            inoc = (0.0, 1.0)
        elif w % 4 == 2:
            inoc = (0.5, 0.5)
        else:
            inoc = (0.7, 0.3)
        temp = float(18.0 + 4.0 * (w % 2)) if vary_temp else 20.0
        y = np.array([3.2 if inoc[0] > 0 else 0.0, 3.0 if inoc[1] > 0 else 0.0], dtype=np.float64)
        for day in range(1, 13):
            dil_ev = 1.0 if day == custom_dil_day else 0.0
            if day > 1:
                if dil_ev > 0.5:
                    y = np.where(np.array(inoc) > 0.0, np.maximum(y - 1.35 + 0.15 * rng.normal(size=2), 0.1), 0.0)
                else:
                    y = np.where(
                        np.array(inoc) > 0.0,
                        np.clip(y + 0.18 + 0.02 * (temp - 20.0) + 0.03 * rng.normal(size=2), 0.1, 7.5),
                        0.0,
                    )
            active_sum = float(np.log10(1.0 + np.sum(np.expm1(y * microcosm_cpu.LN10))))
            row: dict[str, float] = {
                targets[0]: float(y[0]),
                targets[1]: float(y[1]),
                "inoc_synwsp_frac": float(inoc[0]),
                "inoc_chlre_frac": float(inoc[1]),
                "culture_day": float(day),
                "richness": float(sum(1 for v in inoc if v > 0.0)),
                "log_total_density": active_sum,
                "temperature_c": temp,
            }
            if with_v2_dilution:
                row["dilution_event"] = dil_ev
            else:
                row["post_dilution"] = 1.0 if day >= custom_dil_day else 0.0
                row["days_since_dilution"] = float(day - (custom_dil_day - 1)) if day >= custom_dil_day else 0.0
            rows.append(row)
            fut_dil_rows.append(
                [1.0 if (day + h == custom_dil_day) else (0.0 if day + h <= 12 else np.nan) for h in (1, 2, 3)]
            )
            fut_temp_rows.append([temp if day + h <= 12 else np.nan for h in (1, 2, 3)])
            times.append(cur_t)
            cur_t += pd.Timedelta(days=1)

        for _ in range(3):
            barrier = {k: np.nan for k in rows[-1]}
            rows.append(barrier)
            fut_dil_rows.append([np.nan, np.nan, np.nan])
            fut_temp_rows.append([np.nan, np.nan, np.nan])
            times.append(cur_t)
            cur_t += pd.Timedelta(days=1)

    df = pd.DataFrame(rows, index=pd.DatetimeIndex(times, name="time"))
    fut = {
        "dilution_event": np.asarray(fut_dil_rows, dtype=np.float64),
        "temperature_c": np.asarray(fut_temp_rows, dtype=np.float64),
    }
    return df, fut


class _WidthCheckingDummyModel:
    """Stub regressor enforcing exact input feature width on predict()."""

    def __init__(self) -> None:
        self.n_features_in_: int = 0
        self.estimator = self

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> _WidthCheckingDummyModel:
        del y, kwargs
        self.n_features_in_ = int(x.shape[1])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Feature width mismatch: got {arr.shape[1]}, expected {self.n_features_in_}")
        return np.full(arr.shape[0], 3.0, dtype=np.float64)

    def get_best_iteration(self) -> int:
        return 100


class _FakeGreenhouseBatch:
    """Minimal CausalBatch double recording causal_ewma_diurnal calls."""

    def __init__(self, n_origins: int) -> None:
        self.n_origins = n_origins
        self.calls: list[tuple[str, tuple[int, ...], float, float]] = []

    def causal_ewma_diurnal(
        self,
        column: str,
        horizons: list[int],
        *,
        alpha: float = 0.25,
        fallback_median: float = 0.0,
    ) -> tuple[dict[int, np.ndarray], np.ndarray, np.ndarray]:
        self.calls.append((column, tuple(int(h) for h in horizons), float(alpha), float(fallback_median)))
        anc = {int(h): np.full(self.n_origins, float(fallback_median), dtype=np.float64) for h in horizons}
        a0 = np.zeros(self.n_origins, dtype=np.float64)
        da = np.zeros(self.n_origins, dtype=np.float64)
        return anc, a0, da


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN and HAS_TORCH, "requires pandas, scikit-learn, and torch")
class TestMicrocosmGpuCounterfactualFixes(unittest.TestCase):
    """Defects 1A (MiRNN_Masked) and 1B (NSM_UDE_Pulse)."""

    def test_mirnn_rollout_tracks_counterfactual_and_suppressed_dilution_causally(self) -> None:
        import torch
        from benchmarks.external_baselines import microcosm_gpu

        net = microcosm_gpu._build_mirnn_module(n_sp=2, n_env=1, hidden_dim=8, y_scale=5.0)
        net.eval()

        recorded: list[np.ndarray] = []
        orig_proto = net.step_protocol_tensor

        def _spy_proto(*args: Any, **kwargs: Any) -> Any:
            out = orig_proto(*args, **kwargs)
            recorded.append(out.detach().cpu().numpy().copy())
            return out

        net.step_protocol_tensor = _spy_proto  # type: ignore[method-assign]

        inoc = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
        active = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
        env = torch.tensor([[0.0]], dtype=torch.float32)
        rich = torch.tensor([[2.0]], dtype=torch.float32)
        h0 = net.initial_hidden(inoc, active, env, rich)
        y0 = torch.tensor([[4.0, 3.8]], dtype=torch.float32)
        dt0 = torch.tensor([[1.0]], dtype=torch.float32)
        obs0 = torch.tensor([[1.0]], dtype=torch.float32)

        with torch.no_grad():
            # 1) Counterfactual step_1 dilution on Day 3: [1, 0, 0]
            recorded.clear()
            net.rollout_from_state(
                h0,
                y0,
                dt0,
                obs0,
                inoc,
                active,
                env,
                rich,
                start_day_1based=3,
                max_h=3,
                dil_overrides=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
            )
            self.assertEqual(len(recorded), 3)
            np.testing.assert_allclose(recorded[0][0], [3.0 / 12.0, 0.0, 1.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(recorded[1][0], [4.0 / 12.0, 1.0, 0.0, 1.0 / 6.0], atol=1e-6)
            np.testing.assert_allclose(recorded[2][0], [5.0 / 12.0, 1.0, 0.0, 2.0 / 6.0], atol=1e-6)

            # 2) Unannounced-Dilution ablation on Day 5: [0, 0, 0] (must NOT leak Day 7 post_d=1)
            recorded.clear()
            net.rollout_from_state(
                h0,
                y0,
                dt0,
                obs0,
                inoc,
                active,
                env,
                rich,
                start_day_1based=5,
                max_h=3,
                dil_overrides=torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32),
            )
            np.testing.assert_allclose(recorded[0][0], [5.0 / 12.0, 0.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(recorded[1][0], [6.0 / 12.0, 0.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(recorded[2][0], [7.0 / 12.0, 0.0, 0.0, 0.0], atol=1e-6)

            # 3) Standard Day 5 schedule (dil_overrides=None) matches explicit [0, 1, 0] bit-for-bit
            recorded.clear()
            out_default = net.rollout_from_state(
                h0, y0, dt0, obs0, inoc, active, env, rich, start_day_1based=5, max_h=3
            )
            rec_default = [r.copy() for r in recorded]
            recorded.clear()
            out_explicit = net.rollout_from_state(
                h0,
                y0,
                dt0,
                obs0,
                inoc,
                active,
                env,
                rich,
                start_day_1based=5,
                max_h=3,
                dil_overrides=torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32),
            )
            for rd, re_, yd, ye in zip(rec_default, recorded, out_default, out_explicit, strict=True):
                np.testing.assert_allclose(rd, re_, atol=1e-6)
                np.testing.assert_allclose(yd.numpy(), ye.numpy(), atol=1e-6)
            np.testing.assert_allclose(rec_default[0][0], [5.0 / 12.0, 0.0, 0.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(rec_default[1][0], [6.0 / 12.0, 0.0, 1.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(rec_default[2][0], [7.0 / 12.0, 1.0, 0.0, 1.0 / 6.0], atol=1e-6)

            # 4) Repeat dilution on Day 8: [1, 0, 0] resets dsd cleanly to 1/6, 2/6
            recorded.clear()
            net.rollout_from_state(
                h0,
                y0,
                dt0,
                obs0,
                inoc,
                active,
                env,
                rich,
                start_day_1based=8,
                max_h=3,
                dil_overrides=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32),
            )
            np.testing.assert_allclose(recorded[0][0], [8.0 / 12.0, 1.0, 1.0, 2.0 / 6.0], atol=1e-6)
            np.testing.assert_allclose(recorded[1][0], [9.0 / 12.0, 1.0, 0.0, 1.0 / 6.0], atol=1e-6)
            np.testing.assert_allclose(recorded[2][0], [10.0 / 12.0, 1.0, 0.0, 2.0 / 6.0], atol=1e-6)

    def test_mirnn_predictor_uses_causal_past_and_future_dilution_in_predict_causal(self) -> None:
        from benchmarks.external_baselines import microcosm_gpu

        df, _ = _make_microcosm_fit_df(n_wells=1, vary_temp=False, with_v2_dilution=True, custom_dil_day=4)
        spec = {"targets": ("log_synwsp", "log_chlre"), "horizons": (1, 2, 3)}
        pred = microcosm_gpu.MiRNNMaskedPredictor(spec, device="cpu", hidden_dim=8)
        pred.run_device = "cpu"
        net = microcosm_gpu._build_mirnn_module(n_sp=2, n_env=0, hidden_dim=8, y_scale=5.0)
        net.eval()
        pred.models = [net]

        recorded: list[np.ndarray] = []
        orig_proto = net.step_protocol_tensor

        def _spy_proto(*args: Any, **kwargs: Any) -> Any:
            out = orig_proto(*args, **kwargs)
            recorded.append(out.detach().cpu().numpy().copy())
            return out

        net.step_protocol_tensor = _spy_proto  # type: ignore[method-assign]

        fut_no_dil = np.zeros((1, 3, 1), dtype=np.float64)
        batch = _FakeMicrocosmBatch(
            df, origin_positions=[4], future_columns=("dilution_event",), origin_future=fut_no_dil
        )
        out = pred.predict_causal(batch)  # type: ignore[arg-type]

        # Prefix: Day 1->2, 2->3, 3->4 (dil!), 4->5 (post=1, dsd=1/6); Rollout: 5->6 (2/6), 6->7 (3/6), 7->8 (4/6)
        self.assertEqual(len(recorded), 7)
        np.testing.assert_allclose(recorded[2][0], [3.0 / 12.0, 0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(recorded[3][0], [4.0 / 12.0, 1.0, 0.0, 1.0 / 6.0], atol=1e-6)
        np.testing.assert_allclose(recorded[4][0], [5.0 / 12.0, 1.0, 0.0, 2.0 / 6.0], atol=1e-6)
        np.testing.assert_allclose(recorded[5][0], [6.0 / 12.0, 1.0, 0.0, 3.0 / 6.0], atol=1e-6)
        np.testing.assert_allclose(recorded[6][0], [7.0 / 12.0, 1.0, 0.0, 4.0 / 6.0], atol=1e-6)
        np.testing.assert_allclose(out["log_chlre"], 0.0, atol=1e-12)
        self.assertTrue(bool(np.all(np.isfinite(out["log_synwsp"]))))

    def test_nsm_ude_ode_rhs_and_rollout_track_pre_day6_counterfactual_dsd(self) -> None:
        import torch
        from benchmarks.external_baselines import microcosm_gpu

        net = microcosm_gpu._build_nsm_ude_module(n_sp=2, n_env=0, n_med=3, y_scale=5.0)
        net.eval()

        # 1) Direct ode_rhs check: on t_day=4.0 with post_dil=1.0, different dsd_t must yield different dy
        y = torch.tensor([[3.5, 3.2]], dtype=torch.float32)
        m = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32)
        act = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
        env = torch.zeros((1, 0), dtype=torch.float32)
        t_day = torch.tensor([[4.0]], dtype=torch.float32)
        post = torch.tensor([[1.0]], dtype=torch.float32)
        with torch.no_grad():
            dy_d0, _ = net.ode_rhs(y, m, act, env, t_day, post, dsd_t=torch.tensor([[0.0]]))
            dy_d2, _ = net.ode_rhs(y, m, act, env, t_day, post, dsd_t=torch.tensor([[2.0]]))
        self.assertFalse(
            bool(torch.allclose(dy_d0, dy_d2, atol=1e-6)),
            "ode_rhs must distinguish post-dilution elapsed dsd on Day 4",
        )

        # 2) Full predictor rollout spy on Day 3 counterfactual step_1 dilution [1, 0, 0]
        df, _ = _make_microcosm_fit_df(n_wells=1, vary_temp=False, with_v2_dilution=True, custom_dil_day=7)
        spec = {"targets": ("log_synwsp", "log_chlre"), "horizons": (1, 2, 3)}
        pred = microcosm_gpu.NSMUDEPulsePredictor(spec, device="cpu")
        pred.run_device = "cpu"
        pred.models = [net]

        ode_calls: list[tuple[float, float, float]] = []
        orig_rhs = net.ode_rhs

        def _spy_rhs(
            y_arg: Any,
            m_arg: Any,
            a_arg: Any,
            e_arg: Any,
            t_arg: Any,
            p_arg: Any,
            dsd_t: Any = None,
        ) -> Any:
            ode_calls.append(
                (
                    float(t_arg[0, 0].item()),
                    float(p_arg[0, 0].item()),
                    float(dsd_t[0, 0].item()) if dsd_t is not None else float("nan"),
                )
            )
            return orig_rhs(y_arg, m_arg, a_arg, e_arg, t_arg, p_arg, dsd_t=dsd_t)

        net.ode_rhs = _spy_rhs  # type: ignore[method-assign]

        fut_step1 = np.array([[[1.0], [0.0], [0.0]]], dtype=np.float64)
        batch_cf = _FakeMicrocosmBatch(
            df, origin_positions=[2], future_columns=("dilution_event",), origin_future=fut_step1
        )
        pred.predict_causal(batch_cf)  # type: ignore[arg-type]

        self.assertEqual(len(ode_calls), 24)
        self.assertTrue(all(c[1] == 1.0 for c in ode_calls))
        np.testing.assert_allclose(
            [c[2] for c in ode_calls[:8]], [0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            [c[2] for c in ode_calls[8:16]], [1.0, 1.25, 1.25, 1.5, 1.5, 1.75, 1.75, 2.0], atol=1e-6
        )
        np.testing.assert_allclose(
            [c[2] for c in ode_calls[16:24]], [2.0, 2.25, 2.25, 2.5, 2.5, 2.75, 2.75, 3.0], atol=1e-6
        )

        # 3) Unannounced-Dilution ablation on Day 5 (row index 4): [0, 0, 0] keeps post=0 across Day 6->7->8
        ode_calls.clear()
        fut_zero = np.zeros((1, 3, 1), dtype=np.float64)
        batch_abl = _FakeMicrocosmBatch(
            df, origin_positions=[4], future_columns=("dilution_event",), origin_future=fut_zero
        )
        pred.predict_causal(batch_abl)  # type: ignore[arg-type]
        self.assertEqual(len(ode_calls), 24)
        self.assertTrue(all(c[1] == 0.0 for c in ode_calls))

        # 4) Repeat dilution on Day 8 (row index 7): [1, 0, 0] resets dsd cleanly to 0->1, 1->2, 2->3
        ode_calls.clear()
        batch_rep = _FakeMicrocosmBatch(
            df, origin_positions=[7], future_columns=("dilution_event",), origin_future=fut_step1
        )
        pred.predict_causal(batch_rep)  # type: ignore[arg-type]
        self.assertEqual(len(ode_calls), 24)
        self.assertTrue(all(c[1] == 1.0 for c in ode_calls))
        np.testing.assert_allclose(
            [c[2] for c in ode_calls[:8]], [0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0], atol=1e-6
        )
        np.testing.assert_allclose(
            [c[2] for c in ode_calls[8:16]], [1.0, 1.25, 1.25, 1.5, 1.5, 1.75, 1.75, 2.0], atol=1e-6
        )


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "requires pandas and scikit-learn")
class TestMicrocosmAndGreenhouseCpuFixes(unittest.TestCase):
    """Defects 2 (Chronos2 covariates), 3 (MAR1/gLV/PySINDy), 4 (vary_env guard), and 5 (OnlineEW4d median)."""

    def test_chronos2_build_dict_input_tracks_past_and_future_dilution_causally(self) -> None:
        from benchmarks.external_baselines import microcosm_gpu

        fn = microcosm_gpu.Chronos2ShortSeqControlPredictor._build_dict_input

        # 1) Counterfactual step_1 dilution on Day 3
        d_cf = fn(
            np.array([3.0, 3.2, 3.5], dtype=np.float32),
            d_cur=3,
            env_map={"temperature_c": 20.0},
            max_h=3,
            fut_dil_vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_allclose(d_cf["past_covariates"]["dilution_event"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(d_cf["past_covariates"]["post_dilution"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(d_cf["past_covariates"]["days_since_dilution"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(d_cf["future_covariates"]["dilution_event"], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(d_cf["future_covariates"]["post_dilution"], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(d_cf["future_covariates"]["days_since_dilution"], [1.0, 2.0, 3.0])

        # 2) Unannounced-Dilution ablation on Day 5 (fut_dil_vec=[0, 0, 0] must NOT leak Day 7 dsd=[0, 1, 2])
        d_abl = fn(
            np.array([3.0, 3.2, 3.5, 3.8, 4.0], dtype=np.float32),
            d_cur=5,
            env_map={"temperature_c": 20.0},
            max_h=3,
            fut_dil_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_allclose(d_abl["future_covariates"]["dilution_event"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(d_abl["future_covariates"]["post_dilution"], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(d_abl["future_covariates"]["days_since_dilution"], [0.0, 0.0, 0.0])

        # 3) Repeat dilution on Day 8 resets future days_since_dilution cleanly to [1, 2, 3]
        d_rep = fn(
            np.ones(8, dtype=np.float32) * 3.0,
            d_cur=8,
            env_map={},
            max_h=3,
            fut_dil_vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_allclose(d_rep["past_covariates"]["days_since_dilution"], [0, 0, 0, 0, 0, 0, 1, 2])
        np.testing.assert_allclose(d_rep["future_covariates"]["days_since_dilution"], [1.0, 2.0, 3.0])

        # 4) Non-Day-7 past dilution vector propagates causally into past and future covariates
        d_past = fn(
            np.ones(5, dtype=np.float32) * 3.0,
            d_cur=5,
            env_map={},
            max_h=3,
            fut_dil_vec=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            past_dil_vec=np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )
        np.testing.assert_allclose(d_past["past_covariates"]["dilution_event"], [0, 0, 1, 0, 0])
        np.testing.assert_allclose(d_past["past_covariates"]["post_dilution"], [0, 0, 1, 1, 1])
        np.testing.assert_allclose(d_past["past_covariates"]["days_since_dilution"], [0, 0, 1, 2, 3])
        np.testing.assert_allclose(d_past["future_covariates"]["post_dilution"], [1, 1, 1])
        np.testing.assert_allclose(d_past["future_covariates"]["days_since_dilution"], [4, 5, 6])

    def test_chronos2_collect_well_items_extracts_actual_past_dilution_event(self) -> None:
        from benchmarks.external_baselines import microcosm_gpu

        df, _ = _make_microcosm_fit_df(n_wells=1, vary_temp=False, with_v2_dilution=True, custom_dil_day=4)
        fut_zero = np.zeros((1, 3, 1), dtype=np.float64)
        batch = _FakeMicrocosmBatch(
            df, origin_positions=[7], future_columns=("dilution_event",), origin_future=fut_zero
        )
        spec = {"targets": ("log_synwsp", "log_chlre"), "horizons": (1, 2, 3)}
        pred = microcosm_gpu.Chronos2ShortSeqControlPredictor(spec, device="cpu")
        items = pred._collect_well_items(batch)  # type: ignore[arg-type]
        self.assertEqual(len(items), 1)
        _orig_i, _sp_i, series, d_cur, env_map, fut_env_map, fut_dil_vec, past_dil_vec = items[0]
        self.assertEqual(d_cur, 8)
        self.assertIsNotNone(past_dil_vec)
        assert past_dil_vec is not None
        np.testing.assert_allclose(past_dil_vec, [0, 0, 0, 1, 0, 0, 0, 0])
        built = pred._build_dict_input(
            series,
            d_cur,
            env_map,
            max_h=3,
            fut_env_map=fut_env_map,
            fut_dil_vec=fut_dil_vec,
            past_dil_vec=past_dil_vec,
        )
        np.testing.assert_allclose(built["past_covariates"]["dilution_event"], [0, 0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_allclose(built["past_covariates"]["days_since_dilution"], [0, 0, 0, 1, 2, 3, 4, 5])
        np.testing.assert_allclose(built["future_covariates"]["days_since_dilution"], [6, 7, 8])

    def test_one_step_ecological_pulse_nonnegative_day_in_phase_under_step1_probe(self) -> None:
        from benchmarks.external_baselines import microcosm_cpu

        fit_df, fit_fut = _make_microcosm_fit_df(n_wells=8, vary_temp=True, with_v2_dilution=True)
        spec = {"targets": ("log_synwsp", "log_chlre"), "horizons": (1, 2, 3)}

        for cls in (microcosm_cpu.MAR1GompertzPulsePredictor, microcosm_cpu.GLVAbundancePulsePredictor):
            pred = cls(spec, n_folds=3)
            pred.fit(fit_df, future=fit_fut)

            y_vec = np.array([2.5, 2.3], dtype=np.float64)
            f_d4 = pred._grow_features(y_vec, 0, 0.5, cd=4.0, post_d=1.0, dsd=1.0, env_vals=[20.0])
            f_d5 = pred._grow_features(y_vec, 0, 0.5, cd=5.0, post_d=1.0, dsd=2.0, env_vals=[20.0])
            # Ends with [..., day_in_phase / 6.0, post_d, dsd / 6.0, *env_vals]
            self.assertAlmostEqual(f_d4[-4], 1.0 / 6.0, places=12)
            self.assertAlmostEqual(f_d5[-4], 2.0 / 6.0, places=12)

            seen_dip: list[float] = []
            orig_grow = pred._grow_features

            def _spy_grow(
                *args: Any, _orig: Any = orig_grow, _seen: list[float] = seen_dip, **kwargs: Any
            ) -> list[float]:
                res = _orig(*args, **kwargs)
                _seen.append(res[-4])
                return res

            pred._grow_features = _spy_grow  # type: ignore[method-assign]
            fut_cf = np.array([[[1.0, 20.0], [0.0, 20.0], [0.0, 20.0]]], dtype=np.float64)
            batch = _FakeMicrocosmBatch(
                fit_df,
                origin_positions=[2],
                future_columns=("dilution_event", "temperature_c"),
                origin_future=fut_cf,
            )
            out = pred.predict_causal(batch)  # type: ignore[arg-type]
            self.assertTrue(bool(seen_dip), "Expected growth steps after step_1 dilution")
            self.assertTrue(all(v >= 0.0 for v in seen_dip), f"Negative day_in_phase detected: {seen_dip}")
            np.testing.assert_allclose(seen_dip, [1.0 / 6.0, 2.0 / 6.0], atol=1e-12)
            self.assertTrue(bool(np.all(np.isfinite(out["log_synwsp"]))))

    def test_pysindy_discrete_pulse_nonnegative_day_in_phase_under_step1_probe(self) -> None:
        from benchmarks.external_baselines import microcosm_cpu

        fit_df, fit_fut = _make_microcosm_fit_df(n_wells=8, vary_temp=True, with_v2_dilution=True)
        spec = {"targets": ("log_synwsp", "log_chlre"), "horizons": (1, 2, 3)}
        pred = microcosm_cpu.PySINDyDiscretePulsePredictor(spec, n_folds=3)
        pred.fit(fit_df, future=fit_fut)

        _, ctrl_d4 = pred._state_control(np.array([2.5, 2.3]), 0.5, cd=4.0, post_d=1.0, env_vals=[20.0], dsd=1.0)
        _, ctrl_d5 = pred._state_control(np.array([2.5, 2.3]), 0.5, cd=5.0, post_d=1.0, env_vals=[20.0], dsd=2.0)
        _, ctrl_fallback = pred._state_control(np.array([2.5, 2.3]), 0.5, cd=4.0, post_d=1.0, env_vals=[20.0])
        self.assertAlmostEqual(ctrl_d4[1], 1.0 / 6.0, places=12)
        self.assertAlmostEqual(ctrl_d5[1], 2.0 / 6.0, places=12)
        self.assertGreaterEqual(ctrl_fallback[1], 0.0)

        seen_dip: list[float] = []
        orig_sc = pred._state_control

        def _spy_sc(*args: Any, **kwargs: Any) -> tuple[list[float], list[float]]:
            st, ctrl = orig_sc(*args, **kwargs)
            seen_dip.append(ctrl[1])
            return st, ctrl

        pred._state_control = _spy_sc  # type: ignore[method-assign]
        fut_cf = np.array([[[1.0, 20.0], [0.0, 20.0], [0.0, 20.0]]], dtype=np.float64)
        batch = _FakeMicrocosmBatch(
            fit_df,
            origin_positions=[2],
            future_columns=("dilution_event", "temperature_c"),
            origin_future=fut_cf,
        )
        out = pred.predict_causal(batch)  # type: ignore[arg-type]
        self.assertTrue(all(v >= 0.0 for v in seen_dip), f"Negative day_in_phase detected: {seen_dip}")
        np.testing.assert_allclose(seen_dip, [1.0 / 6.0, 2.0 / 6.0], atol=1e-12)
        self.assertTrue(bool(np.all(np.isfinite(out["log_synwsp"]))))

    def test_online_microcosm_predictors_preserve_vary_env_on_empty_refit(self) -> None:
        from benchmarks.external_baselines import microcosm_cpu, microcosm_gpu

        fit_df, fit_fut = _make_microcosm_fit_df(n_wells=6, vary_temp=False, with_v2_dilution=True)
        spec = {"targets": ("log_synwsp", "log_chlre"), "horizons": (1, 2, 3)}
        step_ts = fit_df.index[-1] + pd.Timedelta(days=1)
        step2_ts = step_ts + pd.Timedelta(days=1)
        new_row = {
            "log_synwsp": 3.4,
            "log_chlre": 0.0,
            "inoc_synwsp_frac": 1.0,
            "inoc_chlre_frac": 0.0,
            "culture_day": 1.0,
            "richness": 1.0,
            "log_total_density": 3.4,
            "temperature_c": 26.0,
            "dilution_event": 0.0,
        }
        row_day2 = dict(new_row, culture_day=2.0, log_synwsp=3.6, log_total_density=3.6)
        fut_step = pd.DataFrame({"dilution_event": [0.0, 0.0, 0.0], "temperature_c": [26.0, 26.0, 26.0]})
        probe_batch = _FakeMicrocosmBatch(
            fit_df,
            origin_positions=[2],
            future_columns=("dilution_event", "temperature_c"),
            origin_future=np.array([[[0.0, 20.0], [0.0, 20.0], [0.0, 20.0]]], dtype=np.float64),
        )
        empty_tables = {h: (np.zeros((0, 1)), np.zeros(0), []) for h in (1, 2, 3)}
        empty_group_tables = {h: (np.zeros((0, 1)), np.zeros(0), [], np.zeros(0, dtype=np.int64)) for h in (1, 2, 3)}

        # 1) ExtraTreesOnlinePredictor
        et_pred = microcosm_cpu.ExtraTreesOnlinePredictor(spec, n_estimators=10, seed=0)
        et_pred.fit(fit_df, future=fit_fut)
        self.assertEqual(et_pred.vary_env, ())
        self.assertEqual(et_pred._refit_count, 1)
        old_et_models = dict(et_pred.models)

        et_pred._append_step_and_check_refit(step_ts, new_row, future=fut_step)
        with mock.patch.object(microcosm_cpu, "build_pooled_train_arrays", return_value=empty_tables):
            et_pred._fit_from_buffer()
        self.assertEqual(et_pred.vary_env, ())
        self.assertEqual(et_pred.models, old_et_models)
        self.assertEqual(et_pred._refit_count, 1)
        self.assertTrue(all(np.isfinite(et_pred.forecast_step(step2_ts, row_day2, future=fut_step)["log_synwsp"])))
        self.assertTrue(bool(np.all(np.isfinite(et_pred.predict_probe_causal(probe_batch)["log_synwsp"]))))  # type: ignore[arg-type]
        et_pred._fit_from_buffer()
        self.assertEqual(et_pred.vary_env, ("temperature_c",))
        self.assertEqual(et_pred._refit_count, 2)
        self.assertTrue(bool(np.all(np.isfinite(et_pred.predict_probe_causal(probe_batch)["log_synwsp"]))))  # type: ignore[arg-type]

        # 2) CatBoostOnlinePredictor (stubbing _make_cb so test runs offline without catboost installed)
        cb_pred = microcosm_cpu.CatBoostOnlinePredictor(spec, seed=0)
        cb_pred._make_cb = lambda iterations, seed_offset: _WidthCheckingDummyModel()  # type: ignore[method-assign]
        cb_pred.fit(fit_df, future=fit_fut)
        self.assertEqual(cb_pred.vary_env, ())
        self.assertEqual(cb_pred._refit_count, 1)
        old_cb_models = dict(cb_pred.models)

        cb_pred._append_step_and_check_refit(step_ts, new_row, future=fut_step)
        with mock.patch.object(microcosm_cpu, "build_pooled_train_arrays_with_groups", return_value=empty_group_tables):
            cb_pred._fit_from_buffer(calibrate_iters=False)
        self.assertEqual(cb_pred.vary_env, ())
        self.assertEqual(cb_pred.models, old_cb_models)
        self.assertEqual(cb_pred._refit_count, 1)
        self.assertTrue(all(np.isfinite(cb_pred.forecast_step(step2_ts, row_day2, future=fut_step)["log_synwsp"])))
        self.assertTrue(bool(np.all(np.isfinite(cb_pred.predict_probe_causal(probe_batch)["log_synwsp"]))))  # type: ignore[arg-type]
        cb_pred._fit_from_buffer(calibrate_iters=False)
        self.assertEqual(cb_pred.vary_env, ("temperature_c",))
        self.assertEqual(cb_pred._refit_count, 2)
        self.assertTrue(bool(np.all(np.isfinite(cb_pred.predict_probe_causal(probe_batch)["log_synwsp"]))))  # type: ignore[arg-type]

        # 3) TabICLv2OnlinePredictor (stubbing _make_model so test runs offline without tabicl installed)
        ticl_pred = microcosm_gpu.TabICLv2OnlinePredictor(spec, device="cpu", seed=0)
        ticl_pred._make_model = lambda seed_offset: (_WidthCheckingDummyModel(), "cpu")  # type: ignore[method-assign]
        ticl_pred.fit(fit_df, future=fit_fut)
        self.assertEqual(ticl_pred.vary_env, ())
        self.assertEqual(ticl_pred._refit_count, 1)
        old_ticl_models = dict(ticl_pred.models)

        ticl_pred._append_step_and_check_refit(step_ts, new_row, future=fut_step)
        with mock.patch.object(microcosm_gpu, "build_pooled_train_arrays", return_value=empty_tables):
            ticl_pred._fit_from_buffer()
        self.assertEqual(ticl_pred.vary_env, ())
        self.assertEqual(ticl_pred.models, old_ticl_models)
        self.assertEqual(ticl_pred._refit_count, 1)
        self.assertTrue(all(np.isfinite(ticl_pred.forecast_step(step2_ts, row_day2, future=fut_step)["log_synwsp"])))
        self.assertTrue(bool(np.all(np.isfinite(ticl_pred.predict_probe_causal(probe_batch)["log_synwsp"]))))  # type: ignore[arg-type]
        ticl_pred._fit_from_buffer()
        self.assertEqual(ticl_pred.vary_env, ("temperature_c",))
        self.assertEqual(ticl_pred._refit_count, 2)
        self.assertTrue(bool(np.all(np.isfinite(ticl_pred.predict_probe_causal(probe_batch)["log_synwsp"]))))  # type: ignore[arg-type]

    def test_online_ew4d_adaptive_ar_predict_probe_uses_fit_target_median(self) -> None:
        from benchmarks.external_baselines import greenhouse_cpu

        n = 120
        idx = pd.date_range("2025-01-01", periods=n, freq="h")
        temp = 22.0 + 2.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0)
        co2 = 800.0 + 50.0 * np.cos(2.0 * np.pi * np.arange(n) / 24.0)
        fit_df = pd.DataFrame({"air_temperature": temp, "co2_concentration": co2}, index=idx)

        spec = {"targets": ["air_temperature", "co2_concentration"], "horizons": [1, 6, 24]}
        pred = greenhouse_cpu.OnlineEW4dAdaptiveARPredictor(spec)
        pred.fit(fit_df)

        expected_temp_med = float(np.median(temp))
        expected_co2_med = float(np.median(co2))
        self.assertAlmostEqual(pred.target_medians_["air_temperature"], expected_temp_med, places=10)
        self.assertAlmostEqual(pred.target_medians_["co2_concentration"], expected_co2_med, places=10)

        assert pred.buffer_ is not None
        buf_size_before = pred.buffer_.size
        refits_before = pred._n_refits
        phis_before = {k: v.copy() for k, v in pred.phis_.items()}

        fake_batch = _FakeGreenhouseBatch(n_origins=4)
        out = pred.predict_probe_causal(fake_batch)  # type: ignore[arg-type]

        call_by_col = {col: fb for col, _hs, _a, fb in fake_batch.calls}
        self.assertAlmostEqual(call_by_col["air_temperature"], expected_temp_med, places=10)
        self.assertAlmostEqual(call_by_col["co2_concentration"], expected_co2_med, places=10)
        np.testing.assert_allclose(out["air_temperature"], expected_temp_med, atol=1e-12)
        np.testing.assert_allclose(out["co2_concentration"], expected_co2_med, atol=1e-12)

        # Strictly non-mutating w.r.t. online state (required for core.py inline R3_online probe replay)
        self.assertEqual(pred.buffer_.size, buf_size_before)
        self.assertEqual(pred._n_refits, refits_before)
        for k, v in phis_before.items():
            np.testing.assert_array_equal(pred.phis_[k], v)


if __name__ == "__main__":
    unittest.main()
