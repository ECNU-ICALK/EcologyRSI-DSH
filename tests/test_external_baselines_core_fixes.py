"""Unit tests for counterfactual probe harness fixes in ``benchmarks/external_baselines/core.py``.

Covers:
1. ``probe_stage_values`` propagation for episodic-constant treatments (historical + future shifts)
   without mutating shared ``Stream`` or ``Frame`` arrays, plus zero-copy fast path for future-only
   probes and ``CausalBatch.select_origins`` / ``history_fingerprint`` parity.
2. Strictly causal point-in-time ``R3_online`` probe evaluation across all online predictor interfaces:
   - streaming ``forecast_step`` + ``predict_probe_causal`` (inline point-in-time, zero extra refits),
   - real ``ExtraTreesOnlinePredictor`` on bundled ``microcosm.b1.control@1``,
   - streaming ``forecast_step``-only (future-only pre-step clone + historical post-fit replay),
   - streaming ``forecast``-only (inline pre-step clone with perturbed history + future),
   - ``predict_online_causal`` both with ``point_in_time_probes = True`` hook and generic prefix replay,
   - ``max_origins`` smoke truncation and direct ``_make_probe_callable`` invocation.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

if HAS_PANDAS:
    import pandas as pd
    from benchmarks.external_baselines import core

    from ecogym.data.frame import Frame
    from ecogym.data.spec import ColumnSpec
    from ecogym.episodes.judge import predictor_spec, stage_stream
    from ecogym.evaluation.harness import Bench
    from ecogym.evaluation.probes import _apply_probe_perturbation, _make_perturbed_frame
    from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec


def _make_segmented_constant_treatment_bench() -> tuple[Bench, Any, Any]:
    """Synthetic single-episode segmented task with both episodic-constant treatment and time-varying action."""
    n_segments = 16
    seg_len = 10
    gap_len = 2
    slot = seg_len + gap_len
    n_total = n_segments * slot
    times = np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(7)
    y = np.full(n_total, np.nan, dtype=np.float64)
    trt = np.full(n_total, np.nan, dtype=np.float64)
    act = np.full(n_total, np.nan, dtype=np.float64)
    seg_id = np.full(n_total, -1, dtype=np.int64)

    for s in range(n_segments):
        base = s * slot
        trt_val = 10.0 if (s % 2 == 0) else 20.0
        for d in range(seg_len):
            idx = base + d
            seg_id[idx] = s
            trt[idx] = trt_val
            act[idx] = float(d % 3)
            y[idx] = 2.0 + 0.05 * trt_val + 0.2 * act[idx] + 0.02 * d + float(rng.normal(0.0, 0.01))

    specs = {
        "y": ColumnSpec("y", "population", "u"),
        "trt": ColumnSpec("trt", "environment", "c"),
        "act": ColumnSpec("act", "action", "u"),
    }
    frame = Frame.build(
        "syn_const_trt",
        "1d",
        [("EP0", times, {"y": y, "trt": trt, "act": act})],
        specs,
        segment_ids={"EP0": seg_id},
    )
    task = TaskSpec(
        id="syn.const_trt.control@1",
        title="Synthetic constant-treatment + action control task",
        dataset="syn_const_trt",
        episodes=("EP0",),
        targets=(Target("y", weight=1.0, lo=0.0, hi=50.0),),
        horizons=(1, 2),
        history_steps=2,
        history_scope="causal",
        exogenous_roles=("environment", "action"),
        fill_age={"environment": 0, "action": 0},
        min_coverage=0.2,
        block_steps=slot,
        season_steps=1,
        periods=(),
        baselines=("persistence",),
        tie_tolerance=1e-12,
        known_future_roles=("environment", "action"),
        probes=(
            {
                "name": "trt_pos",
                "column": "trt",
                "delta": 10.0,
                "target": "y",
                "expected_sign": 1,
                "clip": [10.0, 20.0],
                "min_compliance": 0.9,
            },
            {
                "name": "act_pos",
                "column": "act",
                "delta": 1.0,
                "target": "y",
                "expected_sign": 1,
                "perturb_mode": "step_1",
                "min_compliance": 0.9,
            },
        ),
        protocol=ProtocolSpec(
            kind="four_stage",
            train_fraction=0.5,
            feedback_fraction=0.25,
            development_fraction=0.25,
            feedback_gap=0,
            embargo=0,
            calibration_percent=60,
            min_fit_origins=8,
            min_fit_blocks=2,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(min_blocks=2, min_starts=2),
    )
    bench = Bench(task, frame, optimization=["EP0"])
    stream, data = stage_stream(bench, core.ALLOWED_STAGE)
    return bench, stream, data


@unittest.skipUnless(HAS_PANDAS, "pandas required for external_baselines.core tests")
class ProbeStageValuesPropagationTests(unittest.TestCase):
    """Verify Bug 1 fix: episodic-constant treatment probes shift both history and future without mutation."""

    def test_microcosm_b1_history_and_future_probes_without_mutation(self) -> None:
        task_ref = "microcosm.b1.control@1"
        bench = core.open_bench(task_ref)
        raw_stream, _ = stage_stream(bench, core.ALLOWED_STAGE)
        orig_stage_vals = raw_stream.values.copy()
        orig_fit_vals = raw_stream.fit_values.copy()
        orig_stage_fut = raw_stream.stage_future.copy() if raw_stream.stage_future is not None else None
        orig_frame_temp = bench.frame.columns["temperature_c"].copy()
        orig_frame_phos = bench.frame.columns["phosphorus_wc_pct"].copy()

        observed_batches: list[tuple[str, str]] = []

        class _HistoryReadingControlPredictor:
            """Reads treatment covariates strictly from historical CausalBatch accessors + dilution from future."""

            def __init__(self, spec: dict[str, Any]) -> None:
                self.targets = tuple(spec["targets"])
                self.horizons = tuple(int(h) for h in spec["horizons"])

            def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                del fit_df, future

            def predict_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                observed_batches.append((batch.history_fingerprint, batch.future_fingerprint))
                n = batch.n_origins
                # Read episodic-constant treatments strictly from history (window_array / current),
                # mirroring microcosm_gpu.py extract_causal_well_prefix.
                phos = np.nan_to_num(batch.current("phosphorus_wc_pct"), nan=0.0)
                nd = np.nan_to_num(batch.current("nd_filter_level"), nan=0.0)
                temp_win = np.array(
                    [batch.window_array(i, columns=("temperature_c",), lookback=3)[1][-1, 0] for i in range(n)],
                    dtype=np.float64,
                )
                temp = np.nan_to_num(temp_win, nan=25.0)
                dil_traj = np.nan_to_num(batch.future_trajectory(["dilution_event"]), nan=0.0)[:, :, 0]

                out: dict[str, np.ndarray] = {}
                for tname in self.targets:
                    sp = tname.replace("log_", "")
                    inoc = np.nan_to_num(batch.current(f"inoc_{sp}_frac"), nan=0.0)
                    active = (inoc > 0.0).astype(np.float64)
                    y0 = np.clip(np.nan_to_num(batch.current(tname), nan=2.0), 1.0, 5.0)
                    mat = np.zeros((n, len(self.horizons)), dtype=np.float64)
                    for hi, h in enumerate(self.horizons):
                        any_dil = (np.max(dil_traj[:, :h], axis=1) > 0.5).astype(np.float64)
                        val = y0 - 0.5 * any_dil
                        if tname in ("log_chlre", "log_scesp"):
                            val = val + 0.01 * phos
                        if tname == "log_chlre":
                            val = val - 0.1 * nd
                        if tname in ("log_synwsp", "log_chlre", "log_gollo"):
                            val = val - 0.05 * (temp - 25.0)
                        mat[:, hi] = active * np.clip(val, 0.0, 8.0)
                    out[tname] = mat
                return out

        res = core.evaluate_method(
            task_ref,
            _HistoryReadingControlPredictor,
            method="HistoryControlDummy",
            regime="R2_static",
            run_v2_audits=True,
            probe_sample_size=16,
        )
        self.assertEqual(res.status, "ok")
        self.assertIsNotNone(res.probes)
        assert res.probes is not None
        by_name = {p["name"]: p for p in res.probes["probes"]}

        # Treatment probes read ONLY from historical batch.current / batch.window_array must pass!
        for pname in (
            "phosphorus_to_chlre",
            "phosphorus_to_scesp",
            "light_nd_to_chlre",
            "temp_to_synwsp",
            "temp_to_chlre",
        ):
            self.assertEqual(by_name[pname]["status"], "passed", f"{pname} failed: {by_name[pname]}")
            self.assertAlmostEqual(float(by_name[pname]["compliance_rate"]), 1.0, places=6)

        # Future-only dilution probes + uninoculated invariance probes must also pass!
        for pname in ("dilution_to_synwsp", "dilution_to_chlre", "uninoculated_synwsp_invariance"):
            self.assertEqual(by_name[pname]["status"], "passed", f"{pname} failed: {by_name[pname]}")

        # Multiple distinct history_fingerprints observed (unperturbed base + shifted treatments)
        self.assertGreater(len({hf for hf, _ in observed_batches}), 1)

        # Shared stream & frame arrays must remain completely unmutated
        np.testing.assert_array_equal(raw_stream.values, orig_stage_vals)
        np.testing.assert_array_equal(raw_stream.fit_values, orig_fit_vals)
        if orig_stage_fut is not None:
            np.testing.assert_array_equal(raw_stream.stage_future, orig_stage_fut)
        np.testing.assert_array_equal(bench.frame.columns["temperature_c"], orig_frame_temp)
        np.testing.assert_array_equal(bench.frame.columns["phosphorus_wc_pct"], orig_frame_phos)

    def test_prepare_probe_scenario_history_and_future_parity_and_select_origins(self) -> None:
        bench, stream, data = _make_segmented_constant_treatment_bench()
        spec = predictor_spec(bench)
        base_origins = data.origins.without_labels().take(np.arange(min(8, data.size), dtype=np.int64))

        orig_stage = stream.values.copy()
        orig_fit = stream.fit_values.copy()
        orig_sf = stream.stage_future.copy() if stream.stage_future is not None else None

        # 1) Unperturbed scenario -> zero history perturbation, exact match
        sc_base = core._prepare_probe_scenario(base_origins, bench, stream, data, spec, "R2_static")
        self.assertFalse(sc_base.has_history_perturbation)
        self.assertFalse(sc_base.has_future_override)
        self.assertIsNone(sc_base.pert_stage_values)
        self.assertIsNone(sc_base.pert_fit_values)

        # 2) Future-only perturbation on 'act' -> history stays unperturbed, future shifts by +1.0
        fut_origins = base_origins.with_future_override(
            lambda col, h, vals: vals + 1.0 if (col == "act" and h == 1) else vals
        )
        sc_fut = core._prepare_probe_scenario(fut_origins, bench, stream, data, spec, "R2_static")
        self.assertFalse(sc_fut.has_history_perturbation)
        self.assertTrue(sc_fut.has_future_override)
        self.assertIsNone(sc_fut.pert_stage_values)
        self.assertEqual(sc_fut.batch.history_fingerprint, sc_base.batch.history_fingerprint)
        self.assertNotEqual(sc_fut.batch.future_fingerprint, sc_base.batch.future_fingerprint)
        np.testing.assert_array_equal(sc_fut.batch.current("act"), sc_base.batch.current("act"))
        np.testing.assert_allclose(
            sc_fut.batch.future_known("act", 1) - sc_base.batch.future_known("act", 1),
            1.0,
            atol=1e-12,
        )

        # 3) Episodic-constant treatment perturbation on 'trt' -> BOTH history (stage + fit) & future shift
        pert_frame = _make_perturbed_frame(bench.frame, "trt", 10.0, [10.0, 20.0])
        pert_origins = _apply_probe_perturbation(
            base_origins,
            lambda _c, _h, vals: vals,
            pert_frame=pert_frame,
        )
        sc_hist = core._prepare_probe_scenario(pert_origins, bench, stream, data, spec, "R2_static")
        self.assertTrue(sc_hist.has_history_perturbation)
        self.assertIsNotNone(sc_hist.pert_stage_values)
        self.assertIsNotNone(sc_hist.pert_fit_values)
        self.assertNotEqual(sc_hist.batch.history_fingerprint, sc_base.batch.history_fingerprint)

        # Exact parity with ecogym Origins.past and Origins.future_known across lag 0, lag 1, and h=1..2
        np.testing.assert_allclose(sc_hist.batch.current("trt"), pert_origins.past("trt", 0), equal_nan=True)
        np.testing.assert_allclose(sc_hist.batch.lag("trt", 1), pert_origins.past("trt", 1), equal_nan=True)
        np.testing.assert_allclose(
            sc_hist.batch.future_known("trt", 1),
            pert_origins.future_known("trt", 1),
            equal_nan=True,
        )
        # Lookback reaching back into fit_time on origin 0 also sees the consistent perturbed treatment
        win0 = sc_hist.batch.window_matrix(["trt"], lookback=15)[0, :, 0]
        fin_win0 = win0[np.isfinite(win0)]
        self.assertGreater(fin_win0.size, 0)
        self.assertTrue(np.allclose(fin_win0, 20.0))

        # 4) CausalBatch.select_origins preserves exact values & shares read-only EWMA full cache
        sub = sc_hist.batch.select_origins([1, 4])
        self.assertEqual(sub.n_origins, 2)
        self.assertEqual(sub.history_fingerprint, sc_hist.batch.history_fingerprint)
        np.testing.assert_array_equal(sub.origin_steps, sc_hist.batch.origin_steps[[1, 4]])
        np.testing.assert_allclose(sub.current("trt"), sc_hist.batch.current("trt")[[1, 4]], equal_nan=True)
        np.testing.assert_allclose(
            sub.future_known("trt", 1),
            sc_hist.batch.future_known("trt", 1)[[1, 4]],
            equal_nan=True,
        )
        anc_full, anom_full, da_full = sc_hist.batch.causal_ewma_diurnal("y", (1, 2), alpha=0.25)
        anc_sub, anom_sub, da_sub = sub.causal_ewma_diurnal("y", (1, 2), alpha=0.25)
        for h in (1, 2):
            np.testing.assert_allclose(anc_sub[h], anc_full[h][[1, 4]], equal_nan=True)
        np.testing.assert_allclose(anom_sub, anom_full[[1, 4]], equal_nan=True)
        np.testing.assert_allclose(da_sub, da_full[[1, 4]], equal_nan=True)
        self.assertIs(sub._ewma_full_cache, sc_hist.batch._ewma_full_cache)

        # Shared stream arrays never mutated
        np.testing.assert_array_equal(stream.values, orig_stage)
        np.testing.assert_array_equal(stream.fit_values, orig_fit)
        if orig_sf is not None:
            np.testing.assert_array_equal(stream.stage_future, orig_sf)


@unittest.skipUnless(HAS_PANDAS, "pandas required for external_baselines.core tests")
class R3OnlineCausalProbeReplayTests(unittest.TestCase):
    """Verify Bug 2 fix: strictly causal point-in-time probe evaluation for all R3_online interfaces."""

    def test_r3_online_streaming_with_predict_probe_causal_has_zero_future_leakage(self) -> None:
        task_ref = "microcosm.b1.control@1"
        bench = core.open_bench(task_ref)
        raw_stream, _ = stage_stream(bench, core.ALLOWED_STAGE)
        stage_steps = raw_stream.time
        mid_step = int(stage_steps[stage_steps.size // 2])
        end_step = int(stage_steps[-1])

        audit_log: dict[str, Any] = {
            "fit_calls": 0,
            "probe_seen_steps": [],
            "probe_origin_steps": [],
            "live_temp_values": [],
        }

        class _CanaryOnlineStreamingPredictor:
            """Tracks exact online state timestamp; flips slope after midpoint to catch end-of-stage leakage."""

            def __init__(self, spec: dict[str, Any]) -> None:
                self.targets = tuple(spec["targets"])
                self.horizons = tuple(int(h) for h in spec["horizons"])
                self.last_seen_step: int = -1
                self.slope_temp: float = -0.1  # early causal slope
                self.n_steps: int = 0
                self.runtime_meta: dict[str, Any] = {}

            def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                del future
                audit_log["fit_calls"] += 1
                fit_unix = core.index_to_unix_steps(fit_df.index, "1d")
                self.last_seen_step = int(fit_unix[-1])
                self.slope_temp = -0.1
                self.n_steps = 0
                self.runtime_meta = {"n_steps": 0}

            def forecast_step(
                self,
                ts: pd.Timestamp,
                row: Mapping[str, float],
                future: pd.DataFrame | None = None,
            ) -> dict[str, list[float]]:
                del future
                cur_unix = int(core.index_to_unix_steps(pd.DatetimeIndex([ts]), "1d")[0])
                self.last_seen_step = cur_unix
                self.n_steps += 1
                self.runtime_meta["n_steps"] = self.n_steps
                if np.isfinite(row.get("temperature_c", np.nan)):
                    audit_log["live_temp_values"].append(float(row["temperature_c"]))
                # Online refit after midpoint flips temperature slope to +0.5 (would invert early origins if leaked!)
                mid_unix = int(core.steps_to_unix_steps(np.array([mid_step], dtype=np.int64), "1d")[0])
                self.slope_temp = 0.5 if cur_unix >= mid_unix else -0.1

                temp = float(row.get("temperature_c", 25.0))
                if not np.isfinite(temp):
                    temp = 25.0
                out: dict[str, list[float]] = {}
                for tname in self.targets:
                    sp = tname.replace("log_", "")
                    inoc = float(row.get(f"inoc_{sp}_frac", 0.0))
                    y0 = float(row.get(tname, 0.0))
                    if not (np.isfinite(inoc) and inoc > 0.0 and np.isfinite(y0)):
                        out[tname] = [0.0 for _ in self.horizons]
                    else:
                        val = float(np.clip(y0 + self.slope_temp * (temp - 25.0), 0.0, 8.0))
                        out[tname] = [val for _ in self.horizons]
                return out

            def predict_probe_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                for u_step in batch.origin_unix_steps:
                    audit_log["probe_seen_steps"].append(int(self.last_seen_step))
                    audit_log["probe_origin_steps"].append(int(u_step))
                n = batch.n_origins
                temp = np.nan_to_num(batch.current("temperature_c"), nan=25.0)
                dil = np.nan_to_num(batch.future_trajectory(["dilution_event"]), nan=0.0)[:, :, 0]
                out: dict[str, np.ndarray] = {}
                for tname in self.targets:
                    sp = tname.replace("log_", "")
                    inoc = np.nan_to_num(batch.current(f"inoc_{sp}_frac"), nan=0.0)
                    active = (inoc > 0.0).astype(np.float64)
                    y0 = np.clip(np.nan_to_num(batch.current(tname), nan=2.0), 1.0, 5.0)
                    mat = np.zeros((n, len(self.horizons)), dtype=np.float64)
                    for hi, h in enumerate(self.horizons):
                        any_dil = (np.max(dil[:, :h], axis=1) > 0.5).astype(np.float64)
                        mat[:, hi] = active * np.clip(
                            y0 - 0.5 * any_dil + self.slope_temp * (temp - 25.0),
                            0.0,
                            8.0,
                        )
                    out[tname] = mat
                return out

        res_with_probes = core.evaluate_method(
            task_ref,
            _CanaryOnlineStreamingPredictor,
            method="CanaryOnline",
            regime="R3_online",
            run_v2_audits=True,
            probe_sample_size=16,
        )
        # Single fit(), exact single passive stream pass
        self.assertEqual(audit_log["fit_calls"], 1)
        self.assertEqual(res_with_probes.extra["n_steps"], int(raw_stream.time.size))

        # STRICT ZERO LEAKAGE: every probe evaluation saw ONLY state at exact origin step (never end-of-stage!)
        self.assertGreater(len(audit_log["probe_origin_steps"]), 0)
        end_unix = int(core.steps_to_unix_steps(np.array([end_step], dtype=np.int64), "1d")[0])
        for seen_step, orig_step in zip(
            audit_log["probe_seen_steps"], audit_log["probe_origin_steps"], strict=True
        ):
            self.assertEqual(seen_step, orig_step, "probe saw future online weights beyond origin step!")
        self.assertTrue(any(s < end_unix for s in audit_log["probe_seen_steps"]))

        # Live forecast_step stream never received perturbed temperature values (both 25 and 35 present cleanly)
        orig_temps = raw_stream.values[:, raw_stream.columns.index("temperature_c")]
        np.testing.assert_allclose(audit_log["live_temp_values"], orig_temps[np.isfinite(orig_temps)])

        # Passive evaluation score must be bit-for-bit identical without probes
        res_no_probes = core.evaluate_method(
            task_ref,
            _CanaryOnlineStreamingPredictor,
            method="CanaryOnline",
            regime="R3_online",
            run_v2_audits=False,
        )
        self.assertEqual(res_with_probes.score, res_no_probes.score)
        self.assertEqual(res_with_probes.extra["n_steps"], res_no_probes.extra["n_steps"])

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn required for ExtraTreesOnlinePredictor test")
    def test_real_extratrees_online_predictor_single_pass_parity(self) -> None:
        from benchmarks.external_baselines.microcosm_cpu import ExtraTreesOnlinePredictor

        task_ref = "microcosm.b1.control@1"
        factory = lambda spec, seed=0: ExtraTreesOnlinePredictor(spec, n_estimators=8, seed=seed)  # noqa: E731
        res_no = core.evaluate_method(
            task_ref,
            factory,
            method="ExtraTrees_Online_Test",
            regime="R3_online",
            seed=0,
            run_v2_audits=False,
        )
        res_yes = core.evaluate_method(
            task_ref,
            factory,
            method="ExtraTrees_Online_Test",
            regime="R3_online",
            seed=0,
            run_v2_audits=True,
            probe_sample_size=12,
        )
        self.assertEqual(res_yes.status, "ok")
        self.assertAlmostEqual(float(res_yes.coverage or 0.0), 1.0, places=9)
        # Exact bit-for-bit passive score & online refit count parity (zero extra refits from probes!)
        self.assertAlmostEqual(float(res_yes.score or 0.0), float(res_no.score or 0.0), places=12)
        self.assertEqual(res_yes.extra.get("online_refits"), res_no.extra.get("online_refits"))
        self.assertIsNotNone(res_yes.probes)
        assert res_yes.probes is not None
        self.assertGreater(int(res_yes.probes["summary"]["evaluated"]), 0)

    def test_r3_online_forecast_step_only_future_and_history_probes_zero_leakage(self) -> None:
        bench, stream, data = _make_segmented_constant_treatment_bench()
        spec = predictor_spec(bench)
        mid_step_arr = np.array([stream.time[stream.time.size // 2]], dtype=np.int64)
        mid_unix = int(core.steps_to_unix_steps(mid_step_arr, "1d")[0])

        class _StepOnlyOnlinePredictor:
            """Implements ONLY fit + forecast_step (no predict_probe_causal)."""

            def __init__(self, sp: dict[str, Any]) -> None:
                self.horizons = tuple(int(h) for h in sp["horizons"])
                self.seen_steps: list[int] = []
                self.w_act = 1.0
                self.w_trt = 0.2

            def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                del fit_df, future
                self.seen_steps = []
                self.w_act = 1.0
                self.w_trt = 0.2

            def forecast_step(
                self,
                ts: pd.Timestamp,
                row: Mapping[str, float],
                future: pd.DataFrame | None = None,
            ) -> dict[str, list[float]]:
                cur_unix = int(core.index_to_unix_steps(pd.DatetimeIndex([ts]), "1d")[0])
                self.seen_steps.append(cur_unix)
                # Online adaptation after midpoint flips w_act sign — must NEVER leak back to earlier origins!
                self.w_act = -2.0 if cur_unix >= mid_unix else 1.0
                y0 = float(row.get("y", 2.0))
                trt = float(row.get("trt", 10.0))
                if not np.isfinite(y0):
                    y0 = 2.0
                if not np.isfinite(trt):
                    trt = 10.0
                preds: list[float] = []
                for h in self.horizons:
                    if future is not None and "act" in future.columns:
                        sl = future["act"].to_numpy(dtype=np.float64)[:h]
                        f_act = float(np.nansum(sl)) if np.any(np.isfinite(sl)) else 0.0
                    else:
                        f_act = 0.0
                    preds.append(float(y0 + self.w_trt * trt + self.w_act * f_act))
                return {"y": preds}

        # Direct point-in-time probe evaluation via _make_probe_callable on synthetic segmented bench
        pred = _StepOnlyOnlinePredictor(spec)
        fit_df = core._fit_frame_for_regime(bench, stream, "R3_online")
        fit_fut = core._fit_future_for_regime(bench, stream, "R3_online")
        pred.fit(fit_df, future=fit_fut)
        probe_fn = core._make_probe_callable(pred, bench, stream, data, spec, "R3_online")
        # Caller's predictor must NOT be mutated by replay
        rep = bench.run_counterfactual_probe(probe_fn, core.ALLOWED_STAGE, equal_history=True, sample_size=16)
        self.assertEqual(pred.seen_steps, [])

        by_name = {p["name"]: p for p in rep["probes"]}
        # Constant-treatment historical + future probe 'trt_pos' (+10 * 0.2 = +2.0) passes with 100% compliance!
        self.assertEqual(by_name["trt_pos"]["status"], "passed", by_name["trt_pos"])
        self.assertAlmostEqual(float(by_name["trt_pos"]["mean_delta"]), 2.0, places=6)

        # Future-only probe 'act_pos': early origins (< midpoint) have dy = +1.0, late origins have dy = -2.0!
        # If end-of-stage leakage occurred, ALL origins would have dy = -2.0 (strict_sign_rate == 0.0)!
        act_h1 = by_name["act_pos"]["horizons"][1]
        self.assertGreater(float(act_h1["strict_sign_rate"]), 0.25, f"early origins leaked late slope: {act_h1}")
        self.assertLess(float(act_h1["strict_sign_rate"]), 0.85, f"late origins missed online update: {act_h1}")

        # Also verify end-to-end through evaluate_method (inline future-only + post-fit historical replay)
        with patch.object(core, "open_bench", return_value=bench):
            res_ev = core.evaluate_method(
                bench.task.id,
                _StepOnlyOnlinePredictor,
                method="StepOnlyOnline",
                regime="R3_online",
                run_v2_audits=True,
                probe_sample_size=16,
            )
            res_ev_no = core.evaluate_method(
                bench.task.id,
                _StepOnlyOnlinePredictor,
                method="StepOnlyOnline",
                regime="R3_online",
                run_v2_audits=False,
            )
        self.assertEqual(res_ev.status, "ok")
        self.assertEqual(res_ev.score, res_ev_no.score)
        assert res_ev.probes is not None
        ev_by_name = {p["name"]: p for p in res_ev.probes["probes"]}
        self.assertEqual(ev_by_name["trt_pos"]["status"], "passed")
        self.assertGreater(float(ev_by_name["act_pos"]["strict_sign_rate"]), 0.25)
        self.assertLess(float(ev_by_name["act_pos"]["strict_sign_rate"]), 0.85)

    def test_r3_online_forecast_only_point_in_time_zero_leakage(self) -> None:
        bench, stream, data = _make_segmented_constant_treatment_bench()
        spec = predictor_spec(bench)
        mid_step_arr = np.array([stream.time[stream.time.size // 2]], dtype=np.int64)
        mid_unix = int(core.steps_to_unix_steps(mid_step_arr, "1d")[0])

        class _ForecastOnlyOnlinePredictor:
            """Implements ONLY fit + forecast(history_df, future) (no forecast_step, no predict_probe_causal)."""

            def __init__(self, sp: dict[str, Any]) -> None:
                self.horizons = tuple(int(h) for h in sp["horizons"])
                self.last_unix: int | None = None
                self.w_act = 1.0

            def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                del fit_df, future
                self.last_unix = None
                self.w_act = 1.0

            def forecast(
                self,
                history_df: pd.DataFrame,
                future: pd.DataFrame | None = None,
            ) -> dict[str, list[float]]:
                cur_unix = int(core.index_to_unix_steps(history_df.index[-1:], "1d")[0])
                # Strict causality guard: never called on an earlier step after a later step!
                if self.last_unix is not None and cur_unix < self.last_unix:
                    raise AssertionError(f"Non-causal forecast call: {cur_unix} < {self.last_unix}")
                self.last_unix = cur_unix
                self.w_act = -2.0 if cur_unix >= mid_unix else 1.0
                y0 = float(history_df["y"].iloc[-1])
                trt = float(history_df["trt"].iloc[-1])
                if not np.isfinite(y0):
                    y0 = 2.0
                if not np.isfinite(trt):
                    trt = 10.0
                preds: list[float] = []
                for h in self.horizons:
                    if future is not None and "act" in future.columns:
                        sl = future["act"].to_numpy(dtype=np.float64)[:h]
                        f_act = float(np.nansum(sl)) if np.any(np.isfinite(sl)) else 0.0
                    else:
                        f_act = 0.0
                    preds.append(float(y0 + 0.3 * trt + self.w_act * f_act))
                return {"y": preds}

        pred = _ForecastOnlyOnlinePredictor(spec)
        fit_df = core._fit_frame_for_regime(bench, stream, "R3_online")
        fit_fut = core._fit_future_for_regime(bench, stream, "R3_online")
        pred.fit(fit_df, future=fit_fut)
        probe_fn = core._make_probe_callable(pred, bench, stream, data, spec, "R3_online")
        rep = bench.run_counterfactual_probe(probe_fn, core.ALLOWED_STAGE, equal_history=True, sample_size=16)

        by_name = {p["name"]: p for p in rep["probes"]}
        # Perturbed history 'trt' (+10 * 0.3 = +3.0) reaches forecast(history_df) cleanly
        self.assertEqual(by_name["trt_pos"]["status"], "passed", by_name["trt_pos"])
        self.assertAlmostEqual(float(by_name["trt_pos"]["mean_delta"]), 3.0, places=6)
        # Future-only 'act_pos' sees point-in-time online w_act (positive early, negative late)
        act_h1 = by_name["act_pos"]["horizons"][1]
        self.assertGreater(float(act_h1["strict_sign_rate"]), 0.25)
        self.assertLess(float(act_h1["strict_sign_rate"]), 0.85)

        # Also verify direct single-call __call__(origins, ctx) and end-to-end evaluate_method
        single_out = probe_fn(data.origins.without_labels().take(np.array([0, 2], dtype=np.int64)), bench.context)
        self.assertEqual(single_out["y@1"].shape, (2,))
        with patch.object(core, "open_bench", return_value=bench):
            res_ev = core.evaluate_method(
                bench.task.id,
                _ForecastOnlyOnlinePredictor,
                method="ForecastOnlyOnline",
                regime="R3_online",
                run_v2_audits=True,
                probe_sample_size=16,
            )
            res_ev_no = core.evaluate_method(
                bench.task.id,
                _ForecastOnlyOnlinePredictor,
                method="ForecastOnlyOnline",
                regime="R3_online",
                run_v2_audits=False,
            )
        self.assertEqual(res_ev.status, "ok")
        self.assertEqual(res_ev.score, res_ev_no.score)
        assert res_ev.probes is not None
        ev_by_name = {p["name"]: p for p in res_ev.probes["probes"]}
        self.assertEqual(ev_by_name["trt_pos"]["status"], "passed")
        self.assertGreater(float(ev_by_name["act_pos"]["strict_sign_rate"]), 0.25)
        self.assertLess(float(ev_by_name["act_pos"]["strict_sign_rate"]), 0.85)

    def test_r3_online_predict_online_causal_point_in_time_hook_and_prefix_replay(self) -> None:
        bench, stream, data = _make_segmented_constant_treatment_bench()
        spec = predictor_spec(bench)
        mid_step = int(stream.time[stream.time.size // 2])

        # 1) Hooked predictor (point_in_time_probes = True, mirrors OnlineChronos2BiasCalPredictor)
        hook_calls = {"online": 0, "probe": 0}

        class _HookedOnlineCausalPredictor:
            point_in_time_probes: bool = True

            def __init__(self, sp: dict[str, Any]) -> None:
                self.horizons = tuple(int(h) for h in sp["horizons"])
                self.origin_adj_steps_: np.ndarray = np.empty(0, dtype=np.int64)
                self.origin_adj_: np.ndarray = np.empty((0, len(self.horizons)), dtype=np.float64)

            def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                del fit_df, future
                self.origin_adj_steps_ = np.empty(0, dtype=np.int64)
                self.origin_adj_ = np.empty((0, len(self.horizons)), dtype=np.float64)

            def predict_online_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                hook_calls["online"] += 1
                self.origin_adj_steps_ = batch.origin_steps.copy()
                # Causal time-varying bias: 0 before midpoint, +4.0 after midpoint
                adj = np.where(batch.origin_steps >= mid_step, 4.0, 0.0)[:, None]
                self.origin_adj_ = np.repeat(adj, len(self.horizons), axis=1)
                return self.predict_probe_causal(batch)

            def predict_probe_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                hook_calls["probe"] += 1
                idx = np.searchsorted(self.origin_adj_steps_, batch.origin_steps, side="right") - 1
                adj = np.where((idx >= 0)[:, None], self.origin_adj_[np.maximum(idx, 0)], 0.0)
                y0 = np.nan_to_num(batch.current("y"), nan=2.0)[:, None]
                trt = np.nan_to_num(batch.current("trt"), nan=10.0)[:, None]
                act_f = np.cumsum(np.nan_to_num(batch.future_trajectory(["act"]), nan=0.0)[:, :, 0], axis=1)
                return {"y": y0 + 0.1 * trt + 0.5 * act_f + adj}

        hooked = _HookedOnlineCausalPredictor(spec)
        hooked.fit(core._fit_frame_for_regime(bench, stream, "R3_online"))
        full_batch = core.CausalBatch(bench, stream, data, spec, regime="R3_online")
        hooked.predict_online_causal(full_batch)
        self.assertEqual(hook_calls["online"], 1)
        hook_probe_fn = core._make_probe_callable(hooked, bench, stream, data, spec, "R3_online")
        rep_hook = bench.run_counterfactual_probe(hook_probe_fn, core.ALLOWED_STAGE, equal_history=True, sample_size=12)
        # Hook avoids prefix replay completely: predict_online_causal still called only once!
        self.assertEqual(hook_calls["online"], 1)
        self.assertEqual(
            {p["name"]: p["status"] for p in rep_hook["probes"]},
            {"trt_pos": "passed", "act_pos": "passed"},
        )

        # 2) Generic predict_online_causal predictor WITHOUT point_in_time_probes
        #    (tested both with and without predict_probe_causal)
        for include_probe_method in (True, False):
            class _GenericOnlineCausalPredictor:
                def __init__(self, sp: dict[str, Any]) -> None:
                    self.horizons = tuple(int(h) for h in sp["horizons"])
                    self.w_act = 1.0
                    self.seen_max = -1

                def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                    del fit_df, future
                    self.w_act = 1.0
                    self.seen_max = -1

                def predict_online_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                    self.seen_max = int(batch.origin_steps[-1]) if batch.n_origins else -1
                    self.w_act = -2.0 if self.seen_max >= mid_step else 1.0
                    y0 = np.nan_to_num(batch.current("y"), nan=2.0)[:, None]
                    trt = np.nan_to_num(batch.current("trt"), nan=10.0)[:, None]
                    act_f = np.cumsum(np.nan_to_num(batch.future_trajectory(["act"]), nan=0.0)[:, :, 0], axis=1)
                    return {"y": y0 + 0.1 * trt + self.w_act * act_f}

            if include_probe_method:
                def _probe_fn(self: Any, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                    for st in batch.origin_steps:
                        self.assert_ok = int(self.seen_max) <= int(st)
                        if not self.assert_ok:
                            raise AssertionError(f"leaked future step {self.seen_max} > {int(st)}")
                    y0 = np.nan_to_num(batch.current("y"), nan=2.0)[:, None]
                    trt = np.nan_to_num(batch.current("trt"), nan=10.0)[:, None]
                    act_f = np.cumsum(np.nan_to_num(batch.future_trajectory(["act"]), nan=0.0)[:, :, 0], axis=1)
                    return {"y": y0 + 0.1 * trt + self.w_act * act_f}

                _GenericOnlineCausalPredictor.predict_probe_causal = _probe_fn  # type: ignore[attr-defined]

            gen = _GenericOnlineCausalPredictor(spec)
            gen.fit(core._fit_frame_for_regime(bench, stream, "R3_online"))
            fitted_snap = core._clone_predictor_or_none(gen)
            # Simulate end-of-stage passive evaluation mutating `gen` to w_act = -2.0!
            gen.predict_online_causal(full_batch)
            self.assertEqual(gen.w_act, -2.0)

            gen_probe_fn = core._make_probe_callable(
                gen,
                bench,
                stream,
                data,
                spec,
                "R3_online",
                fitted_snapshot=fitted_snap,
            )
            rep_gen = bench.run_counterfactual_probe(
                gen_probe_fn, core.ALLOWED_STAGE, equal_history=True, sample_size=12
            )
            by_name = {p["name"]: p for p in rep_gen["probes"]}
            self.assertEqual(by_name["trt_pos"]["status"], "passed", by_name["trt_pos"])
            # Early origins MUST still use w_act = +1.0 (not leaked end-of-stage -2.0!)
            act_h1 = by_name["act_pos"]["horizons"][1]
            self.assertGreater(float(act_h1["strict_sign_rate"]), 0.25, f"mode={include_probe_method}: {act_h1}")
            self.assertLess(float(act_h1["strict_sign_rate"]), 0.85, f"mode={include_probe_method}: {act_h1}")

    def test_r3_online_max_origins_truncation_with_probes(self) -> None:
        task_ref = "microcosm.b1.control@1"
        bench = core.open_bench(task_ref)
        raw_stream, _ = stage_stream(bench, core.ALLOWED_STAGE)
        trunc_last_step = int(raw_stream.time[int(raw_stream.ask[14])])
        trunc_last_unix = int(core.steps_to_unix_steps(np.array([trunc_last_step], dtype=np.int64), "1d")[0])

        seen_pairs: list[tuple[int, int]] = []

        class _TruncOnlinePredictor:
            def __init__(self, spec: dict[str, Any]) -> None:
                self.targets = tuple(spec["targets"])
                self.horizons = tuple(int(h) for h in spec["horizons"])
                self.last_seen_unix = -1

            def fit(self, fit_df: pd.DataFrame, future: Mapping[str, np.ndarray] | None = None) -> None:
                del future
                self.last_seen_unix = int(core.index_to_unix_steps(fit_df.index[-1:], "1d")[0])

            def forecast_step(
                self,
                ts: pd.Timestamp,
                row: Mapping[str, float],
                future: pd.DataFrame | None = None,
            ) -> dict[str, list[float]]:
                del future
                self.last_seen_unix = int(core.index_to_unix_steps(pd.DatetimeIndex([ts]), "1d")[0])
                return {
                    t: [float(row.get(t, 0.0)) if np.isfinite(row.get(t, np.nan)) else 0.0 for _ in self.horizons]
                    for t in self.targets
                }

            def predict_probe_causal(self, batch: core.CausalBatch) -> dict[str, np.ndarray]:
                for u in batch.origin_unix_steps:
                    seen_pairs.append((self.last_seen_unix, int(u)))
                return {
                    t: np.repeat(np.nan_to_num(batch.current(t), nan=0.0)[:, None], len(self.horizons), axis=1)
                    for t in self.targets
                }

        res = core.evaluate_method(
            task_ref,
            _TruncOnlinePredictor,
            method="TruncOnline",
            regime="R3_online",
            max_origins=15,
            probe_sample_size=12,
            run_v2_audits=True,
        )
        self.assertEqual(res.status, "ok")
        self.assertTrue(res.extra.get("smoke_truncated"))
        self.assertIsNotNone(res.probes)
        self.assertGreater(len(seen_pairs), 0)
        # Zero future leakage even on origins beyond the truncated prefix!
        for seen_u, orig_u in seen_pairs:
            self.assertLessEqual(seen_u, orig_u)
            self.assertLessEqual(seen_u, trunc_last_unix)

    def test_clear_accelerator_cache_guards_unavailable_mps(self) -> None:
        from types import SimpleNamespace

        called = {"mps_empty": False}

        def _fail_mps() -> None:
            called["mps_empty"] = True
            raise AssertionError("torch.mps.empty_cache should not be called when mps is unavailable")

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            mps=SimpleNamespace(empty_cache=_fail_mps),
        )
        with patch.dict(sys.modules, {"torch": fake_torch}):
            core.clear_accelerator_cache()
        self.assertFalse(called["mps_empty"])


if __name__ == "__main__":
    unittest.main()
