"""Focused regression tests for P0-1, P0-2, P0-3, P0-4, and P1 evolution/evaluation fixes."""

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

from ecogym.data.frame import Frame, _canonical_float_bytes
from ecogym.data.spec import ColumnSpec
from ecogym.domains import load_domains
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import (
    Limits,
    ProbeScenario,
    judge_program,
    predictor_spec,
    run_predictor_scenarios,
    stage_stream,
)
from ecogym.episodes.models.broker import ModelBroker, _build_dense_causal_windows, _build_sparse_causal_windows
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.workspace import task_brief
from ecogym.evaluation import Bench, Evaluation
from ecogym.evaluation.probes import run_counterfactual_probe
from ecogym.evaluation.suite import TaskPair, compare_suite, summarize_probes
from ecogym.evolution import verify
from ecogym.evolution.evolver import (
    EvolverTools,
    evaluate_program_diagnostics,
    run_program_counterfactual_probes,
)
from ecogym.evolution.loop import Evolution
from ecogym.kernel import clock
from ecogym.task.suite import SuiteGates, suite_spec

from .helpers import synthetic_bench, synthetic_frame, synthetic_task

load_domains()

_CACHE_TMP: tempfile.TemporaryDirectory[str] | None = None
_CACHE_PATCH: Any = None


def setUpModule() -> None:
    global _CACHE_TMP, _CACHE_PATCH
    _CACHE_TMP = tempfile.TemporaryDirectory(prefix="ecogym-p0-fixes-cache-")
    _CACHE_PATCH = mock.patch.dict(os.environ, {"ECOGYM_CACHE_DIR": _CACHE_TMP.name})
    _CACHE_PATCH.start()


def tearDownModule() -> None:
    global _CACHE_TMP, _CACHE_PATCH
    if _CACHE_PATCH is not None:
        _CACHE_PATCH.stop()
        _CACHE_PATCH = None
    if _CACHE_TMP is not None:
        _CACHE_TMP.cleanup()
        _CACHE_TMP = None


def _try_runtime() -> sbx.Runtime | None:
    try:
        return sbx.discover_runtime()
    except (sbx.SandboxUnavailable, OSError):
        return None


def _improved_eval(base_eval: Evaluation, improve: float = 0.35) -> Evaluation:
    obs = base_eval.stage.observed
    pred = base_eval.predicted.copy()
    ok = np.isfinite(obs) & np.isfinite(pred)
    pred[ok] = pred[ok] + improve * (obs[ok] - pred[ok])
    return Evaluation(
        genome=base_eval.genome,
        stage=base_eval.stage,
        predicted=pred,
        clipped=np.zeros_like(base_eval.clipped),
        fit=dict(base_eval.fit),
        raw_predicted=pred.copy(),
    )


class P02ProbeGroupingAndExecutionTests(unittest.TestCase):
    def test_probes_grouping_cuts_microcosm_b1_b2_and_greenhouse_forward_passes(self) -> None:
        # Microcosm B1: 16 probes -> 4 unique perturbations (+ 1 base = 5 calls total, vs 32 previously!)
        b1 = Bench.open("microcosm.b1.control@1")
        b1_stage = b1.stage("model_selection")
        b1_spec, b1_state = b1.preset("expert"), None
        from ecogym.solvers.base import get_solver

        solver_b1 = get_solver(b1_spec.solver)
        b1_state = b1.fitted(b1_spec)
        b1_calls = 0

        def _counting_b1(origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            nonlocal b1_calls
            b1_calls += 1
            return solver_b1.predict(b1_state, origins, ctx)

        rep_b1 = run_counterfactual_probe(
            _counting_b1, b1_stage.origins.without_labels(), b1.context, fit_origins=b1.fit_data, sample_size=32
        )
        self.assertEqual(rep_b1["summary"]["total"], 16)
        self.assertEqual(rep_b1["summary"]["passed"], 16, rep_b1)
        self.assertEqual(b1_calls, 5, "B1 must execute 1 base + 4 grouped perturbation passes (16 -> 4)")

        # Microcosm B2: 14 probes -> 4 unique perturbations (+ 1 base = 5 calls total!)
        b2 = Bench.open("microcosm.b2.control@1")
        b2_stage = b2.stage("model_selection")
        b2_preset = b2.preset("expert")
        solver_b2 = get_solver(b2_preset.solver)
        b2_state = b2.fitted(b2_preset)
        b2_calls = 0

        def _counting_b2(origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            nonlocal b2_calls
            b2_calls += 1
            return solver_b2.predict(b2_state, origins, ctx)

        rep_b2 = run_counterfactual_probe(
            _counting_b2, b2_stage.origins.without_labels(), b2.context, fit_origins=b2.fit_data, sample_size=32
        )
        self.assertEqual(rep_b2["summary"]["total"], 14)
        self.assertEqual(rep_b2["summary"]["passed"], 14, rep_b2)
        self.assertEqual(b2_calls, 5, "B2 must execute 1 base + 4 grouped perturbation passes (14 -> 4)")

        # Synthetic 5-probe greenhouse-like spec -> 3 unique perturbations (+ 1 base = 4 calls total!)
        frame = synthetic_frame(days=40, seed=19)
        gh_like_probes = (
            {"name": "p1_a", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1, "clip": [0.0, 100.0]},
            {"name": "p1_b", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1, "clip": [0.0, 100.0]},
            {"name": "p2", "column": "x", "delta": 5.0, "target": "y", "expected_sign": 1, "clip": [0.0, 100.0]},
            {"name": "p3_a", "column": "x", "delta": -2.0, "target": "y", "expected_sign": -1, "clip": [0.0, 100.0]},
            {"name": "p3_b", "column": "x", "delta": -2.0, "target": "y", "expected_sign": -1, "clip": [0.0, 100.0]},
        )
        task = synthetic_task(id="syn_gh5@1", known_future_roles=("action",), probes=gh_like_probes)
        bench = synthetic_bench(task=task, frame=frame)
        st = bench.stage("model_selection")
        gh_calls = 0

        def _counting_gh(origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            nonlocal gh_calls
            gh_calls += 1
            return {
                cell.key: 10.0 + 0.5 * origins.future_known("x", cell.horizon)
                for cell in ctx.task.cells
            }

        rep_gh = run_counterfactual_probe(
            _counting_gh, st.origins.without_labels(), bench.context, fit_origins=bench.fit_data, sample_size=16
        )
        self.assertEqual(rep_gh["summary"]["total"], 5)
        self.assertEqual(rep_gh["summary"]["passed"], 5)
        self.assertEqual(gh_calls, 4, "5 probes sharing 3 perturbation signatures must run 1 base + 3 pert passes")

    def test_broker_sparse_probe_warmup_evaluates_only_asked_positions_and_blocks_sealed(self) -> None:
        rng = np.random.default_rng(123)
        n_fit, n_stage, n_cols = 80, 240, 3
        fit_time = np.arange(1000, 1000 + n_fit, dtype=np.int64)
        stage_time = np.arange(1000 + n_fit, 1000 + n_fit + n_stage, dtype=np.int64)
        fit_vals = rng.normal(20.0, 2.0, size=(n_fit, n_cols))
        stage_vals = rng.normal(20.0, 2.0, size=(n_stage, n_cols))
        stage_fut = rng.normal(20.0, 2.0, size=(n_stage, 6, 1))
        positions = np.array([5, 40, 100, 180, 230], dtype=np.int64)

        # Bit-identical causal lookback windows compared to full dense warmup!
        dense_w = _build_dense_causal_windows(fit_vals, stage_vals, context_length=64)
        sparse_w = _build_sparse_causal_windows(fit_vals, stage_vals, positions, context_length=64)
        self.assertEqual(sparse_w.shape, (5, 64, 3))
        np.testing.assert_array_equal(sparse_w, dense_w[positions])

        spec = {"targets": ["y"], "horizons": [1, 6]}
        with tempfile.TemporaryDirectory() as tmp:
            cache = ModelCache(Path(tmp) / "cache")
            broker = ModelBroker(device="cpu", cache=cache)
            try:
                # Strictly prohibited on sealed stages
                for sealed in ("validation", "final_test"):
                    with self.assertRaises(PermissionError):
                        broker.warmup_probe_tsfm(
                            "chronos3_cov",
                            stage=sealed,
                            columns=("y", "x1", "x2"),
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stage_time,
                            stage_values=stage_vals,
                            step="1h",
                            spec=spec,
                            probe_positions=positions,
                        )

                captured_batches: list[int] = []

                def _fake_worker_call(op: str, meta: Any, in_arrays: Any = None, **_kw: Any):
                    self.assertEqual(op, "forecast_tsfm")
                    bw = in_arrays["batch_windows"]
                    captured_batches.append(int(bw.shape[0]))
                    fc = np.zeros((bw.shape[0], 1, 2), dtype=np.float64)
                    if "future_covariates" in in_arrays:
                        fc[:, 0, 0] = in_arrays["future_covariates"][:, 0, 0]
                        fc[:, 0, 1] = in_arrays["future_covariates"][:, 5, 0]
                    return {"guard": "ok"}, {"forecasts": fc}

                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call):
                    # First call at position 40 warms ONLY the 5 probe positions (NOT all 240 rows!)
                    resp1 = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos3_cov", "source": "raw_history", "use_known_future": True},
                        session_id="s1",
                        ipc_dir=Path(tmp) / "ipc",
                        stage="model_selection",
                        columns=("y", "x1", "x2"),
                        fit_time=fit_time,
                        fit_values=fit_vals,
                        stage_time=stage_time,
                        stage_values=stage_vals,
                        step="1h",
                        spec=spec,
                        position=40,
                        stage_future=stage_fut,
                        future_columns=("x1",),
                        probe_positions=positions,
                    )
                    self.assertTrue(resp1["ok"], resp1)
                    self.assertFalse(resp1["cache_hit"])
                    self.assertEqual(captured_batches, [5])
                    self.assertAlmostEqual(resp1["result"]["forecasts"]["y"][0], float(stage_fut[40, 0, 0]))

                    # Second call at position 180 hits LRU cache with ZERO worker calls!
                    resp2 = broker.handle_judge_call(
                        "forecast_tsfm",
                        {"model_id": "chronos3_cov", "source": "raw_history", "use_known_future": True},
                        session_id="s1",
                        ipc_dir=Path(tmp) / "ipc",
                        stage="model_selection",
                        columns=("y", "x1", "x2"),
                        fit_time=fit_time,
                        fit_values=fit_vals,
                        stage_time=stage_time,
                        stage_values=stage_vals,
                        step="1h",
                        spec=spec,
                        position=180,
                        stage_future=stage_fut,
                        future_columns=("x1",),
                        probe_positions=positions,
                    )
                    self.assertTrue(resp2["ok"], resp2)
                    self.assertTrue(resp2["cache_hit"])
                    self.assertEqual(captured_batches, [5])
                    self.assertAlmostEqual(resp2["result"]["forecasts"]["y"][1], float(stage_fut[180, 5, 0]))
            finally:
                broker.close()

    def test_run_predictor_scenarios_single_fit_stateless_and_stateful_real_sandbox(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")

        frame = synthetic_frame(days=30, seed=42)
        task = synthetic_task(
            id="syn_scen@1",
            known_future_roles=("action",),
            probes=(
                {"name": "x_pos_1", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},
                {"name": "x_pos_2", "column": "x", "delta": 5.0, "target": "y", "expected_sign": 1},
            ),
        )
        bench = synthetic_bench(task=task, frame=frame)
        base_stream, _stage_data = stage_stream(bench, "calibration_uq")
        spec = predictor_spec(bench)
        ask = base_stream.ask[:4].copy()
        self.assertEqual(ask.size, 4)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Stateless predictor: fit() runs ONCE, forecast() runs ONLY at asked positions (not full stage!)
            p_stateless = Path(tmp) / "stateless"
            p_stateless.mkdir()
            (p_stateless / "predictor.py").write_text(
                "import sys\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.bias = 0.0\n"
                "    def fit(self, history, future=None):\n"
                "        print('FIT_CALLED', file=sys.stderr)\n"
                "        self.bias = float(history['y'].iloc[-1])\n"
                "    def forecast(self, history, future=None):\n"
                "        print('FORECAST_CALLED', file=sys.stderr)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        out = []\n"
                "        for h in self.spec['horizons']:\n"
                "            fx = float(future['x'].iloc[h - 1]) if future is not None else 0.0\n"
                "            out.append(0.5 * y0 + 0.5 * self.bias + 0.25 * fx)\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            _, base_ev = judge_program(bench, p_stateless, "calibration_uq", rt, limits=Limits(total_seconds=60.0))
            assert base_stream.stage_future is not None
            fut1 = base_stream.stage_future.copy()
            fut1[ask, :, 0] += 2.0
            fut2 = base_stream.stage_future.copy()
            fut2[ask, :, 0] += 6.0
            runs = run_predictor_scenarios(
                p_stateless,
                base_stream,
                [ProbeScenario(ask=ask, stage_future=fut1), ProbeScenario(ask=ask, stage_future=fut2)],
                spec,
                rt,
                limits=Limits(total_seconds=60.0),
                step=bench.frame.step,
            )
            self.assertEqual(len(runs), 2)
            self.assertEqual(runs[0].status, "ok", runs[0].stderr)
            self.assertEqual(runs[1].status, "ok", runs[1].stderr)
            # Fit ran ONCE across both scenarios!
            self.assertEqual(runs[0].stderr.count("FIT_CALLED"), 1)
            # Forecast ran ONLY on asked positions (4 * 2 = 8), NOT full stage (~100+)!
            self.assertEqual(runs[0].stderr.count("FORECAST_CALLED"), int(ask.size) * 2)
            # Counterfactual delta matches exact 0.25 * (6 - 2) = 1.0!
            np.testing.assert_allclose(runs[1].predicted - runs[0].predicted, 1.0, atol=1e-6)

            # End-to-end run_program_counterfactual_probes passes with 1 subprocess!
            ps = run_program_counterfactual_probes(
                bench, p_stateless, "calibration_uq", rt, base_evaluation=base_ev, sample_size=8
            )
            assert ps is not None
            self.assertTrue(ps["probe_passed"], ps)
            self.assertEqual(ps["probe_status"], "passed")

            # 2) Stateful forecast_step predictor: fit() runs ONCE, probe_at clones don't corrupt online state!
            p_step = Path(tmp) / "step_pred"
            p_step.mkdir()
            (p_step / "predictor.py").write_text(
                "import sys\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.steps = 0\n"
                "    def fit(self, history, future=None):\n"
                "        print('STEP_FIT', file=sys.stderr)\n"
                "    def forecast_step(self, ts, row, future=None):\n"
                "        self.steps += 1\n"
                "        out = []\n"
                "        for h in self.spec['horizons']:\n"
                "            fx = float(future['x'].iloc[h - 1]) if future is not None else 0.0\n"
                "            out.append(float(self.steps) + 0.5 * fx)\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            runs_step = run_predictor_scenarios(
                p_step,
                base_stream,
                [ProbeScenario(ask=ask, stage_future=fut1), ProbeScenario(ask=ask, stage_future=fut2)],
                spec,
                rt,
                limits=Limits(total_seconds=60.0),
                step=bench.frame.step,
            )
            self.assertEqual(runs_step[0].status, "ok", runs_step[0].stderr)
            self.assertEqual(runs_step[0].stderr.count("STEP_FIT"), 1)
            # Both scenarios at same step see identical `self.steps` and differ strictly by 0.5 * (6 - 2) = 2.0!
            np.testing.assert_allclose(runs_step[1].predicted - runs_step[0].predicted, 2.0, atol=1e-6)

            # Sealed stage strictly rejected
            sealed_stream = mock.Mock(stage="validation")
            with self.assertRaises(PermissionError):
                run_predictor_scenarios(p_stateless, sealed_stream, [ProbeScenario(ask=ask)], spec, rt)

    def test_evolver_skips_probes_when_require_probes_false_and_upgrades_cache_when_true(self) -> None:
        frame = synthetic_frame(days=30, seed=17)
        task = synthetic_task(
            id="syn_skip_gate@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        naive_g = bench.genome({
            "solver": "recipe_ridge@1",
            "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
        })
        naive_ev = bench.evaluate(naive_g, "calibration_uq")
        fake_report = {
            "status": "ok",
            "score": 0.1,
            "coverage": 1.0,
            "fit_seconds": 0.01,
            "seconds": 0.02,
            "errors": [],
            "stderr": "",
            "cells": naive_ev.cells(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl = root / "tpl"
            tpl.mkdir()
            (tpl / "predictor.py").write_text("# stub\n", encoding="utf-8")

            # 1) require_probes=False -> zero probe calls!
            tools_off = EvolverTools(
                root=root, incumbent=None, names=["a"], tag="t", smoke=bench, runtime=None,
                limits=Limits(), forbidden=(), deadline=clock.now() + 600, usage=dict,
                event=lambda *_: None, generation=1, suite_gates=SuiteGates(require_probes=False),
            )
            with (
                mock.patch("ecogym.evolution.evolver.judge_program", return_value=(dict(fake_report), naive_ev)),
                mock.patch("ecogym.evolution.evolver.run_program_counterfactual_probes") as probe_mock,
            ):
                rep_off = tools_off._judge_template(tpl, root / "chk1")
            probe_mock.assert_not_called()
            self.assertNotIn("probes", rep_off[task.id])

            # 2) Same template now requested with run_probes=True -> upgrades cached report with probes!
            probe_ok = {"total": 1, "evaluated": 1, "passed_count": 1, "failed_count": 0, "skipped_count": 0,
                        "probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed", "failed_probes": []}
            with (
                mock.patch("ecogym.evolution.evolver.judge_program") as judge_mock,
                mock.patch("ecogym.evolution.evolver.run_program_counterfactual_probes", return_value=probe_ok) as pm,
            ):
                rep_up = tools_off._judge_template(tpl, root / "chk2", run_probes=True)
            judge_mock.assert_not_called()
            pm.assert_called_once()
            self.assertEqual(rep_up[task.id]["probes"]["probe_passed"], True)


class P03FailClosedAdoptionGatesTests(unittest.TestCase):
    def test_compare_suite_fails_closed_on_missing_or_error_probes_and_diagnostics(self) -> None:
        base_pairs: list[TaskPair] = []
        for idx in range(4):
            frame = synthetic_frame(days=40, seed=90 + idx)
            task = synthetic_task(id=f"syn_fc_{idx}@1", episodes=("A",))
            bench = synthetic_bench(task=task, frame=frame)
            naive_g = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            inc = bench.evaluate(naive_g, "model_selection")
            cand = _improved_eval(inc, improve=0.35)
            base_pairs.append(TaskPair(
                task.id, (cand,), (inc,), group=f"g{idx}",
                probe_passed=True, probe_pass_rate=1.0, probe_status="passed",
                diagnostic_violation_rate=0.0, diagnostic_status="ok",
            ))

        gates = SuiteGates(min_delta=0.005, resamples=200, require_probes=True, max_diagnostic_violation_rate=0.05)

        # 1) Legitimate skipped_inactive passes
        skip_pairs = list(base_pairs)
        skip_pairs[0] = TaskPair(
            base_pairs[0].task, base_pairs[0].candidate, base_pairs[0].incumbent, group=base_pairs[0].group,
            probe_passed=None, probe_pass_rate=None, probe_status="skipped_inactive",
            diagnostic_violation_rate=0.0, diagnostic_status="ok",
        )
        self.assertTrue(compare_suite(skip_pairs, gates, "s", deterministic=True).adopted)

        # 2) Probe missing/None/error -> FAIL CLOSED (even under deterministic Pareto!)
        for bad_status in (None, "missing", "error"):
            bad_p = list(base_pairs)
            bad_p[1] = TaskPair(
                base_pairs[1].task, base_pairs[1].candidate, base_pairs[1].incumbent, group=base_pairs[1].group,
                probe_passed=None, probe_pass_rate=None, probe_status=bad_status,
                diagnostic_violation_rate=0.0, diagnostic_status="ok",
            )
            dec = compare_suite(bad_p, gates, "s", deterministic=True)
            self.assertFalse(dec.adopted, f"status={bad_status!r} must fail closed")
            self.assertTrue(dec.reason.startswith("probe_gate_failed:"), dec.reason)
            self.assertIn(base_pairs[1].task, dec.probe_failures)

        # 3) Diagnostic missing/None/error -> FAIL CLOSED; not_declared -> passes
        not_decl_d = list(base_pairs)
        not_decl_d[0] = TaskPair(
            base_pairs[0].task, base_pairs[0].candidate, base_pairs[0].incumbent, group=base_pairs[0].group,
            probe_passed=True, probe_pass_rate=1.0, probe_status="passed",
            diagnostic_violation_rate=None, diagnostic_status="not_declared",
        )
        self.assertTrue(compare_suite(not_decl_d, gates, "s", deterministic=True).adopted)

        for bad_d in (None, "missing", "error"):
            bad_diag = list(base_pairs)
            bad_diag[2] = TaskPair(
                base_pairs[2].task, base_pairs[2].candidate, base_pairs[2].incumbent, group=base_pairs[2].group,
                probe_passed=True, probe_pass_rate=1.0, probe_status="passed",
                diagnostic_violation_rate=None, diagnostic_status=bad_d,
            )
            dec = compare_suite(bad_diag, gates, "s", deterministic=True)
            self.assertFalse(dec.adopted, f"diag status={bad_d!r} must fail closed")
            self.assertTrue(dec.reason.startswith("diagnostic_gate_failed:"), dec.reason)
            self.assertIn(base_pairs[2].task, dec.diagnostic_errors)

    def test_loop_v2_metadata_fails_closed_on_sandbox_extraction_and_diag_failures(self) -> None:
        frame = synthetic_frame(days=40, seed=31)
        task = synthetic_task(
            id="syn_loop_fc@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
            diagnostics=("microcosm.ecology@1",),
        )
        bench = synthetic_bench(task=task, frame=frame)
        naive_g = bench.genome({
            "solver": "recipe_ridge@1",
            "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
        })
        ev_sel = bench.evaluate(naive_g, "model_selection")

        fake_evo = object.__new__(Evolution)
        fake_evo.benches = {task.id: bench}
        fake_evo.suite = types.SimpleNamespace(
            gates=SuiteGates(require_probes=True, max_diagnostic_violation_rate=0.05)
        )
        fake_evo.config = types.SimpleNamespace(limits=Limits())
        fake_evo.cancel = None
        fake_evo._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
        fake_evo._episode_scored_meta = lambda *_a, **_kw: None  # type: ignore[method-assign]

        # 1) discover_runtime raises SandboxUnavailable -> probes FAIL CLOSED (not None!)
        with mock.patch("ecogym.evolution.loop.discover_runtime", side_effect=sbx.SandboxUnavailable("no sandbox")):
            meta_no_rt = fake_evo._task_pair_v2_metadata(
                task, [{"scored_start": True, "program_digest": "d1"}], [ev_sel], None, run_id="r1", generation=1
            )
        self.assertFalse(meta_no_rt["probe_passed"])
        self.assertEqual(meta_no_rt["probe_status"], "error")
        self.assertIn("probe_sandbox_unavailable", meta_no_rt["failed_probes"])

        # 2) Extraction fails (resolved_prog=None) -> probes FAIL CLOSED!
        dummy_rt = sbx.Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None, links=())
        with mock.patch("ecogym.evolution.loop.discover_runtime", return_value=dummy_rt):
            meta_no_prog = fake_evo._task_pair_v2_metadata(
                task, [{"predictions": "/nonexistent/pred.npz", "program_digest": "d2"}], [ev_sel],
                None, run_id="r1", generation=1,
            )
        self.assertFalse(meta_no_prog["probe_passed"])
        self.assertIn("probe_program_unavailable", meta_no_prog["failed_probes"])

        # 3) Legitimate skipped_inactive passes cleanly!
        skip_sum = summarize_probes({
            "summary": {"total": 1, "passed": 0, "failed": 0, "skipped": 1, "failed_probes": []},
        })
        assert skip_sum is not None
        self.assertEqual(skip_sum["probe_status"], "skipped_inactive")
        diag_ok = {"passed": True, "violation_rate": 0.0, "diagnostic_status": "ok"}
        with (
            mock.patch("ecogym.evolution.loop.discover_runtime", return_value=dummy_rt),
            mock.patch("ecogym.evolution.loop.run_program_counterfactual_probes", return_value=skip_sum),
            mock.patch("ecogym.evolution.loop.evaluate_program_diagnostics", return_value=diag_ok),
            tempfile.TemporaryDirectory() as tmp,
        ):
            h_root = Path(tmp)
            (h_root / "template").mkdir()
            (h_root / "template" / "predictor.py").write_text("# ok\n", encoding="utf-8")
            meta_skip = fake_evo._task_pair_v2_metadata(
                task, [{"scored_start": True, "program_digest": "d3"}], [ev_sel],
                types.SimpleNamespace(root=h_root), run_id="r1", generation=1,
            )
        self.assertIsNone(meta_skip["probe_passed"])
        self.assertEqual(meta_skip["probe_status"], "skipped_inactive")
        self.assertEqual(meta_skip["diagnostic_status"], "ok")

        # 4) Clipped eval missing raw_predicted where rejudge fails -> diagnostic FAILS CLOSED!
        clipped_ev = Evaluation(
            genome=ev_sel.genome,
            stage=ev_sel.stage,
            predicted=ev_sel.predicted.copy(),
            clipped=np.ones_like(ev_sel.clipped),
            raw_predicted=None,
        )
        with mock.patch("ecogym.evolution.loop.discover_runtime", side_effect=sbx.SandboxUnavailable("no sandbox")):
            meta_diag_fail = fake_evo._task_pair_v2_metadata(
                task, [{"scored_start": True, "program_digest": "d4"}], [clipped_ev], None, run_id="r1", generation=1
            )
        self.assertEqual(meta_diag_fail["diagnostic_status"], "error")

        # 5) evaluate_program_diagnostics returns explicit error dict on exception
        with mock.patch.object(bench, "evaluate_diagnostics", side_effect=RuntimeError("diag boom")):
            d_err = evaluate_program_diagnostics(bench, ev_sel)
        assert d_err is not None
        self.assertEqual(d_err["diagnostic_status"], "error")
        self.assertIsNone(d_err["violation_rate"])

        # 6) verify._compare enforces require_probes / max_diagnostic_violation_rate fail-closed when missing,
        #    and adopts once verified probes+diagnostics (or explicit allow_unverified_gates=True) are supplied.
        ev_better = _improved_eval(ev_sel, improve=0.4)
        strict_gates = SuiteGates(
            min_delta=0.005, resamples=200, require_probes=True, max_diagnostic_violation_rate=0.05
        )
        with mock.patch("ecogym.evolution.verify.task_spec", return_value=task):
            dec_missing = verify._compare(
                {"final": {task.id: (ev_better,)}, "seed": {task.id: (ev_sel,)}},
                strict_gates,
                "seal-seed",
            )
            dec_verified = verify._compare(
                {"final": {task.id: (ev_better,)}, "seed": {task.id: (ev_sel,)}},
                strict_gates,
                "seal-seed",
                probes_by_version={
                    "final": {task.id: {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed"}},
                    "seed": {task.id: {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed"}},
                },
                diagnostics_by_version={
                    "final": {task.id: {"violation_rate": 0.0, "diagnostic_status": "ok"}},
                },
            )
            dec_waived = verify._compare(
                {"final": {task.id: (ev_better,)}, "seed": {task.id: (ev_sel,)}},
                strict_gates,
                "seal-seed",
                allow_unverified_gates=True,
            )
        assert dec_missing is not None and dec_verified is not None and dec_waived is not None
        self.assertFalse(dec_missing["adopted"], dec_missing)
        self.assertTrue(dec_missing["reason"].startswith("probe_gate_failed:"), dec_missing)
        self.assertTrue(dec_verified["adopted"], dec_verified)
        self.assertTrue(dec_waived["adopted"], dec_waived)
        self.assertTrue(dec_waived.get("gates_waived"), dec_waived)


class P04FrameDigestDeterminismTests(unittest.TestCase):
    def test_frame_digest_invariant_to_1ulp_neg_zero_and_nan_payloads_for_v1_and_v2(self) -> None:
        t = np.arange(100, 120, dtype=np.int64)
        specs = {
            "y": ColumnSpec("y", "state", "u"),
            "x": ColumnSpec("x", "action", "u"),
        }
        vspecs = {"vf": ColumnSpec("vf", "weather_forecast", "u", max_horizon=3)}

        base_y = np.linspace(-1.0, 25.0, 20, dtype=np.float64)
        base_y[0] = 0.0
        base_y[5] = np.nan
        base_x = np.linspace(0.0, 100.0, 20, dtype=np.float64)
        base_v = np.stack([base_x + 1.0, base_x + 2.0, base_x + 3.0], axis=1)
        base_v[2, 1] = np.nan
        base_v[3, 0] = 0.0

        # Construct perturbed copy with 1-ULP / 1e-13 SIMD drift, -0.0, and non-canonical NaN bit payloads!
        drift_y = base_y.copy()
        drift_y[1:4] += 1e-13
        drift_y[6:10] -= 2e-14
        drift_y[0] = -0.0
        drift_y.view("<u8")[5] = np.uint64(0xFFF8000000000042)

        drift_v = base_v.copy()
        drift_v[4:8, :] += 5e-14
        drift_v[3, 0] = -0.0
        drift_v.view("<u8")[2, 1] = np.uint64(0x7FF8000000000099)

        # v1 (no vintages)
        f1_a = Frame.build("ds", "1h", [("A", t, {"y": base_y, "x": base_x})], specs)
        f1_b = Frame.build("ds", "1h", [("A", t, {"y": drift_y, "x": base_x})], specs)
        self.assertEqual(f1_a.digest, f1_b.digest)

        # v2 (with vintages)
        f2_a = Frame.build(
            "ds", "1h", [("A", t, {"y": base_y, "x": base_x})], specs,
            vintages={"A": {"vf": base_v}}, vintage_specs=vspecs,
        )
        f2_b = Frame.build(
            "ds", "1h", [("A", t, {"y": drift_y, "x": base_x})], specs,
            vintages={"A": {"vf": drift_v}}, vintage_specs=vspecs,
        )
        self.assertEqual(f2_a.digest, f2_b.digest)
        self.assertNotEqual(f1_a.digest, f2_a.digest)

        # Real data change (1e-6) still changes digest!
        changed_y = base_y.copy()
        changed_y[1] += 1e-6
        f1_c = Frame.build("ds", "1h", [("A", t, {"y": changed_y, "x": base_x})], specs)
        self.assertNotEqual(f1_a.digest, f1_c.digest)

        # Extreme values (1e20, 1e300, +-inf) produce no warnings and deterministic bytes
        ext = np.array([0.0, -0.0, 1e20, 1e300, np.inf, -np.inf, np.nan], dtype="<f8")
        b_ext = _canonical_float_bytes(ext)
        self.assertEqual(len(b_ext), ext.size * 8)


class P1SequencePromptsAndSuitesTests(unittest.TestCase):
    def test_seed_predictor_accepts_future_kwarg(self) -> None:
        seed_path = (
            Path(__file__).resolve().parents[2]
            / "src" / "ecogym" / "harness" / "seed" / "template" / "predictor.py"
        )
        mod_spec = importlib.util.spec_from_file_location("_test_seed_predictor", seed_path)
        assert mod_spec is not None and mod_spec.loader is not None
        seed_mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(seed_mod)
        spec = {
            "targets": ["y"],
            "horizons": [1, 3],
            "season_steps": 1,
            "baselines": {"y@1": "persistence", "y@3": "persistence"},
        }
        p = seed_mod.Predictor(spec)

        class _Col:
            def __init__(self, vals: list[float]) -> None:
                self._vals = np.asarray(vals, dtype=float)

            def to_numpy(self, dtype=float) -> np.ndarray:
                return np.asarray(self._vals, dtype=dtype)

        hist = {"y": _Col([1.0, 2.5, 4.0])}
        p.fit(hist, future={"x": np.ones((3, 3))})
        out = p.forecast(hist, future={"x": np.ones(3)})
        self.assertEqual(out, {"y": [4.0, 4.0]})

    def test_sequence_role_future_streaming_avoids_quadratic_index_scan(self) -> None:
        class _CountingIndex(list):
            def __init__(self, items: list[int]) -> None:
                super().__init__(items)
                self.iter_count = 0

            def __iter__(self):
                self.iter_count += 1
                return super().__iter__()

        class _Col:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = np.asarray(arr, dtype=np.float64)
                self.iloc = self._arr

            def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
                return np.array(self._arr, dtype=dtype, copy=copy)

        class _Frame:
            def __init__(self, data: dict[str, np.ndarray], idx: _CountingIndex) -> None:
                self.columns = list(data)
                self._data = {k: _Col(v) for k, v in data.items()}
                self.index = idx
                self._n = len(idx)

            def __len__(self) -> int:
                return self._n

            def __getitem__(self, col: str) -> _Col:
                return self._data[col]

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "seq_o1"
            EvolverTools._render_artifact_probe_template(
                tdir,
                artifact_digest="seq_o1",
                kind="linear_seq",
                alias="seq_o1",
                is_sequence=True,
                channel_independent=True,
                feature_schema={"role_semantic_exog": True, "role_semantic_future": True},
            )
            code = (tdir / "predictor.py").read_text(encoding="utf-8")
            seen: list[np.ndarray] = []

            def _fake_pred(_d: str, body: dict[str, Any], *, spec: dict[str, Any], **_kw: Any):
                arr = np.asarray(body["history_tail"], dtype=np.float64)
                seen.append(arr.copy())
                return {"y": [float(arr[-1, 0]) for _ in spec["horizons"]]}

            stub_mod = types.ModuleType("ecogym_models")
            stub_mod.predict_artifact = _fake_pred  # type: ignore[attr-defined]
            ns: dict[str, Any] = {}
            spec = {
                "targets": ["y"],
                "horizons": [1, 3, 7],
                "columns": [{"name": "y", "role": "state"}, {"name": "u", "role": "action"}],
                "known_future_columns": ["u"],
                "known_future_specs": [{"name": "u", "role": "action"}],
                "future_pairings": {},
            }
            with mock.patch.dict(sys.modules, {"ecogym_models": stub_mod}):
                exec(compile(code, "predictor.py", "exec"), ns)
                pred = ns["Predictor"](spec)
                n0 = 40
                y_fit = np.linspace(1.0, 5.0, n0)
                u_fit = np.linspace(0.0, 1.0, n0)
                fut_fit = np.stack([u_fit + 0.1 * h for h in range(1, 8)], axis=1)
                pred.fit(_Frame({"y": y_fit, "u": u_fit}, _CountingIndex(list(range(n0)))), future={"u": fut_fit})

                # Stream 15 consecutive steps: full-index iteration count MUST stay 0 on incremental appends!
                y_cur, u_cur = y_fit.tolist(), u_fit.tolist()
                for step in range(15):
                    y_cur.append(5.0 + 0.1 * step)
                    u_cur.append(0.5 + 0.02 * step)
                    idx = _CountingIndex(list(range(n0 + step + 1)))
                    hf = _Frame({"y": np.array(y_cur), "u": np.array(u_cur)}, idx)
                    fut_step = _Frame(
                        {"u": np.array([0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8])},
                        _CountingIndex(list(range(7))),
                    )
                    pred.forecast(hf, future=fut_step)
                    self.assertEqual(idx.iter_count, 0, "incremental streaming must NOT scan full history.index!")
                self.assertEqual(seen[-1].shape, (n0 + 15, 17))

    def test_workspace_task_brief_consistent_packages_tsfm_future_and_shapes(self) -> None:
        frame = synthetic_frame(days=30, seed=5)
        task = synthetic_task(id="syn_brief@1", known_future_roles=("action",))
        bench = synthetic_bench(task=task, frame=frame)
        bounds = {"scored_days": 5.0}
        mctx = types.SimpleNamespace(
            enabled=True,
            config=types.SimpleNamespace(
                model_pretrained_enabled=True,
                model_training_enabled=True,
                model_device="cuda",
            ),
            allowed_models=("chronos3_cov", "tabpfn_v2", "tabicl_v2", "tirex2"),
        )
        brief = task_brief(
            bench,
            bounds,
            minutes=10,
            tokens=100_000,
            deadline=clock.now() + 600,
            limits=Limits(),
            model_context=mctx,
        )
        # Consistent preinstalled sandbox packages (no 3-way contradiction)
        self.assertNotIn("仅预装了 numpy/scipy/sklearn/statsmodels", brief)
        self.assertIn("lightgbm", brief)
        self.assertIn("xgboost", brief)
        self.assertIn("numpy、pandas、scipy、scikit-learn、statsmodels、lightgbm、xgboost", brief)
        # Documented TSFM known-future API + fit/forecast shape asymmetry + early GPU guidance
        self.assertIn("use_known_future=True", brief)
        self.assertIn("future_covariates", brief)
        self.assertIn("dict[str, np.ndarray]", brief)
        self.assertIn("(len(history), max_h)", brief)
        self.assertIn("(max_h, C_fut)", brief)
        self.assertIn("chronos3_cov", brief)
        self.assertIn("tabpfn_v2", brief)
        self.assertIn("tabicl_v2", brief)
        self.assertIn("tirex2", brief)

    def test_v2_suite_tomls_enable_require_probes_and_diagnostic_cap(self) -> None:
        for sid in (
            "ecology.control.cross_domain@1",
            "greenhouse.control.climate@1",
            "microcosm.control.world_model@1",
        ):
            s = suite_spec(sid)
            self.assertTrue(s.gates.require_probes, sid)
            self.assertAlmostEqual(s.gates.max_diagnostic_violation_rate or 0.0, 0.05, msg=sid)


if __name__ == "__main__":
    unittest.main()
