"""Comprehensive regression tests for V16 P0-1, P0-2, and P0-3 evolution gate, probe, and relay fixes."""

from __future__ import annotations

import os
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.domains import load_domains
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.judge import Limits, Run
from ecogym.episodes.tools import (
    LOCAL_PROBE_SAMPLE_SIZE,
    EpisodeTools,
    run_local_counterfactual_probes,
    summarize_local_probes,
)
from ecogym.evaluation import Bench, Evaluation
from ecogym.evaluation.probes import run_counterfactual_probe
from ecogym.evaluation.suite import (
    CALIBRATED_PROBE_FLOOR,
    ProbeGateVerdict,
    TaskPair,
    compare_suite,
    evaluate_probe_gate,
)
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.evolution.relay import (
    _relay_beats_incumbent,
    rank_stage_candidates,
    select_finalists,
)
from ecogym.kernel import clock
from ecogym.kernel.config import ConfigError
from ecogym.task.suite import SuiteGates, gates_body, load_suite_spec, suite_spec

from .helpers import synthetic_bench, synthetic_frame, synthetic_task

load_domains()

_CACHE_TMP: tempfile.TemporaryDirectory[str] | None = None
_CACHE_PATCH: Any = None


def setUpModule() -> None:
    global _CACHE_TMP, _CACHE_PATCH
    _CACHE_TMP = tempfile.TemporaryDirectory(prefix="ecogym-v16-gates-cache-")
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


class V16SuiteGatesAndCalibratedProbeGateTests(unittest.TestCase):
    def test_suite_gates_defaults_preserve_legacy_digest_and_v2_tomls_calibrate_probes(self) -> None:
        default_gates = SuiteGates()
        self.assertIsNone(default_gates.min_probe_pass_rate)
        self.assertAlmostEqual(default_gates.probe_regression_tol, 0.02)
        body = gates_body(default_gates)
        self.assertNotIn("min_probe_pass_rate", body)
        self.assertNotIn("probe_regression_tol", body)

        cal_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.03)
        cal_body = gates_body(cal_gates)
        self.assertAlmostEqual(cal_body["min_probe_pass_rate"], 0.70)
        self.assertAlmostEqual(cal_body["probe_regression_tol"], 0.03)

        for sid in (
            "ecology.control.cross_domain@1",
            "greenhouse.control.climate@1",
            "microcosm.control.world_model@1",
        ):
            spec = suite_spec(sid)
            self.assertTrue(spec.gates.require_probes, sid)
            self.assertAlmostEqual(spec.gates.min_probe_pass_rate or 0.0, 0.70, msg=sid)
            self.assertAlmostEqual(spec.gates.probe_regression_tol, 0.02, msg=sid)
            self.assertAlmostEqual(spec.gates.max_diagnostic_violation_rate or 0.0, 0.05, msg=sid)

        with tempfile.TemporaryDirectory() as tmp:
            bad_toml = Path(tmp) / "bad_suite.toml"
            bad_toml.write_text(
                'id = "bad@1"\ntitle = "bad"\ntrain = ["t1"]\n[gates]\nmin_probe_pass_rate = 1.5\n',
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_suite_spec(bad_toml)

    def test_evaluate_probe_gate_strict_calibrated_and_fail_closed_semantics(self) -> None:
        strict_gates = SuiteGates(require_probes=True)
        cal_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        off_gates = SuiteGates(require_probes=False)

        # 1) Disabled mode always passes while reporting informational rates
        v_off = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.25, "probe_status": "failed", "failed_probes": ["p1"]}},
            off_gates,
        )
        self.assertIsInstance(v_off, ProbeGateVerdict)
        self.assertTrue(v_off.passed)
        self.assertEqual(v_off.mode, "disabled")
        self.assertEqual(v_off.reason, "not_required")
        self.assertAlmostEqual(v_off.candidate_pass_rate or 0.0, 0.25)

        # 2) Strict legacy mode (min_probe_pass_rate=None): 1 failed probe out of 80 blocks!
        probes_95 = {
            "t1": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed", "failed_probes": []},
            "t2": {"probe_passed": False, "probe_pass_rate": 0.90, "probe_status": "failed", "failed_probes": ["p9"]},
        }
        v_strict = evaluate_probe_gate(probes_95, strict_gates)
        self.assertFalse(v_strict.passed)
        self.assertEqual(v_strict.mode, "strict")
        self.assertTrue(v_strict.reason.startswith("probe_gate_failed:"))
        self.assertEqual(v_strict.probe_failures, {"t2": ["p9"]})

        # 3) Calibrated mode against weak/unavailable Gen-1 incumbent (inc=0.0 / None) -> required=0.50
        v_gen1_pass = evaluate_probe_gate(
            {
                "t1": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.60,
                    "probe_status": "failed",
                    "failed_probes": ["a"],
                },
                "t2": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.56,
                    "probe_status": "failed",
                    "failed_probes": ["b"],
                },
            },
            cal_gates,
            incumbent_probes={"t1": {"probe_pass_rate": 0.0}, "t2": {"probe_pass_rate": 0.0}},
        )
        self.assertTrue(v_gen1_pass.passed, v_gen1_pass)
        self.assertEqual(v_gen1_pass.mode, "calibrated")
        self.assertAlmostEqual(v_gen1_pass.required_pass_rate or 0.0, CALIBRATED_PROBE_FLOOR)
        self.assertAlmostEqual(v_gen1_pass.candidate_pass_rate or 0.0, 0.58)
        self.assertEqual(v_gen1_pass.probe_failures, {})

        # Gen 1 broken candidate at 0.29 (e.g. g1r2-b2a) MUST still be blocked!
        v_gen1_fail = evaluate_probe_gate(
            {
                "t1": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.29,
                    "probe_status": "failed",
                    "failed_probes": ["vent"],
                }
            },
            cal_gates,
            incumbent_pass_rate=0.0,
        )
        self.assertFalse(v_gen1_fail.passed)
        self.assertAlmostEqual(v_gen1_fail.required_pass_rate or 0.0, 0.50)
        self.assertTrue(v_gen1_fail.reason.startswith("probe_gate_failed:"))
        self.assertEqual(v_gen1_fail.probe_failures, {"t1": ["vent"]})

        # Unavailable incumbent also requires min(0.70, 0.50) = 0.50
        v_unavail = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.55, "probe_status": "failed", "failed_probes": ["a"]}},
            cal_gates,
        )
        self.assertTrue(v_unavail.passed)
        self.assertAlmostEqual(v_unavail.required_pass_rate or 0.0, 0.50)

        # 4) Calibrated mode with mid-level incumbent (0.65 < 0.70) -> required = 0.65 - 0.02 = 0.63
        v_mid_ok = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.64, "probe_status": "failed", "failed_probes": ["a"]}},
            cal_gates,
            incumbent_pass_rate=0.65,
        )
        self.assertTrue(v_mid_ok.passed)
        self.assertAlmostEqual(v_mid_ok.required_pass_rate or 0.0, 0.63)

        v_mid_regress = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.60, "probe_status": "failed", "failed_probes": ["a"]}},
            cal_gates,
            incumbent_pass_rate=0.65,
        )
        self.assertFalse(v_mid_regress.passed)
        self.assertAlmostEqual(v_mid_regress.required_pass_rate or 0.0, 0.63)

        # 5) Calibrated mode with strong incumbent (>= 0.70, e.g. 0.90) -> non-regression floor
        #    required = min(1.0, max(0.70, 0.90 - 0.02)) = 0.88: a 0.90 incumbent cannot regress to 0.72!
        v_strong_ok = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.89, "probe_status": "failed", "failed_probes": ["a"]}},
            cal_gates,
            incumbent_pass_rate=0.90,
        )
        self.assertTrue(v_strong_ok.passed)
        self.assertAlmostEqual(v_strong_ok.required_pass_rate or 0.0, 0.88)

        v_strong_regress = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.72, "probe_status": "failed", "failed_probes": ["a"]}},
            cal_gates,
            incumbent_pass_rate=0.90,
        )
        self.assertFalse(v_strong_regress.passed)
        self.assertAlmostEqual(v_strong_regress.required_pass_rate or 0.0, 0.88)

        # Incumbent slightly above min_rate (0.71 - 0.02 = 0.69) is still floored at min_rate (0.70)
        v_floor_fail = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.69, "probe_status": "failed", "failed_probes": ["a"]}},
            cal_gates,
            incumbent_pass_rate=0.71,
        )
        self.assertFalse(v_floor_fail.passed)
        self.assertAlmostEqual(v_floor_fail.required_pass_rate or 0.0, 0.70)

        # 6) Always FAIL CLOSED on probe error or missing even when other tasks average 1.0!
        v_err = evaluate_probe_gate(
            {
                "t1": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed", "failed_probes": []},
                "t2": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed", "failed_probes": []},
                "t3": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.0,
                    "probe_status": "error",
                    "failed_probes": ["probe_sandbox_unavailable"],
                },
            },
            cal_gates,
            incumbent_pass_rate=0.0,
        )
        self.assertFalse(v_err.passed)
        self.assertEqual(v_err.probe_errors, {"t3": ["probe_sandbox_unavailable"]})
        self.assertEqual(v_err.reason, "probe_gate_failed:t3")

        # Missing probe entry (None) fails closed too
        v_miss = evaluate_probe_gate(
            {
                "t1": {"probe_passed": True, "probe_pass_rate": 1.0, "probe_status": "passed", "failed_probes": []},
                "t2": None,
            },
            cal_gates,
        )
        self.assertFalse(v_miss.passed)
        self.assertEqual(v_miss.probe_errors, {"t2": ["probe_missing"]})

        # Calibrated mode: stray skipped_early_exit MUST fail closed even when another task had partial failure!
        v_cal_skip = evaluate_probe_gate(
            {
                "t1": {
                    "probe_passed": False,
                    "probe_pass_rate": 0.80,
                    "probe_status": "failed",
                    "failed_probes": ["minor_p"],
                },
                "t2": {
                    "probe_passed": None,
                    "probe_pass_rate": None,
                    "probe_status": "skipped_early_exit",
                    "failed_probes": [],
                },
            },
            cal_gates,
            incumbent_pass_rate=0.0,
        )
        self.assertFalse(v_cal_skip.passed)
        self.assertEqual(v_cal_skip.probe_errors, {"t2": ["probe_missing"]})
        self.assertEqual(v_cal_skip.reason, "probe_gate_failed:t2")

        # Custom low min_probe_pass_rate (< 0.50) caps required at min_probe_pass_rate
        low_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.40)
        v_low = evaluate_probe_gate(
            {"t1": {"probe_passed": False, "probe_pass_rate": 0.42, "probe_status": "failed", "failed_probes": ["a"]}},
            low_gates,
        )
        self.assertTrue(v_low.passed)
        self.assertAlmostEqual(v_low.required_pass_rate or 0.0, 0.40)

    def test_compare_suite_calibrated_probe_gate_adoption_and_regression_veto(self) -> None:
        base_pairs: list[TaskPair] = []
        for idx in range(4):
            frame = synthetic_frame(days=40, seed=200 + idx)
            task = synthetic_task(id=f"syn_cal_{idx}@1", episodes=("A",))
            bench = synthetic_bench(task=task, frame=frame)
            naive_g = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            inc = bench.evaluate(naive_g, "model_selection")
            cand = _improved_eval(inc, improve=0.35)
            base_pairs.append(
                TaskPair(
                    task.id,
                    (cand,),
                    (inc,),
                    group=f"g{idx}",
                    probe_passed=(idx != 0),
                    probe_pass_rate=(0.60 if idx == 0 else 0.80),
                    probe_status=("failed" if idx == 0 else "passed"),
                    failed_probes=(("p_minor",) if idx == 0 else ()),
                    incumbent_probe_pass_rate=0.20,
                    diagnostic_violation_rate=0.0,
                    diagnostic_status="ok",
                )
            )

        cal_gates = SuiteGates(
            min_delta=0.005,
            resamples=200,
            require_probes=True,
            min_probe_pass_rate=0.70,
            probe_regression_tol=0.02,
            max_diagnostic_violation_rate=0.05,
        )
        dec_ok = compare_suite(base_pairs, cal_gates, "cal-seed", deterministic=True)
        self.assertTrue(dec_ok.adopted, dec_ok)
        self.assertAlmostEqual(dec_ok.probe_pass_rate or 0.0, 0.75)
        self.assertAlmostEqual(dec_ok.incumbent_probe_pass_rate or 0.0, 0.20)
        self.assertAlmostEqual(dec_ok.required_probe_pass_rate or 0.0, 0.50)
        self.assertEqual(dec_ok.probe_failures, {})

        # Strict legacy gate (min_probe_pass_rate=None) rejects the exact same pairs
        strict_gates = SuiteGates(min_delta=0.005, resamples=200, require_probes=True)
        dec_strict = compare_suite(base_pairs, strict_gates, "cal-seed", deterministic=True)
        self.assertFalse(dec_strict.adopted)
        self.assertTrue(dec_strict.reason.startswith("probe_gate_failed:"))

        # Regressing below incumbent (0.65 -> 0.55 < 0.63) is blocked in calibrated mode
        regressed = [
            TaskPair(
                p.task,
                p.candidate,
                p.incumbent,
                group=p.group,
                probe_passed=False,
                probe_pass_rate=0.55,
                probe_status="failed",
                failed_probes=("p_bad",),
                incumbent_probe_pass_rate=0.65,
                diagnostic_violation_rate=0.0,
                diagnostic_status="ok",
            )
            for p in base_pairs
        ]
        dec_reg = compare_suite(regressed, cal_gates, "cal-seed", deterministic=True)
        self.assertFalse(dec_reg.adopted)
        self.assertTrue(dec_reg.reason.startswith("probe_gate_failed:"))
        self.assertAlmostEqual(dec_reg.required_probe_pass_rate or 0.0, 0.63)


class V16ConstantTreatmentPerturbationTests(unittest.TestCase):
    def test_microcosm_constant_in_well_treatments_perturb_history_consistently_without_mutation(self) -> None:
        bench = Bench.open("microcosm.b1.control@1")
        stage = bench.stage("model_selection")
        orig_temp = bench.frame.columns["temperature_c"].copy()
        orig_phos = bench.frame.columns["phosphorus_wc_pct"].copy()

        # History-only predictor: reads past(col, 0) for well-constant treatments (identical to future in training!)
        # and future_known("dilution_event", k) for time-varying atomic dilution actions.
        def _history_treatment_predict(origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            t_past = np.nan_to_num(origins.past("temperature_c", 0), nan=25.0)
            p_past = np.nan_to_num(origins.past("phosphorus_wc_pct", 0), nan=1.0)
            nd_past = np.nan_to_num(origins.past("nd_filter_level", 0), nan=0.0)
            for cell in ctx.task.cells:
                base = ctx.baseline(origins, cell.key).copy()
                inoc_col = f"inoc_{cell.target.removeprefix('log_')}_frac"
                inoc = origins.past(inoc_col, 0)
                present = np.isfinite(inoc) & (inoc > 0.0)
                cum_dil = np.zeros(origins.size, dtype=np.float64)
                for k in range(1, cell.horizon + 1):
                    cum_dil += np.nan_to_num(origins.future_known("dilution_event", k), nan=0.0)
                floor_base = np.where(np.isfinite(base), np.maximum(base, 1.0), np.nan)
                pred = (
                    floor_base
                    - 0.5 * cum_dil
                    - 0.04 * (t_past - 25.0)
                    + 0.004 * (p_past - 1.0)
                    - 0.04 * nd_past
                )
                out[cell.key] = np.where(present, np.clip(pred, 0.0, 8.0), 0.0)
            return out

        rep = run_counterfactual_probe(
            _history_treatment_predict,
            stage.origins.without_labels(),
            bench.context,
            fit_origins=bench.fit_data,
            sample_size=24,
        )
        self.assertEqual(rep["summary"]["total"], 16)
        self.assertEqual(rep["summary"]["passed"], 16, rep)
        by_name = {p["name"]: p for p in rep["probes"]}
        self.assertTrue(by_name["temp_to_synwsp"]["perturb_history"])
        self.assertTrue(by_name["phosphorus_to_chlre"]["perturb_history"])
        self.assertTrue(by_name["light_nd_to_chlre"]["perturb_history"])
        self.assertFalse(by_name["dilution_to_synwsp"]["perturb_history"])

        # Original Frame arrays must remain strictly unmutated!
        np.testing.assert_array_equal(bench.frame.columns["temperature_c"], orig_temp)
        np.testing.assert_array_equal(bench.frame.columns["phosphorus_wc_pct"], orig_phos)

        # Explicit perturb_history=False disables history perturbation on demand
        temp_probe = dict(next(p for p in bench.task.probes if p["name"] == "temp_to_synwsp"))
        temp_probe["perturb_history"] = False
        rep_fut_only = run_counterfactual_probe(
            _history_treatment_predict,
            stage.origins.without_labels(),
            bench.context,
            probes=[temp_probe],
            fit_origins=bench.fit_data,
            sample_size=16,
        )
        self.assertFalse(rep_fut_only["probes"][0]["perturb_history"])
        self.assertFalse(rep_fut_only["summary"]["all_passed"])

    def test_time_varying_controls_do_not_perturb_past_preserving_delta_features(self) -> None:
        frame = synthetic_frame(days=40, seed=77)
        probe = {"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1}
        task = synthetic_task(id="syn_tv@1", known_future_roles=("action",), probes=(probe,))
        bench = synthetic_bench(task=task, frame=frame)
        st = bench.stage("model_selection")

        # Difference-feature predictor: depends strictly on future_known(x) - past(x, 0)
        def _diff_predict(origins: Any, ctx: Any) -> dict[str, np.ndarray]:
            p0 = origins.past("x", 0)
            return {
                cell.key: 5.0 + 0.5 * (origins.future_known("x", cell.horizon) - p0)
                for cell in ctx.task.cells
            }

        rep = run_counterfactual_probe(
            _diff_predict, st.origins.without_labels(), bench.context, fit_origins=bench.fit_data, sample_size=16
        )
        self.assertTrue(rep["summary"]["all_passed"], rep)
        self.assertFalse(rep["probes"][0]["perturb_history"])


class V16LocalToolsProbesTests(unittest.TestCase):
    def test_summarize_local_probes_extracts_compact_signs_and_relations(self) -> None:
        raw_rep = {
            "summary": {"total": 3, "passed": 1, "failed": 2, "skipped": 0, "failed_probes": ["p_wrong", "p_zero"]},
            "probes": [
                {
                    "name": "p_ok",
                    "column": "heating_setpoint",
                    "target": "air_temperature",
                    "expected_sign": 1,
                    "median_delta": 0.42,
                    "compliance_rate": 1.0,
                    "status": "passed",
                },
                {
                    "name": "p_wrong",
                    "column": "ventilation_setpoint",
                    "target": "air_temperature",
                    "expected_sign": 1,
                    "median_delta": -0.35,
                    "compliance_rate": 0.0,
                    "status": "failed",
                },
                {
                    "name": "p_zero",
                    "column": "co2_setpoint",
                    "target": "co2_concentration",
                    "expected_sign": 1,
                    "median_delta": 0.0,
                    "compliance_rate": 0.0,
                    "status": "failed",
                },
            ],
        }
        compact = summarize_local_probes(raw_rep, sample_size=8)
        assert compact is not None
        self.assertEqual(compact["passed"], 1)
        self.assertEqual(compact["total"], 3)
        self.assertAlmostEqual(compact["pass_rate"], round(1 / 3, 4))
        self.assertEqual(compact["sample_size"], 8)
        self.assertEqual(len(compact["failed_probes"]), 2)
        self.assertEqual(compact["failed_probes"][0]["relation"], "ventilation_setpoint -> air_temperature")
        self.assertEqual(compact["failed_probes"][0]["expected_sign"], 1)
        self.assertEqual(compact["failed_probes"][0]["observed_sign"], -1)
        self.assertEqual(compact["failed_probes"][1]["observed_sign"], 0)

    def test_evaluate_local_runs_and_caches_lightweight_probes_for_v2_tasks(self) -> None:
        frame = synthetic_frame(days=40, seed=55)
        probe = {"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1}
        task = synthetic_task(id="syn_loc_probe@1", known_future_roles=("action",), probes=(probe,))
        bench = synthetic_bench(task=task, frame=frame)
        naive_g = bench.genome({
            "solver": "recipe_ridge@1",
            "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
        })
        ev_uq = bench.evaluate(naive_g, "calibration_uq")
        fake_report = {
            "status": "ok",
            "score": float(ev_uq.score()),
            "origins": int(ev_uq.stage.size),
            "coverage": 1.0,
            "interval": [0.0, 0.0],
            "seconds": 0.2,
            "fit_seconds": 0.1,
            "errors": [],
            "stderr": "",
            "cells": ev_uq.cells(),
        }
        fake_probe_summary = {
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "evaluated": 1,
            "total": 1,
            "pass_rate": 0.0,
            "all_passed": False,
            "status": "failed",
            "sample_size": LOCAL_PROBE_SAMPLE_SIZE,
            "failed_probes": [
                {
                    "name": "x_pos",
                    "relation": "x -> y",
                    "control": "x",
                    "target": "y",
                    "expected_sign": 1,
                    "observed_sign": -1,
                    "median_delta": -0.25,
                    "compliance_rate": 0.0,
                }
            ],
        }
        dummy_rt = sbx.Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None, links=())
        events: list[tuple[str, dict[str, Any]]] = []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=dummy_rt,
                limits=Limits(),
                deadline=clock.now() + 600,
                usage=dict,
                event=lambda kind, body: events.append((kind, body)),
                selection_policy="single_window/1",
            )
            with (
                mock.patch("ecogym.episodes.tools.judge_program", return_value=(fake_report, ev_uq)),
                mock.patch(
                    "ecogym.episodes.tools.run_local_counterfactual_probes",
                    side_effect=lambda *a, sample_size=LOCAL_PROBE_SAMPLE_SIZE, **kw: {
                        **fake_probe_summary,
                        "sample_size": sample_size,
                    },
                ) as probe_mock,
            ):
                res1 = tools.evaluate_local()
                res2 = tools.evaluate_local()
                sub_res = tools.submit("v1")
                res3 = tools.evaluate_local()

            # V31 Pillar 3 two-tier probes: evaluate_local() runs sample_size=10 once & caches (digest, 10)
            # for res2; submit() upgrades to sample_size=24, and res3 hits superset cache (digest, 24)!
            self.assertEqual(probe_mock.call_count, 2)
            self.assertEqual(probe_mock.call_args_list[0].kwargs["sample_size"], 10)
            self.assertEqual(probe_mock.call_args_list[1].kwargs["sample_size"], LOCAL_PROBE_SAMPLE_SIZE)
            self.assertEqual(res3["probes"]["sample_size"], LOCAL_PROBE_SAMPLE_SIZE)
            self.assertEqual(res1["probes"]["pass_rate"], 0.0)
            self.assertEqual(res1["probes"]["failed_probes"][0]["relation"], "x -> y")
            self.assertEqual(res1["probes"]["failed_probes"][0]["observed_sign"], -1)
            self.assertTrue(any("反事实探针" in w for w in res1.get("audit_warnings", ())))
            self.assertEqual(res2["probes"]["passed"], 0)
            self.assertEqual(sub_res["probes"]["passed"], 0)
            self.assertIn("probes", events[0][1])

        # Task without declared probes omits "probes" completely
        task_v1 = synthetic_task(id="syn_loc_v1@1")
        bench_v1 = synthetic_bench(task=task_v1, frame=frame)
        ev_v1 = bench_v1.evaluate(naive_g, "calibration_uq")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            tools_v1 = EpisodeTools(
                bench=bench_v1,
                root=root,
                runtime=dummy_rt,
                limits=Limits(),
                deadline=clock.now() + 600,
                usage=dict,
                event=lambda *_: None,
                selection_policy="single_window/1",
            )
            with mock.patch("ecogym.episodes.tools.judge_program", return_value=(fake_report, ev_v1)):
                res_v1 = tools_v1.evaluate_local()
            self.assertNotIn("probes", res_v1)

        # End-to-end test of run_local_counterfactual_probes reusing base_evaluation (1 perturbed scenario only!)
        with tempfile.TemporaryDirectory() as tmp:
            prog_dir = Path(tmp)
            (prog_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            seen_scenarios: list[Any] = []

            def _fake_run_scenarios(_prog: Path, _stream: Any, scenarios: Any, _spec: Any, _rt: Any, **_kw: Any):
                seen_scenarios.extend(scenarios)
                runs = []
                for sc in scenarios:
                    # Return predictions higher than base by +0.5 on every cell -> passes expected_sign=+1
                    n_ask = sc.ask.size
                    n_t = len(task.target_names)
                    n_h = len(task.horizons)
                    pred = np.full((n_t, n_h, n_ask), 0.5, dtype=np.float64)
                    # Add base_evaluation predictions at asked times so dy = +0.5
                    pos = np.searchsorted(ev_uq.stage.time, _stream.time[sc.ask])
                    for ti, tgt in enumerate(task.target_names):
                        for hi, h in enumerate(task.horizons):
                            ci = next(i for i, c in enumerate(ev_uq.stage.cells) if c.key == f"{tgt}@{h}")
                            pred[ti, hi] = ev_uq.predicted[ci, pos] + 0.5
                    runs.append(Run(status="ok", predicted=pred, fit_seconds=0.01, seconds=0.02, errors=(), stderr=""))
                return runs

            with mock.patch("ecogym.episodes.tools.run_predictor_scenarios", side_effect=_fake_run_scenarios):
                loc_res = run_local_counterfactual_probes(
                    bench, prog_dir, dummy_rt, base_evaluation=ev_uq, sample_size=LOCAL_PROBE_SAMPLE_SIZE
                )
            assert loc_res is not None
            self.assertEqual(
                len(seen_scenarios),
                1,
                "base_evaluation should be reused so only 1 perturbed scenario runs",
            )
            self.assertEqual(loc_res["passed"], 1)
            self.assertEqual(loc_res["total"], 1)
            self.assertAlmostEqual(loc_res["pass_rate"], 1.0)
            self.assertEqual(loc_res["failed_probes"], [])


class V16ParallelProbesAndLoopDefaultsTests(unittest.TestCase):
    def test_evolve_config_model_pretrained_enabled_defaults_false(self) -> None:
        cfg = EvolveConfig(suite="smoke")
        self.assertFalse(cfg.model_pretrained_enabled)
        self.assertTrue(cfg.model_training_enabled)
        rt = EvolveConfig.from_dict(cfg.to_dict())
        self.assertFalse(rt.model_pretrained_enabled)
        # Explicit pretrained ablation still works cleanly
        cfg_pre = EvolveConfig(suite="smoke", model_tools_enabled=True, model_pretrained_enabled=True)
        self.assertTrue(cfg_pre.model_pretrained_enabled)
        self.assertTrue(EvolveConfig.from_dict(cfg_pre.to_dict()).model_pretrained_enabled)

    def test_prefetch_round_v2_metadata_runs_concurrently_deduplicates_and_early_exits(self) -> None:
        benches: dict[str, Bench] = {}
        tasks = []
        evals: dict[str, Evaluation] = {}
        for idx in range(3):
            frame = synthetic_frame(days=40, seed=300 + idx)
            task = synthetic_task(
                id=f"syn_par_{idx}@1",
                known_future_roles=("action",),
                probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
            )
            bench = synthetic_bench(task=task, frame=frame)
            naive_g = bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            benches[task.id] = bench
            tasks.append(task)
            evals[task.id] = bench.evaluate(naive_g, "model_selection")

        dummy_rt = sbx.Runtime(python=Path("/usr/bin/python3"), python_roots=(), node_root=None, dsh=None, links=())

        with tempfile.TemporaryDirectory() as tmp:
            h_root = Path(tmp)
            (h_root / "template").mkdir()
            (h_root / "template" / "predictor.py").write_text("# ok\n", encoding="utf-8")
            fake_harness = types.SimpleNamespace(root=h_root)

            # 1) Calibrated mode: parallel overlap + (task_id, program_digest) dedup + incumbent probe capture
            evo_cal = object.__new__(Evolution)
            evo_cal.tasks = tasks
            evo_cal.benches = benches
            evo_cal.suite = types.SimpleNamespace(
                gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
            )
            evo_cal.config = types.SimpleNamespace(limits=Limits(), concurrency=4)
            evo_cal.cancel = threading.Event()
            evo_cal._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo_cal._episode_scored_meta = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo_cal._evaluation = lambda e: evals[e["task"]]  # type: ignore[method-assign]

            barrier = threading.Barrier(2, timeout=5.0)
            calls: list[tuple[str, str]] = []
            calls_lock = threading.Lock()

            def _parallel_probe(bench_arg: Bench, *_a: Any, **_kw: Any) -> dict[str, Any]:
                with calls_lock:
                    calls.append((bench_arg.task.id, threading.current_thread().name))
                    n_so_far = len(calls)
                if n_so_far <= 2:
                    barrier.wait()
                return {
                    "total": 1,
                    "evaluated": 1,
                    "passed_count": 1,
                    "failed_count": 0,
                    "skipped_count": 0,
                    "probe_passed": True,
                    "probe_pass_rate": 1.0,
                    "probe_status": "passed",
                    "failed_probes": [],
                }

            # Candidate "a" has 2 replicates sharing the SAME program_digest on task 0 (must deduplicate to 1 call!)
            # plus distinct digest on task 1, plus incumbent on task 0 with another digest.
            candidates = [{"name": "a", "harness": fake_harness}]
            entries = [
                {"role": "candidate", "candidate": "a", "task": tasks[0].id, "status": "finished", "score": 0.2,
                 "score_status": "ok", "predictions": "p0.npz", "scored_start": True, "program_digest": "dig_same"},
                {"role": "candidate", "candidate": "a", "task": tasks[0].id, "status": "finished", "score": 0.21,
                 "score_status": "ok", "predictions": "p1.npz", "scored_start": True, "program_digest": "dig_same"},
                {"role": "candidate", "candidate": "a", "task": tasks[1].id, "status": "finished", "score": 0.2,
                 "score_status": "ok", "predictions": "p2.npz", "scored_start": True, "program_digest": "dig_t1"},
                {"role": "incumbent", "candidate": None, "task": tasks[0].id, "status": "finished", "score": 0.1,
                 "score_status": "ok", "predictions": "p3.npz", "scored_start": True, "program_digest": "dig_inc0"},
            ]
            with (
                mock.patch("ecogym.evolution.loop.discover_runtime", return_value=dummy_rt),
                mock.patch("ecogym.evolution.loop.run_program_counterfactual_probes", side_effect=_parallel_probe),
            ):
                cache = evo_cal._prefetch_round_v2_metadata(
                    "r1", 1, candidates, entries, incumbent_harness=fake_harness
                )
            # 4 entries -> only 3 unique (task_id, program_digest) calls (and 2 ran concurrently through barrier!)
            self.assertEqual(len(calls), 3)
            self.assertIn((tasks[0].id, "dig_same"), cache)
            self.assertEqual(entries[0]["probes"]["probe_pass_rate"], 1.0)
            self.assertEqual(entries[1]["probes"]["probe_pass_rate"], 1.0)
            self.assertEqual(entries[3]["probes"]["probe_pass_rate"], 1.0)

            meta = evo_cal._task_pair_v2_metadata(
                tasks[0],
                entries[:2],
                [evals[tasks[0].id], evals[tasks[0].id]],
                fake_harness,
                run_id="r1",
                generation=1,
                incumbent_entries=[entries[3]],
                shared_probe_cache=cache,
            )
            self.assertAlmostEqual(meta["incumbent_probe_pass_rate"] or 0.0, 1.0)

            # 2) Strict mode early-exit: candidate "bad" fails on task 0 -> remaining tasks skip without running!
            evo_strict = object.__new__(Evolution)
            evo_strict.tasks = tasks
            evo_strict.benches = benches
            evo_strict.suite = types.SimpleNamespace(gates=SuiteGates(require_probes=True, min_probe_pass_rate=None))
            evo_strict.config = types.SimpleNamespace(limits=Limits(), concurrency=1)
            evo_strict.cancel = threading.Event()
            evo_strict._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo_strict._episode_scored_meta = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo_strict._evaluation = lambda e: evals[e["task"]]  # type: ignore[method-assign]

            strict_calls: list[str] = []

            def _fail_first_probe(bench_arg: Bench, *_a: Any, **_kw: Any) -> dict[str, Any]:
                strict_calls.append(bench_arg.task.id)
                return {
                    "total": 1,
                    "evaluated": 1,
                    "passed_count": 0,
                    "failed_count": 1,
                    "skipped_count": 0,
                    "probe_passed": False,
                    "probe_pass_rate": 0.0,
                    "probe_status": "failed",
                    "failed_probes": ["x_pos"],
                }

            strict_entries = [
                {"role": "candidate", "candidate": "bad", "task": tasks[i].id, "status": "finished", "score": 0.2,
                 "score_status": "ok", "predictions": f"s{i}.npz", "scored_start": True,
                 "program_digest": f"dig_bad_{i}"}
                for i in range(3)
            ]
            with (
                mock.patch("ecogym.evolution.loop.discover_runtime", return_value=dummy_rt),
                mock.patch("ecogym.evolution.loop.run_program_counterfactual_probes", side_effect=_fail_first_probe),
            ):
                evo_strict._prefetch_round_v2_metadata(
                    "r1", 1, [{"name": "bad", "harness": fake_harness}], strict_entries
                )
            # Only 1 probe ran; tasks 1 and 2 skipped early!
            self.assertEqual(len(strict_calls), 1)
            self.assertEqual(strict_entries[0]["probes"]["probe_status"], "failed")
            self.assertEqual(strict_entries[1]["probes"]["probe_status"], "skipped_early_exit")
            self.assertEqual(strict_entries[2]["probes"]["probe_status"], "skipped_early_exit")

            # Passing all 3 tasks into evaluate_probe_gate still fails cleanly on task 0!
            verdict_strict = evaluate_probe_gate(
                {tasks[i].id: strict_entries[i]["probes"] for i in range(3)},
                evo_strict.suite.gates,
            )
            self.assertFalse(verdict_strict.passed)
            self.assertEqual(verdict_strict.reason, f"probe_gate_failed:{tasks[0].id}")

            # 3) Calibrated mode does NOT early-exit on a partial failure (still evaluates all 3 tasks)
            cal_calls: list[str] = []

            def _partial_probe(bench_arg: Bench, *_a: Any, **_kw: Any) -> dict[str, Any]:
                cal_calls.append(bench_arg.task.id)
                rate = 0.5 if bench_arg.task.id == tasks[0].id else 1.0
                return {
                    "total": 2,
                    "evaluated": 2,
                    "passed_count": 1 if rate < 1.0 else 2,
                    "failed_count": 1 if rate < 1.0 else 0,
                    "skipped_count": 0,
                    "probe_passed": rate == 1.0,
                    "probe_pass_rate": rate,
                    "probe_status": "failed" if rate < 1.0 else "passed",
                    "failed_probes": ["x_pos"] if rate < 1.0 else [],
                }

            cal_entries = [
                {"role": "candidate", "candidate": "ok_cal", "task": tasks[i].id, "status": "finished", "score": 0.2,
                 "score_status": "ok", "predictions": f"c{i}.npz", "scored_start": True,
                 "program_digest": f"dig_cal_{i}"}
                for i in range(3)
            ]
            evo_cal.config = types.SimpleNamespace(limits=Limits(), concurrency=1)
            with (
                mock.patch("ecogym.evolution.loop.discover_runtime", return_value=dummy_rt),
                mock.patch("ecogym.evolution.loop.run_program_counterfactual_probes", side_effect=_partial_probe),
            ):
                evo_cal._prefetch_round_v2_metadata(
                    "r1", 1, [{"name": "ok_cal", "harness": fake_harness}], cal_entries
                )
            self.assertEqual(len(cal_calls), 3)
            verdict_cal = evaluate_probe_gate(
                {tasks[i].id: cal_entries[i]["probes"] for i in range(3)},
                evo_cal.suite.gates,
                incumbent_pass_rate=0.0,
            )
            self.assertTrue(verdict_cal.passed)
            self.assertAlmostEqual(verdict_cal.candidate_pass_rate or 0.0, round(2.5 / 3, 4))

            # 4) _task_pair_v2_metadata parallel early-exit keeps diagnostics intact & marks queued replicates
            #    as skipped_early_exit instead of cancelling futures and losing diagnostics / raising probe_missing!
            diag_task = synthetic_task(
                id="syn_par_diag@1",
                known_future_roles=("action",),
                probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
                diagnostics=("microcosm.ecology@1",),
            )
            diag_frame = synthetic_frame(days=40, seed=333)
            diag_bench = synthetic_bench(task=diag_task, frame=diag_frame)
            diag_naive = diag_bench.genome({
                "solver": "recipe_ridge@1",
                "params": {"terms": [{"op": "target_lag", "k": 0}], "scale": 0.0},
            })
            diag_ev = diag_bench.evaluate(diag_naive, "model_selection")
            evo_diag = object.__new__(Evolution)
            evo_diag.tasks = [diag_task]
            evo_diag.benches = {diag_task.id: diag_bench}
            evo_diag.suite = types.SimpleNamespace(
                gates=SuiteGates(require_probes=True, min_probe_pass_rate=None, max_diagnostic_violation_rate=0.05)
            )
            evo_diag.config = types.SimpleNamespace(limits=Limits(), concurrency=2)
            evo_diag.cancel = threading.Event()
            evo_diag._ensure_model_context = lambda *_a, **_kw: None  # type: ignore[method-assign]
            evo_diag._episode_scored_meta = lambda *_a, **_kw: None  # type: ignore[method-assign]

            rep_entries = [
                {"role": "candidate", "candidate": "c1", "task": diag_task.id, "status": "finished", "score": 0.2,
                 "score_status": "ok", "predictions": f"r{i}.npz", "scored_start": True, "program_digest": f"rd{i}"}
                for i in range(4)
            ]
            diag_ok = {"passed": True, "violation_rate": 0.01, "diagnostic_status": "ok"}
            with (
                mock.patch("ecogym.evolution.loop.discover_runtime", return_value=dummy_rt),
                mock.patch("ecogym.evolution.loop.run_program_counterfactual_probes", side_effect=_fail_first_probe),
                mock.patch("ecogym.evolution.loop.evaluate_program_diagnostics", return_value=diag_ok),
            ):
                meta_diag = evo_diag._task_pair_v2_metadata(
                    diag_task, rep_entries, [diag_ev] * 4, fake_harness, run_id="r1", generation=1
                )
            self.assertEqual(meta_diag["diagnostic_status"], "ok")
            self.assertAlmostEqual(meta_diag["diagnostic_violation_rate"] or 0.0, 0.01)
            self.assertEqual(meta_diag["probe_status"], "failed")
            self.assertTrue(all(isinstance(e.get("diagnostics"), dict) for e in rep_entries))
            self.assertNotIn("probe_missing_result", meta_diag["failed_probes"])

            # 5) _any_fast_track_passes forwards incumbent_harness into _prefetch_round_v2_metadata
            seen_inc_harness: list[Any] = []

            def _spy_prefetch(
                _rid: str, _gen: int, _cands: Any, _ents: Any, incumbent_harness: Any = None
            ) -> dict[tuple[str, str], dict[str, Any]]:
                seen_inc_harness.append(incumbent_harness)
                return {}

            evo_cal._prefetch_round_v2_metadata = _spy_prefetch  # type: ignore[method-assign]
            evo_cal._any_fast_track_passes("r1", 1, candidates, [], incumbent_harness=fake_harness)
            self.assertEqual(seen_inc_harness, [fake_harness])


class V16RelaySelectionAsymmetryAndSplitTests(unittest.TestCase):
    def test_select_finalists_v15_deliverable_replay_keeps_verified_leader_over_unverified_stage1(self) -> None:
        # Exact replay of evo:b544c71d62ae Gen 1:
        # Stage 1: r1a (+0.0543, 3/4, leader), r1c (+0.0559, 3/4), r1b (+0.0335, 3/4).
        # Stage 2: r2_lead(r1a) (-0.0005, 2/4), r2a (+0.0013, 2/4, beats=False), r2b (-0.0886, 0/4).
        # Must promote Stage-2-verified r1a (8 tasks, 5/8, +0.0269) instead of dropping r1a for unverified r1c/r1b!
        stages = [
            {
                "stage": 1,
                "tasks": ["t0", "t1", "t2", "t3"],
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_r1a", "behavior": "b_r1a"},
                    {"name": "r1b", "label": "g1r1b", "digest": "d_r1b", "behavior": "b_r1b"},
                    {"name": "r1c", "label": "g1r1c", "digest": "d_r1c", "behavior": "b_r1c"},
                ],
                "ranking": [
                    {
                        "name": "r1a", "label": "g1r1a", "digest": "d_r1a", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0543, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.17, "candidate": 0.25, "delta": 0.080},
                            {"task": "t1", "incumbent": 0.18, "candidate": 0.24, "delta": 0.060},
                            {"task": "t2", "incumbent": 0.35, "candidate": 0.43, "delta": 0.080},
                            {"task": "t3", "incumbent": 0.30, "candidate": 0.2972, "delta": -0.0028},
                        ],
                    },
                    {
                        "name": "r1c", "label": "g1r1c", "digest": "d_r1c", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0559, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.17, "candidate": 0.26, "delta": 0.090},
                            {"task": "t1", "incumbent": 0.18, "candidate": 0.24, "delta": 0.060},
                            {"task": "t2", "incumbent": 0.35, "candidate": 0.44, "delta": 0.090},
                            {"task": "t3", "incumbent": 0.30, "candidate": 0.2836, "delta": -0.0164},
                        ],
                    },
                    {
                        "name": "r1b", "label": "g1r1b", "digest": "d_r1b", "beats_incumbent": True,
                        "paired": 4, "better": 3, "total_tasks": 4, "mean_delta": 0.0335, "win_rate": 0.75,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.17, "candidate": 0.23, "delta": 0.060},
                            {"task": "t1", "incumbent": 0.18, "candidate": 0.22, "delta": 0.040},
                            {"task": "t2", "incumbent": 0.35, "candidate": 0.39, "delta": 0.040},
                            {"task": "t3", "incumbent": 0.30, "candidate": 0.294, "delta": -0.006},
                        ],
                    },
                ],
            },
            {
                "stage": 2,
                "tasks": ["t4", "t5", "t6", "t7"],
                "candidates": [
                    {"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a",
                     "base": {"digest": "d_r1a"}},
                    {"name": "r2_lead", "label": "g1r1a", "digest": "d_r1a", "behavior": "b_r1a",
                     "carried_leader": True},
                    {"name": "r2b", "label": "g1r2b", "digest": "d_r2b", "behavior": "b_r2b",
                     "base": {"digest": "d_r1a"}},
                ],
                "ranking": [
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "d_r2a", "beats_incumbent": False,
                        "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": 0.0013, "win_rate": 0.50,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.18, "candidate": 0.20, "delta": 0.020},
                            {"task": "t5", "incumbent": 0.19, "candidate": 0.20, "delta": 0.010},
                            {"task": "t6", "incumbent": 0.40, "candidate": 0.39, "delta": -0.010},
                            {"task": "t7", "incumbent": 0.42, "candidate": 0.4052, "delta": -0.0148},
                        ],
                    },
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_r1a", "beats_incumbent": False,
                        "paired": 4, "better": 2, "total_tasks": 4, "mean_delta": -0.0005, "win_rate": 0.50,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.18, "candidate": 0.20, "delta": 0.020},
                            {"task": "t5", "incumbent": 0.19, "candidate": 0.20, "delta": 0.010},
                            {"task": "t6", "incumbent": 0.40, "candidate": 0.39, "delta": -0.010},
                            {"task": "t7", "incumbent": 0.42, "candidate": 0.398, "delta": -0.022},
                        ],
                    },
                    {
                        "name": "r2b", "label": "g1r2b", "digest": "d_r2b", "beats_incumbent": False,
                        "paired": 4, "better": 0, "total_tasks": 4, "mean_delta": -0.0886, "win_rate": 0.0,
                        "task_deltas": [
                            {"task": "t4", "incumbent": 0.18, "candidate": 0.10, "delta": -0.080},
                            {"task": "t5", "incumbent": 0.19, "candidate": 0.10, "delta": -0.090},
                            {"task": "t6", "incumbent": 0.40, "candidate": 0.30, "delta": -0.100},
                            {"task": "t7", "incumbent": 0.42, "candidate": 0.3356, "delta": -0.0844},
                        ],
                    },
                ],
            },
        ]
        chosen = select_finalists(stages, limit=2)
        self.assertEqual([c["digest"] for c in chosen], ["d_r1a"])
        self.assertEqual(chosen[0]["relay_origin"]["paired"], 8)
        self.assertEqual(chosen[0]["relay_origin"]["stages_tested"], [1, 2])

        # Even if unverified Stage-1 r1c had calibrated_delta slightly positive (+0.002 < 0.005),
        # verified Stage-2 r1a STILL ranks #1 and drops unverified r1c!
        stages_slight = [dict(stages[0]), dict(stages[1])]
        stages_slight[0] = {
            **stages[0],
            "ranking": [
                stages[0]["ranking"][0],
                {
                    **stages[0]["ranking"][1],
                    "task_deltas": [
                        {"task": "t0", "incumbent": 0.17, "candidate": 0.26, "delta": 0.090},
                        {"task": "t1", "incumbent": 0.18, "candidate": 0.245, "delta": 0.065},
                        {"task": "t2", "incumbent": 0.35, "candidate": 0.445, "delta": 0.095},
                        {"task": "t3", "incumbent": 0.30, "candidate": 0.295, "delta": -0.005},
                    ],
                },
                stages[0]["ranking"][2],
            ],
        }
        chosen_slight = select_finalists(stages_slight, limit=2)
        self.assertEqual(chosen_slight[0]["digest"], "d_r1a")

        # And if unverified Stage-1 r1c had calibrated_delta >= 0.005, it MUST NOT evict verified r1a!
        stages_strong_s1 = [dict(stages[0]), dict(stages[1])]
        stages_strong_s1[0] = {
            **stages[0],
            "ranking": [
                stages[0]["ranking"][0],
                {
                    **stages[0]["ranking"][1],
                    "mean_delta": 0.085,
                    "task_deltas": [
                        {"task": "t0", "incumbent": 0.17, "candidate": 0.28, "delta": 0.110},
                        {"task": "t1", "incumbent": 0.18, "candidate": 0.27, "delta": 0.090},
                        {"task": "t2", "incumbent": 0.35, "candidate": 0.45, "delta": 0.100},
                        {"task": "t3", "incumbent": 0.30, "candidate": 0.34, "delta": 0.040},
                    ],
                },
                stages[0]["ranking"][2],
            ],
        }
        chosen_both = select_finalists(stages_strong_s1, limit=2)
        self.assertIn("d_r1a", [c["digest"] for c in chosen_both])

    def test_relay_strong_2of4_split_not_discarded_by_mild_single_task_noise(self) -> None:
        # Exact replay of v15_control_v2_l4 Gen 1 g1r2b: 2/4 split with strong mean +0.0278,
        # positive HL +0.023, mild single-task dip -0.034 (robust_delta -0.0105).
        tasks = [types.SimpleNamespace(id=f"t{i}", dataset="g" if i < 2 else "m") for i in range(4)]
        baseline = {"t0": 0.19, "t1": 0.19, "t2": 0.40, "t3": 0.40}
        cands = [
            {"name": "r2b_strong", "label": "g1r2b", "digest": "d_strong", "behavior": "b_strong"},
            {"name": "r2c_noisy", "label": "g1r2c", "digest": "d_noisy", "behavior": "b_noisy"},
            {"name": "r2d_crash", "label": "g1r2d", "digest": "d_crash", "behavior": "b_crash"},
        ]

        def _ep(cname: str, tid: str, delta: float) -> dict[str, Any]:
            return {
                "role": "candidate",
                "candidate": cname,
                "task": tid,
                "status": "finished",
                "score": baseline[tid] + delta,
                "score_status": "ok",
                "score_rejudged": False,
            }

        entries = [
            # Strong 2/4 cross-domain lift: mean=+0.02775, hl=+0.023, min=-0.034, robust=-0.0105 -> BEATS!
            _ep("r2b_strong", "t0", +0.070),
            _ep("r2b_strong", "t1", +0.080),
            _ep("r2b_strong", "t2", -0.005),
            _ep("r2b_strong", "t3", -0.034),
            # Noisy weak 2/4 split: mean=+0.004, hl=+0.005, min=-0.037, robust=-0.0315 -> BLOCKED!
            _ep("r2c_noisy", "t0", +0.043),
            _ep("r2c_noisy", "t1", +0.019),
            _ep("r2c_noisy", "t2", -0.009),
            _ep("r2c_noisy", "t3", -0.037),
            # Severe single-task crash on 2/4: min=-0.080 -> BLOCKED!
            _ep("r2d_crash", "t0", +0.090),
            _ep("r2d_crash", "t1", +0.080),
            _ep("r2d_crash", "t2", -0.005),
            _ep("r2d_crash", "t3", -0.080),
        ]
        ranked = rank_stage_candidates(cands, entries, tasks, incumbent_baseline=baseline)
        by_name = {r["name"]: r for r in ranked}
        self.assertTrue(by_name["r2b_strong"]["beats_incumbent"], by_name["r2b_strong"])
        self.assertFalse(by_name["r2c_noisy"]["beats_incumbent"], by_name["r2c_noisy"])
        self.assertFalse(by_name["r2d_crash"]["beats_incumbent"], by_name["r2d_crash"])

        # select_finalists promotes g1r2b cleanly instead of returning [] (relay_no_viable_candidate)
        stage_payload = [{"stage": 2, "tasks": [t.id for t in tasks], "candidates": cands, "ranking": ranked}]
        chosen = select_finalists(stage_payload, limit=2)
        self.assertEqual([c["digest"] for c in chosen], ["d_strong"])

        # Direct unit check on _relay_beats_incumbent boundaries
        self.assertTrue(
            _relay_beats_incumbent(
                paired=4,
                better=2,
                mean_delta=0.0278,
                hl_delta=0.023,
                robust_delta=-0.0105,
                total_tasks=4,
                min_delta=-0.034,
            )
        )
        self.assertFalse(
            _relay_beats_incumbent(
                paired=4,
                better=2,
                mean_delta=0.004,
                hl_delta=0.005,
                robust_delta=-0.0315,
                total_tasks=4,
                min_delta=-0.037,
            )
        )


if __name__ == "__main__":
    unittest.main()
