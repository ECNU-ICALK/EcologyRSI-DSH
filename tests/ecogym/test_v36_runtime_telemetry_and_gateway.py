"""V36 WS-4 regression tests: probe failure visibility, monotonic wall_deadline forwarding,
local + scored model_tool_seconds telemetry across all exit paths, and active slow-stream
HTTP-200 throttle compensation.

Covers Repro-6 and every WS-4 first-principles fix:
1. ``episodes/tools.py``:
   - ``summarize_local_probes`` preserves ``failed_horizon_reasons`` alongside ``failed_horizons``
     and ``reason`` (both top-level and horizon-derived);
   - ``evaluate_local`` renders BOTH ``failed_horizons`` and structured ``reason`` /
     ``zero_floor_violation`` / ``failed_horizon_reasons`` (fixing ``elif`` -> ``if`` parity with
     ``workspace.py``);
   - ``_filter_optional_kwargs`` safely forwards monotonic ``wall_deadline`` to ``judge_program``,
     ``run_local_counterfactual_probes``, ``run_predictor_scenarios``, and ``run_predictor`` when
     accepted while tolerating pre-merge/mock signatures cleanly;
   - ``EpisodeTools.model_tool_seconds`` accumulates local judge/pre/probe/sanity GPU waits
     without double-counting cache hits or multi-scenario session totals.
2. ``episodes/runner.py``:
   - Emits ``model_tool_seconds``, ``local_model_tool_seconds``, and ``scored_model_tool_seconds``
     on BOTH top-level ``episode_finished`` ledger events and ``stats`` across ALL exit paths
     (``finished``, ``timeout``, ``tool_loop_aborted``, ``infra_failed``, ``interrupted``).
3. ``episodes/gateway.py``:
   - Cross-call high-water anchor in ``_ThroughputTracker`` survives prolonged degradation that
     evicts the 2,000-sample reservoir while remaining immune to single-call spikes;
   - Nominal floor ``THROUGHPUT_NOMINAL_FLOOR_TPS`` compensates globally degraded endpoints from
     call #1 (including short-output slow reasoning turns with ``call_wait >= SLOW_CALL_THRESHOLD_SECONDS``)
     under ``throttle_compensation_cap`` / ``stall_compensation_cap``;
   - Normal-TPS verbose generation, natively slow healthy models, and missing-usage calls receive
     strictly ``0.0s`` extra compensation.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Cancelled, Session
from ecogym.episodes.gateway import (
    SLOW_CALL_BASELINE_SECONDS,
    SLOW_CALL_THRESHOLD_SECONDS,
    THROUGHPUT_MIN_OUTPUT_TOKENS,
    THROUGHPUT_NOMINAL_FLOOR_TPS,
    Gateway,
    GatewayTimeouts,
    _ThroughputTracker,
)
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits, Run
from ecogym.episodes.runner import EpisodeConfig, run_episode
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    _filter_optional_kwargs,
    run_local_counterfactual_probes,
    summarize_local_probes,
)
from ecogym.episodes.workspace import LOCAL_STAGE, export_visible
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from tests.ecogym.helpers import synthetic_bench, synthetic_frame


def _make_eval(score_err: float = 0.25, *, stage_name: str = LOCAL_STAGE) -> Evaluation:
    n_orig = 16
    blocks = np.repeat(np.arange(4, dtype=np.int64), 4)
    times = np.arange(n_orig, dtype=np.int64)
    cells = (Cell("signal_a", 1),)
    observed = np.ones((1, n_orig), dtype=np.float64)
    baseline = np.zeros((1, n_orig), dtype=np.float64)
    predicted = np.full((1, n_orig), 1.0 - score_err, dtype=np.float64)
    origins = SimpleNamespace(size=n_orig, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(1, dtype=np.float64),
        weights=np.ones(1, dtype=np.float64),
    )
    return Evaluation(Genome("v36-synth"), stage, predicted, np.zeros(1, dtype=np.int64))


def _make_report(
    score: float = 0.5,
    *,
    stage: str = LOCAL_STAGE,
    status: str = "ok",
    model_tool_seconds: float = 0.0,
) -> dict[str, Any]:
    finite_score = score if np.isfinite(score) else 0.0
    return {
        "stage": stage,
        "judge_protocol": "causal_stream/2",
        "status": status,
        "origins": 16,
        "score": score,
        "interval": [finite_score - 0.05, finite_score + 0.05],
        "coverage": 1.0 if status == "ok" else 0.0,
        "cells": [
            {
                "cell": "signal_a@1",
                "skill": finite_score,
                "rmse": 0.2,
                "baseline_rmse": 0.5,
                "n": 16,
            }
        ],
        "fit_seconds": 0.1,
        "seconds": max(0.2, model_tool_seconds + 0.1),
        "model_tool_seconds": model_tool_seconds,
        "errors": [] if status == "ok" else [status],
        "stderr": "",
    }


class TestV36ToolsProbeVisibilityWallDeadlineAndModelToolSeconds(unittest.TestCase):
    def test_summarize_local_probes_preserves_failed_horizon_reasons_and_zero_floor_violation(self) -> None:
        raw_report = {
            "probes": [
                {
                    "name": "ctrl_a_to_tgt_b",
                    "column": "ctrl_a",
                    "target": "tgt_b",
                    "expected_sign": -1,
                    "observed_sign": -1,
                    "median_delta": -0.045,
                    "active_median_delta": -0.052,
                    "compliance_rate": 1.0,
                    "status": "failed",
                    "passed": False,
                    "reason": "zero_floor_violation:horizons:2,3",
                    "failed_horizon_reasons": {"2": "zero_floor_violation", "3": "zero_floor_violation"},
                    "horizons": {
                        1: {"n": 10, "passed": True, "reason": "ok"},
                        2: {"n": 10, "passed": False, "reason": "zero_floor_violation"},
                        3: {"n": 10, "passed": False, "reason": "zero_floor_violation"},
                    },
                },
                {
                    "name": "ctrl_c_to_tgt_d",
                    "column": "ctrl_c",
                    "target": "tgt_d",
                    "expected_sign": -1,
                    "observed_sign": -1,
                    "median_delta": -0.02,
                    "compliance_rate": 0.9,
                    "status": "failed",
                    "passed": False,
                    "reason": "zero_floor_violation:horizons:1",
                    # No top-level failed_horizon_reasons; derived from per-horizon report
                    "horizons": {
                        1: {"n": 8, "passed": False, "reason": "zero_floor_violation"},
                    },
                },
            ],
            "summary": {"total": 2, "passed": 0, "failed": 2, "skipped": 0},
        }
        compact = summarize_local_probes(raw_report, sample_size=10)
        assert compact is not None
        failed = compact["failed_probes"]
        self.assertEqual(len(failed), 2)
        self.assertEqual(failed[0]["failed_horizons"], [2, 3])
        self.assertEqual(failed[0]["reason"], "zero_floor_violation:horizons:2,3")
        self.assertEqual(
            failed[0]["failed_horizon_reasons"],
            {"2": "zero_floor_violation", "3": "zero_floor_violation"},
        )
        self.assertEqual(failed[1]["failed_horizons"], [1])
        self.assertEqual(failed[1]["failed_horizon_reasons"], {"1": "zero_floor_violation"})

    def test_evaluate_local_renders_failed_horizons_zero_floor_violation_and_horizon_reasons(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            ev_cand = _make_eval(0.20)
            rep_cand = _make_report(0.80)
            probe_fail = {
                "passed": 1,
                "failed": 1,
                "skipped": 0,
                "evaluated": 2,
                "total": 2,
                "pass_rate": 0.5,
                "all_passed": False,
                "status": "failed",
                "sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                "failed_probes": [
                    {
                        "name": "ctrl_a_to_tgt_b",
                        "relation": "ctrl_a -> tgt_b",
                        "expected_sign": -1,
                        "observed_sign": -1,
                        "median_delta": -0.011,
                        "active_median_delta": -0.052,
                        "compliance_rate": 1.0,
                        "failed_horizons": [2, 3, 7],
                        "reason": "zero_floor_violation:horizons:2,3,7",
                        "failed_horizon_reasons": {
                            "1": "ok",
                            "2": "zero_floor_violation",
                            "3": "zero_floor_violation",
                            "4": "ok",
                            "5": "ok",
                            "6": "ok",
                            "7": "zero_floor_violation",
                        },
                    }
                ],
            }
            events_log: list[tuple[str, dict[str, Any]]] = []
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=Runtime(
                    python=Path(sys.executable),
                    python_roots=(Path(sys.prefix),),
                    node_root=None,
                    dsh=None,
                ),
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda k, b: events_log.append((k, b)),
                selection_policy=SINGLE_WINDOW_SELECTION,
            )
            with (
                mock.patch.object(tools_mod, "judge_program", return_value=(rep_cand, ev_cand)),
                mock.patch.object(tools, "_run_local_probes", return_value=probe_fail),
            ):
                out = tools.evaluate_local()
            warnings = out.get("audit_warnings") or []
            self.assertTrue(warnings, "expected probe failure warning in audit_warnings")
            joined = "\n".join(warnings)
            # Repro-6: BOTH failed_horizons AND zero_floor_violation / failed_horizon_reasons MUST render!
            # Also verifies filtering "ok" happens BEFORE slicing [:6] so h=7 is never dropped.
            self.assertIn("失败步 h=2,3,7", joined)
            self.assertIn("zero_floor_violation:horizons:2,3,7", joined)
            self.assertIn(
                "分步原因 h=2:zero_floor_violation,h=3:zero_floor_violation,h=7:zero_floor_violation",
                joined,
            )
            self.assertIn("合规率 100%", joined)
            self.assertIn("中位Δ=-0.052", joined)

            # Parity check against workspace.py:350-355 via export_visible -> profile.md
            data_dir = root / "work" / "data"
            export_visible(bench, data_dir, start_probes=probe_fail)
            prof_txt = (data_dir / "profile.md").read_text(encoding="utf-8")
            self.assertIn("失败步 h=2,3,7", prof_txt)
            self.assertIn("zero_floor_violation:horizons:2,3,7", prof_txt)

    def test_filter_optional_kwargs_and_monotonic_wall_deadline_forwarding(self) -> None:
        def _legacy_fn(a: int, b: int = 1) -> tuple[int, int]:
            return a, b

        def _ws1_fn(a: int, wall_deadline: float | None = None) -> float | None:
            return wall_deadline

        def _var_fn(a: int, **kwargs: Any) -> dict[str, Any]:
            return kwargs

        self.assertEqual(_filter_optional_kwargs(_legacy_fn, {"wall_deadline": 123.0}), {})
        self.assertEqual(
            _filter_optional_kwargs(_ws1_fn, {"wall_deadline": 123.0, "unused": 1}),
            {"wall_deadline": 123.0},
        )
        self.assertEqual(
            _filter_optional_kwargs(_var_fn, {"wall_deadline": 123.0}),
            {"wall_deadline": 123.0},
        )

        bench = synthetic_bench(frame=synthetic_frame(days=30))
        bench_with_probe = SimpleNamespace(
            task=SimpleNamespace(
                id="synth-probe",
                probes=({"name": "p1", "column": "c1", "target": "signal_a", "expected_sign": -1},),
                target_names=("signal_a",),
                horizons=(1,),
                max_horizon=1,
            ),
            frame=bench.frame,
            run_counterfactual_probe=bench.run_counterfactual_probe,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            remaining_s = 300.0
            grace_s = 45.0
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + remaining_s,
                grace_seconds=grace_s,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                selection_policy=SINGLE_WINDOW_SELECTION,
                reuse_local=False,
            )

            seen_judge_deadlines: list[float | None] = []

            def _ws1_judge(
                _bench: Any,
                _prog: Path,
                _stage: str,
                _rt: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
                wall_deadline: float | None = None,
                **_kw: Any,
            ) -> tuple[dict[str, Any], Evaluation]:
                seen_judge_deadlines.append(wall_deadline)
                return _make_report(0.6), _make_eval(0.4)

            mono_before = time.monotonic()
            with mock.patch.object(tools_mod, "judge_program", side_effect=_ws1_judge):
                tools.evaluate_local()
                tools.submit("sub-1")
                # Post-timeout ratchet (check_open=False) must NOT pass an already-expired deadline
                tools.evaluate_ratchet_snapshot(sub, "ratchet-dig")
            mono_after = time.monotonic()

            self.assertEqual(len(seen_judge_deadlines), 3)
            eval_dl, submit_dl, ratchet_dl = seen_judge_deadlines
            assert eval_dl is not None and submit_dl is not None
            # Strictly on time.monotonic() (NOT Unix epoch ~1.7e9)
            self.assertGreaterEqual(eval_dl, mono_before + remaining_s - 5.0)
            self.assertLessEqual(eval_dl, mono_after + remaining_s + 5.0)
            self.assertGreaterEqual(submit_dl, mono_before + remaining_s + grace_s - 5.0)
            self.assertLessEqual(submit_dl, mono_after + remaining_s + grace_s + 5.0)
            self.assertAlmostEqual(submit_dl - eval_dl, grace_s, delta=2.0)
            self.assertIsNone(ratchet_dl)

            # Pre-merge judge_program without wall_deadline kwarg must still succeed cleanly
            legacy_calls = 0

            def _legacy_judge(
                _bench: Any,
                _prog: Path,
                _stage: str,
                _rt: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
            ) -> tuple[dict[str, Any], Evaluation]:
                nonlocal legacy_calls
                legacy_calls += 1
                return _make_report(0.6), _make_eval(0.4)

            with mock.patch.object(tools_mod, "judge_program", side_effect=_legacy_judge):
                tools.evaluate_local()
            self.assertEqual(legacy_calls, 1)

            # Probe runner forwards wall_deadline into run_local_counterfactual_probes via _filter_optional_kwargs
            tools_probe = EpisodeTools(
                bench=bench_with_probe,  # type: ignore[arg-type]
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 240.0,
                grace_seconds=30.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                selection_policy=SINGLE_WINDOW_SELECTION,
            )
            seen_probe_dl: list[float | None] = []

            def _ws1_probe_fn(
                _bench: Any,
                _prog: Path,
                _rt: Any,
                *,
                base_evaluation: Any = None,
                limits: Any = None,
                sample_size: int = 10,
                cancel: Any = None,
                model_context: Any = None,
                wall_deadline: float | None = None,
            ) -> dict[str, Any]:
                seen_probe_dl.append(wall_deadline)
                return {
                    "passed": 1,
                    "failed": 0,
                    "skipped": 0,
                    "evaluated": 1,
                    "total": 1,
                    "pass_rate": 1.0,
                    "all_passed": True,
                    "status": "passed",
                    "sample_size": sample_size,
                    "failed_probes": [],
                    "model_tool_seconds": 6.5,
                }

            mono_p0 = time.monotonic()
            with mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=_ws1_probe_fn):
                tools_probe._run_local_probes(
                    sub,
                    "dig-p1",
                    None,
                    {"status": "ok", "fit_seconds": 1.0},
                    grace_seconds=30.0,
                    probe_sample_size=LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                )
            self.assertEqual(len(seen_probe_dl), 1)
            assert seen_probe_dl[0] is not None
            self.assertGreaterEqual(seen_probe_dl[0], mono_p0 + 265.0)
            self.assertLessEqual(seen_probe_dl[0], mono_p0 + 275.0)
            self.assertAlmostEqual(tools_probe.model_tool_seconds, 6.5, places=3)

    def test_tools_accumulates_local_model_tool_seconds_across_eval_submit_probes_and_skips_cache_hits(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    v = 1\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                selection_policy=WALK_FORWARD_SELECTION,
                reuse_local=True,
            )
            self.assertEqual(tools.model_tool_seconds, 0.0)

            call_idx = [0]

            def _fake_judge(
                _b: Any, _prog: Path, stage: str, _rt: Any, **_kw: Any
            ) -> tuple[dict[str, Any], Evaluation]:
                call_idx[0] += 1
                if stage == PRE_LOCAL_STAGE:
                    return _make_report(0.65, stage=stage, model_tool_seconds=4.5), _make_eval(0.35, stage_name=stage)
                if call_idx[0] == 1:
                    return _make_report(0.70, stage=stage, model_tool_seconds=12.5), _make_eval(0.30, stage_name=stage)
                if call_idx[0] == 3:
                    return _make_report(0.75, stage=stage, model_tool_seconds=8.0), _make_eval(0.25, stage_name=stage)
                # Timed-out local check still records its GPU wait
                return _make_report(float("nan"), stage=stage, status="timeout", model_tool_seconds=95.0), _make_eval(
                    1.0, stage_name=stage
                )

            with (
                mock.patch.object(tools_mod, "judge_program", side_effect=_fake_judge),
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=PRE_LOCAL_STAGE),
            ):
                # 1) First evaluate_local on v=1: LOCAL (12.5s) + PRE (4.5s) = 17.0s
                tools.evaluate_local()
                self.assertAlmostEqual(tools.model_tool_seconds, 17.0, places=3)

                # 2) Repeat evaluate_local on identical v=1 hits _local_cache -> 0 additional seconds!
                tools.evaluate_local()
                self.assertAlmostEqual(tools.model_tool_seconds, 17.0, places=3)

                # 3) Edit to v=2 and submit(): LOCAL (8.0s) + PRE (4.5s) = +12.5s -> 29.5s
                (sub / "predictor.py").write_text("class Predictor:\n    v = 2\n", encoding="utf-8")
                tools.submit("v2")
                self.assertAlmostEqual(tools.model_tool_seconds, 29.5, places=3)

                # 4) Edit to v=3 that times out on LOCAL (95.0s) -> still accumulated -> 124.5s!
                (sub / "predictor.py").write_text("class Predictor:\n    v = 3\n", encoding="utf-8")
                tools.evaluate_local()
                self.assertAlmostEqual(tools.model_tool_seconds, 124.5, places=3)

    def test_inline_probe_model_tool_seconds_counted_once_not_double_counted_on_inline_hit(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        bench_with_probe = SimpleNamespace(
            task=SimpleNamespace(
                id="synth-inline-probe",
                probes=({"name": "p1", "column": "c1", "target": "signal_a", "expected_sign": -1},),
                target_names=("signal_a",),
                horizons=(1,),
                max_horizon=1,
            ),
            frame=bench.frame,
            run_counterfactual_probe=bench.run_counterfactual_probe,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            tools = EpisodeTools(
                bench=bench_with_probe,  # type: ignore[arg-type]
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                selection_policy=SINGLE_WINDOW_SELECTION,
            )
            inline_run = Run(
                np.zeros((1, 1, 2), dtype=np.float64),
                "ok",
                [],
                0.1,
                4.0,
                "",
                model_tool_seconds=3.25,
            )

            def _judge_with_inline(
                _b: Any,
                _p: Path,
                _st: str,
                _rt: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
                probe_scenarios: Any = None,
                wall_deadline: float | None = None,
                **_kw: Any,
            ) -> tuple[dict[str, Any], Evaluation, list[Run]]:
                return _make_report(0.7, model_tool_seconds=12.5), _make_eval(0.3), [inline_run]

            inline_probe_summary = {
                "passed": 1,
                "failed": 0,
                "skipped": 0,
                "evaluated": 1,
                "total": 1,
                "pass_rate": 1.0,
                "all_passed": True,
                "status": "passed",
                "sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                "failed_probes": [],
                "model_tool_seconds": 3.25,
            }
            with (
                mock.patch.object(
                    tools_mod,
                    "plan_local_probe_scenarios",
                    return_value=[SimpleNamespace(ask=np.array([0, 1]))],
                ),
                mock.patch.object(tools_mod, "judge_program", side_effect=_judge_with_inline),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", return_value=inline_probe_summary),
            ):
                tools.evaluate_local()
            # Main stage (12.5) + inline probe delta (3.25) = 15.75; evaluate_local()'s _run_local_probes
            # consumes _inline_probe_results without double-counting 3.25!
            self.assertAlmostEqual(tools.model_tool_seconds, 15.75, places=3)

    def test_unexecuted_inline_probe_fallback_stubs_do_not_double_count_model_tool_seconds(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        targets = bench.task.target_names
        horizons = bench.task.horizons
        stream, _ = tools_mod.stage_stream(bench, LOCAL_STAGE)
        n_ask = min(3, int(stream.ask.size))
        ask_times = stream.time[stream.ask[:n_ask]]

        def _fake_run_probe(runner: Any, _stage: str, **_kw: Any) -> dict[str, Any]:
            s1 = SimpleNamespace(size=n_ask, time=ask_times, _future_override={0: np.zeros((1, 1))})
            runner.predict_many([s1], SimpleNamespace(task=bench.task))
            return {"probes": [], "summary": {"total": 1, "passed": 0, "failed": 1, "skipped": 0}}

        bench_with_probe = SimpleNamespace(
            task=SimpleNamespace(
                id="synth-stub-probe",
                probes=({"name": "p1", "column": "c1", "target": targets[0], "expected_sign": -1},),
                target_names=targets,
                horizons=horizons,
                max_horizon=bench.task.max_horizon,
            ),
            frame=bench.frame,
            stage=bench.stage,
            run_counterfactual_probe=_fake_run_probe,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            tools = EpisodeTools(
                bench=bench_with_probe,  # type: ignore[arg-type]
                root=root,
                runtime=rt,
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
                event=lambda _k, _b: None,
                selection_policy=SINGLE_WINDOW_SELECTION,
            )
            # Mimic judge.py:2960-2984 when main stage finishes healthy (120.0s model_tool_seconds, 125.0s total)
            # but inline probes never executed (all-NaN, status="timeout", copying main-stage timings).
            rep_main = _make_report(0.7, model_tool_seconds=120.0)
            rep_main["seconds"] = 125.0
            stub_run = Run(
                np.full((len(targets), len(horizons), n_ask), np.nan, dtype=np.float64),
                "timeout",
                ["wall_deadline_exceeded"],
                0.1,
                125.0,
                "",
                model_tool_seconds=120.0,
            )

            def _judge_with_unexecuted_stub(
                _b: Any,
                _p: Path,
                _st: str,
                _rt: Any,
                *,
                limits: Any = None,
                cancel: Any = None,
                probe_scenarios: Any = None,
                wall_deadline: float | None = None,
                **_kw: Any,
            ) -> tuple[dict[str, Any], Evaluation, list[Run]]:
                return rep_main, _make_eval(0.3), [stub_run]

            with (
                mock.patch.object(
                    tools_mod,
                    "plan_local_probe_scenarios",
                    return_value=[SimpleNamespace(ask=np.arange(n_ask, dtype=np.int64))],
                ),
                mock.patch.object(tools_mod, "judge_program", side_effect=_judge_with_unexecuted_stub),
                mock.patch.object(tools_mod, "stage_stream", return_value=(stream, None)),
                mock.patch.object(tools_mod, "predictor_spec", return_value={}),
                mock.patch.object(
                    tools_mod,
                    "build_probe_scenario",
                    side_effect=lambda o, _bs, **_k: SimpleNamespace(ask=np.arange(o.size, dtype=np.int64)),
                ),
            ):
                out = tools.evaluate_local()
            # Must count 120.0s ONCE (never 240.0s!) and probe result must NOT report 120.0s for unexecuted probes.
            self.assertAlmostEqual(tools.model_tool_seconds, 120.0, places=3)
            probes_out = out.get("probes") or {}
            self.assertEqual(probes_out.get("status"), "error")
            self.assertNotIn("model_tool_seconds", probes_out)

    def test_run_local_counterfactual_probes_forwards_wall_deadline_and_dedups_session_model_tool_seconds(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        targets = bench.task.target_names
        horizons = bench.task.horizons
        seen_scen_dl: list[float | None] = []

        def _fake_run_scenarios(
            _prog: Path,
            _stream: Any,
            scenarios: list[Any],
            _spec: Any,
            _rt: Any,
            *,
            limits: Any = None,
            step: Any = None,
            cancel: Any = None,
            model_context: Any = None,
            base_predicted: Any = None,
            wall_deadline: float | None = None,
        ) -> list[Run]:
            seen_scen_dl.append(wall_deadline)
            # All scenarios share ONE session.model_tool_seconds=7.25s; must NOT be multiplied by len(scenarios)!
            return [
                Run(
                    np.zeros((len(targets), len(horizons), int(sc.ask.size)), dtype=np.float64),
                    "ok",
                    [],
                    0.1,
                    8.0,
                    "",
                    model_tool_seconds=7.25,
                )
                for sc in scenarios
            ]

        def _fake_run_probe(runner: Any, _stage: str, **_kw: Any) -> dict[str, Any]:
            # Trigger predict_many with 2 pending perturbed scenarios in one batch
            stream, _ = tools_mod.stage_stream(bench, LOCAL_STAGE)
            n_ask = min(3, int(stream.ask.size))
            ask_times = stream.time[stream.ask[:n_ask]]
            s1 = SimpleNamespace(size=n_ask, time=ask_times, _future_override={0: np.zeros((1, 1))})
            s2 = SimpleNamespace(size=n_ask, time=ask_times, _future_override={0: np.ones((1, 1))})
            ctx = SimpleNamespace(task=bench.task)
            runner.predict_many([s1, s2], ctx)
            return {"probes": [], "summary": {"total": 1, "passed": 1, "failed": 0, "skipped": 0}}

        fake_bench = SimpleNamespace(
            task=SimpleNamespace(
                id="p",
                probes=({"name": "p1", "column": "c1", "target": targets[0], "expected_sign": -1},),
                target_names=targets,
                horizons=horizons,
                max_horizon=bench.task.max_horizon,
            ),
            frame=bench.frame,
            stage=bench.stage,
            run_counterfactual_probe=_fake_run_probe,
        )
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp) / "prog"
            prog.mkdir()
            (prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            target_dl = time.monotonic() + 180.0
            with (
                mock.patch.object(tools_mod, "run_predictor_scenarios", side_effect=_fake_run_scenarios),
                mock.patch.object(tools_mod, "stage_stream", return_value=tools_mod.stage_stream(bench, LOCAL_STAGE)),
                mock.patch.object(tools_mod, "predictor_spec", return_value={}),
                mock.patch.object(
                    tools_mod,
                    "build_probe_scenario",
                    side_effect=lambda o, _bs, **_k: SimpleNamespace(ask=np.arange(o.size, dtype=np.int64)),
                ),
            ):
                res = run_local_counterfactual_probes(
                    fake_bench,  # type: ignore[arg-type]
                    prog,
                    rt,
                    wall_deadline=target_dl,
                )
            assert res is not None
            self.assertEqual(seen_scen_dl, [target_dl])
            self.assertAlmostEqual(res["model_tool_seconds"], 7.25, places=3)


class TestV36RunnerModelToolSecondsAllExitPaths(unittest.TestCase):
    def _run_mocked_episode(
        self,
        *,
        session_status: str,
        local_mtool: float,
        scored_mtool: float,
        termination_reason: str = "",
        tool_loop_aborted: bool = False,
        raise_cancelled: bool = False,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / f"gw_{session_status}.jsonl")
            fake_gw.answered = 0 if session_status == "infra_failed" else 5
            if tool_loop_aborted:
                fake_gw.tool_loop_aborted = True
                fake_gw.tool_loop_reason = "repeated_noop"

            def _fake_start(_b: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.1, "status": "ok"},
                    "report": {"stage": LOCAL_STAGE, "score": 0.1, "status": "ok"},
                    "start": True,
                }

            def _fake_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                if raise_cancelled:
                    raise Cancelled("user cancelled")
                return Session(
                    status=session_status,
                    exit_code=0 if session_status == "finished" else -9,
                    killed=session_status != "finished",
                    seconds=600.0,
                    tokens=10_000,
                    metered_tokens=2_000,
                    llm_calls=5,
                    answered_calls=0 if session_status == "infra_failed" else 5,
                    failed_calls=5 if session_status == "infra_failed" else 0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    termination_reason=termination_reason or session_status,
                    tool_loop_aborted=tool_loop_aborted,
                )

            scored_rep = _make_report(0.35, stage="model_selection", model_tool_seconds=scored_mtool)
            scored_ev = _make_eval(0.65, stage_name="model_selection")
            orig_init = tools_mod.EpisodeTools.__init__

            def _patched_init(self_t: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self_t, *args, **kwargs)
                self_t.model_tool_seconds = local_mtool

            with (
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(runner_mod, "export_visible", return_value={"rows": 100, "boundaries": {}}),
                mock.patch.object(runner_mod, "task_brief", return_value="brief"),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                mock.patch.object(runner_mod, "judge_steady", return_value=(scored_rep, scored_ev)),
                mock.patch.object(runner_mod, "reference_scores", return_value={}),
                mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "pred.npz"),
                mock.patch.object(runner_mod, "file_digest", return_value="pred-dig"),
                mock.patch.object(tools_mod.EpisodeTools, "__init__", _patched_init),
            ):
                ret: dict[str, Any] | None = None
                try:
                    ret = run_episode(
                        EpisodeConfig(task=bench.task.id, minutes=35.0),
                        ledger_path,
                        bench=bench,
                    )
                except Cancelled:
                    if not raise_cancelled:
                        raise
            with Ledger(ledger_path) as ledger:
                rows = [r for r in ledger.events() if r.kind == "episode_finished"]
            self.assertEqual(len(rows), 1)
            return ret, dict(rows[0].body)

    def test_runner_emits_model_tool_seconds_across_finished_timeout_loop_abort_infra_failed_and_interrupted(
        self,
    ) -> None:
        # 1) finished
        ret_fin, ev_fin = self._run_mocked_episode(
            session_status="finished", local_mtool=140.25, scored_mtool=480.5
        )
        assert ret_fin is not None
        for container in (ret_fin, ev_fin, ev_fin["stats"]):
            self.assertAlmostEqual(container["local_model_tool_seconds"], 140.25, places=3)
            self.assertAlmostEqual(container["scored_model_tool_seconds"], 480.5, places=3)
            self.assertAlmostEqual(container["model_tool_seconds"], 620.75, places=3)

        # 2) timeout (Run 4 g3_r1 reproduction: huge local + scored GPU stall!)
        ret_to, ev_to = self._run_mocked_episode(
            session_status="timeout",
            termination_reason="wall_timeout",
            local_mtool=1962.0,
            scored_mtool=4674.3,
        )
        assert ret_to is not None
        self.assertEqual(ev_to["status"], "timeout")
        for container in (ret_to, ev_to, ev_to["stats"]):
            self.assertAlmostEqual(container["local_model_tool_seconds"], 1962.0, places=3)
            self.assertAlmostEqual(container["scored_model_tool_seconds"], 4674.3, places=3)
            self.assertAlmostEqual(container["model_tool_seconds"], 6636.3, places=3)

        # 3) tool_loop_aborted
        ret_tl, ev_tl = self._run_mocked_episode(
            session_status="tool_loop_aborted",
            termination_reason="tool_loop_aborted",
            tool_loop_aborted=True,
            local_mtool=55.0,
            scored_mtool=120.0,
        )
        assert ret_tl is not None
        self.assertEqual(ev_tl["status"], "tool_loop_aborted")
        for container in (ret_tl, ev_tl, ev_tl["stats"]):
            self.assertAlmostEqual(container["local_model_tool_seconds"], 55.0, places=3)
            self.assertAlmostEqual(container["scored_model_tool_seconds"], 120.0, places=3)
            self.assertAlmostEqual(container["model_tool_seconds"], 175.0, places=3)

        # 4) infra_failed (no hidden judge run -> scored=0.0, local still surfaced!)
        ret_inf, ev_inf = self._run_mocked_episode(
            session_status="infra_failed",
            termination_reason="infra_starved",
            local_mtool=210.4,
            scored_mtool=999.0,
        )
        assert ret_inf is not None
        self.assertEqual(ev_inf["status"], "infra_failed")
        for container in (ret_inf, ev_inf, ev_inf["stats"]):
            self.assertAlmostEqual(container["local_model_tool_seconds"], 210.4, places=3)
            self.assertAlmostEqual(container["scored_model_tool_seconds"], 0.0, places=3)
            self.assertAlmostEqual(container["model_tool_seconds"], 210.4, places=3)

        # 5) interrupted (Cancelled exception path)
        _ret_int, ev_int = self._run_mocked_episode(
            session_status="interrupted",
            local_mtool=88.5,
            scored_mtool=999.0,
            raise_cancelled=True,
        )
        self.assertEqual(ev_int["status"], "interrupted")
        for container in (ev_int, ev_int["stats"]):
            self.assertAlmostEqual(container["local_model_tool_seconds"], 88.5, places=3)
            self.assertAlmostEqual(container["scored_model_tool_seconds"], 0.0, places=3)
            self.assertAlmostEqual(container["model_tool_seconds"], 88.5, places=3)


class TestV36GatewaySlowStreamCompensation(unittest.TestCase):
    def test_high_water_anchor_survives_prolonged_degradation_and_resists_single_spike(self) -> None:
        tracker = _ThroughputTracker()
        # 12 healthy calls at 44 tok/s establish confirmed rolling P75 high-water mark
        for _ in range(12):
            tracker.observe(44.0)
        self.assertAlmostEqual(tracker.high_water_tps or 0.0, 44.0, places=2)
        self.assertAlmostEqual(tracker.reference_tps() or 0.0, 44.0, places=2)

        # 5,000 degraded calls at 14 tok/s flush BOTH recent(60) AND reservoir(2000), yet high-water holds 44.0!
        for _ in range(5000):
            tracker.observe(14.0)
        self.assertAlmostEqual(tracker.reference_tps() or 0.0, 44.0, places=2)

        # Single outlier spike (120 tok/s) amidst 20 calls at 20 tok/s must NOT inflate reference_tps
        spiky = _ThroughputTracker()
        spiky.observe(120.0)
        for _ in range(20):
            spiky.observe(20.0)
        self.assertAlmostEqual(spiky.reference_tps() or 0.0, 20.0, places=1)

    def test_globally_degraded_http200_stream_compensated_from_call_one_and_capped(self) -> None:
        pool = ("https", f"v36-global-degraded-{id(self)}.local", 443, "")
        model = "v36-degraded-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 2000.0
            base_budget = 1800.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "degraded.jsonl",
                deadline=t0 + base_budget,
                model_ref=model,
            )
            GatewayTimeouts().apply(gw, base_budget=base_budget)  # stall_cap=900, throttle_cap=900
            try:
                # Call #1 on a brand-new globally degraded endpoint: 900 tokens in 155s (5s TTFB, 0s pause -> 6.0 tok/s)
                gw.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "slow step 1"}},
                        "usage": {"completion_tokens": 900, "total_tokens": 3000},
                        "seconds": 155.0,
                        "upstream_seconds": 155.0,
                        "first_byte_seconds": 5.0,
                        "stream_pause_seconds": 0.0,
                    },
                    started=t0,
                    ended=t0 + 155.0,
                    pool_key=pool,
                )
                # Even on call #1 (before 8-sample calibration!), sub-nominal slow HTTP-200 stream is compensated!
                self.assertEqual(gw.ttfb_excess_seconds, 0.0)
                self.assertEqual(gw.stream_pause_seconds, 0.0)
                self.assertGreater(gw.throttle_excess_seconds, 70.0)
                self.assertGreater(gw.throttle_compensated_seconds(include_ongoing=False), 70.0)
                self.assertGreater(gw.effective_deadline(t0 + 160.0) or 0.0, t0 + base_budget + 70.0)

                # 11 more globally degraded 6.0 tok/s calls (12 total, zero fast calls ever observed)
                for i in range(1, 12):
                    gw.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": f"slow step {i + 1}"}},
                            "usage": {"completion_tokens": 900, "total_tokens": 3000},
                            "seconds": 155.0,
                            "upstream_seconds": 155.0,
                            "first_byte_seconds": 5.0,
                            "stream_pause_seconds": 0.0,
                        },
                        started=t0 + i * 160.0,
                        ended=t0 + i * 160.0 + 155.0,
                        pool_key=pool,
                    )
                # Baseline anchored at nominal floor (never dragged to 6.0 tok/s!)
                self.assertAlmostEqual(gw.baseline_stream_tps or 0.0, THROUGHPUT_NOMINAL_FLOOR_TPS, places=1)
                self.assertGreater(gw.throttle_excess_seconds, 950.0)
                # Strictly capped under throttle_compensation_cap / stall_compensation_cap (900.0s)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 900.0, places=1)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 900.0, places=1)
            finally:
                gw.close()

    def test_short_output_slow_reasoning_turn_compensated_without_polluting_tracker(self) -> None:
        pool = ("https", f"v36-short-slow-{id(self)}.local", 443, "")
        model = "v36-short-turn-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 1000.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "short_slow.jsonl",
                deadline=t0 + 1800.0,
                model_ref=model,
            )
            GatewayTimeouts().apply(gw, base_budget=1800.0)
            try:
                # Short-output (<64 tok) slow turn: 36 tokens taking 200s (8s TTFB, 0s pause)
                short_tokens = min(36, THROUGHPUT_MIN_OUTPUT_TOKENS - 1)
                gw.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "tool_call()"}},
                        "usage": {"completion_tokens": short_tokens, "total_tokens": 2000},
                        "seconds": 200.0,
                        "upstream_seconds": 200.0,
                        "first_byte_seconds": 8.0,
                        "stream_pause_seconds": 0.0,
                    },
                    started=t0,
                    ended=t0 + 200.0,
                    pool_key=pool,
                )
                # Credits excess beyond SLOW_CALL_BASELINE_SECONDS (200 - 60 = 140s)
                expected_excess = 200.0 - SLOW_CALL_BASELINE_SECONDS
                self.assertAlmostEqual(gw.throttle_excess_seconds, expected_excess, places=1)
                self.assertAlmostEqual(
                    gw.throttle_compensated_seconds(include_ongoing=False), expected_excess, places=1
                )
                # Short turn must NOT pollute qualifying throughput calibration counters
                self.assertEqual(gw.qualifying_output_tokens, 0)
                self.assertEqual(gw.active_stream_seconds, 0.0)
                self.assertEqual(gateway_mod._throughput_tracker_for(pool, model).count, 0)

                # Fast short turn (< SLOW_CALL_THRESHOLD_SECONDS) receives 0.0s additional credit
                gw.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "ok"}},
                        "usage": {"completion_tokens": short_tokens, "total_tokens": 2000},
                        "seconds": SLOW_CALL_THRESHOLD_SECONDS - 50.0,
                        "upstream_seconds": SLOW_CALL_THRESHOLD_SECONDS - 50.0,
                        "first_byte_seconds": 4.0,
                    },
                    started=t0 + 210.0,
                    ended=t0 + 250.0,
                    pool_key=pool,
                )
                self.assertAlmostEqual(gw.throttle_excess_seconds, expected_excess, places=1)
            finally:
                gw.close()

    def test_normal_tps_verbose_generation_and_missing_usage_get_zero_extra_credit(self) -> None:
        pool_cold = ("https", f"v36-verbose-cold-{id(self)}.local", 443, "")
        pool_cal = ("https", f"v36-verbose-cal-{id(self)}.local", 443, "")
        model = "v36-nominal-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 2000.0
            # 1) Cold-start verbose turn at 40 tok/s (12,000 tokens in 305s, 5s TTFB) -> 0.0s credit!
            gw_cold = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "v_cold.jsonl", deadline=t0 + 1800.0, model_ref=model
            )
            GatewayTimeouts().apply(gw_cold, base_budget=1800.0)
            try:
                gw_cold.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "verbose reasoning"}},
                        "usage": {"completion_tokens": 12_000, "total_tokens": 15_000},
                        "seconds": 305.0,
                        "upstream_seconds": 305.0,
                        "first_byte_seconds": 5.0,
                    },
                    started=t0,
                    ended=t0 + 305.0,
                    pool_key=pool_cold,
                )
                # Missing usage slow call also gets 0.0s credit
                gw_cold.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "no usage"}},
                        "seconds": 260.0,
                        "upstream_seconds": 260.0,
                        "first_byte_seconds": 8.0,
                    },
                    started=t0 + 310.0,
                    ended=t0 + 570.0,
                    pool_key=pool_cold,
                )
                self.assertEqual(gw_cold.throttle_excess_seconds, 0.0)
                self.assertEqual(gw_cold.throttle_compensated_seconds(include_ongoing=False), 0.0)
                self.assertEqual(gw_cold.slow_wait_compensated_seconds(include_ongoing=False), 0.0)
                self.assertEqual(gw_cold.compensated_seconds(include_ongoing=False), 0.0)
            finally:
                gw_cold.close()

            # 2) Calibrated 40 tok/s endpoint + massive 40,000-token verbose turn at 40 tok/s -> 0.0s credit!
            gw_cal = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "v_cal.jsonl", deadline=t0 + 1800.0, model_ref=model
            )
            GatewayTimeouts().apply(gw_cal, base_budget=1800.0)
            try:
                for i in range(10):
                    gw_cal.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "ok"}},
                            "usage": {"completion_tokens": 2000},
                            "seconds": 52.0,
                            "upstream_seconds": 52.0,
                            "first_byte_seconds": 2.0,
                        },
                        started=t0 + i * 60.0,
                        ended=t0 + i * 60.0 + 52.0,
                        pool_key=pool_cal,
                    )
                gw_cal.record(
                    {
                        "status": 200,
                        "model": model,
                        "reply": {"message": {"content": "very verbose"}},
                        "usage": {"completion_tokens": 40_000},
                        "seconds": 1005.0,
                        "upstream_seconds": 1005.0,
                        "first_byte_seconds": 5.0,
                    },
                    started=t0 + 700.0,
                    ended=t0 + 1705.0,
                    pool_key=pool_cal,
                )
                self.assertAlmostEqual(gw_cal.baseline_stream_tps or 0.0, 40.0, places=1)
                self.assertEqual(gw_cal.throttle_excess_seconds, 0.0)
                self.assertEqual(gw_cal.throttle_compensated_seconds(include_ongoing=False), 0.0)
                self.assertEqual(gw_cal.compensated_seconds(include_ongoing=False), 0.0)
            finally:
                gw_cal.close()

    def test_joint_cap_bounds_hard_stall_slow_wait_and_throttle_under_stall_cap(self) -> None:
        pool = ("https", f"v36-joint-cap-{id(self)}.local", 443, "")
        model = "v36-joint-cap-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 2000.0
            gw = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "joint.jsonl", deadline=t0 + 1800.0, model_ref=model
            )
            GatewayTimeouts().apply(gw, base_budget=1800.0)  # stall_cap=900, slow_cap=240, throttle_cap=900
            try:
                gw._stalled_spans = [(t0, t0 + 400.0)]  # hard_comp = 400.0
                for i in range(6):
                    gw.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "throttled"}},
                            "usage": {"completion_tokens": 500},
                            "seconds": 260.0,
                            "upstream_seconds": 260.0,
                            "first_byte_seconds": 120.0,  # 60s TTFB excess each -> 360s -> slow_comp capped at 240s
                            "stream_pause_seconds": 0.0,
                        },
                        started=t0 + 500.0 + i * 265.0,
                        ended=t0 + 500.0 + i * 265.0 + 260.0,
                        pool_key=pool,
                    )
                hard_c = gw.hard_stall_compensated_seconds(include_ongoing=False)
                slow_c = gw.slow_wait_compensated_seconds(include_ongoing=False)
                throt_c = gw.throttle_compensated_seconds(include_ongoing=False)
                total_c = gw.compensated_seconds(include_ongoing=False)
                self.assertAlmostEqual(hard_c, 400.0, places=1)
                self.assertAlmostEqual(slow_c, 240.0, places=1)
                # V40 RC-P0-4: decoupled combined_compensation_cap=1200s preserves remaining SSE budget
                # (1200 - 400 = 800s; minus 240s slow_comp -> 560s throttle_comp, total=1200s).
                self.assertAlmostEqual(throt_c, 560.0, places=1)
                self.assertAlmostEqual(total_c, 1200.0, places=1)
                self.assertLessEqual(hard_c + slow_c + throt_c, gw.combined_compensation_cap + 1e-6)
            finally:
                gw.close()


if __name__ == "__main__":
    unittest.main()
