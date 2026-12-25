from __future__ import annotations

import ast
import concurrent.futures
import json
import math
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.judge import (
    Limits,
    ProbeScenario,
    Run,
    judge_program,
    judge_steady,
    predictor_spec,
    run_predictor_scenarios,
    stage_stream,
)
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    StartCache,
    apply_probe_non_regression_guard,
    plan_local_probe_scenarios,
    starting_program,
)
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Bench
from ecogym.kernel import clock
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _try_runtime() -> sbx.Runtime | None:
    try:
        return sbx.discover_runtime()
    except (sbx.SandboxUnavailable, PermissionError):
        return None


def _make_segmented_bench(*, days: int = 35, seed: int = 13) -> Bench:
    n = days * 24
    rng = np.random.default_rng(seed)
    times = np.arange(10_000, 10_000 + n, dtype=np.int64)
    phase = 2.0 * np.pi * (times % 24) / 24.0
    x = 1.5 + np.sin(phase) + rng.normal(0.0, 0.2, size=n)
    y = 20.0 + 2.0 * np.sin(phase) + 1.2 * x + rng.normal(0.0, 0.1, size=n)
    # Build explicit segment_id with 7 segments across the timeline (including a gap marker -1)
    seg_len = n // 7
    seg = np.repeat(np.arange(7, dtype=np.int64), seg_len + 1)[:n]
    seg[seg_len - 1] = -1
    specs = {
        "y": ColumnSpec("y", "target", "u"),
        "x": ColumnSpec("x", "action", "u"),
    }
    frame = Frame.build(
        "syn_seg_frame",
        "1h",
        [("A", times, {"y": y, "x": x})],
        specs,
        segment_ids={"A": seg},
    )
    task = TaskSpec(
        id="syn_seg_task@1",
        title="synthetic segmented",
        dataset="syn_seg_frame",
        episodes=("A",),
        targets=(Target("y", 1.0, lo=None, hi=None),),
        horizons=(1, 6),
        history_steps=24,
        history_scope="partition",
        exogenous_roles=("action",),
        known_future_roles=("action",),
        fill_age={"action": 6},
        min_coverage=0.2,
        block_steps=24,
        season_steps=24,
        periods=(24,),
        baselines=("persistence", "seasonal"),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(
            embargo=6,
            min_fit_origins=8,
            min_fit_blocks=3,
            min_uq_rows=8,
            min_uq_blocks=2,
        ),
        gates=GateSpec(resamples=200),
        probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
    )
    return Bench(task, frame, optimization=["A"])


class P1JudgeDiagnosticsTimingAndHeadroomTests(unittest.TestCase):
    def test_scored_stage_excludes_runtime_diagnostics_and_runner_passes_false(self) -> None:
        # 1) Static verification that runner.py explicitly passes check_runtime_diagnostics=False on SCORED_STAGE
        runner_src = (
            Path(__file__).resolve().parents[2] / "src/ecogym/episodes/runner.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(runner_src)
        found_scored_steady = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "judge_steady"
                and any(isinstance(a, ast.Name) and a.id == "SCORED_STAGE" for a in node.args)
            ):
                kw_map = {kw.arg: kw.value for kw in node.keywords}
                self.assertIn("check_runtime_diagnostics", kw_map)
                self.assertIsInstance(kw_map["check_runtime_diagnostics"], ast.Constant)
                self.assertIs(kw_map["check_runtime_diagnostics"].value, False)
                found_scored_steady = True
        self.assertTrue(found_scored_steady)

        # 2) judge_steady forwards check_runtime_diagnostics cleanly and tolerates legacy mocks without that kwarg
        seen_kwargs: list[dict] = []

        def fake_judge(*_args, **kwargs):
            seen_kwargs.append(kwargs)
            return {"status": "ok", "score": 0.1}, "ev"

        judge_steady(
            None, Path("."), SCORED_STAGE, None, judge=fake_judge, check_runtime_diagnostics=False  # type: ignore[arg-type]
        )
        self.assertEqual(seen_kwargs[-1].get("check_runtime_diagnostics"), False)

        def legacy_mock(bench, prog, stage, rt, limits=None, sealed=None, cancel=None):
            return {"status": "ok", "score": 0.2}, "ev2"

        rep_leg, _ = judge_steady(
            None, Path("."), SCORED_STAGE, None, judge=legacy_mock, check_runtime_diagnostics=False  # type: ignore[arg-type]
        )
        self.assertEqual(rep_leg["status"], "ok")

        # 3) Real sandbox check: SCORED_STAGE never runs deepcopy, joint_future_scen, or quadratic probe!
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        frame = synthetic_frame(days=30, seed=17)
        task = synthetic_task(id="syn_scored_diag@1", known_future_roles=("action",))
        bench = synthetic_bench(task=task, frame=frame)
        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            sub_dir.mkdir()
            (sub_dir / "predictor.py").write_text(
                "import sys, time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def __deepcopy__(self, memo):\n"
                "        print('DEEPCOPY_CALLED', file=sys.stderr)\n"
                "        raise AssertionError('deepcopy must not run on SCORED_STAGE')\n"
                "    def fit(self, history, future=None):\n"
                "        print('FIT_MARKER', file=sys.stderr)\n"
                "    def forecast(self, history, future=None):\n"
                "        time.sleep(0.018)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        return {'y': [y0 for _ in self.spec['horizons']]}\n",
                encoding="utf-8",
            )
            with patch.object(judge_mod, "_probe_quadratic_scaling_in_slot") as quad_spy:
                # Even with default check_runtime_diagnostics=True, SCORED_STAGE must exclude diagnostics!
                rep, _ = judge_program(bench, sub_dir, SCORED_STAGE, rt, limits=Limits(total_seconds=60.0))
            quad_spy.assert_not_called()
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(rep["stderr"].count("FIT_MARKER"), 1)
            self.assertEqual(rep["stderr"].count("DEEPCOPY_CALLED"), 0)
            self.assertNotIn("future_sensitivity", rep)
            self.assertNotIn("quadratic_probe", rep)

    def test_fit_seconds_excludes_deepcopy_and_main_timing_isolated_from_probes(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        frame = synthetic_frame(days=30, seed=23)
        task = synthetic_task(
            id="syn_timing_iso@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        scenarios = plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=3)
        self.assertEqual(len(scenarios), 1)

        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            sub_dir.mkdir()
            (sub_dir / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.is_clone = False\n"
                "    def __deepcopy__(self, memo):\n"
                "        time.sleep(0.55)\n"
                "        clone = Predictor(self.spec)\n"
                "        clone.is_clone = True\n"
                "        return clone\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        if self.is_clone:\n"
                "            time.sleep(0.12)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        out = []\n"
                "        for h in self.spec['horizons']:\n"
                "            fx = float(future['x'].iloc[h - 1]) if future is not None else 0.0\n"
                "            out.append(y0 + 0.3 * fx)\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            rep, _ev, probe_runs = judge_program(
                bench,
                sub_dir,
                LOCAL_STAGE,
                rt,
                limits=Limits(total_seconds=60.0),
                probe_scenarios=scenarios,
                check_runtime_diagnostics=True,
            )
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(len(probe_runs), 1)
            self.assertEqual(probe_runs[0].status, "ok")
            # 1) fit_seconds measured strictly around predictor.fit() BEFORE 0.55s __deepcopy__!
            self.assertIsNotNone(rep["fit_seconds"])
            self.assertLess(rep["fit_seconds"], 0.25)
            # 2) Probe phase (clone sleeps 0.12s per origin across user_scenarios + joint_future_scen + deepcopy)
            #    must NOT pollute main stage total_seconds / python_seconds!
            self.assertGreater(probe_runs[0].seconds, 0.3)
            self.assertLess(rep["seconds"], 0.9)
            self.assertLess(rep["python_seconds"], 0.9)

    def test_main_stage_cache_and_tool_stats_not_polluted_by_inline_probes(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        frame = synthetic_frame(days=30, seed=29)
        task = synthetic_task(
            id="syn_cache_iso@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        scenarios = plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=2)
        orig_exec = judge_mod._execute_scenarios_on_session

        def _exec_with_probe_tool_stats(session, base_stream, scens, **kwargs):
            # Simulate inline probe making extra broker tool calls and cache lookups
            session.model_tool_seconds += 3.5
            session.model_cache_hits += 7
            session.model_cache_misses += 4
            return orig_exec(session, base_stream, scens, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            sub_dir.mkdir()
            (sub_dir / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        out = [y0 + (float(future['x'].iloc[h - 1]) if future is not None else 0.0)\n"
                "               for h in self.spec['horizons']]\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            with patch.object(judge_mod, "_execute_scenarios_on_session", side_effect=_exec_with_probe_tool_stats):
                rep, _ev, probe_runs = judge_program(
                    bench,
                    sub_dir,
                    LOCAL_STAGE,
                    rt,
                    limits=Limits(total_seconds=60.0),
                    probe_scenarios=scenarios,
                    check_runtime_diagnostics=True,
                )
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["model_tool_seconds"], 0.0)
        self.assertEqual(rep["model_cache_hits"], 0)
        self.assertEqual(rep["model_cache_misses"], 0)
        # Meanwhile probe_runs carry their own probe-phase tool & cache stats!
        self.assertEqual(len(probe_runs), 1)
        self.assertAlmostEqual(probe_runs[0].model_tool_seconds, 3.5, places=3)
        self.assertEqual(probe_runs[0].model_cache_hits, 7)
        self.assertEqual(probe_runs[0].model_cache_misses, 4)

    def test_inline_probes_receive_bounded_headroom_when_main_finishes_near_deadline(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        frame = synthetic_frame(days=30, seed=37)
        task = synthetic_task(
            id="syn_headroom@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        scenarios = plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=2)

        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            sub_dir.mkdir()
            # Main fit sleeps 1.35s out of total_seconds=1.8s (leaving ~0.3-0.4s);
            # inline probe clone sleeps 0.35s per probe origin (~0.7s+ total) which WOULD have timed out
            # without dedicated bounded inline probe headroom!
            (sub_dir / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.is_clone = False\n"
                "    def __deepcopy__(self, memo):\n"
                "        c = Predictor(self.spec)\n"
                "        c.is_clone = True\n"
                "        return c\n"
                "    def fit(self, history, future=None):\n"
                "        time.sleep(1.35)\n"
                "    def forecast(self, history, future=None):\n"
                "        if self.is_clone:\n"
                "            time.sleep(0.35)\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        out = [y0 + 0.5 * (float(future['x'].iloc[h - 1]) if future is not None else 0.0)\n"
                "               for h in self.spec['horizons']]\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            rep, _ev, probe_runs = judge_program(
                bench,
                sub_dir,
                LOCAL_STAGE,
                rt,
                limits=Limits(fit_seconds=2.5, forecast_seconds=2.0, total_seconds=1.9),
                probe_scenarios=scenarios,
                check_runtime_diagnostics=False,
            )
            self.assertEqual(rep["status"], "ok")
            self.assertEqual(len(probe_runs), 1)
            self.assertEqual(probe_runs[0].status, "ok")
            self.assertTrue(np.all(np.isfinite(probe_runs[0].predicted)))

    def test_transient_inline_probe_error_falls_back_to_standalone_and_still_fails_closed(self) -> None:
        frame = synthetic_frame(days=30, seed=41)
        task = synthetic_task(
            id="syn_probe_fb@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        stage = bench.stage(LOCAL_STAGE)
        ev_good = judge_mod.score(
            bench,
            stage,
            Run(
                np.zeros((1, len(task.horizons), stage.size), dtype=np.float64),
                "ok",
                [],
                0.1,
                0.5,
                "",
            ),
            "cand",
        )
        rep_good = judge_mod.report_of(
            bench,
            ev_good,
            Run(np.zeros((1, len(task.horizons), stage.size), dtype=np.float64), "ok", [], 0.1, 0.5, ""),
        )
        inline_timeout_run = Run(
            np.full((1, len(task.horizons), 2), np.nan, dtype=np.float64),
            "timeout",
            ["inline timeout"],
            0.1,
            1.0,
            "",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            start = {
                "digest": "start-dig",
                "healthy": True,
                "local": {"status": "ok", "score": 0.0, "fit_seconds": 0.1},
                "report": rep_good,
                "evaluation": ev_good,
                "probes": {"status": "passed", "evaluated": 1, "passed": 1, "failed": 0, "pass_rate": 1.0},
            }
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(total_seconds=60.0),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start=start,
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
            )

            probe_calls: list[dict] = []

            req_n = tools_mod.LOCAL_SUBMIT_PROBE_SAMPLE_SIZE

            def fake_run_probes(*_args, precomputed_runs=None, sample_size=req_n, **_kwargs):
                probe_calls.append({"inline": precomputed_runs is not None})
                if precomputed_runs is not None:
                    return {
                        "passed": 0,
                        "failed": 1,
                        "skipped": 0,
                        "evaluated": 1,
                        "total": 1,
                        "pass_rate": 0.0,
                        "all_passed": False,
                        "status": "error",
                        "error": "probe_run_timeout",
                        "sample_size": int(sample_size),
                        "failed_probes": [],
                    }
                return {
                    "passed": 1,
                    "failed": 0,
                    "skipped": 0,
                    "evaluated": 1,
                    "total": 1,
                    "pass_rate": 1.0,
                    "all_passed": True,
                    "status": "passed",
                    "sample_size": int(sample_size),
                    "failed_probes": [],
                }

            def fake_judge_program(_bench, _prog, _stage, _rt, *, probe_scenarios=None, **_kw):
                if probe_scenarios is not None:
                    return rep_good, ev_good, [inline_timeout_run for _ in probe_scenarios]
                return rep_good, ev_good

            with (
                patch.object(tools_mod, "judge_program", side_effect=fake_judge_program),
                patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes),
            ):
                _rep, _ev, _reused = tools._judge_stage(sub_dir, "cand-dig-1", LOCAL_STAGE, run_inline_probes=True)
                # V31: _inline_probe_results and _local_probe_cache are keyed by (digest, sample_size);
                # inline probe error is held in _inline_probe_results so _run_local_probes consumes it
                # without wasting a duplicate standalone run, while NEVER poisoning _local_probe_cache!
                self.assertIn(("cand-dig-1", req_n), tools._inline_probe_results)
                self.assertFalse(any(k[0] == "cand-dig-1" for k in tools._local_probe_cache))
                res = tools._run_local_probes(
                    sub_dir, "cand-dig-1", ev_good, {"status": "ok", "fit_seconds": 0.1}
                )
            self.assertEqual(probe_calls, [{"inline": True}])
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["status"], "error")
            self.assertEqual(res["error"], "probe_run_timeout")
            self.assertFalse(any(k[0] == "cand-dig-1" for k in tools._local_probe_cache))

            # Inline error returned directly (no duplicate standalone run) and require_probes STILL fails closed!
            tools._inline_probe_results[("cand-dig-2", req_n)] = {
                "status": "error",
                "error": "probe_run_timeout",
                "evaluated": 1,
                "passed": 0,
                "failed": 1,
                "pass_rate": 0.0,
                "sample_size": req_n,
            }
            standalone_err = {
                "status": "error",
                "error": "probe_run_crashed",
                "evaluated": 1,
                "passed": 0,
                "failed": 1,
                "total": 1,
                "pass_rate": 0.0,
                "all_passed": False,
                "sample_size": req_n,
            }
            with patch.object(tools_mod, "run_local_counterfactual_probes", return_value=standalone_err) as sa_mock:
                res2 = tools._run_local_probes(
                    sub_dir, "cand-dig-2", ev_good, {"status": "ok", "fit_seconds": 0.1}
                )
            sa_mock.assert_not_called()
            self.assertIsNotNone(res2)
            assert res2 is not None
            self.assertEqual(res2["status"], "error")
            self.assertEqual(res2["error"], "probe_run_timeout")
            self.assertFalse(any(k[0] == "cand-dig-2" for k in tools._local_probe_cache))
            blocked, _warn = apply_probe_non_regression_guard(
                {"passed": True, "reason": "passed"},
                res2,
                start["probes"],
                require_probes=True,
            )
            self.assertFalse(blocked["passed"])
            self.assertEqual(blocked["reason"], "probe_eval_error")


class P1SegmentIdJudgeContractTests(unittest.TestCase):
    def test_stage_stream_and_sandbox_expose_segment_id_via_history_attrs_only(self) -> None:
        bench = _make_segmented_bench(days=35, seed=13)
        stream, _data = stage_stream(bench, LOCAL_STAGE)
        self.assertIsNotNone(stream.fit_segment_id)
        self.assertIsNotNone(stream.stage_segment_id)
        assert stream.fit_segment_id is not None and stream.stage_segment_id is not None
        self.assertEqual(stream.fit_segment_id.dtype, np.int64)
        self.assertEqual(stream.stage_segment_id.dtype, np.int64)
        self.assertEqual(stream.fit_segment_id.shape, (stream.fit_time.size,))
        self.assertEqual(stream.stage_segment_id.shape, (stream.time.size,))
        self.assertIn(-1, stream.fit_segment_id.tolist())

        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")

        scenarios = plan_local_probe_scenarios(bench, LOCAL_STAGE, sample_size=3)
        expected_fit_len = int(stream.fit_time.size)
        expected_fit_last = int(stream.fit_segment_id[-1])
        expected_stage_first = int(stream.stage_segment_id[0])
        expected_stage_last = int(stream.stage_segment_id[-1])

        with tempfile.TemporaryDirectory() as tmp:
            sub_dir = Path(tmp) / "sub"
            sub_dir.mkdir()
            (sub_dir / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.expected_cols = [c['name'] for c in spec['columns']]\n"
                "    def fit(self, history, future=None):\n"
                "        assert list(history.columns) == self.expected_cols, list(history.columns)\n"
                "        assert 'segment_id' not in history.columns\n"
                "        assert history.to_numpy().shape == (len(history), len(self.expected_cols))\n"
                "        seg = history.attrs.get('segment_id')\n"
                "        assert isinstance(seg, np.ndarray) and seg.ndim == 1 and seg.dtype == np.int64\n"
                f"        assert len(seg) == len(history) == {expected_fit_len}\n"
                f"        assert int(seg[-1]) == {expected_fit_last}\n"
                "        # Mutating attrs in-place must NOT corrupt predictor_runner internal buffer!\n"
                "        seg[:] = 999999\n"
                "    def forecast(self, history, future=None):\n"
                "        assert list(history.columns) == self.expected_cols\n"
                "        assert 'segment_id' not in history.columns\n"
                "        seg = history.attrs.get('segment_id')\n"
                "        assert isinstance(seg, np.ndarray) and seg.ndim == 1 and seg.dtype == np.int64\n"
                "        assert len(seg) == len(history)\n"
                f"        assert int(seg[{expected_fit_len - 1}]) == {expected_fit_last}\n"
                f"        if len(history) == {expected_fit_len + 1}:\n"
                f"            assert int(seg[-1]) == {expected_stage_first}\n"
                "        seg[-1] = -999\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        out = [y0 + 0.5 * (float(future['x'].iloc[h - 1]) if future is not None else 0.0)\n"
                "               for h in self.spec['horizons']]\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            rep, _ev, probe_runs = judge_program(
                bench,
                sub_dir,
                LOCAL_STAGE,
                rt,
                limits=Limits(total_seconds=60.0),
                probe_scenarios=scenarios,
            )
            self.assertEqual(rep["status"], "ok", rep.get("errors"))
            self.assertEqual(rep["errors"], [])
            self.assertEqual(len(probe_runs), 1)
            self.assertEqual(probe_runs[0].status, "ok", probe_runs[0].errors)

            # Also verify stateful predictor path (probe_at + step + reset) in run_predictor_scenarios!
            (sub_dir / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.calls = 0\n"
                "    def fit(self, history, future=None):\n"
                "        seg = history.attrs.get('segment_id')\n"
                f"        assert isinstance(seg, np.ndarray) and len(seg) == {expected_fit_len}\n"
                "    def forecast(self, history, future=None):\n"
                "        self.calls += 1\n"
                "        seg = history.attrs.get('segment_id')\n"
                "        assert isinstance(seg, np.ndarray) and seg.dtype == np.int64 and len(seg) == len(history)\n"
                "        assert 'segment_id' not in history.columns\n"
                "        y0 = float(history['y'].iloc[-1])\n"
                "        # Make forecast stateful on self.calls so sparse check falls back to probe_at path\n"
                "        out = [\n"
                "            y0 + 0.01 * self.calls + (float(future['x'].iloc[h - 1]) if future is not None else 0.0)\n"
                "            for h in self.spec['horizons']\n"
                "        ]\n"
                "        return {'y': out}\n",
                encoding="utf-8",
            )
            ask = stream.ask[:2].copy()
            base_pred = {int(pos): np.zeros((1, 2), dtype=np.float64) for pos in ask}
            runs_stateful = run_predictor_scenarios(
                sub_dir,
                stream,
                [ProbeScenario(ask=ask, stage_future=stream.stage_future)],
                predictor_spec(bench),
                rt,
                limits=Limits(total_seconds=60.0),
                step=bench.frame.step,
                base_predicted=base_pred,
            )
            self.assertEqual(runs_stateful[0].status, "ok", runs_stateful[0].errors)

        # Direct IPC check for legacy row/forecast/reset AND backward compatibility when segment_id is None
        runner_path = Path(__file__).resolve().parents[2] / "src/ecogym/episodes/predictor_runner.py"
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "predictor.py").write_text(
                "import numpy as np\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history):\n"
                "        seg = history.attrs.get('segment_id')\n"
                "        self.fit_seg = seg.tolist() if seg is not None else None\n"
                "    def forecast(self, history):\n"
                "        assert 'segment_id' not in history.columns\n"
                "        seg = history.attrs.get('segment_id')\n"
                "        if seg is None:\n"
                "            assert 'segment_id' not in history.attrs\n"
                "            return {'y': [0.0]}\n"
                "        assert seg.dtype == np.int64 and len(seg) == len(history)\n"
                "        return {'y': [float(seg[-1] * 100 + len(seg))]}\n",
                encoding="utf-8",
            )
            msgs_with_seg = [
                {
                    "op": "start",
                    "spec": {"targets": ["y"], "horizons": [1]},
                    "columns": ["y"],
                    "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
                    "rows": [[1.0], [2.0]],
                    "segment_id": [0, 0],
                    "stream": 3,
                    "keep_fit_snapshot": True,
                },
                {"op": "step", "time": "2025-01-01T02:00", "values": [3.0], "segment_id": 1},
                {"op": "row", "time": "2025-01-01T03:00", "values": [4.0], "segment_id": 2},
                {"op": "forecast"},
                {"op": "reset", "final_scenario": True},
                {"op": "step", "time": "2025-01-01T02:00", "values": [3.0], "segment_id": 5},
                {"op": "end"},
            ]
            proc = subprocess.run(
                [str(rt.python), str(runner_path)],
                input="\n".join(json.dumps(m) for m in msgs_with_seg) + "\n",
                cwd=work,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual([r["op"] for r in replies], ["ready", "forecast", "forecast", "reset_ok", "forecast"])
            self.assertEqual(replies[1]["values"]["y"], [103.0])  # seg=1, len=3
            self.assertEqual(replies[2]["values"]["y"], [204.0])  # seg=2, len=4
            self.assertEqual(replies[4]["values"]["y"], [503.0])  # after reset: seg=5, len=3

            # Without segment_id -> history.attrs has NO 'segment_id' key
            msgs_no_seg = [
                {
                    "op": "start",
                    "spec": {"targets": ["y"], "horizons": [1]},
                    "columns": ["y"],
                    "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
                    "rows": [[1.0], [2.0]],
                    "stream": 1,
                },
                {"op": "step", "time": "2025-01-01T02:00", "values": [3.0]},
                {"op": "end"},
            ]
            proc2 = subprocess.run(
                [str(rt.python), str(runner_path)],
                input="\n".join(json.dumps(m) for m in msgs_no_seg) + "\n",
                cwd=work,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            replies2 = [json.loads(line) for line in proc2.stdout.splitlines() if line.strip()]
            self.assertEqual([r["op"] for r in replies2], ["ready", "forecast"])
            self.assertEqual(replies2[1]["values"]["y"], [0.0])
            self.assertEqual(expected_stage_last, int(stream.stage_segment_id[-1]))

        # Verify large int64 > 2**53 preservation and non-finite / out-of-range coercion -> -1
        big_id = (1 << 55) + 7
        coerced = judge_mod._coerce_segment_id([big_id, None, float("nan"), float("inf"), 1e30, True, 42])
        self.assertEqual(coerced.dtype, np.int64)
        self.assertEqual(coerced.tolist(), [big_id, -1, -1, -1, -1, -1, 42])
        coerced_f = judge_mod._coerce_segment_id(np.array([1.0, np.nan, np.inf, 1e30, -1e30, 5.0], dtype=np.float64))
        self.assertEqual(coerced_f.tolist(), [1, -1, -1, -1, -1, 5])


class P2StartCacheConcurrencyTests(unittest.TestCase):
    def test_start_cache_c32_concurrency_no_race_and_no_duplicate_probes(self) -> None:
        frame = synthetic_frame(days=30, seed=43)
        task = synthetic_task(
            id="syn_c32_cache@1",
            known_future_roles=("action",),
            probes=({"name": "x_pos", "column": "x", "delta": 2.0, "target": "y", "expected_sign": 1},),
        )
        bench = synthetic_bench(task=task, frame=frame)
        stage = bench.stage(LOCAL_STAGE)
        ev = judge_mod.score(
            bench,
            stage,
            Run(np.zeros((1, len(task.horizons), stage.size), dtype=np.float64), "ok", [], 0.05, 0.2, ""),
            "start",
        )
        rep = judge_mod.report_of(
            bench,
            ev,
            Run(np.zeros((1, len(task.horizons), stage.size), dtype=np.float64), "ok", [], 0.05, 0.2, ""),
        )
        inline_run = Run(np.zeros((1, len(task.horizons), 2), dtype=np.float64), "ok", [], 0.05, 0.1, "")

        cache = StartCache()
        limits = Limits(total_seconds=60.0)
        judge_calls = 0
        probe_calls = 0
        count_lock = threading.Lock()

        def fake_judge(_bench, _prog, _stage, _rt, *, probe_scenarios=None, **_kw):
            nonlocal judge_calls
            with count_lock:
                judge_calls += 1
            time.sleep(0.03)
            if probe_scenarios is not None:
                return rep, ev, [inline_run for _ in probe_scenarios]
            return rep, ev

        def fake_probes(*_args, **_kw):
            nonlocal probe_calls
            with count_lock:
                probe_calls += 1
            time.sleep(0.02)
            return {
                "passed": 1,
                "failed": 0,
                "skipped": 0,
                "evaluated": 1,
                "total": 1,
                "pass_rate": 1.0,
                "all_passed": True,
                "status": "passed",
                "sample_size": 8,
                "failed_probes": [],
            }

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            roots: list[Path] = []
            for idx in range(32):
                r = base / f"rep_{idx:02d}"
                sub = r / "work" / "submission"
                sub.mkdir(parents=True)
                (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
                roots.append(r)

            stop_peek = threading.Event()
            peek_errors: list[BaseException] = []

            def _peeker():
                while not stop_peek.is_set():
                    try:
                        # Continuously exercise peek_local, get_pre, set_pre, get_probes, set_probes_if_absent
                        for dig in ("missing",):
                            cache.peek_local(bench, dig, limits)
                        for k in list(cache._entries):  # read keys only to pick active digest
                            dig = k[1]
                            snap = cache.peek_local(bench, dig, limits)
                            if snap is not None:
                                snap["local"]["mutated"] = True
                            cache.set_pre(bench, dig, limits, ev)
                            cache.get_pre(bench, dig, limits)
                            cache.get_probes(bench, dig, limits)
                            cache.set_probes_if_absent(
                                bench,
                                dig,
                                limits,
                                {"status": "passed", "evaluated": 1, "passed": 1, "failed": 0, "pass_rate": 1.0},
                            )
                    except BaseException as exc:  # pragma: no cover - regression check
                        peek_errors.append(exc)

            peeker_threads = [threading.Thread(target=_peeker, daemon=True) for _ in range(4)]
            for t in peeker_threads:
                t.start()

            try:
                with (
                    patch.object(tools_mod, "judge_program", side_effect=fake_judge),
                    patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_probes),
                    concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool,
                ):
                    futs = [
                        pool.submit(
                            starting_program,
                            bench,
                            r,
                            SimpleNamespace(),  # type: ignore[arg-type]
                            limits,
                            programs=r / "progs",
                            cache=cache,
                        )
                        for r in roots
                    ]
                    results = [f.result() for f in futs]
            finally:
                stop_peek.set()
                for t in peeker_threads:
                    t.join(timeout=5.0)

            self.assertEqual(peek_errors, [])
            self.assertEqual(judge_calls, 1)
            self.assertEqual(probe_calls, 1)
            self.assertEqual(cache.misses, 1)
            self.assertEqual(cache.hits, 31)
            self.assertEqual(len(results), 32)
            for item in results:
                self.assertIsNotNone(item)
                assert item is not None
                self.assertEqual(item["probes"]["status"], "passed")
                self.assertNotIn("mutated", item["local"])
                # Mutating one caller's returned dicts must not affect cache snapshot
                item["probes"]["status"] = "corrupted"
                item["local"]["score"] = -999.0
            dig0 = results[0]["digest"]  # type: ignore[index]
            snap_after = cache.peek_local(bench, dig0, limits)
            self.assertIsNotNone(snap_after)
            assert snap_after is not None
            self.assertEqual(snap_after["probes"]["status"], "passed")
            self.assertNotEqual(snap_after["local"]["score"], -999.0)


class P2EcotkBacktestArbitraryStepsAndHighFreqTests(unittest.TestCase):
    def test_backtest_step_normalization_zero_warnings_and_short_high_freq_windows(self) -> None:
        rt = _try_runtime()
        if rt is None:
            self.skipTest("sandbox runtime unavailable")
        template_dir = Path(__file__).resolve().parents[2] / "src/ecogym/harness/seed/template"
        script = f"""
import json, sys, warnings
sys.path.insert(0, {str(template_dir)!r})
import numpy as np
import pandas as pd

warnings.simplefilter("error")
from ecotk import backtest

# 1) Verify standalone: ecogym must NOT be imported by ecotk.backtest
assert "ecogym" not in sys.modules, "ecotk.backtest must never import ecogym"

# 2) Arbitrary step normalization: zero ValueError and zero Pandas4Warning under pandas 3.1!
step_cases = [
    ("1wks", pd.Timedelta(days=7)),
    ("wks", pd.Timedelta(days=7)),
    ("2weeks", pd.Timedelta(days=14)),
    ("1wk", pd.Timedelta(days=7)),
    ("1w", pd.Timedelta(days=7)),
    ("1W", pd.Timedelta(days=7)),
    ("2hrs", pd.Timedelta(hours=2)),
    ("hrs", pd.Timedelta(hours=1)),
    ("1H", pd.Timedelta(hours=1)),
    ("15mins", pd.Timedelta(minutes=15)),
    ("mins", pd.Timedelta(minutes=1)),
    ("15T", pd.Timedelta(minutes=15)),
    ("1d", pd.Timedelta(days=1)),
    ("1D", pd.Timedelta(days=1)),
    ("3days", pd.Timedelta(days=3)),
    ("30secs", pd.Timedelta(seconds=30)),
    ("1S", pd.Timedelta(seconds=1)),
]
for raw, expected in step_cases:
    got = backtest._parse_step(raw)
    assert got == expected, (raw, got, expected)

class NaivePred:
    def __init__(self, spec):
        self.spec = spec
    def fit(self, history):
        pass
    def forecast(self, history):
        y0 = float(history["y"].iloc[-1])
        return {{"y": [y0 for _ in self.spec["horizons"]]}}

# 3) High-frequency 1min 2-day (2,880-row) series: windows() returns non-empty rolling windows!
idx_1m = pd.date_range("2025-01-01", periods=2880, freq="1min")
df_1m = pd.DataFrame({{"y": np.sin(np.arange(2880) * 2 * np.pi / 60.0)}}, index=idx_1m)
spec_1m = {{"targets": ["y"], "horizons": [1, 15], "step": "1mins", "season_steps": 60,
            "history_steps": 10, "baselines": {{"y@1": "persistence", "y@15": "persistence"}}}}
w_1m_fit = backtest.windows(df_1m, count=3, step="1mins", fit_only=True, spec=spec_1m)
w_1m_all = backtest.windows(df_1m, count=3, step="1mins", fit_only=False, spec=spec_1m)
roll_1m = backtest.rolling(NaivePred, spec_1m, df_1m, count=3, fit_only=True)

# 4) Sub-minute 30s 6-hour (720-row) series
idx_30s = pd.date_range("2025-01-01", periods=720, freq="30s")
df_30s = pd.DataFrame({{"y": np.cos(np.arange(720) * 2 * np.pi / 40.0)}}, index=idx_30s)
spec_30s = {{"targets": ["y"], "horizons": [1, 4], "step": "30secs", "season_steps": 40,
             "history_steps": 6, "baselines": {{"y@1": "persistence", "y@4": "persistence"}}}}
w_30s = backtest.windows(df_30s, count=3, step="30secs", fit_only=True, spec=spec_30s)

# 5) Weekly '1wks' & 2-hour '2hrs' arbitrary-step rolling backtests
idx_wk = pd.date_range("2020-01-05", periods=100, freq="1W")
df_wk = pd.DataFrame({{"y": np.sin(np.arange(100) * 2 * np.pi / 52.0)}}, index=idx_wk)
spec_wk = {{"targets": ["y"], "horizons": [1, 4], "step": "1wks", "season_steps": 52,
            "history_steps": 4, "baselines": {{"y@1": "persistence", "y@4": "persistence"}}}}
roll_wk = backtest.rolling(NaivePred, spec_wk, df_wk, count=3, fit_only=True)

idx_2h = pd.date_range("2025-01-01", periods=500, freq="2h")
df_2h = pd.DataFrame({{"y": np.sin(np.arange(500) * 2 * np.pi / 12.0)}}, index=idx_2h)
spec_2h = {{"targets": ["y"], "horizons": [1, 6], "step": "2hrs", "season_steps": 12,
            "history_steps": 4, "baselines": {{"y@1": "persistence", "y@6": "persistence"}}}}
roll_2h = backtest.rolling(NaivePred, spec_2h, df_2h, count=3, fit_only=True)

# 6) Standard multi-week 1h (45 days) and 1d (120 days) preserve exact standard behavior!
idx_1h = pd.date_range("2025-01-01", periods=45 * 24, freq="1h")
df_1h = pd.DataFrame({{"y": np.sin(np.arange(len(idx_1h)) * 2 * np.pi / 24.0)}}, index=idx_1h)
w_1h = backtest.windows(df_1h, count=3, step="1h", fit_only=True)
w_1h_lens = [float((b - a) / pd.Timedelta(days=1)) for a, b in w_1h]

idx_1d = pd.date_range("2024-01-01", periods=120, freq="1D")
df_1d = pd.DataFrame({{"y": np.sin(np.arange(120) * 2 * np.pi / 7.0)}}, index=idx_1d)
w_1d = backtest.windows(df_1d, count=3, step="1d", fit_only=True)

print(json.dumps({{
    "w_1m_fit": len(w_1m_fit),
    "w_1m_all": len(w_1m_all),
    "w_1m_fit_before_all": str(w_1m_fit[-1][1]) < str(w_1m_all[-1][1]),
    "roll_1m_mean": roll_1m["mean"],
    "roll_1m_n": len(roll_1m["windows"]),
    "w_30s": len(w_30s),
    "roll_wk_mean": roll_wk["mean"],
    "roll_wk_n": len(roll_wk["windows"]),
    "roll_2h_mean": roll_2h["mean"],
    "roll_2h_n": len(roll_2h["windows"]),
    "w_1h_lens": w_1h_lens,
    "w_1d": len(w_1d),
    "w_one_row": len(backtest.windows(df_1m.iloc[:1])),
}}))
"""
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": ""}
        proc = subprocess.run(
            [str(rt.python), "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        data = json.loads(proc.stdout.strip())
        self.assertEqual(data["w_1m_fit"], 3)
        self.assertEqual(data["w_1m_all"], 3)
        self.assertTrue(data["w_1m_fit_before_all"])
        self.assertEqual(data["roll_1m_n"], 3)
        self.assertIsNotNone(data["roll_1m_mean"])
        self.assertTrue(math.isfinite(data["roll_1m_mean"]))
        self.assertEqual(data["w_30s"], 3)
        self.assertEqual(data["roll_wk_n"], 3)
        self.assertIsNotNone(data["roll_wk_mean"])
        self.assertEqual(data["roll_2h_n"], 3)
        self.assertIsNotNone(data["roll_2h_mean"])
        self.assertEqual(data["w_1h_lens"], [5.0, 5.0, 5.0])
        self.assertGreaterEqual(data["w_1d"], 1)
        self.assertEqual(data["w_one_row"], 0)


if __name__ == "__main__":
    unittest.main()
