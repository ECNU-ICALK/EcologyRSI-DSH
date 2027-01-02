"""V26 WS-5a regression tests: inner episode loop, telemetry, loop-breaker, slow-wait compensation,
segment_id propagation, O(T^2) forecast_step probe, judge_steady retry, governor timeout, and bwrap fallback."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import agent as agent_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import providers as providers_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sandbox_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import (
    SESSION_TELEMETRY_KEYS,
    AgentSpec,
    Session,
    run_agent,
    session_telemetry_dict,
)
from ecogym.episodes.gateway import (
    SLOW_WAIT_COMPENSATION_WEIGHT,
    Gateway,
    _ToolLoopBreaker,
)
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.judge import (
    HOST_SENSITIVE,
    Limits,
    ProbeScenario,
    Run,
    Stream,
    _execute_judge_tool_call,
    judge_steady,
    probe_quadratic_scaling,
    run_predictor,
    run_predictor_scenarios,
    stage_stream,
)
from ecogym.episodes.runner import (
    EpisodeConfig,
    _final_program,
    _is_substantive_workspace_edit,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    BEST_LOCAL_SELECTION,
    CALIBRATED_PROBE_TARGET_BAR,
    ROLLING_SELECTION,
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE, export_visible
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, Target
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task


def _judge_runtime() -> Runtime:
    try:
        return sandbox_mod.discover_runtime()
    except Exception:
        return Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)


def _bash_reply(cmd: str, *, workdir: str | None = None) -> dict[str, Any]:
    args: dict[str, Any] = {"command": cmd}
    if workdir is not None:
        args["workdir"] = workdir
    return {
        "message": {
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps(args)},
                }
            ]
        }
    }


def _tool_reply(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "message": {
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ]
        }
    }


def _poll_request_with_output(cmd: str, output: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "p1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "p1", "content": output},
        ]
    }


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = LOCAL_STAGE,
    origins_per_block: int = 8,
) -> Evaluation:
    """Create a synthetic Evaluation with baseline RMSE = 1.0 and exact per-block errors."""

    n_blocks = len(block_errors)
    n_origins = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_origins, dtype=np.int64)
    cells = (Cell("air_temperature", 1),)
    baseline = np.zeros((1, n_origins), dtype=np.float64)
    observed = np.ones((1, n_origins), dtype=np.float64)
    err_arr = np.repeat(np.asarray(block_errors, dtype=np.float64), origins_per_block)
    predicted = np.asarray([observed[0] - err_arr], dtype=np.float64)
    origins = SimpleNamespace(size=n_origins, time=times, _frame=SimpleNamespace(step="1h"))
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
    return Evaluation(Genome("synthetic"), stage, predicted, np.zeros(1, dtype=np.int64))


def _make_segmented_bench(*, n_steps_per_seg: int = 120) -> tuple[Any, np.ndarray]:
    """Build a synthetic Bench whose Frame carries distinct physical segments with different levels."""

    total = n_steps_per_seg * 6  # 720 hourly steps (30 days) -> multiple segments in visible + local stages
    times = np.arange(1_000_000, 1_000_000 + total, dtype=np.int64)
    seg = (np.arange(total, dtype=np.int64) // n_steps_per_seg).astype(np.int64)
    rng = np.random.default_rng(7)
    # Each segment jumps by +1000.0 at every 120-step boundary (massive level jump across boundary)
    target_vals = 10.0 + 1000.0 * seg.astype(np.float64) + rng.normal(0.0, 0.2, size=total)
    action_vals = 1.0 + 4.0 * (seg % 2).astype(np.float64)
    frame = Frame.build(
        "synthetic_segmented",
        "1h",
        [("A", times, {"air_temperature": target_vals, "heating_setpoint": action_vals})],
        {
            "air_temperature": ColumnSpec("air_temperature", "state", "degC", valid_min=0.0, valid_max=10000.0),
            "heating_setpoint": ColumnSpec("heating_setpoint", "action", "degC", valid_min=0.0, valid_max=50.0),
        },
        segment_ids={"A": seg},
    )
    task = synthetic_task(
        id="syn.segmented@1",
        dataset="synthetic_segmented",
        episodes=("A",),
        targets=(Target("air_temperature", 1.0),),
        horizons=(1, 3),
    )
    bench = synthetic_bench(task=task, frame=frame)
    return bench, seg


# ---------------------------------------------------------------------------
# 1. Canonical SessionTelemetry & Crash / Ratchet State Machine
# ---------------------------------------------------------------------------


class TestV26SessionTelemetryAndStateMachine(unittest.TestCase):
    def test_session_telemetry_dict_lossless_projection(self) -> None:
        expected_keys = (
            "status", "termination_reason", "seconds", "tokens", "metered_tokens",
            "llm_calls", "answered_calls", "failed_calls", "refused_calls",
            "trajectory", "activity", "upstream_error", "continuations",
            "stalled_seconds", "queued_seconds", "lost_seconds", "extended_seconds",
            "hard_stall_compensated_seconds", "slow_wait_compensated_seconds",
            "ttfb_excess_seconds", "stream_pause_seconds",
            "throttle_excess_seconds", "throttle_compensated_seconds",
            "baseline_stream_tps", "throttle_cap_saturated",
            "degenerate_aborts",
            "sse_degenerate_aborts", "main_sse_degenerate_aborts",
            "sse_degenerate_retries", "sse_degenerate_graceful_stops",
            "last_chat_was_sse_degenerate",
            "token_budget_refused", "tool_loop_aborted",
            "tool_loop_reason",
            "mcp_tools_missing", "budget_hints_emitted",
            "zero_eval_checkpoints_emitted", "token_budget_hints_emitted",
            "pacing_hints_emitted", "noop_hints_emitted", "noop_hard_errors_emitted",
            "slow_call_count", "excess_slow_wait_seconds", "llm_wait_seconds",
            "active_stream_seconds", "qualifying_output_tokens",
        )
        self.assertEqual(SESSION_TELEMETRY_KEYS, expected_keys)

        sess = Session(
            status="crashed",
            exit_code=137,
            killed=False,
            seconds=123.4,
            tokens=9000,
            metered_tokens=3000,
            llm_calls=5,
            answered_calls=4,
            failed_calls=1,
            refused_calls=0,
            final_text="partial",
            trajectory={"dir": "/tmp/t", "files": {"a": "b"}},
            activity={"steps": 4},
            upstream_error="502",
            continuations=1,
            stalled_seconds=12.5,
            queued_seconds=3.2,
            lost_seconds=15.7,
            extended_seconds=8.0,
            degenerate_aborts=1,
            token_budget_refused=False,
            tool_loop_aborted=True,
            tool_loop_reason="edit oscillation detected",
            mcp_tools_missing=False,
            termination_reason="crashed",
            budget_hints_emitted=2,
            noop_hints_emitted=1,
            slow_call_count=3,
            excess_slow_wait_seconds=145.6,
            llm_wait_seconds=325.6,
        )
        proj = session_telemetry_dict(sess)
        self.assertEqual(tuple(proj.keys()), expected_keys)
        self.assertEqual(proj["status"], "crashed")
        self.assertEqual(proj["termination_reason"], "crashed")
        self.assertEqual(proj["tool_loop_reason"], "edit oscillation detected")
        self.assertEqual(proj["slow_call_count"], 3)
        self.assertAlmostEqual(proj["excess_slow_wait_seconds"], 145.6)
        self.assertAlmostEqual(proj["llm_wait_seconds"], 325.6)
        self.assertEqual(proj["budget_hints_emitted"], 2)
        self.assertEqual(proj["noop_hints_emitted"], 1)

        # Mapping and partial-attribute fallback
        from_map = session_telemetry_dict({"status": "finished", "slow_call_count": 7})
        self.assertEqual(set(from_map.keys()), set(expected_keys))
        self.assertEqual(from_map["status"], "finished")
        self.assertEqual(from_map["slow_call_count"], 7)
        self.assertEqual(from_map["excess_slow_wait_seconds"], 0.0)

        from_ns = session_telemetry_dict(SimpleNamespace(status="timeout", llm_wait_seconds=99.5))
        self.assertEqual(from_ns["status"], "timeout")
        self.assertEqual(from_ns["llm_wait_seconds"], 99.5)

    def test_mid_session_dsh_crash_sets_crashed_not_finished(self) -> None:
        for label, exit_code, gw_flags, exp_status, exp_reason in (
            ("oom_137", 137, {}, "crashed", "crashed"),
            ("nonzero_1", 1, {}, "crashed", "crashed"),
            ("clean_0", 0, {}, "finished", "finished"),
            ("wall_timeout", 1, {"deadline_refused": True}, "timeout", "wall_timeout"),
            (
                "tool_loop",
                1,
                {"tool_loop_aborted": True, "tool_loop_reason": "stagnant polling for 8 turns"},
                "tool_loop_aborted",
                "tool_loop_aborted",
            ),
            ("token_budget", 1, {"token_budget_refused": True}, "timeout", "token_budget_exhausted"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                root, traj = base / "ep", base / "traj"
                traj.mkdir(parents=True)
                fake_dsh = base / "dsh"
                fake_dsh.write_text(f"#!/bin/sh\nexit {exit_code}\n", encoding="utf-8")
                fake_dsh.chmod(0o755)
                fake_node = base / "node"
                (fake_node / "bin").mkdir(parents=True)
                rt = Runtime(
                    python=Path(sys.executable),
                    python_roots=(Path(sys.prefix),),
                    node_root=fake_node,
                    dsh=fake_dsh,
                )
                now = clock.now()
                gw = Gateway(key="k", token="tok", log_path=traj / "llm_calls.jsonl", deadline=now + 120.0)
                gw.record({"status": 200, "reply": {"message": {"content": "ok"}}}, started=now - 5.0, ended=now - 4.0)
                gw._calls_started = 1
                for k, v in gw_flags.items():
                    setattr(gw, k, v)
                with (
                    mock.patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                    mock.patch.object(agent_mod, "agent_profile", return_value=""),
                    mock.patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
                ):
                    sess = run_agent(
                        root=root,
                        prompt="hi",
                        agent=AgentSpec(model="deepseek-v4-flash", web_search=False),
                        tools=[],
                        gateway=gw,
                        deadline=now + 120.0,
                        trajectory=traj,
                        runtime=rt,
                    )
                self.assertEqual(sess.status, exp_status)
                self.assertEqual(sess.termination_reason, exp_reason)
                if "tool_loop_reason" in gw_flags:
                    self.assertEqual(sess.tool_loop_reason, gw_flags["tool_loop_reason"])

    def test_final_program_never_overrides_keep_start_and_ratchet_only_on_wall_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_obj = {"digest": "start_dig", "start": True, "program": str(root / "start")}
            eval_obj = {"n": 1, "digest": "eval_dig", "program": str(root / "eval"), "auto_ratchet": True}

            # Direct _final_program contract: kept_start blocks allow_ratchet=True!
            tools_kept = SimpleNamespace(
                final=lambda: None,
                best_passing_eval=lambda: eval_obj,
                start=start_obj,
                kept_start={"reason": "verified start is best"},
            )
            chosen_kept = _final_program(tools_kept, root, root, allow_ratchet=True)
            self.assertIs(chosen_kept, start_obj)

            # Without kept_start, allow_ratchet=True still promotes best_passing_eval
            tools_open = SimpleNamespace(
                final=lambda: None,
                best_passing_eval=lambda: eval_obj,
                start=start_obj,
                kept_start=None,
            )
            self.assertIs(_final_program(tools_open, root, root, allow_ratchet=False), start_obj)
            self.assertIs(_final_program(tools_open, root, root, allow_ratchet=True), eval_obj)

        # End-to-end run_episode: ratchet runs ONLY on wall_timeout without kept_start
        bench = synthetic_bench()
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

            def _run_case(
                *,
                status: str,
                term_reason: str,
                exit_code: int,
                set_kept_start: bool,
                tool_loop_aborted: bool = False,
                tool_loop_reason: str = "",
            ) -> dict[str, Any]:
                fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / f"gw_{status}_{term_reason}.jsonl")
                orig_cls = runner_mod.EpisodeTools
                captured_tools: list[EpisodeTools] = []

                def _make_tools(*a: Any, **kw: Any) -> EpisodeTools:
                    t = orig_cls(*a, **kw)
                    captured_tools.append(t)
                    return t

                def _fake_starting_program(
                    _bench: Any, root: Path, _runtime: Any, _limits: Any, *, programs: Path, **_kw: Any
                ) -> dict[str, Any]:
                    start_dir = programs / "start"
                    start_dir.mkdir(parents=True, exist_ok=True)
                    dig = tools_mod.snapshot(root / "work" / "submission", start_dir)
                    return {
                        "digest": dig,
                        "healthy": True,
                        "program": str(start_dir),
                        "local": {"score": 0.25, "status": "ok"},
                        "report": {"stage": "calibration_uq", "score": 0.25, "status": "ok"},
                        "start": True,
                    }

                def _fake_run_agent(*, root: Path, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                    on_start({"dsh": "0.0.1", "profile": "test"})
                    t = captured_tools[-1]
                    eval_dir = t.programs / "eval_pass"
                    eval_dir.mkdir(parents=True, exist_ok=True)
                    (eval_dir / "predictor.py").write_text("# passing\n", encoding="utf-8")
                    t._passing_evals.append({
                        "n": 1,
                        "digest": "eval_pass_dig",
                        "program": str(eval_dir),
                        "auto_ratchet": True,
                        "local": {"score": 0.35, "status": "ok"},
                        "local_selection": {"policy": WALK_FORWARD_SELECTION, "passed": True, "candidate_score": 0.35},
                    })
                    if set_kept_start:
                        t.kept_start = {"reason": "deliberately kept start", "at": 1.0}
                    on_close()
                    return Session(
                        status=status,
                        exit_code=exit_code,
                        killed=(status == "timeout"),
                        seconds=120.0,
                        tokens=1000,
                        metered_tokens=500,
                        llm_calls=4,
                        answered_calls=4,
                        failed_calls=0,
                        refused_calls=0,
                        final_text="done",
                        trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                        termination_reason=term_reason,
                        tool_loop_aborted=tool_loop_aborted,
                        tool_loop_reason=tool_loop_reason,
                    )

                fake_rep = {
                    "stage": "model_selection",
                    "judge_protocol": "causal_stream/2",
                    "status": "ok",
                    "origins": 10,
                    "score": 0.25,
                    "interval": [0.2, 0.3],
                    "coverage": 1.0,
                    "cells": {},
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                }
                with (
                    mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                    mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                    mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                    mock.patch.object(runner_mod, "starting_program", side_effect=_fake_starting_program),
                    mock.patch.object(runner_mod, "EpisodeTools", side_effect=_make_tools),
                    mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                    mock.patch.object(runner_mod, "judge_steady", return_value=(dict(fake_rep), object())),
                    mock.patch.object(runner_mod, "reference_scores", return_value={}),
                    mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                    mock.patch.object(runner_mod, "file_digest", return_value="pd"),
                ):
                    (tmp_path / "scored.npz").write_bytes(b"npz")
                    return run_episode(EpisodeConfig(task="synthetic", minutes=10.0), ledger_path, bench=bench)

            # (a) Clean finish + explicit keep_start -> NEVER ratchets!
            r_keep = _run_case(status="finished", term_reason="finished", exit_code=0, set_kept_start=True)
            self.assertTrue(r_keep["scored"]["start"])
            self.assertFalse(r_keep["scored"]["auto_ratchet"])
            self.assertTrue(r_keep["kept_start"])
            for k in SESSION_TELEMETRY_KEYS:
                self.assertIn(k, r_keep)

            # (b) Mid-session crash (OOM 137) -> NEVER ratchets and skips hidden judge_steady (V47-RC-10)!
            r_crash = _run_case(status="crashed", term_reason="crashed", exit_code=137, set_kept_start=False)
            self.assertEqual(r_crash["status"], "crashed")
            self.assertEqual(r_crash["termination_reason"], "crashed")
            self.assertEqual(r_crash["scored"], {})
            self.assertIsNone(r_crash["score"])
            self.assertIsNone(r_crash["predictions"])
            self.assertFalse(r_crash["scored_start"])

            # (c) Tool-loop abort -> NEVER ratchets, and tool_loop_reason persists!
            r_loop = _run_case(
                status="timeout",
                term_reason="tool_loop_aborted",
                exit_code=1,
                set_kept_start=False,
                tool_loop_aborted=True,
                tool_loop_reason="edit oscillation detected across 6 turns",
            )
            self.assertTrue(r_loop["scored"]["start"])
            self.assertFalse(r_loop["scored"]["auto_ratchet"])
            self.assertEqual(r_loop["tool_loop_reason"], "edit oscillation detected across 6 turns")

            # (d) Actual wall_timeout without keep_start -> DOES ratchet!
            r_to = _run_case(status="timeout", term_reason="wall_timeout", exit_code=-9, set_kept_start=False)
            self.assertFalse(r_to["scored"]["start"])
            self.assertTrue(r_to["scored"]["auto_ratchet"])
            self.assertEqual(r_to["scored"]["digest"], "eval_pass_dig")


# ---------------------------------------------------------------------------
# 2. Inner-Loop Probe Visibility, keep_start Guard & Calibrated Probe Repair
# ---------------------------------------------------------------------------


class TestV26ProbeVisibilityKeepStartAndCalibratedRepair(unittest.TestCase):
    def test_profile_md_renders_start_probes_and_exact_failing_names(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        start_report = {
            "status": "ok",
            "score": 0.24,
            "interval": [0.20, 0.28],
            "coverage": 1.0,
            "fit_seconds": 0.2,
            "seconds": 0.5,
            "cells": [{"cell": "air_temperature@1", "skill": 0.24, "rmse": 0.5, "baseline_rmse": 0.66, "n": 20}],
        }
        start_probes = {
            "status": "failed",
            "passed": 12,
            "failed": 4,
            "evaluated": 16,
            "total": 16,
            "pass_rate": 0.75,
            "all_passed": False,
            "failed_probes": [
                {
                    "name": "ctrl_alpha_to_target_x",
                    "relation": "ctrl_alpha -> target_x",
                    "expected_sign": 1,
                    "observed_sign": -1,
                    "compliance_rate": 0.25,
                    "median_delta": -0.042,
                    "failed_horizons": [1, 6],
                },
                {
                    "name": "ctrl_beta_to_target_y",
                    "relation": "ctrl_beta -> target_y",
                    "expected_sign": -1,
                    "observed_sign": 0,
                    "reason": "zero_response",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            export_visible(
                bench,
                data_dir,
                start_report=start_report,
                start_probes=start_probes,
                target_probe_bar=0.90,
            )
            profile_md = (data_dir / "profile.md").read_text(encoding="utf-8")
            self.assertIn("12/16 (75.0%)", profile_md)
            self.assertIn("90.0%", profile_md)
            self.assertIn("-15.0%", profile_md)
            self.assertIn("ctrl_alpha_to_target_x", profile_md)
            self.assertIn("ctrl_beta_to_target_y", profile_md)
            self.assertIn("ctrl_alpha -> target_x", profile_md)
            self.assertIn("h=1,6", profile_md)
            start_eval = json.loads((data_dir / "start_eval.json").read_text(encoding="utf-8"))
            self.assertEqual(start_eval["probes"]["pass_rate"], 0.75)

        cfg_bar = EpisodeConfig(task="synthetic", target_probe_bar=0.88)
        self.assertEqual(cfg_bar.target_probe_bar, 0.88)

    def test_keep_start_zero_eval_guard_for_probe_defective_start(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        bad_probes = {
            "status": "failed",
            "passed": 7,
            "failed": 3,
            "evaluated": 10,
            "pass_rate": 0.70,
            "all_passed": False,
            "failed_probes": [{"name": "p_broken_sign", "relation": "u -> y"}],
        }
        good_probes = {
            "status": "passed",
            "passed": 10,
            "failed": 0,
            "evaluated": 10,
            "pass_rate": 1.0,
            "all_passed": True,
            "failed_probes": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # require_probes=True + evaluations==0 + start probes below target bar -> refused!
            t_req = EpisodeTools(
                bench=bench, root=root, runtime=None, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None,
                start={"digest": "s1", "healthy": True, "local": {"score": 0.25}, "probes": bad_probes},
                require_probes=True, min_probe_pass_rate=0.70, max_ref_local=0.10,
            )
            res_refused = t_req.keep_start("start looks strong")
            self.assertFalse(res_refused["kept_start"])
            self.assertEqual(res_refused["refused_reason"], "zero_eval_start_probes_below_bar")
            self.assertIn("p_broken_sign", res_refused["failed_probes"])
            self.assertIn("p_broken_sign", res_refused["warning"])

            # After 1 real evaluation attempt, keep_start succeeds cleanly
            t_req.evaluations = 1
            res_after = t_req.keep_start("tested fix, start still stronger")
            self.assertTrue(res_after["kept_start"])

            # require_probes=False -> preserves kept_start=True while emitting actionable warning
            t_adv = EpisodeTools(
                bench=bench, root=root, runtime=None, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None,
                start={"digest": "s1", "healthy": True, "local": {"score": 0.25}, "probes": bad_probes},
                require_probes=False, min_probe_pass_rate=0.70, max_ref_local=0.10,
            )
            res_adv = t_adv.keep_start("keeping start")
            self.assertTrue(res_adv["kept_start"])
            self.assertIn("p_broken_sign", res_adv.get("warning", ""))

            # Healthy probes >= target bar -> zero-eval keep_start succeeds with no warning
            t_ok = EpisodeTools(
                bench=bench, root=root, runtime=None, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None,
                start={"digest": "s2", "healthy": True, "local": {"score": 0.25}, "probes": good_probes},
                require_probes=True, min_probe_pass_rate=0.70, max_ref_local=0.10,
            )
            res_ok = t_ok.keep_start("healthy start")
            self.assertTrue(res_ok["kept_start"])
            self.assertNotIn("warning", res_ok)

            # Explicit calibrated target_probe_bar=0.90 refuses 0.85 start on 0-eval keep_start
            p_85 = {"status": "passed", "passed": 17, "failed": 3, "evaluated": 20, "pass_rate": 0.85,
                    "all_passed": False, "failed_probes": [{"name": "p_gap"}]}
            t_cal = EpisodeTools(
                bench=bench, root=root, runtime=None, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None,
                start={"digest": "s3", "healthy": True, "local": {"score": 0.25}, "probes": p_85},
                require_probes=True, min_probe_pass_rate=0.70, target_probe_bar=0.90, max_ref_local=0.10,
            )
            res_cal = t_cal.keep_start("start is fine")
            self.assertFalse(res_cal["kept_start"])
            self.assertEqual(res_cal["target_probe_pass_rate"], 0.90)

    def test_probe_below_required_floor_inversion_allows_strict_double_improvement(self) -> None:
        base_sel = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed", "delta": 0.023}
        p_20 = {"status": "failed", "evaluated": 10, "passed": 2, "failed": 8, "pass_rate": 0.20, "all_passed": False}
        p_40 = {"status": "failed", "evaluated": 10, "passed": 4, "failed": 6, "pass_rate": 0.40, "all_passed": False}
        p_33 = {
            "status": "failed", "evaluated": 6, "passed": 2, "failed": 4,
            "pass_rate": 1.0 / 3.0, "all_passed": False,
        }
        p_err = {
            "status": "error", "evaluated": 10, "passed": 4, "failed": 6,
            "pass_rate": 0.40, "all_passed": False, "error": "timeout",
        }

        # 1) Run 1 G3 pattern: start 0.20 -> cand 0.40 (strict double improvement, 0 errors) -> ACCEPTED!
        upd_ok, _warn = apply_probe_non_regression_guard(
            base_sel, p_40, p_20, require_probes=True, min_probe_pass_rate=0.70,
        )
        self.assertTrue(upd_ok["passed"], upd_ok)
        self.assertEqual(upd_ok["required_probe_pass_rate"], 0.20)
        self.assertAlmostEqual(upd_ok["probe_delta"], 0.20, places=4)

        # 2) Flat 33.3% -> 33.3% below required floor -> STILL rejected with probe_below_required_floor
        upd_flat, _ = apply_probe_non_regression_guard(
            base_sel, p_33, p_33, require_probes=True, min_probe_pass_rate=0.70,
        )
        self.assertFalse(upd_flat["passed"], upd_flat)
        self.assertEqual(upd_flat["reason"], "probe_below_required_floor")

        # 3) Candidate probe error -> STILL fail-closed rejected
        upd_err, _ = apply_probe_non_regression_guard(
            base_sel, p_err, p_20, require_probes=True, min_probe_pass_rate=0.70,
        )
        self.assertFalse(upd_err["passed"], upd_err)
        self.assertEqual(upd_err["reason"], "probe_eval_error")

    def test_calibrated_strong_start_probe_repair_digilog_and_no_ladder_bypass(self) -> None:
        self.assertGreaterEqual(CALIBRATED_PROBE_TARGET_BAR, 0.85)
        s_uq = _make_block_eval([0.75] * 10, stage_name="calibration_uq")  # start_score = 0.25
        s_pre = _make_block_eval([0.75] * 10, stage_name="calibration_pre")
        p_80 = {"status": "passed", "evaluated": 10, "passed": 8, "pass_rate": 0.80, "all_passed": False}
        p_88 = {"status": "passed", "evaluated": 25, "passed": 22, "pass_rate": 0.88, "all_passed": False}
        p_100 = {"status": "passed", "evaluated": 10, "passed": 10, "pass_rate": 1.00, "all_passed": True}

        # 1) Digilog 0.80 -> 1.00 (+0.20 >= +0.15), non-regressing (uq=-0.001 >= -0.002, wf=-0.003 >= -0.005) -> PASS!
        c_uq_ok = _make_block_eval([0.751] * 10, stage_name="calibration_uq")  # uq_delta = -0.001
        c_pre_ok = _make_block_eval([0.755] * 10, stage_name="calibration_pre")  # pre_delta = -0.005, wf_delta = -0.003
        res_dig = walk_forward_selection(
            c_uq_ok, s_uq, candidate_pre=c_pre_ok, start_pre=s_pre,
            candidate_probes=p_100, start_probes=p_80,
            require_probes=True, min_probe_pass_rate=0.70,
        )
        self.assertTrue(res_dig["passed"], res_dig)
        self.assertTrue(res_dig.get("probe_fix_unblocked"), res_dig)
        self.assertTrue(res_dig.get("probe_repair_skill_tolerated"), res_dig)

        # 2) Skill regression exceeding -0.002 on UQ (uq_delta = -0.004) for 0.80 -> 1.00 -> BLOCKED!
        c_uq_bad = _make_block_eval([0.754] * 10, stage_name="calibration_uq")
        res_reg = walk_forward_selection(
            c_uq_bad, s_uq, candidate_pre=c_pre_ok, start_pre=s_pre,
            candidate_probes=p_100, start_probes=p_80,
            require_probes=True, min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_reg["passed"], res_reg)

        # 3) Start ALREADY >= target_probe_bar (0.88 -> 1.00, +0.12): NEVER bypasses Ladder penalty!
        c_uq_tiny = _make_block_eval([0.748] * 10, stage_name="calibration_uq")  # +0.002 < 0.005
        c_pre_tiny = _make_block_eval([0.748] * 10, stage_name="calibration_pre")
        res_no_bypass = walk_forward_selection(
            c_uq_tiny, s_uq, candidate_pre=c_pre_tiny, start_pre=s_pre,
            candidate_probes=p_100, start_probes=p_88,
            require_probes=True, min_probe_pass_rate=0.70, unique_evals=8,
        )
        self.assertFalse(res_no_bypass["passed"], res_no_bypass)
        self.assertNotIn("probe_fix_unblocked", res_no_bypass)

    def test_require_probes_enforced_across_non_walk_forward_policies(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        start_probes = {"status": "passed", "evaluated": 10, "passed": 9, "pass_rate": 0.90, "all_passed": False}
        bad_cand_probes = {"status": "failed", "evaluated": 10, "passed": 4, "pass_rate": 0.40, "all_passed": False}
        for policy in (BEST_LOCAL_SELECTION, ROLLING_SELECTION, SINGLE_WINDOW_SELECTION):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as tmp:
                tools = EpisodeTools(
                    bench=bench, root=Path(tmp), runtime=None, limits=Limits(), deadline=clock.now() + 600,
                    usage=dict, event=lambda *_: None,
                    start={"digest": "s", "healthy": True, "local": {"score": 0.10}, "probes": start_probes},
                    selection_policy=policy, require_probes=True, min_probe_pass_rate=0.70,
                )
                sel, warn = tools._apply_local_probe_guard(
                    {"policy": policy, "passed": True, "reason": "passed", "delta": 0.05},
                    bad_cand_probes,
                    accepted=True,
                )
                self.assertFalse(sel["passed"], (policy, sel))
                self.assertIn(sel["reason"], ("probe_below_required_floor", "probe_regression_above_cap"))
                self.assertIsNotNone(warn)

    def test_inline_probe_error_does_not_trigger_duplicate_standalone_run(self) -> None:
        bench = synthetic_bench(
            task=replace(synthetic_task(id="syn.inline_err@1"), probes=("p_ctrl",)),
            frame=synthetic_frame(days=30),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            fake_rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
            stage = bench.stage(LOCAL_STAGE)
            ev = Evaluation(Genome("c"), stage, stage.observed.copy(), np.zeros(len(stage.cells), dtype=int))
            rep = {
                "status": "ok", "origins": stage.size, "score": 0.5, "interval": [0.4, 0.6], "coverage": 1.0,
                "cells": [], "fit_seconds": 0.1, "seconds": 0.2, "errors": [], "stderr": "",
            }
            fake_inline_run = Run(np.empty((1, 1, 1)), "timeout", ["probe timeout"], 0.1, 1.0, "")
            tools = EpisodeTools(
                bench=bench, root=root, runtime=fake_rt, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, start=None,
                selection_policy=BEST_LOCAL_SELECTION, require_probes=True,
            )
            probe_calls = 0

            def _counting_probes(*_a: Any, precomputed_runs: Any = None, **_kw: Any) -> dict[str, Any]:
                nonlocal probe_calls
                probe_calls += 1
                assert precomputed_runs is not None, "must NOT launch a second standalone probe run!"
                return {
                    "passed": 0, "failed": 1, "skipped": 0, "evaluated": 1, "total": 1,
                    "pass_rate": 0.0, "all_passed": False, "status": "error", "error": "probe_run_timeout",
                    "failed_probes": [],
                }

            with (
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", return_value=[object()]),
                mock.patch.object(tools_mod, "judge_program", return_value=(rep, ev, [fake_inline_run])),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=_counting_probes),
            ):
                out = tools.evaluate_local()
            self.assertEqual(probe_calls, 1)
            self.assertEqual(out["probes"]["status"], "error")
            self.assertFalse(out["local_selection"]["passed"])
            self.assertEqual(out["local_selection"]["reason"], "probe_eval_error")

    def test_best_passing_eval_is_order_independent_transitive(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        items = [
            {
                "n": 1, "digest": "d1", "program": "/p1", "auto_ratchet": True,
                "local": {"score": 0.2000, "status": "ok"},
                "local_selection": {
                    "passed": True, "candidate_score": 0.2000, "walk_forward_score": 0.2000, "probe_pass_rate": 0.55,
                },
            },
            {
                "n": 2, "digest": "d2", "program": "/p2", "auto_ratchet": True,
                "local": {"score": 0.1900, "status": "ok"},
                "local_selection": {
                    "passed": True, "candidate_score": 0.1900, "walk_forward_score": 0.1900, "probe_pass_rate": 1.00,
                },
            },
            {
                "n": 3, "digest": "d3", "program": "/p3", "auto_ratchet": True,
                "local": {"score": 0.2100, "status": "ok"},
                "local_selection": {
                    "passed": True, "candidate_score": 0.2100, "walk_forward_score": 0.2100, "probe_pass_rate": 0.55,
                },
            },
        ]
        winners = set()
        for perm in (
            [items[0], items[1], items[2]],
            [items[0], items[2], items[1]],
            [items[1], items[0], items[2]],
            [items[1], items[2], items[0]],
            [items[2], items[0], items[1]],
            [items[2], items[1], items[0]],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                t = EpisodeTools(
                    bench=bench, root=Path(tmp), runtime=None, limits=Limits(), deadline=clock.now() + 600,
                    usage=dict, event=lambda *_: None, start=None,
                    selection_policy=WALK_FORWARD_SELECTION, require_probes=True, min_probe_pass_rate=0.50,
                )
                for item in perm:
                    t._passing_evals.append(item)
                picked = t.best_passing_eval()
                assert picked is not None
                winners.add(picked["digest"])
        # Because d3 (0.210) exceeds d2 (0.190) by 0.020 > PROBE_REPAIR_SKILL_TOL (0.015), d3 wins in ALL 6 orders!
        self.assertEqual(winners, {"d3"})


# ---------------------------------------------------------------------------
# 3. _ToolLoopBreaker Decoupling + Slow-Wait Compensation + providers.answers
# ---------------------------------------------------------------------------


class TestV26ToolLoopBreakerAndSlowWaitCompensation(unittest.TestCase):
    def test_poll_decoupled_from_noop_and_resets_on_changing_output(self) -> None:
        # 1) Pure no-op still aborts on turn 3
        b_noop = _ToolLoopBreaker()
        self.assertIsNone(b_noop.observe(_bash_reply("echo ok"), now=0.0))
        self.assertIsNone(b_noop.observe(_bash_reply("true"), now=1.0))
        hit_noop = b_noop.observe(_bash_reply("pwd"), now=2.0)
        self.assertIsNotNone(hit_noop)
        self.assertIn("no-op", str(hit_noop).lower())

        # 2) Compound sleep && tail is is_poll=True, is_noop=False -> NOT killed at turn 3!
        _sig, is_noop, is_poll, _prog = _ToolLoopBreaker._normalize_call(
            "bash", json.dumps({"command": "sleep 20 && tail -n 20 notes/train.log"})
        )
        self.assertTrue(is_poll)
        self.assertFalse(is_noop)

        b_stagnant = _ToolLoopBreaker(poll_wall_seconds=180.0, poll_turn_threshold=8)
        cmd = "sleep 15 && tail -n 20 notes/train.log"
        same_req = _poll_request_with_output(cmd, "epoch 1 loss=0.50")
        for turn in range(1, 8):
            self.assertIsNone(
                b_stagnant.observe(_bash_reply(cmd), request=same_req, now=float(turn * 15)),
                f"must not abort healthy/short poll at turn {turn}",
            )
        # Turn 8 hits poll_turn_threshold=8
        hit_turn8 = b_stagnant.observe(_bash_reply(cmd), request=same_req, now=120.0)
        self.assertIsNotNone(hit_turn8)
        self.assertIn("polling", str(hit_turn8).lower())

        # 3) Healthy polling whose tail output changes every turn resets poll_streak -> NEVER killed!
        b_progress = _ToolLoopBreaker(poll_wall_seconds=180.0, poll_turn_threshold=8)
        for turn in range(1, 13):
            req = _poll_request_with_output(cmd, f"epoch {turn} loss={1.0 / turn:.4f}")
            self.assertIsNone(
                b_progress.observe(_bash_reply(cmd), request=req, now=float(turn * 30)),
                f"changing output on turn {turn} must reset poll streak",
            )

    def test_short_bash_preserves_digits_and_detects_edit_oscillation(self) -> None:
        breaker = _ToolLoopBreaker(repeat_threshold=10)
        # exp1.py .. exp12.py have distinct fingerprints (digits preserved!)
        for i in range(1, 13):
            self.assertIsNone(breaker.observe(_bash_reply(f"python3 notes/exp{i}.py"), now=float(i)))
        for i in range(12):
            lo, hi = i * 100 + 1, (i + 1) * 100
            self.assertIsNone(
                breaker.observe(_bash_reply(f"sed -n '{lo},{hi}p' submission/predictor.py"), now=20.0 + i)
            )

        # Exact identical short bash repeated 10 times STILL aborts
        b_rep = _ToolLoopBreaker(repeat_threshold=10)
        for i in range(9):
            self.assertIsNone(b_rep.observe(_bash_reply("python3 notes/exp1.py"), now=float(i)))
        self.assertIsNotNone(b_rep.observe(_bash_reply("python3 notes/exp1.py"), now=10.0))

        # A<->B edit oscillation across interleaved bash checks is detected!
        b_osc = _ToolLoopBreaker(edit_oscillation_cycles=3)
        edit_a = _tool_reply(
            "edit", {"path": "submission/predictor.py", "old_string": "alpha = 1", "new_string": "alpha = 2"}
        )
        edit_b = _tool_reply(
            "edit", {"path": "submission/predictor.py", "old_string": "alpha = 2", "new_string": "alpha = 1"}
        )
        test_cmd = _bash_reply("python3 notes/quick_check.py")
        hit_osc = None
        for cyc in range(3):
            self.assertIsNone(b_osc.observe(edit_a, now=float(cyc * 4)))
            self.assertIsNone(b_osc.observe(test_cmd, now=float(cyc * 4 + 1)))
            hit_osc = b_osc.observe(edit_b, now=float(cyc * 4 + 2))
            if cyc < 2:
                self.assertIsNone(hit_osc)
                self.assertIsNone(b_osc.observe(test_cmd, now=float(cyc * 4 + 3)))
        self.assertIsNotNone(hit_osc)
        self.assertIn("oscillation", str(hit_osc).lower())

    def test_compensated_seconds_includes_bounded_excess_slow_wait_and_excludes_cutoff(self) -> None:
        self.assertAlmostEqual(SLOW_WAIT_COMPENSATION_WEIGHT, 0.75)
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 5000.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "llm.jsonl",
                deadline=t0 + 1800.0,
                stall_compensation_cap=400.0,
            )
            try:
                # Active SSE generation with fast TTFB (8s) and 0 pauses gets ZERO deadline extension!
                gw.record(
                    {
                        "status": 200, "seconds": 260.0, "upstream_seconds": 260.0,
                        "first_byte_seconds": 8.0,
                        "reply": {"message": {"content": "ok"}},
                    },
                    started=t0,
                    ended=t0 + 260.0,
                )
                self.assertEqual(gw.compensated_seconds(t0 + 270.0), 0.0)

                # Two calls with TTFB excess (160s -> 100s excess each = 200s total -> 0.75 * 200 = 150s)
                gw.record(
                    {
                        "status": 200, "seconds": 260.0, "upstream_seconds": 260.0,
                        "first_byte_seconds": 160.0,
                        "reply": {"message": {"content": "ok"}},
                    },
                    started=t0 + 300.0,
                    ended=t0 + 560.0,
                )
                gw.record(
                    {
                        "status": 200, "seconds": 260.0, "upstream_seconds": 260.0,
                        "first_byte_seconds": 160.0,
                        "reply": {"message": {"content": "ok"}},
                    },
                    started=t0 + 600.0,
                    ended=t0 + 860.0,
                )
                self.assertAlmostEqual(gw.ttfb_excess_seconds, 200.0, places=1)
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(t0 + 900.0), 150.0, places=1)
                self.assertAlmostEqual(gw.compensated_seconds(t0 + 900.0), 150.0, places=1)
                self.assertAlmostEqual(gw.effective_deadline(t0 + 900.0), t0 + 1950.0, places=1)

                # Teardown cutoff slow call and raw excess_slow_wait_seconds mutation must NOT inflate
                # compensated_seconds (which reads ONLY _compensated_slow_wait_seconds on valid_reply calls)!
                gw.record(
                    {
                        "status": 499,
                        "seconds": 260.0,
                        "upstream_seconds": 260.0,
                        "first_byte_seconds": 120.0,
                        "aborted_by_close": True,
                    },
                    started=t0 + 900.0,
                    ended=t0 + 1160.0,
                )
                gw.excess_slow_wait_seconds += 500.0
                self.assertAlmostEqual(gw.compensated_seconds(t0 + 1200.0), 150.0, places=1)

                # Additional TTFB/stream-pause calls are strictly capped at slow_wait_compensation_cap=240.0!
                gw.record(
                    {
                        "status": 200, "seconds": 360.0, "upstream_seconds": 360.0,
                        "first_byte_seconds": 260.0, "stream_pause_seconds": 60.0,
                        "reply": {"message": {"content": "ok"}},
                    },
                    started=t0 + 1200.0,
                    ended=t0 + 1560.0,
                )
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(t0 + 1600.0), 240.0, places=1)
                self.assertAlmostEqual(gw.compensated_seconds(t0 + 1600.0), 240.0, places=1)
            finally:
                gw.close()

            # Queued wait is NEVER double-counted in _compensated_slow_wait_seconds!
            gw_q = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "llm_q.jsonl",
                deadline=t0 + 1800.0,
                stall_compensation_cap=500.0,
            )
            try:
                # 300s total = 100s queued + 200s upstream (first_byte_seconds=200s -> 140s TTFB excess)
                # hard_stall_comp = 100s (queued), slow_wait_comp = 0.75 * 140 = 105s -> total = 205.0
                gw_q.record(
                    {
                        "status": 200,
                        "seconds": 300.0,
                        "upstream_seconds": 300.0,  # even if caller forgot to subtract queued_seconds!
                        "first_byte_seconds": 260.0,  # clamped to call_wait=200 -> 140s TTFB excess!
                        "queued_seconds": 100.0,
                        "reply": {"message": {"content": "ok"}},
                    },
                    started=t0,
                    ended=t0 + 300.0,
                )
                self.assertAlmostEqual(gw_q._compensated_slow_wait_seconds, 140.0, places=1)
                self.assertAlmostEqual(gw_q.hard_stall_compensated_seconds(t0 + 350.0), 100.0, places=1)
                self.assertAlmostEqual(gw_q.slow_wait_compensated_seconds(t0 + 350.0), 105.0, places=1)
                self.assertAlmostEqual(gw_q.compensated_seconds(t0 + 350.0), 205.0, places=1)
            finally:
                gw_q.close()

    def test_subagent_late_failed_call_does_not_extrapolate_phantom_stall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 10_000.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "llm.jsonl", deadline=t0 + 2700.0)
            try:
                # Main agent call starts at t0+100 and answers at t0+120
                gw.record(
                    {"status": 200, "seconds": 20.0, "reply": {"message": {"content": "main ok"}}},
                    started=t0 + 100.0,
                    ended=t0 + 120.0,
                )
                # Overlapping subagent call started slightly later (t0+105) and failed earlier (t0+110)
                gw.record(
                    {"status": 502, "seconds": 5.0, "error": "subagent 502"},
                    started=t0 + 105.0,
                    ended=t0 + 110.0,
                )
                # Latest completed call is main (ended t0+120, ok=True) -> NOT failing!
                self.assertFalse(gw.failing)
                # Stalled seconds must ONLY be the bounded [105, 110] span (5s), NOT extrapolated to deadline!
                self.assertAlmostEqual(gw.stalled_seconds(until=t0 + 2700.0), 5.0, places=1)
            finally:
                gw.close()

    def test_one_byte_workspace_edit_does_not_defeat_slow_stream_infra_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_dir, ws_dir = root / "start", root / "ws"
            start_dir.mkdir()
            ws_dir.mkdir()
            base_code = "class Predictor:\n    def fit(self, h, s):\n        pass\n"
            (start_dir / "predictor.py").write_text(base_code, encoding="utf-8")

            # 1-byte trailing newline or comment-only touch is NOT substantive
            (ws_dir / "predictor.py").write_text(base_code + "\n", encoding="utf-8")
            self.assertFalse(_is_substantive_workspace_edit(start_dir, ws_dir))
            (ws_dir / "predictor.py").write_text(base_code + "# note\n", encoding="utf-8")
            self.assertFalse(_is_substantive_workspace_edit(start_dir, ws_dir))

            # Substantive code edit IS detected
            (ws_dir / "predictor.py").write_text(
                base_code + "    def forecast(self, h, s):\n        return {'air_temperature': [1.0, 2.0]}\n",
                encoding="utf-8",
            )
            self.assertTrue(_is_substantive_workspace_edit(start_dir, ws_dir))

        # Substantive workspace edit still preserves _provider_starved(..., workspace_edited=True) -> None
        sess = SimpleNamespace(
            status="timeout", exit_code=-9, stalled_seconds=0.0, queued_seconds=0.0,
            lost_seconds=0.0, extended_seconds=0.0,
            slow_call_count=10, excess_slow_wait_seconds=1100.0, llm_wait_seconds=1700.0,
            budget_hints_emitted=0, noop_hints_emitted=0,
        )
        tools = SimpleNamespace(
            evaluations=0, submissions=[], kept_start=None,
            final=lambda: None, best_passing_eval=lambda: None,
        )
        self.assertIsNone(_provider_starved(sess, tools, budget=1800.0, workspace_edited=True))
        self.assertIsNotNone(_provider_starved(sess, tools, budget=1800.0, workspace_edited=False))

        # End-to-end run_episode: a 1-byte newline edit to predictor.py under slow-stream starvation
        # MUST still classify as infra_failed / infra_starved (does NOT defeat slow-stream guard)!
        bench = synthetic_bench()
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
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw_1byte.jsonl")
            fake_gw.slow_call_count = 8
            fake_gw.excess_slow_wait_seconds = 600.0
            fake_gw.llm_wait_seconds = 900.0

            def _fake_start(
                _bench: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any
            ) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.25, "status": "ok"},
                    "report": {"stage": "calibration_uq", "score": 0.25, "status": "ok"},
                    "start": True,
                }

            def _fake_agent_1byte(*, root: Path, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.0.1", "profile": "test"})
                pred_py = root / "work" / "submission" / "predictor.py"
                pred_py.write_text(pred_py.read_text(encoding="utf-8") + "\n", encoding="utf-8")
                on_close()
                return Session(
                    status="timeout", exit_code=-9, killed=True, seconds=600.0,
                    tokens=1000, metered_tokens=500, llm_calls=8, answered_calls=8,
                    failed_calls=0, refused_calls=1, final_text="",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={}, termination_reason="wall_timeout",
                    slow_call_count=8, excess_slow_wait_seconds=600.0, llm_wait_seconds=900.0,
                )

            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent_1byte),
            ):
                res = run_episode(EpisodeConfig(task="synthetic", minutes=10.0), ledger_path, bench=bench)
            self.assertEqual(res["status"], "infra_failed")
            self.assertEqual(res["termination_reason"], "infra_starved")
            self.assertTrue(res["provider_starved"])

    def test_providers_answers_rejects_empty_delta_200_responses(self) -> None:
        route = providers_mod.Route("demo", "demo", "openai-completions", "https://api.example/v1", "K", ("m1",))

        def _check_body(raw_bytes: bytes) -> tuple[str, str]:
            class _Opener:
                def open(self, _req: Any, timeout: float = 10.0) -> io.BytesIO:
                    return io.BytesIO(raw_bytes)

            with (
                mock.patch.object(providers_mod, "resolve", return_value=(route, "m1")),
                mock.patch.object(providers_mod, "_test_request", return_value=(object(), _Opener())),
            ):
                return providers_mod.answers("demo/m1")

        # Empty delta:{} and empty content:"" must return "down"
        st_empty, _ = _check_body(b'data: {"choices":[{"delta":{}}]}\n\ndata: [DONE]\n\n')
        self.assertEqual(st_empty, "down")
        st_role_only, _ = _check_body(
            b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\ndata: [DONE]\n\n'
        )
        self.assertEqual(st_role_only, "down")
        st_json_empty, _ = _check_body(b'{"choices":[{"message":{"role":"assistant","content":"   "}}]}')
        self.assertEqual(st_json_empty, "down")

        # Substantive content, reasoning_content, or tool_calls returns "ok"
        self.assertEqual(_check_body(b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n')[0], "ok")
        self.assertEqual(_check_body(b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n')[0], "ok")
        self.assertEqual(
            _check_body(b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"echo"}}]}}]}\n\n')[0],
            "ok",
        )
        self.assertEqual(_check_body(b'{"choices":[{"message":{"role":"assistant","content":"OK"}}]}')[0], "ok")


# ---------------------------------------------------------------------------
# 4. segment_id End-to-End, O(T^2) forecast_step Probe, Retry, Governor, Sandbox
# ---------------------------------------------------------------------------


class TestV26SegmentIdScalingProbeRetryGovernorSandbox(unittest.TestCase):
    def test_export_visible_segment_id_npy_and_backtest_segment_isolation(self) -> None:
        bench, _seg = _make_segmented_bench(n_steps_per_seg=120)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            summary = export_visible(bench, data_dir)
            self.assertTrue(summary.get("has_segment_id"))
            seg_path = data_dir / "segment_id.npy"
            self.assertTrue(seg_path.is_file())
            loaded_seg = np.load(seg_path, allow_pickle=False)
            with (data_dir / "history.csv").open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            header = rows[0]
            # history.csv format is unchanged (no segment_id column added!)
            self.assertNotIn("segment_id", header)
            self.assertEqual(loaded_seg.shape, (len(rows) - 1,))
            self.assertEqual(loaded_seg.dtype, np.int64)

            # Exercise seed/template/ecotk/backtest.py inside the judge/workspace Python runtime
            # (which provides pandas) across a window straddling the 0 -> 1 segment boundary at row 120.
            # Without segment_id isolation, persistence at row 119 (~10) scored against row 120 (~1000)
            # yields RMSE ~990; WITH segment isolation, boundary origins are skipped and RMSE stays < 5!
            template_root = Path(__file__).resolve().parents[1] / "src" / "ecogym" / "harness" / "seed" / "template"
            rt = _judge_runtime()
            script = (
                "import json, pathlib, sys\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                f"sys.path.insert(0, {str(template_root)!r})\n"
                "from ecotk import backtest\n"
                f"data_dir = pathlib.Path({str(data_dir)!r})\n"
                "history = pd.read_csv(data_dir / 'history.csv', index_col='time', parse_dates=True)\n"
                "spec = json.loads((data_dir / 'spec.json').read_text(encoding='utf-8'))\n"
                "seen_fit_seg = []\n"
                "seen_step_segs = []\n"
                "class _StepSegPredictor:\n"
                "    def __init__(self, _spec):\n"
                "        self.current_segment_id = None\n"
                "    def fit(self, df):\n"
                "        seen_fit_seg.append(df.attrs.get('segment_id') is not None)\n"
                "    def forecast_step(self, _ts, row):\n"
                "        seen_step_segs.append(self.current_segment_id)\n"
                "        v = float(row['air_temperature'])\n"
                "        return {'air_temperature': [v for _ in spec['horizons']]}\n"
                "res = backtest.run(\n"
                "    _StepSegPredictor, spec, history, history.index[70], history.index[170],\n"
                "    segment_id=data_dir / 'segment_id.npy',\n"
                ")\n"
                "res_unseg = backtest.run(\n"
                "    _StepSegPredictor, spec, history, history.index[70], history.index[170],\n"
                "    segment_id=None,\n"
                ")\n"
                "out = {\n"
                "    'fit_has_seg': bool(seen_fit_seg and seen_fit_seg[0]),\n"
                "    'saw_seg0': any(s == 0 for s in seen_step_segs),\n"
                "    'saw_seg1': any(s == 1 for s in seen_step_segs),\n"
                "    'rmse': res['cells']['air_temperature@1']['rmse'],\n"
                "    'rmse_unseg': res_unseg['cells']['air_temperature@1']['rmse'],\n"
                "}\n"
                "print(json.dumps(out))\n"
            )
            proc = subprocess.run(
                [str(rt.python), "-c", script],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertTrue(out["fit_has_seg"], out)
            self.assertTrue(out["saw_seg0"] and out["saw_seg1"], out)
            self.assertLess(out["rmse"], 5.0, out)
            self.assertGreater(out["rmse_unseg"], 100.0, out)

    def test_predictor_runner_exposes_current_segment_id_for_two_arg_forecast_step(self) -> None:
        bench, _seg = _make_segmented_bench(n_steps_per_seg=120)
        stream, _data = stage_stream(bench, LOCAL_STAGE)
        self.assertIsNotNone(stream.stage_segment_id)
        with tempfile.TemporaryDirectory() as tmp:
            prog_dir = Path(tmp) / "prog"
            prog_dir.mkdir()
            # Strict 2-arg forecast_step(self, ts, row) reading self.current_segment_id!
            (prog_dir / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.fit_has_seg = False\n"
                "    def fit(self, history):\n"
                "        self.fit_has_seg = 'segment_id' in history.attrs\n"
                "    def forecast_step(self, ts, row):\n"
                "        seg = getattr(self, 'current_segment_id', -99)\n"
                "        val = float(seg) if self.fit_has_seg else -50.0\n"
                "        return {t: [val] * len(self.spec['horizons']) for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            rt = _judge_runtime()
            with mock.patch.object(judge_mod, "confine_program", side_effect=lambda _d, _rt, _sb, cmd, **_k: cmd):
                run = run_predictor(
                    prog_dir,
                    stream,
                    judge_mod.predictor_spec(bench),
                    rt,
                    limits=Limits(fit_seconds=15.0, forecast_seconds=5.0, total_seconds=30.0),
                    step=bench.frame.step,
                    check_runtime_diagnostics=False,
                )
            self.assertEqual(run.status, "ok", run.errors)
            expected = stream.stage_segment_id[stream.ask].astype(np.float64)
            np.testing.assert_array_equal(run.predicted[0, 0], expected)

    def test_judge_threads_segment_id_to_broker_safely(self) -> None:
        stream = Stream(
            stage="calibration_uq",
            columns=("air_temperature",),
            fit_time=np.arange(10, dtype=np.int64),
            fit_values=np.ones((10, 1), dtype=np.float64),
            time=np.arange(10, 15, dtype=np.int64),
            values=np.ones((5, 1), dtype=np.float64),
            ask=np.arange(5, dtype=np.int64),
            fit_segment_id=np.zeros(10, dtype=np.int64),
            stage_segment_id=np.ones(5, dtype=np.int64),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "_ecogym_ipc"
            ipc_dir.mkdir()
            captured: dict[str, Any] = {}

            class _ModernBroker:
                def handle_judge_call(
                    self, method: str, payload: dict[str, Any], *,
                    fit_segment_id: Any = None, stage_segment_id: Any = None, **_kw: Any,
                ) -> dict[str, Any]:
                    captured["fit_seg"] = fit_segment_id
                    captured["stage_seg"] = stage_segment_id
                    return {"ok": True, "result": {}}

            class _LegacyBroker:
                def handle_judge_call(
                    self, method: str, payload: dict[str, Any], *,
                    session_id: str, ipc_dir: Path, stage: str, columns: Any,
                    fit_time: Any, fit_values: Any, stage_time: Any, stage_values: Any,
                    step: str, spec: Any, position: int, context: Any, timeout: float, cancel: Any,
                ) -> dict[str, Any]:
                    return {"ok": True, "result": {"legacy": True}}

            r_mod = _execute_judge_tool_call(
                broker=_ModernBroker(), model_context=None,
                request={"method": "forecast_tsfm", "payload": {}},
                session_id="s1", ipc_dir=ipc_dir, expected_ipc=ipc_dir.resolve(),
                stream=stream, step="1h", spec={}, position=0, timeout=10.0, cancel=None,
            )
            self.assertTrue(r_mod["ok"])
            np.testing.assert_array_equal(captured["fit_seg"], stream.fit_segment_id)
            np.testing.assert_array_equal(captured["stage_seg"], stream.stage_segment_id)

            r_leg = _execute_judge_tool_call(
                broker=_LegacyBroker(), model_context=None,
                request={"method": "forecast_tsfm", "payload": {}},
                session_id="s2", ipc_dir=ipc_dir, expected_ipc=ipc_dir.resolve(),
                stream=stream, step="1h", spec={}, position=0, timeout=10.0, cancel=None,
            )
            self.assertTrue(r_leg["ok"], r_leg)

    def test_quadratic_probe_catches_forecast_step_and_passes_o1(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stream, _data = stage_stream(bench, LOCAL_STAGE)
        spec = judge_mod.predictor_spec(bench)
        rt = _judge_runtime()

        with tempfile.TemporaryDirectory() as tmp:
            quad_dir = Path(tmp) / "quad_step"
            quad_dir.mkdir()
            (quad_dir / "predictor.py").write_text(
                "import math\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.buf = []\n"
                "    def fit(self, history):\n"
                "        self.buf = []\n"
                "    def forecast_step(self, ts, row):\n"
                "        self.buf.append(row)\n"
                "        acc = 0.0\n"
                "        # O(T) work per step -> O(T^2) total\n"
                "        for item in self.buf:\n"
                "            for _ in range(120):\n"
                "                acc += math.sin(float(item.get('air_temperature', 0.0)) + 1.0)\n"
                "        return {t: [acc * 0.0] * len(self.spec['horizons']) for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            o1_dir = Path(tmp) / "o1_step"
            o1_dir.mkdir()
            (o1_dir / "predictor.py").write_text(
                "from collections import deque\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.buf = deque(maxlen=64)\n"
                "    def fit(self, history):\n"
                "        self.buf = deque(maxlen=64)\n"
                "    def forecast_step(self, ts, row):\n"
                "        self.buf.append(float(row.get('air_temperature', 0.0)))\n"
                "        val = sum(self.buf) / max(1, len(self.buf))\n"
                "        return {t: [val] * len(self.spec['horizons']) for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            with mock.patch.object(judge_mod, "confine_program", side_effect=lambda _d, _rt, _sb, cmd, **_k: cmd):
                res_quad = probe_quadratic_scaling(
                    quad_dir, stream, spec, rt,
                    limits=Limits(fit_seconds=15.0, forecast_seconds=10.0, total_seconds=30.0),
                    step=bench.frame.step,
                )
                res_o1 = probe_quadratic_scaling(
                    o1_dir, stream, spec, rt,
                    limits=Limits(fit_seconds=15.0, forecast_seconds=10.0, total_seconds=30.0),
                    step=bench.frame.step,
                )
            self.assertEqual(res_quad["status"], "ok", res_quad)
            self.assertEqual(res_quad["mode"], "forecast_step")
            self.assertTrue(res_quad["is_quadratic"], res_quad)
            self.assertGreaterEqual(res_quad["ratio"], 4.0)

            self.assertEqual(res_o1["status"], "ok", res_o1)
            self.assertEqual(res_o1["mode"], "forecast_step")
            self.assertFalse(res_o1["is_quadratic"], res_o1)

    def test_judge_steady_retries_fit_failed_and_probe_error_rate_surfaced(self) -> None:
        self.assertIn("fit_failed", HOST_SENSITIVE)
        calls = 0

        def _flaky_fit(*_a: Any, **_kw: Any) -> tuple[dict[str, Any], object]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"status": "fit_failed", "coverage": 0.0, "score": -1.0}, object()
            return {"status": "ok", "coverage": 1.0, "score": 0.31}, object()

        rep, _ = judge_steady(None, Path("."), "model_selection", None, judge=_flaky_fit)  # type: ignore[arg-type]
        self.assertEqual(calls, 2)
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["rejudged"]["status"], "fit_failed")

        # Probe scenario partial exception rate is surfaced on Run instead of silently swallowed as NaN
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stream, _data = stage_stream(bench, LOCAL_STAGE)
        spec = judge_mod.predictor_spec(bench)
        rt = _judge_runtime()
        with tempfile.TemporaryDirectory() as tmp:
            prog_dir = Path(tmp) / "flaky_probe"
            prog_dir.mkdir()
            (prog_dir / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "        self.calls = 0\n"
                "    def fit(self, history):\n"
                "        self.calls = 0\n"
                "    def forecast(self, history):\n"
                "        self.calls += 1\n"
                "        if self.calls == 2:\n"
                "            raise ValueError('synthetic single-origin probe error')\n"
                "        return {t: [1.0] * len(self.spec['horizons']) for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            ask = np.array([0, 2, 4, 6, 8, 10], dtype=np.int64)
            scen = ProbeScenario(ask=ask, stage_values=stream.values.copy())
            with mock.patch.object(judge_mod, "confine_program", side_effect=lambda _d, _rt, _sb, cmd, **_k: cmd):
                runs = run_predictor_scenarios(
                    prog_dir, stream, [scen], spec, rt,
                    limits=Limits(fit_seconds=15.0, forecast_seconds=5.0, total_seconds=30.0),
                    step=bench.frame.step,
                )
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].status, "ok")
            self.assertEqual(runs[0].probe_error_count, 1)
            self.assertAlmostEqual(runs[0].probe_error_rate, round(1.0 / 6.0, 4), places=4)
            self.assertTrue(any("synthetic single-origin probe error" in e for e in runs[0].errors))

    def test_compute_governor_slot_timeout(self) -> None:
        gov = ComputeGovernor(limit=1)
        with self.assertRaises(ValueError), gov.slot(timeout=-1.0):
            pass
        with gov.slot():
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError), gov.slot(timeout=0.05):
                pass
            self.assertGreaterEqual(time.monotonic() - t0, 0.04)
            self.assertEqual(gov.in_use, 1)
        self.assertEqual(gov.in_use, 0)

        # Releasing slot before timeout succeeds cleanly
        entered = threading.Event()
        release = threading.Event()

        def _holder() -> None:
            with gov.slot():
                entered.set()
                release.wait(timeout=1.0)

        th = threading.Thread(target=_holder, daemon=True)
        th.start()
        entered.wait(timeout=1.0)
        threading.Timer(0.05, release.set).start()
        with gov.slot(timeout=1.0):
            self.assertEqual(gov.in_use, 1)
        th.join(timeout=1.0)
        self.assertEqual(gov.in_use, 0)

    def test_sandbox_bwrap_unshare_net_probe_and_graceful_fallback(self) -> None:
        sandbox_mod._bwrap_usable.cache_clear()
        backend = sandbox_mod.BubblewrapBackend()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prog = root / "prog"
            prog.mkdir()
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)

            # Restricted container: --unshare-net fails, mount/PID/IPC-only succeeds -> graceful fallback!
            def _restricted_probe(cmd: list[str], **_kw: Any) -> SimpleNamespace:
                return SimpleNamespace(returncode=1 if "--unshare-net" in cmd else 0)

            with (
                mock.patch.object(sandbox_mod.sys, "platform", "linux"),
                mock.patch.object(sandbox_mod.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
                mock.patch.object(sandbox_mod.subprocess, "run", side_effect=_restricted_probe),
            ):
                self.assertTrue(backend.available())
                cmd = backend.confine_program(prog, rt, root / "p.sb", ["python3", "run.py"])
                self.assertIn("bwrap", cmd[0])
                self.assertNotIn("--unshare-net", cmd)

            # Full Linux host: --unshare-net succeeds -> keeps --unshare-net!
            sandbox_mod._bwrap_usable.cache_clear()
            with (
                mock.patch.object(sandbox_mod.sys, "platform", "linux"),
                mock.patch.object(sandbox_mod.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
                mock.patch.object(sandbox_mod.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            ):
                self.assertTrue(backend.available())
                cmd_full = backend.confine_program(prog, rt, root / "p2.sb", ["python3", "run.py"])
                self.assertIn("--unshare-net", cmd_full)
        sandbox_mod._bwrap_usable.cache_clear()


class TestV26AuditEdgeCaseRegressions(unittest.TestCase):
    def test_substantive_edit_not_masked_by_added_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_dir, ws_dir = root / "start", root / "ws"
            start_dir.mkdir()
            ws_dir.mkdir()
            base_code = "class Predictor:\n    def fit(self, h):\n        pass\n"
            (start_dir / "predictor.py").write_text(base_code, encoding="utf-8")
            (ws_dir / "predictor.py").write_text(
                base_code
                + "    def forecast(self, h):\n"
                + "        mean_val = float(h['y'].tail(24).mean())\n"
                + "        return {'y': [mean_val, mean_val]}\n",
                encoding="utf-8",
            )
            # Adding an empty __init__.py alongside a substantive predictor.py rewrite must still return True!
            (ws_dir / "ecotk").mkdir()
            (ws_dir / "ecotk" / "__init__.py").write_text("", encoding="utf-8")
            self.assertTrue(_is_substantive_workspace_edit(start_dir, ws_dir))

    def test_export_visible_sanitizes_nan_inf_in_raw_start_probes(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        start_report = {
            "status": "ok",
            "score": 0.22,
            "interval": [0.18, 0.26],
            "coverage": 1.0,
            "fit_seconds": 0.1,
            "seconds": 0.2,
            "cells": [],
        }
        raw_probes = {
            "status": "failed",
            "summary": {"pass_rate": 0.5, "passed": 1, "evaluated": 2},
            "probes": [
                {
                    "name": "p_nan_probe",
                    "relation": "u -> y",
                    "passed": False,
                    "expected_sign": 1,
                    "observed_sign": 0,
                    "mean_delta": float("nan"),
                    "median_delta": float("inf"),
                    "compliance_rate": float("nan"),
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            export_visible(bench, data_dir, start_report=start_report, start_probes=raw_probes)
            loaded = json.loads((data_dir / "start_eval.json").read_text(encoding="utf-8"))
            self.assertIsNone(loaded["probes"]["probes"][0]["mean_delta"])
            self.assertIsNone(loaded["probes"]["probes"][0]["median_delta"])
            self.assertIsNone(loaded["probes"]["probes"][0]["compliance_rate"])

    def test_select_best_passing_honors_target_probe_bar(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        c1 = {
            "n": 1, "digest": "c1", "program": "/c1", "accepted": True,
            "local": {"score": 0.750, "status": "ok"},
            "local_selection": {
                "passed": True, "candidate_score": 0.750, "walk_forward_score": 0.750, "probe_pass_rate": 0.80,
            },
        }
        c2 = {
            "n": 2, "digest": "c2", "program": "/c2", "accepted": True,
            "local": {"score": 0.749, "status": "ok"},
            "local_selection": {
                "passed": True, "candidate_score": 0.749, "walk_forward_score": 0.749, "probe_pass_rate": 1.00,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            t_bar = EpisodeTools(
                bench=bench, root=Path(tmp), runtime=None, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, start=None,
                selection_policy=WALK_FORWARD_SELECTION, require_probes=True,
                min_probe_pass_rate=0.70, target_probe_bar=0.85,
            )
            picked_bar = t_bar._select_best_passing([c1, c2])
            assert picked_bar is not None
            self.assertEqual(picked_bar["digest"], "c2")

            # Without target_probe_bar, legacy max(0.70, min_probe_pass_rate) still picks higher-scoring c1 (0.80>=0.70)
            t_legacy = EpisodeTools(
                bench=bench, root=Path(tmp), runtime=None, limits=Limits(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, start=None,
                selection_policy=WALK_FORWARD_SELECTION, require_probes=True,
                min_probe_pass_rate=0.70,
            )
            picked_legacy = t_legacy._select_best_passing([c1, c2])
            assert picked_legacy is not None
            self.assertEqual(picked_legacy["digest"], "c1")

    def test_gateway_wait_seconds_clamps_closed_failure_intervals_to_until(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw_clamp.jsonl", deadline=100.0)
            try:
                gw.record({"status": 502, "seconds": 10.0, "error": "err"}, started=0.0, ended=10.0)
                gw.record(
                    {"status": 200, "seconds": 10.0, "reply": {"message": {"content": "ok"}}},
                    started=15.0,
                    ended=25.0,
                )
                # Closed failure interval [0, 15] must clamp to until=12.0 (NOT 15.0!) and until=8.0
                self.assertAlmostEqual(gw.stalled_seconds(until=12.0), 12.0, places=3)
                self.assertAlmostEqual(gw.stalled_seconds(until=8.0), 8.0, places=3)
                self.assertAlmostEqual(gw.stalled_seconds(until=30.0), 15.0, places=3)
            finally:
                gw.close()

            gw2 = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw_clamp2.jsonl", deadline=100.0)
            try:
                gw2.record(
                    {"status": 200, "seconds": 5.0, "reply": {"message": {"content": "ok"}}},
                    started=0.0,
                    ended=5.0,
                )
                gw2.record({"status": 502, "seconds": 5.0, "error": "late err"}, started=15.0, ended=20.0)
                # Failure starting after until=12.0 must contribute 0.0s
                self.assertAlmostEqual(gw2.stalled_seconds(until=12.0), 0.0, places=3)
                self.assertAlmostEqual(gw2.stalled_seconds(until=25.0), 10.0, places=3)
            finally:
                gw2.close()


if __name__ == "__main__":
    unittest.main()
