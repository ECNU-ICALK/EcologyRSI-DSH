"""V17 Episodes & Models Fixes Test Suite.

Covers:
1. Bug 5 (`gateway.py` `_ToolLoopBreaker`):
   - `sleep N` and compound polling bash detection (`sleep N && ps/tail/ls/cat/wc/...`)
   - tightened default `noop_threshold = 3`
   - cumulative consecutive polling wall-clock abort (`>= 180s`)
   - OpenHands-style repeated identical Action-Error detection (`>= 3` consecutive failing tool turns)
2. Bug 4 & P0-2 (`runner.py` & `workspace.py`):
   - `CONTINUE_SHARE = 0.35`, explicit `keep_start(reason)` follow-up guidance
   - `final_sub is None` diminishing-returns early-exit on healthy non-weak start templates
   - relative weak-start guidance (`start_local < max(WEAK_START_THRESHOLD, max_ref_local)`)
   - read-only `notes/start_backup/` provisioning (excluded from `submission/`) & `TASK.md` clean-rewrite + sleep ban
3. P1 (`tools.py`):
   - `MIN_PRACTICAL_GAIN = 0.005`, `SE_LADDER_C0 = 0.85`, `SE_PRE_Z = 0.90`, `PRE_MAX_LOSS_CAP = 0.025`
   - `pre_floor` capping under large `se_pre` and preservation of noise tolerance for moderate `se_pre`
4. P2 Track B (`models/worker_main.py`, `models/broker.py`, `models/client_shim.py`):
   - `action_monotonicity` parsing, GBDT `monotone_constraints` forwarding, and `0`-column neutrality masking
   - `control_blind` masking in sequence training & standalone SafeTensors save/reload (`d/du_action == 0`)
   - `_FutureConditionedSeqNet` exact `sign * softplus(W)` + `0`-masking + MLP masking + scale-normalized
     finite-difference counterfactual penalty + `two_stage_orthogonal=True`
   - Invariant 1 affine equivariance under `y' = 1000*y + 5000` and `y' = 1e-4*y`
   - `>= 95%` probe compliance and exact `0.0` cross-target neutrality on synthetic confounded coupled data
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes import workspace as workspace_mod
from ecogym.episodes.gateway import Gateway, _ToolLoopBreaker
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models import worker_main
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, GateSpec, ProtocolSpec, Target, TaskSpec

try:
    import torch  # type: ignore[import-not-found]

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _bash_reply(cmd: str, call_id: str = "c1") -> dict[str, Any]:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                }
            ],
        },
        "finish_reason": "tool_calls",
    }


def _tool_reply(name: str, args: dict[str, Any], call_id: str = "c1") -> dict[str, Any]:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        },
        "finish_reason": "tool_calls",
    }


def _make_block_eval(
    block_errs: list[float],
    block_base: list[float] | float = 1.0,
    *,
    stage_name: str = "calibration_uq",
    rows_per_block: int = 8,
) -> Evaluation:
    n_blocks = len(block_errs)
    n = n_blocks * rows_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), rows_per_block)
    times = np.arange(n, dtype=np.int64)
    observed = np.zeros((1, n), dtype=np.float64)
    base_vec = (
        np.full(n_blocks, float(block_base), dtype=np.float64)
        if isinstance(block_base, (int, float))
        else np.asarray(block_base, dtype=np.float64)
    )
    baseline = np.repeat(base_vec, rows_per_block)[None, :]
    pred = np.repeat(np.asarray(block_errs, dtype=np.float64), rows_per_block)[None, :]
    origins = SimpleNamespace(size=n, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=(Cell("y", 1),),
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.array([1.0], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
    )
    return Evaluation(Genome("synthetic", {}), stage, pred, np.zeros(1, dtype=np.int64))


def _make_synth_bench() -> Bench:
    rng = np.random.default_rng(19)
    n_steps = 40 * 24
    times = np.arange(10_000, 10_000 + n_steps, dtype=np.int64)
    phase = 2.0 * np.pi * (times % 24) / 24.0
    u = 1.5 * np.sin(phase) + rng.normal(0.0, 0.3, size=n_steps)
    y = 10.0 + 2.5 * np.sin(phase - 0.3) + 1.2 * u + rng.normal(0.0, 0.2, size=n_steps)
    specs = {
        "y": ColumnSpec("y", "target", "u"),
        "u": ColumnSpec("u", "action", "u"),
    }
    frame = Frame.build("synth_v17", "1h", [("A", times, {"y": y, "u": u})], specs)
    task = TaskSpec(
        id="synth.v17@1",
        title="Synthetic V17 Task",
        dataset="synth_v17",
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
        protocol=ProtocolSpec(embargo=6, min_fit_origins=8, min_fit_blocks=3, min_uq_rows=8, min_uq_blocks=2),
        gates=GateSpec(resamples=100),
    )
    return Bench(task, frame, optimization=["A"])


# ---------------------------------------------------------------------------
# 1. Bug 5 — _ToolLoopBreaker (sleep polling, 180s wall-clock, Action-Error)
# ---------------------------------------------------------------------------


class TestV17GatewayLoopBreaker(unittest.TestCase):
    def test_default_noop_threshold_is_three_and_catches_sleep_and_compound_polling(self) -> None:
        breaker = _ToolLoopBreaker()
        self.assertEqual(breaker.noop_threshold, 3)

        # Pure sleep trips at turn 3
        self.assertIsNone(breaker.observe(_bash_reply("sleep 30"), now=0.0))
        self.assertIsNone(breaker.observe(_bash_reply("sleep 45"), now=30.0))
        hit = breaker.observe(_bash_reply("sleep 60"), now=75.0)
        self.assertIsNotNone(hit)
        self.assertIn("polling", str(hit).lower())

        # V26: Compound polling commands (sleep && passive inspect) are decoupled from pure-noop threshold=3
        # and trip at poll_turn_threshold=8 (or cumulative poll_wall_seconds=180s), avoiding false early aborts.
        breaker2 = _ToolLoopBreaker()
        self.assertEqual(breaker2.poll_turn_threshold, 8)
        poll_cmds = (
            "sleep 20 && ps aux | grep python",
            "sleep 25; tail -n 20 notes/run.log",
            "sleep 15 && ls -la notes/ && wc -l notes/run.log",
        )
        for i in range(7):
            self.assertIsNone(breaker2.observe(_bash_reply(poll_cmds[i % 3]), now=float(i * 15)))
        hit2 = breaker2.observe(_bash_reply(poll_cmds[1]), now=105.0)
        self.assertIsNotNone(hit2)
        self.assertIn("polling", str(hit2).lower())

        # Passive inspect followed by sleep & /dev/null redirections (incl. real ep:b3e3e4d58ede Step 24) detected
        self.assertTrue(gateway_mod._is_polling_bash("ps -ef | grep train.py; sleep 30"))
        self.assertTrue(gateway_mod._is_polling_bash("sleep 10 && cat notes/out.txt 2>/dev/null || true"))
        self.assertTrue(gateway_mod._is_polling_bash("sleep 45; cat notes/ablate.py > /dev/null; echo waiting"))
        self.assertTrue(gateway_mod._is_polling_bash("sleep 30 && ls notes/ 1>/dev/null 2>&1"))
        self.assertTrue(gateway_mod._is_polling_bash("sleep 30 && ps aux &>/dev/null"))
        # Legitimate work scripts and real file writes are NOT misclassified as polling
        self.assertFalse(gateway_mod._is_polling_bash("python3 notes/train.py && sleep 1"))
        self.assertFalse(gateway_mod._is_polling_bash("sleep 2 && echo done > notes/flag.txt"))
        self.assertFalse(gateway_mod._is_polling_bash("python3 -c 'import time; time.sleep(1)'"))

    def test_cumulative_polling_wall_clock_aborts_at_180s_even_below_turn_threshold(self) -> None:
        breaker = _ToolLoopBreaker(repeat_threshold=10, noop_threshold=6, poll_wall_seconds=180.0)
        self.assertIsNone(breaker.observe(_bash_reply("sleep 100 && ps aux"), now=1000.0))
        self.assertIsNone(breaker.observe(_bash_reply("sleep 90 && tail -n 10 log.txt"), now=1100.0))
        # 1185 - 1000 = 185s >= 180s on turn 3 (well below noop_threshold=6)
        hit = breaker.observe(_bash_reply("sleep 30 && ls"), now=1185.0)
        self.assertIsNotNone(hit)
        self.assertIn("180s", str(hit))

        # Two long sleeps totaling >= 180s trip on turn 2!
        breaker_two = _ToolLoopBreaker(noop_threshold=6, poll_wall_seconds=180.0)
        self.assertIsNone(breaker_two.observe(_bash_reply("sleep 190 && ps"), now=0.0))
        hit_two = breaker_two.observe(_bash_reply("sleep 30 && ps"), now=190.0)
        self.assertIsNotNone(hit_two)
        self.assertIn("polling", str(hit_two).lower())

        # Non-polling real work resets cumulative polling timer
        breaker_reset = _ToolLoopBreaker(noop_threshold=6, poll_wall_seconds=180.0)
        self.assertIsNone(breaker_reset.observe(_bash_reply("sleep 120 && ps"), now=0.0))
        self.assertIsNone(breaker_reset.observe(_bash_reply("python3 notes/check.py"), now=120.0))
        self.assertIsNone(breaker_reset.observe(_bash_reply("sleep 60 && ps"), now=250.0))
        self.assertIsNone(breaker_reset.observe(_bash_reply("sleep 60 && ps"), now=310.0))

    def test_openhands_repeated_identical_action_error_triggers_even_for_edit(self) -> None:
        breaker = _ToolLoopBreaker(repeat_threshold=10, noop_threshold=3, error_repeat_threshold=3)
        edit_args = {"path": "submission/predictor.py", "old_string": "def missing():", "new_string": "def x():"}
        edit_reply = _tool_reply("edit", edit_args)
        failing_req = {
            "messages": [
                {"role": "user", "content": "fix it"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "e1",
                            "type": "function",
                            "function": {"name": "edit", "arguments": json.dumps(edit_args)},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "e1", "content": "Error: old_string not found in file"},
            ]
        }
        # 1st and 2nd identical failing action-error turns allowed; 3rd triggers loop break!
        self.assertIsNone(breaker.observe(edit_reply, request=failing_req, now=10.0))
        self.assertIsNone(breaker.observe(edit_reply, request=failing_req, now=20.0))
        hit = breaker.observe(edit_reply, request=failing_req, now=30.0)
        self.assertIsNotNone(hit)
        self.assertIn("action-error", str(hit).lower())

        # Anthropic tool_result format with is_error=True also triggers at 3 consecutive failures
        breaker_anth = _ToolLoopBreaker(error_repeat_threshold=3)
        anth_req = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu1", "name": "bash", "input": {"command": "cat /nope"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu1",
                            "is_error": True,
                            "content": "cat: /nope: No such file or directory",
                        }
                    ],
                },
            ]
        }
        self.assertIsNone(breaker_anth.observe(_bash_reply("cat /nope"), request=anth_req))
        self.assertIsNone(breaker_anth.observe(_bash_reply("cat /nope"), request=anth_req))
        self.assertIsNotNone(breaker_anth.observe(_bash_reply("cat /nope"), request=anth_req))

        # A succeeding tool result resets the action-error streak
        breaker_ok = _ToolLoopBreaker(error_repeat_threshold=3)
        ok_req = {
            "messages": [
                failing_req["messages"][1],
                {"role": "tool", "tool_call_id": "e1", "content": "Applied 1 edit cleanly."},
            ]
        }
        self.assertIsNone(breaker_ok.observe(edit_reply, request=failing_req))
        self.assertIsNone(breaker_ok.observe(edit_reply, request=failing_req))
        self.assertIsNone(breaker_ok.observe(edit_reply, request=ok_req))
        self.assertIsNone(breaker_ok.observe(edit_reply, request=failing_req))

    def test_gateway_records_and_aborts_on_polling_loop_with_default_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "llm.jsonl")
            # Bare sleep loop trips at default noop_threshold=3; compound polling trips at poll_wall_seconds=180s
            # or poll_turn_threshold=8 (decoupled from pure no-ops in V26).
            cmds = (
                "sleep 30 && ps aux",
                "sleep 30 && tail -n 5 notes/log.txt",
                "sleep 30 && ls notes/",
                "sleep 30 && ps aux",
                "sleep 30 && tail -n 5 notes/log.txt",
                "sleep 30 && ls notes/",
                "sleep 30 && ps aux",
            )
            for idx, cmd in enumerate(cmds):
                gw.record(
                    {
                        "path": "/deepseek/chat/completions",
                        "status": 200,
                        "reply": _bash_reply(cmd),
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    },
                    started=float(idx * 30),
                    ended=float(idx * 30 + 1),
                )
            self.assertTrue(gw.tool_loop_aborted)
            self.assertIsNotNone(gw.refusal())
            self.assertIn("polling", str(gw.refusal()).lower())
            gw.close()


# ---------------------------------------------------------------------------
# 2. Bug 4 & P0-2 — runner.py early exit, relative weak-start, workspace.py
# ---------------------------------------------------------------------------


class TestV17RunnerAndWorkspaceFixes(unittest.TestCase):
    @staticmethod
    def _tools_stub(
        *,
        start_score: float | None,
        unique_scores: list[float],
        final_sub: dict[str, Any] | None = None,
        se_uq: float | None = None,
        healthy: bool = True,
    ) -> SimpleNamespace:
        start = {"healthy": healthy, "local": {"score": start_score}} if start_score is not None else None
        return SimpleNamespace(
            start=start,
            evaluations=len(unique_scores),
            fresh_evaluations=len(unique_scores),
            submissions=[final_sub] if final_sub is not None else [],
            notes=[],
            kept_start=None,
            last_se_uq_paired=se_uq,
            selection_policy="walk_forward/1",
            best_local=lambda: final_sub,
            final=lambda: final_sub,
            scored_text=lambda: "起始模板" if final_sub is None else "提交 #1",
            _unique_eval_scores=[(f"d{i}", s) for i, s in enumerate(unique_scores)],
            _unique_eval_digests={f"d{i}" for i in range(len(unique_scores))},
            _effective_margin=lambda q: 0.005,
        )

    def test_continue_share_is_035_and_follow_up_instructs_keep_start(self) -> None:
        self.assertAlmostEqual(runner_mod.CONTINUE_SHARE, 0.35, places=6)
        now = clock.now()
        tools = self._tools_stub(start_score=0.22, unique_scores=[0.18, 0.20])
        # 30% left (< 0.35) -> stops cleanly
        ask_low = runner_mod._follow_up(tools, deadline=now + 0.30 * 30 * 60, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_low(1, "verified 2 edits"))

        # 50% left (> 0.35), only 2 evals -> continues AND explicitly mentions keep_start + notes/start_backup/
        ask_mid = runner_mod._follow_up(tools, deadline=now + 0.50 * 30 * 60, minutes=30.0)  # type: ignore[arg-type]
        msg = ask_mid(1, "verified 2 edits")
        self.assertIsNotNone(msg)
        self.assertIn("keep_start", msg or "")
        self.assertIn("notes/start_backup/", msg or "")
        self.assertIn("sleep", msg or "")

    def test_follow_up_final_sub_none_diminishing_returns_early_exit(self) -> None:
        # 1) Healthy non-weak start (0.25), n >= 1, >= 3 distinct evals, last 2 <= start + 0.5*se_uq -> STOP (None)!
        tools_stall = self._tools_stub(
            start_score=0.25,
            unique_scores=[0.22, 0.245, 0.254],
            final_sub=None,
            se_uq=0.010,  # noise band = 0.50 * 0.010 = 0.005 -> ceiling 0.255 >= 0.254
        )
        ask_stall = runner_mod._follow_up(tools_stall, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_stall(1, "no beat"))

        # 2) Last 2 evals beat start beyond noise band (e.g. failed probe / pre-fold) -> CONTINUE!
        tools_breakout = self._tools_stub(
            start_score=0.25,
            unique_scores=[0.22, 0.245, 0.265],
            final_sub=None,
            se_uq=0.010,  # ceiling 0.255 < 0.265
        )
        ask_breakout = runner_mod._follow_up(tools_breakout, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNotNone(ask_breakout(1, "beat start on uq, fixing probe"))

        # 3) Weak/naive start (< 0.05) -> NEVER early-exit on final_sub is None!
        tools_weak = self._tools_stub(
            start_score=0.01,
            unique_scores=[0.005, 0.008, 0.012],
            final_sub=None,
            se_uq=0.010,
        )
        ask_weak = runner_mod._follow_up(tools_weak, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNotNone(ask_weak(1, "working on weak start"))

        # 4) Relative weak start (start=0.12 < max_ref_local=0.25) -> NOT treated as strong start, keeps going!
        tools_rel_weak = self._tools_stub(
            start_score=0.12,
            unique_scores=[0.10, 0.11, 0.121],
            final_sub=None,
            se_uq=0.010,
        )
        ask_rel_weak = runner_mod._follow_up(
            tools_rel_weak, deadline=1e12, minutes=30.0, max_ref_local=0.25  # type: ignore[arg-type]
        )
        self.assertIsNotNone(ask_rel_weak(1, "uncanny valley start"))

        # 5) Regime shift (start_pre != start_uq): stage-matched _unique_eval_deltas avoids false stop & false continue!
        # (a) start_pre=0.15 < start_uq=0.25 -> start_wf=0.20; candidate cand_wf=0.23 has wf_delta=+0.03 >> min_gain:
        #     even though 0.23 <= start_uq(0.25), stage-matched delta (+0.03) MUST CONTINUE (no false early-exit)!
        tools_shift_improving = self._tools_stub(
            start_score=0.25,
            unique_scores=[0.18, 0.20, 0.23],
            final_sub=None,
            se_uq=0.010,  # min_gain = 0.005
        )
        tools_shift_improving._unique_eval_deltas = [("d0", -0.02), ("d1", 0.00), ("d2", +0.03)]
        ask_shift_imp = runner_mod._follow_up(tools_shift_improving, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNotNone(ask_shift_imp(1, "improving under pre<uq regime shift"))

        # (b) start_pre=0.35 > start_uq=0.25 -> start_wf=0.30; candidate cand_wf=0.28 has wf_delta=-0.02 <= min_gain:
        #     even though 0.28 > start_uq(0.25), stage-matched delta (-0.02) MUST STOP early!
        tools_shift_regressing = self._tools_stub(
            start_score=0.25,
            unique_scores=[0.27, 0.28, 0.28],
            final_sub=None,
            se_uq=0.010,  # min_gain = 0.005
        )
        tools_shift_regressing._unique_eval_deltas = [("d0", -0.03), ("d1", -0.02), ("d2", -0.02)]
        ask_shift_reg = runner_mod._follow_up(tools_shift_regressing, deadline=1e12, minutes=30.0)  # type: ignore[arg-type]
        self.assertIsNone(ask_shift_reg(1, "regressing under pre>uq regime shift"))

    def test_relative_weak_start_guidance_and_empty_nonfinite_guards(self) -> None:
        # Absolute >= 0.05 (0.12) but below max_ref_local (0.26) -> activates weak-start fast-rewrite guidance!
        start_mid = {"healthy": True, "local": {"score": 0.12}}
        prompt_rel_weak = runner_mod._episode_prompt(start_mid, max_ref_local=0.26)
        self.assertIn("前 1/3 时间", prompt_rel_weak)
        self.assertIn("0.2600", prompt_rel_weak)

        # Above both WEAK_START_THRESHOLD and max_ref_local -> non-weak guidance with start_backup escape hatch
        start_strong = {"healthy": True, "local": {"score": 0.30}}
        prompt_strong = runner_mod._episode_prompt(start_strong, max_ref_local=0.26)
        self.assertNotIn("前 1/3 时间", prompt_strong)
        self.assertIn("notes/start_backup/", prompt_strong)
        self.assertIn("sleep", prompt_strong)

        # Empty / non-finite reference_scores guarded cleanly
        fake_bench = SimpleNamespace()
        with patch.object(runner_mod, "reference_scores", return_value={"a": float("nan"), "b": float("inf")}):
            self.assertIsNone(runner_mod._max_local_reference_score(fake_bench))  # type: ignore[arg-type]
        with patch.object(runner_mod, "reference_scores", return_value={}):
            self.assertIsNone(runner_mod._max_local_reference_score(fake_bench))  # type: ignore[arg-type]
        with patch.object(runner_mod, "reference_scores", return_value={"ridge": 0.21, "bad": float("nan")}):
            self.assertAlmostEqual(
                float(runner_mod._max_local_reference_score(fake_bench) or 0.0),  # type: ignore[arg-type]
                0.21,
                places=6,
            )

    def test_provision_start_backup_is_readonly_excluded_from_submission_and_task_brief_guidance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            sub = work / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            (sub / "helper.py").write_text("X = 1\n", encoding="utf-8")

            backup = workspace_mod.provision_start_backup(work)
            self.assertIsNotNone(backup)
            assert backup is not None
            self.assertEqual(backup, work / "notes" / "start_backup")
            self.assertTrue((backup / "predictor.py").is_file())
            self.assertTrue((backup / "helper.py").is_file())
            # Strictly outside submission/
            self.assertFalse((sub / "start_backup").exists())
            # Read-only permissions applied to files and directory
            file_mode = stat.S_IMODE((backup / "predictor.py").stat().st_mode)
            dir_mode = stat.S_IMODE(backup.stat().st_mode)
            self.assertEqual(file_mode & 0o222, 0)
            self.assertEqual(dir_mode & 0o222, 0)
            # Attempting to overwrite the read-only backup file fails unless root
            if hasattr(os, "geteuid") and os.geteuid() != 0:
                with self.assertRaises(PermissionError):
                    (backup / "predictor.py").write_text("overwrite", encoding="utf-8")
            # Cleanup helper removes read-only backup cleanly without PermissionError
            runner_mod._rmtree_readonly_safe(root)
            self.assertFalse(root.exists())

        bench = _make_synth_bench()
        bounds = workspace_mod.boundaries(bench)
        brief_txt = workspace_mod.task_brief(
            bench,
            bounds,
            minutes=30.0,
            tokens=1_000_000,
            deadline=clock.now() + 1800.0,
            limits=Limits(),
            start_local=0.06,
        )
        self.assertIn("notes/start_backup/", brief_txt)
        self.assertIn("2 次", brief_txt)
        self.assertIn("自动回退", brief_txt)
        self.assertIn("sleep", brief_txt)
        self.assertIn("keep_start", brief_txt)
        self.assertIn("干净收尾。\n- **规则优先级**：", brief_txt)


# ---------------------------------------------------------------------------
# 3. P1 — tools.py tightened practical gain, SE ladder c0, and pre_floor cap
# ---------------------------------------------------------------------------


class TestV17ToolsGatingFixes(unittest.TestCase):
    def test_constants_and_effective_replace_margin(self) -> None:
        # V31 Pillar 3: MIN_PRACTICAL_GAIN = 0.003, SE_LADDER_C0 = 0.70
        self.assertAlmostEqual(tools_mod.MIN_PRACTICAL_GAIN, 0.003, places=9)
        self.assertAlmostEqual(tools_mod.SE_LADDER_C0, 0.70, places=9)
        self.assertAlmostEqual(tools_mod.SE_PRE_Z, 0.90, places=9)
        self.assertAlmostEqual(tools_mod.PRE_MAX_LOSS_CAP, 0.025, places=9)

        # Tiny SE hits MIN_PRACTICAL_GAIN = 0.003 floor
        self.assertAlmostEqual(tools_mod.effective_replace_margin(0.20, 1, paired_se=0.001), 0.003, places=6)
        # Moderate SE scales by SE_LADDER_C0 = 0.70 within free evals
        self.assertAlmostEqual(tools_mod.effective_replace_margin(0.20, 3, paired_se=0.010), 0.007, places=6)

    def test_walk_forward_pre_floor_capped_at_pre_max_loss_cap_and_practical_gain_floor(self) -> None:
        # 1) Tiny gain (+0.002 < MIN_PRACTICAL_GAIN = 0.003) rejected even with tiny SE
        s_lo = _make_block_eval([0.50] * 12)
        c_tiny = _make_block_eval([0.498 + 0.0001 * ((-1) ** i) for i in range(12)])
        res_tiny = tools_mod.walk_forward_selection(c_tiny, s_lo, candidate_pre=c_tiny, start_pre=s_lo, unique_evals=1)
        self.assertFalse(res_tiny["passed"])
        self.assertEqual(res_tiny["reason"], "overall_gain_below_margin")

        # 2) Real gain (+0.009 >= 0.005) with tiny SE passes cleanly
        c_ok = _make_block_eval([0.491 + 0.0001 * ((-1) ** i) for i in range(12)])
        res_ok = tools_mod.walk_forward_selection(c_ok, s_lo, candidate_pre=c_ok, start_pre=s_lo, unique_evals=1)
        self.assertTrue(res_ok["passed"], res_ok)

        # 3) On moderate start (< STRONG_TEMPLATE_SCORE_FLOOR=0.15), large se_pre caps pre_floor at
        #    -PRE_MAX_LOSS_CAP (-0.025), rejecting -0.04 pre regression!
        start_uq = _make_block_eval([0.90] * 12, stage_name="calibration_uq")
        cand_uq = _make_block_eval([0.80] * 12, stage_name="calibration_uq")  # +0.10 uq gain
        start_pre = _make_block_eval([0.90] * 12, stage_name="calibration_pre")
        # Wild pre swings give large se_pre (> 0.05) and mean pre_delta around -0.04 (< -0.025 cap)
        cand_pre_bad = _make_block_eval([0.70, 0.70, 0.70, 1.12, 1.12, 1.12] * 2, stage_name="calibration_pre")
        res_cap = tools_mod.walk_forward_selection(
            cand_uq, start_uq, candidate_pre=cand_pre_bad, start_pre=start_pre, unique_evals=1
        )
        self.assertIn("effective_pre_floor", res_cap)
        self.assertGreaterEqual(res_cap["effective_pre_floor"], -tools_mod.PRE_MAX_LOSS_CAP - 1e-9)
        self.assertEqual(res_cap["effective_pre_floor"], -tools_mod.PRE_MAX_LOSS_CAP)
        self.assertFalse(res_cap["passed"])
        self.assertEqual(res_cap["reason"], "pre_fold_regression")

        # 3b) V31 Pillar 3 strong-template guard (start=0.50 >= 0.20) uses SE-calibrated pre_floor
        #     max(-0.015, -0.75 * se_pre) -> -0.015 here, still blocking the -0.04 regression!
        strong_uq = _make_block_eval([0.50] * 12, stage_name="calibration_uq")
        strong_cand_uq = _make_block_eval([0.40] * 12, stage_name="calibration_uq")
        strong_pre = _make_block_eval([0.50] * 12, stage_name="calibration_pre")
        strong_pre_bad = _make_block_eval([0.30, 0.30, 0.30, 0.72, 0.72, 0.72] * 2, stage_name="calibration_pre")
        res_strong_cap = tools_mod.walk_forward_selection(
            strong_cand_uq, strong_uq, candidate_pre=strong_pre_bad, start_pre=strong_pre, unique_evals=1
        )
        self.assertAlmostEqual(res_strong_cap["effective_pre_floor"], -0.015, places=6)
        self.assertFalse(res_strong_cap["passed"])
        self.assertEqual(res_strong_cap["reason"], "pre_fold_regression")

    def test_episode_tools_records_stage_matched_unique_eval_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            bench = _make_synth_bench()
            start_ev = _make_block_eval([0.75] * 12)  # score = 0.25
            start_info = {
                "healthy": True,
                "digest": "start_dig",
                "local": {"score": 0.25},
                "report": {"status": "ok", "origins": 96, "coverage": 1.0, "score": 0.25},
                "evaluation": start_ev,
            }
            et = tools_mod.EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                start=start_info,
                programs=root / "progs",
            )
            # Case A: 2-fold walk_forward_delta available (regime shift start_pre=0.15, start_uq=0.25 -> start_wf=0.20,
            # cand_wf=0.23, walk_forward_delta=+0.03) -> records +0.03 in _unique_eval_deltas!
            rep_a = {
                "status": "ok",
                "origins": 96,
                "coverage": 1.0,
                "score": 0.27,
                "interval": [0.25, 0.29],
                "cells": [],
                "seconds": 0.5,
                "fit_seconds": 0.2,
                "errors": [],
                "stderr": "",
            }
            with (
                patch.object(
                    et, "_judge_stage", return_value=(rep_a, _make_block_eval([0.73] * 12), False)
                ),
                patch.object(
                    et,
                    "_selection",
                    return_value=(
                        True,
                        {"passed": False, "walk_forward_score": 0.23, "walk_forward_delta": 0.03},
                    ),
                ),
            ):
                et._run_local("evals")
            self.assertEqual(len(et._unique_eval_deltas), 1)
            self.assertAlmostEqual(et._unique_eval_deltas[0][1], 0.03, places=6)

            # Case B: Single-fold / early uq fail (no walk_forward_delta) -> records cand_uq - start_uq = 0.21 - 0.25
            (sub / "predictor.py").write_text("class Predictor:\n    x = 2\n", encoding="utf-8")
            rep_b = {
                "status": "ok",
                "origins": 96,
                "coverage": 1.0,
                "score": 0.21,
                "interval": [0.19, 0.23],
                "cells": [],
                "seconds": 0.5,
                "fit_seconds": 0.2,
                "errors": [],
                "stderr": "",
            }
            with (
                patch.object(
                    et, "_judge_stage", return_value=(rep_b, _make_block_eval([0.79] * 12), False)
                ),
                patch.object(
                    et,
                    "_selection",
                    return_value=(True, {"passed": False, "reason": "overall_gain_below_margin"}),
                ),
            ):
                et._run_local("evals")
            self.assertEqual(len(et._unique_eval_deltas), 2)
            self.assertAlmostEqual(et._unique_eval_deltas[1][1], -0.04, places=6)


# ---------------------------------------------------------------------------
# 4. P2 Track B — action_monotonicity, two_stage_orthogonal, control_blind
# ---------------------------------------------------------------------------


class TestV17ModelsTrackBFixes(unittest.TestCase):
    def test_parse_action_monotonicity_validation_and_wrappers(self) -> None:
        sign_mat, cons_mat = worker_main._parse_action_monotonicity([[1, 0], [0, -1], [None, None]], 3, 2)
        np.testing.assert_array_equal(sign_mat, np.array([[1, 0], [0, -1], [0, 0]], dtype=np.float32))
        np.testing.assert_array_equal(
            cons_mat, np.array([[True, True], [True, True], [False, False]], dtype=bool)
        )
        # 1D shorthand when n_targets == 1
        s1, c1 = worker_main._parse_action_monotonicity([1, 0, -1], 3, 1)
        self.assertEqual(s1.shape, (3, 1))
        self.assertTrue(bool(np.all(c1)))
        # Invalid values / shape mismatch rejected
        with self.assertRaises(ValueError):
            worker_main._parse_action_monotonicity([[2, 0]], 1, 2)
        with self.assertRaises(ValueError):
            worker_main._parse_action_monotonicity([[1, 0]], 2, 2)
        with self.assertRaises(ValueError):
            worker_main._parse_action_monotonicity([[True, 0]], 1, 2)

        # Verify client_shim renders valid Python with the new Track B kwargs
        shim_src = shim_mod.generate_client_shim_source()
        tree = ast.parse(shim_src)
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        fit_seq_kw = {a.arg for a in fns["fit_sequence"].args.kwonlyargs}
        fit_tab_kw = {a.arg for a in fns["fit_tabular"].args.kwonlyargs}
        self.assertTrue({"action_monotonicity", "two_stage_orthogonal", "control_blind"}.issubset(fit_seq_kw))
        self.assertIn("action_monotonicity", fit_tab_kw)

        # Verify broker exposes matching kwargs
        seq_sig = inspect.signature(broker_mod.ModelBroker.fit_sequence).parameters
        tab_sig = inspect.signature(broker_mod.ModelBroker.fit_tabular).parameters
        ts_sig = inspect.signature(broker_mod.ModelBroker.train_standalone).parameters
        self.assertTrue({"action_monotonicity", "two_stage_orthogonal", "control_blind"}.issubset(seq_sig))
        self.assertIn("action_monotonicity", tab_sig)
        self.assertIn("control_blind", ts_sig)

    def test_fit_tabular_forwards_gbdt_monotone_constraints_and_masks_zero_columns(self) -> None:
        rng = np.random.default_rng(13)
        n = 40
        x = rng.normal(size=(n, 3))
        y = np.column_stack([2.0 * x[:, 0] + 0.5 * x[:, 2], -1.5 * x[:, 1] + 0.5 * x[:, 2]])
        # Feature 0: +1 for y0, 0 (neutral/masked) for y1
        # Feature 1: 0 (neutral/masked) for y0, -1 for y1
        # Feature 2: unconstrained (None) for both
        mono = [[1, 0], [0, -1], [None, None]]

        def _make_fake_gbdt(records: list[dict[str, Any]]) -> type[Any]:
            class _FakeGBDT:
                def __init__(self, monotone_constraints=None, **kwargs: Any) -> None:
                    self.monotone_constraints = monotone_constraints
                    self.fit_shape: tuple[int, int] | None = None
                    records.append({"mc": monotone_constraints, "kw": kwargs, "inst": self})

                def fit(self, xf: np.ndarray, yf: np.ndarray, **kwargs: Any) -> None:
                    self.fit_shape = (int(xf.shape[0]), int(xf.shape[1]))
                    # Simple OLS on kept columns to verify exact predict slicing
                    coef, *_ = np.linalg.lstsq(np.column_stack([xf, np.ones(len(xf))]), yf, rcond=None)
                    self.coef_ = coef

                def predict(self, xp: np.ndarray) -> np.ndarray:
                    return np.column_stack([xp, np.ones(len(xp))]) @ self.coef_

            return _FakeGBDT

        # 1) Fake GBDT modules verify exact monotone_constraints forwarding & column dropping
        for model_id, mod_name, cls_name, exp_t0, exp_t1 in (
            ("lightgbm", "lightgbm", "LGBMRegressor", [1, 0], [-1, 0]),
            ("xgboost", "xgboost", "XGBRegressor", (1, 0), (-1, 0)),
            ("catboost", "catboost", "CatBoostRegressor", [1, 0], [-1, 0]),
        ):
            created: list[dict[str, Any]] = []
            fake_mod = types.ModuleType(mod_name)
            setattr(fake_mod, cls_name, _make_fake_gbdt(created))
            if mod_name == "lightgbm":
                fake_mod.early_stopping = lambda *a, **kw: None  # type: ignore[attr-defined]
            with patch.dict(sys.modules, {mod_name: fake_mod}):
                entry = worker_main._fit_tabular_estimator(
                    model_id,
                    x,
                    y,
                    device="cpu",
                    config={"early_stopping": False, "action_monotonicity": mono},
                    seed=0,
                )
                self.assertEqual(len(created), 2)
                self.assertEqual(created[0]["mc"], exp_t0)
                self.assertEqual(created[1]["mc"], exp_t1)
                self.assertEqual(created[0]["inst"].fit_shape, (n, 2))
                self.assertEqual(created[1]["inst"].fit_shape, (n, 2))
                self.assertEqual(entry["kept_cols"], [[0, 2], [1, 2]])

                # Perturbing col 1 has EXACT 0.0 effect on y0; perturbing col 0 has EXACT 0.0 effect on y1!
                x_test = np.array([[0.5, 0.5, 1.0], [0.5, 1e5, 1.0], [1e5, 0.5, 1.0]])
                preds = worker_main._predict_tabular_entry(entry, x_test)
                self.assertEqual(preds.shape, (3, 2))
                self.assertEqual(float(abs(preds[1, 0] - preds[0, 0])), 0.0)
                self.assertEqual(float(abs(preds[2, 1] - preds[0, 1])), 0.0)

        # 2) Real builtin_ridge_mlp also enforces structural 0-masking cleanly (including all-zero edge case)
        entry_rm = worker_main._fit_tabular_estimator(
            "builtin_ridge_mlp",
            x,
            y,
            device="cpu",
            config={"action_monotonicity": [[1, 0], [0, 0], [None, 0]]},
            seed=0,
        )
        p_rm = worker_main._predict_tabular_entry(entry_rm, np.array([[1.0, 0.0, 0.0], [1.0, 999.0, 0.0]]))
        self.assertEqual(float(abs(p_rm[1, 0] - p_rm[0, 0])), 0.0)
        # Target 1 had all columns masked to 0 -> constant mean predictor (0 sensitivity)
        self.assertEqual(float(abs(p_rm[1, 1] - p_rm[0, 1])), 0.0)

    def test_builtin_sequence_control_blind_masks_actions_and_persists_in_safetensors(self) -> None:
        rng = np.random.default_rng(23)
        t_len = 80
        horizons = [1, 2]
        u = rng.normal(size=t_len)
        env = np.sin(np.arange(t_len) * 0.3)
        y = 5.0 + 1.5 * u + 2.0 * env + rng.normal(0.0, 0.1, size=t_len)
        hist = np.column_stack([y, env])
        fut = np.zeros((t_len, 2, 2), dtype=np.float64)
        for i in range(t_len - 2):
            fut[i, 0, :] = [u[i + 1], env[i + 1]]
            fut[i, 1, :] = [u[i + 2], env[i + 2]]
        spec = {
            "targets": ["y"],
            "horizons": horizons,
            "known_future_columns": ["u_act", "env_f"],
            "known_future_specs": [
                {"name": "u_act", "role": "action"},
                {"name": "env_f", "role": "environment"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            saved = worker_main._save_standalone_artifact(
                "builtin_ridge_mlp",
                "sequence",
                {"history": hist, "future": fut},
                Path(tmp),
                device="cpu",
                config={"lookback": 8, "control_blind": True},
                seed=0,
                spec=spec,
            )
            manifest = {"trainer": "builtin_ridge_mlp", "kind": "sequence", "config": saved["config"]}
            f0 = fut[60].copy()
            f_act = f0.copy()
            f_act[:, 0] += 1000.0
            f_env = f0.copy()
            f_env[:, 1] += 5.0
            o0, _ = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist[40:61], "future": f0},
                device="cpu",
                spec=spec,
            )
            oa, _ = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist[40:61], "future": f_act},
                device="cpu",
                spec=spec,
            )
            oe, _ = worker_main._predict_from_artifact(
                Path(saved["weights_path"]),
                manifest,
                {"history_tail": hist[40:61], "future": f_env},
                device="cpu",
                spec=spec,
            )
            self.assertEqual(float(np.max(np.abs(oa["forecasts"] - o0["forecasts"]))), 0.0)
            self.assertGreater(float(np.max(np.abs(oe["forecasts"] - o0["forecasts"]))), 1e-6)

    @unittest.skipUnless(_HAS_TORCH, "optional torch not installed in .venv")
    def test_torch_sequence_monotonicity_affine_equivariance_probe_compliance_and_two_stage(self) -> None:
        assert torch is not None
        rng = np.random.default_rng(7)
        t_len = 160
        horizons = [1, 3, 6]
        max_h = max(horizons)
        t = np.arange(t_len, dtype=np.float64)
        phase = 2.0 * np.pi * (t % 24.0) / 24.0
        env = np.sin(phase) + rng.normal(0.0, 0.2, size=t_len)
        # Closed-loop confounded data: u0 negatively correlated with latent0, u1 positively correlated with latent1
        latent0 = 20.0 + 4.0 * np.sin(phase) + rng.normal(0.0, 0.4, size=t_len)
        latent1 = 10.0 + 3.0 * np.cos(phase) + rng.normal(0.0, 0.4, size=t_len)
        u0 = -0.8 * (latent0 - 20.0) + rng.normal(0.0, 0.5, size=t_len)
        u1 = +0.8 * (latent1 - 10.0) + rng.normal(0.0, 0.5, size=t_len)
        y0 = latent0 + 0.5 * u0 + 0.6 * env
        y1 = latent1 - 0.5 * u1 - 0.4 * env

        fut_base = np.full((t_len, max_h, 3), np.nan, dtype=np.float64)
        for i in range(t_len):
            for hi in range(max_h):
                if i + hi + 1 < t_len:
                    fut_base[i, hi, :] = [u0[i + hi + 1], u1[i + hi + 1], env[i + hi + 1]]

        hist_base = np.column_stack([y0, y1, env])
        seq_spec = {
            "targets": ["y0", "y1"],
            "horizons": horizons,
            "season_steps": 24,
            "known_future_columns": ["u0", "u1", "env"],
            "known_future_specs": [
                {"name": "u0", "role": "action"},
                {"name": "u1", "role": "action"},
                {"name": "env", "role": "environment"},
            ],
        }
        mono = [[1, 0], [0, -1], [None, None]]
        cfg = {
            "lookback": 16,
            "epochs": 20,
            "lr": 3e-3,
            "early_stopping": False,
            "action_monotonicity": mono,
            "two_stage_orthogonal": True,
        }
        e_base = worker_main._fit_sequence_estimator(
            "dlinear_revin",
            hist_base,
            seq_spec,
            device="cpu",
            config=cfg,
            seed=11,
            future=fut_base,
            future_columns=["u0", "u1", "env"],
        )
        self.assertEqual(e_base["metrics"].get("stage1_epochs"), 6.0)
        self.assertEqual(e_base["metrics"].get("action_monotonicity_applied"), 1.0)

        # Invariant 1: strict affine equivariance under y' = 1000*y + 5000 and y' = 1e-4*y
        tail_base = hist_base[90:120]
        f_test = fut_base[119]
        p_base = worker_main._predict_sequence_entry(
            e_base, tail_base, future=f_test, future_columns=["u0", "u1", "env"]
        )
        for label, a, b in (("large_1000y_plus_5000", 1000.0, 5000.0), ("tiny_1e-4y", 1e-4, 0.0)):
            with self.subTest(affine=label):
                hist_t = hist_base.copy()
                hist_t[:, :2] = hist_t[:, :2] * a + b
                e_t = worker_main._fit_sequence_estimator(
                    "dlinear_revin",
                    hist_t,
                    seq_spec,
                    device="cpu",
                    config=cfg,
                    seed=11,
                    future=fut_base,
                    future_columns=["u0", "u1", "env"],
                )
                p_t = worker_main._predict_sequence_entry(
                    e_t, hist_t[90:120], future=f_test, future_columns=["u0", "u1", "env"]
                )
                recovered = (p_t - b) / a
                np.testing.assert_allclose(recovered, p_base, rtol=1e-3, atol=1e-3)

        # Probe compliance >= 95% (actually 100%) on confounded coupled data + exact 0.0 cross-target neutrality
        u0_pos = u0_zero = u1_neg = u1_zero = total = 0
        for orig in range(85, 115):
            tail = hist_base[orig - 24 : orig + 1]
            f0 = fut_base[orig].copy()
            p0 = worker_main._predict_sequence_entry(e_base, tail, future=f0, future_columns=["u0", "u1", "env"])
            fu0 = f0.copy()
            fu0[:, 0] += 1.0
            pu0 = worker_main._predict_sequence_entry(e_base, tail, future=fu0, future_columns=["u0", "u1", "env"])
            fu1 = f0.copy()
            fu1[:, 1] += 1.0
            pu1 = worker_main._predict_sequence_entry(e_base, tail, future=fu1, future_columns=["u0", "u1", "env"])
            du0 = pu0 - p0
            du1 = pu1 - p0
            u0_pos += int(np.sum(du0[0] > 0.0))
            u0_zero += int(np.sum(np.abs(du0[1]) == 0.0))
            u1_neg += int(np.sum(du1[1] < 0.0))
            u1_zero += int(np.sum(np.abs(du1[0]) == 0.0))
            total += len(horizons)
        self.assertGreaterEqual(u0_pos / total, 0.95)
        self.assertGreaterEqual(u1_neg / total, 0.95)
        self.assertEqual(u0_zero, total)
        self.assertEqual(u1_zero, total)

        # control_blind=True standalone artifact round-trip: exact 0.0 action sensitivity, live env sensitivity
        with tempfile.TemporaryDirectory() as tmp:
            res = worker_main._save_standalone_artifact(
                "dlinear_revin",
                "sequence",
                {"history": hist_base, "future": fut_base},
                Path(tmp),
                device="cpu",
                config={"lookback": 16, "epochs": 10, "early_stopping": False, "control_blind": True},
                seed=5,
                spec=seq_spec,
            )
            manifest = {"trainer": "dlinear_revin", "kind": "sequence", "config": res["config"]}
            f0 = fut_base[119].copy()
            f_act = f0.copy()
            f_act[:, 0] += 100.0
            f_act[:, 1] -= 100.0
            f_env = f0.copy()
            f_env[:, 2] += 10.0
            o0, _ = worker_main._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": tail_base, "future": f0},
                device="cpu",
                spec=seq_spec,
            )
            oa, _ = worker_main._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": tail_base, "future": f_act},
                device="cpu",
                spec=seq_spec,
            )
            oe, _ = worker_main._predict_from_artifact(
                Path(res["weights_path"]),
                manifest,
                {"history_tail": tail_base, "future": f_env},
                device="cpu",
                spec=seq_spec,
            )
            self.assertEqual(float(np.max(np.abs(oa["forecasts"] - o0["forecasts"]))), 0.0)
            self.assertGreater(float(np.max(np.abs(oe["forecasts"] - o0["forecasts"]))), 1e-6)


if __name__ == "__main__":
    unittest.main()
