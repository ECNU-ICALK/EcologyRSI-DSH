"""V43 WS-2 comprehensive regression & adversarial tests:

1. [P0 · RC-D] Exogenous zero-progress non-MCP shell-turn budget in ``gateway.py`` & ``runner.py``:
   - Escalating reminders at 30 / 45 consecutive shell-only turns and clean ``tool_loop_aborted=True``
     (``zero_progress_shell_loop``) at 60 turns before any evaluation in episodes.
   - Meaningful progress tools (``evaluate_local``, ``submit``, ``keep_start``, ``check_candidate``,
     ``screen_templates``, ``scaffold_module``, ``train_standalone_model``, ``probe_pretrained_model``,
     and code edits to ``predictor.py`` / ``modules/``) reset the counter, whereas pure reads and
     scratch/tmp writes cannot reset or evade it.
   - Generous 120-turn shell cap after >=1 eval (via observed tool or exogenous callback) or in
     evolver sessions so legitimate debugging is never prematurely aborted.
   - Clean surfacing through ``Gateway`` -> ``runner.py`` -> ``outcome.py`` (strictly exogenous, INV-10).

2. [P0/P1 · PF-3] Mode B ``quadratic_probe`` Python-only fit cap + Mode B ``upgrade_ratchet_eval`` grace:
   - ``_probe_quadratic_scaling_in_slot`` enforces the 30s cap on Python fit time (excluding broker
     ``model_tool_seconds``) while bounding total Mode B wall clock by 90s / ``wall_deadline``.
   - Preserves ``QUADRATIC_PROBE_WALL_CAP_SECONDS <= 45.0`` for Mode A and still fails closed on
     excessive Python fit time or hard ``wall_deadline`` exceedance.
   - ``upgrade_ratchet_eval`` and ``runner.py`` grant Mode B-appropriate grace (``max(grace, 180.0)``
     bounded by wall safety) and log structured ``ratchet_upgrade_outcome`` (``upgraded``,
     ``timeout_reverted``, ``probe_failed_reverted``, ``skipped``) on ``episode_finished``.

3. [P1 · RC-G] Local selection ``error_elimination_tiebreak`` in ``tools.py``:
   - When ``start_errors > 0`` and candidate strictly reduces runtime errors with ``delta >= -1e-4``,
     ``coverage == 1.0``, ``violation_rate <= start_violation_rate`` (within gate), and non-degrading
     local probes, accepts with ``reason == "error_elimination_tiebreak"`` (even on strong starts).
   - Never weakens the anti-noise ``0.003`` threshold when ``start_errors == 0``, and rejects any
     score/coverage/violation/probe/window/pre-fold error regression.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import (
    POST_EVAL_SHELL_ABORT_TURNS,
    ZERO_PROGRESS_SHELL_ABORT_TURNS,
    ZERO_PROGRESS_SHELL_HARD_WARN_TURNS,
    ZERO_PROGRESS_SHELL_WARN_TURNS,
    Gateway,
    _ToolLoopBreaker,
)
from ecogym.episodes.judge import (
    PRE_LOCAL_STAGE,
    QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS,
    QUADRATIC_PROBE_PYTHON_FIT_CAP_SECONDS,
    QUADRATIC_PROBE_WALL_CAP_SECONDS,
    Limits,
    calibration_pre_stage,
    clear_quadratic_probe_cache,
    predictor_spec,
    probe_quadratic_scaling,
    stage_stream,
)
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.outcome import classify_episode_outcome
from ecogym.episodes.runner import EpisodeConfig, run_episode
from ecogym.episodes.tools import (
    ERROR_ELIMINATION_MAX_VIOLATION_RATE,
    ERROR_ELIMINATION_SCORE_TOL,
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    LOCAL_PROBE_MAX_TOTAL_SECONDS,
    LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    MODE_B_RATCHET_UPGRADE_GRACE_SECONDS,
    EpisodeTools,
    apply_probe_non_regression_guard,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Evaluation
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome

from .helpers import synthetic_bench

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None


def _tool_reply(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{idx}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for idx, (name, args) in enumerate(calls, 1)
            ],
        },
        "finish_reason": "tool_calls",
    }


def _bash_reply(cmd: str) -> dict[str, Any]:
    return _tool_reply(("bash", {"command": cmd}))


def _make_eval_pair(
    bench: Any,
    stage_name: str,
    *,
    start_err_scale: float = 0.25,
    cand_err_scale: float = 0.25,
    cand_bias: float = 0.0,
    nan_fraction: float = 0.0,
) -> tuple[Evaluation, Evaluation]:
    """Construct paired (candidate, start) Evaluation objects on ``bench`` stage with controlled skill delta."""

    if stage_name == PRE_LOCAL_STAGE:
        pre = calibration_pre_stage(bench)
        assert pre is not None
        stage = pre[1]
    else:
        stage = bench.stage(stage_name)
    truth = np.asarray(stage.observed, dtype=np.float64)
    naive = np.asarray(stage.baseline, dtype=np.float64)
    # Linear interpolation between naive (skill=0) and truth (skill=1): pred = truth + s * (naive - truth)
    start_pred = truth + start_err_scale * (naive - truth)
    cand_pred = truth + cand_err_scale * (naive - truth) + cand_bias
    if nan_fraction > 0.0:
        flat = cand_pred.ravel()
        n_nan = max(1, round(flat.size * nan_fraction))
        flat[:n_nan] = np.nan
        cand_pred = flat.reshape(cand_pred.shape)
    zeros = np.zeros(len(stage.cells), dtype=np.int64)
    start_ev = Evaluation(Genome("submission", {"label": "start"}), stage, start_pred, zeros.copy())
    cand_ev = Evaluation(Genome("submission", {"label": "cand"}), stage, cand_pred, zeros.copy())
    return cand_ev, start_ev


def _dummy_runtime(root: Path) -> sbx.Runtime:
    fake_node = root / "node"
    (fake_node / "bin").mkdir(parents=True, exist_ok=True)
    fake_dsh = root / "dsh"
    if not fake_dsh.exists():
        fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_dsh.chmod(0o755)
    return sbx.Runtime(
        python=Path(sys.executable),
        python_roots=(Path(sys.prefix),),
        node_root=fake_node,
        dsh=fake_dsh,
    )


class TestV43ZeroProgressShellLoopBreaker(unittest.TestCase):
    """[P0 · RC-D] Exogenous zero-progress non-MCP shell-turn budget."""

    def test_varying_bash_loop_warns_at_30_hard_warns_at_45_and_aborts_at_60(self) -> None:
        self.assertEqual(ZERO_PROGRESS_SHELL_WARN_TURNS, 30)
        self.assertEqual(ZERO_PROGRESS_SHELL_HARD_WARN_TURNS, 45)
        self.assertEqual(ZERO_PROGRESS_SHELL_ABORT_TURNS, 60)
        self.assertEqual(POST_EVAL_SHELL_ABORT_TURNS, 120)

        breaker = _ToolLoopBreaker()
        for turn in range(1, 60):
            hit = breaker.observe(_bash_reply(f"python3 -c 'print(\"probe_step\", {turn}, {turn * 7})'"))
            self.assertIsNone(hit, f"unexpected early abort at turn {turn}: {hit}")
            self.assertEqual(breaker.turns_since_progress, turn)
            if turn < 30:
                self.assertIsNone(breaker.pending_hint, f"unexpected early hint at turn {turn}")
            elif turn == 30:
                hint, kind = breaker.consume_intervention()
                self.assertEqual(kind, "zero_progress_shell_warn")
                self.assertIsNotNone(hint)
                assert hint is not None
                self.assertIn("30", hint)
                self.assertIn("60", hint)
            elif turn < 45:
                self.assertIsNone(breaker.pending_hint, f"duplicate hint at turn {turn}")
            elif turn == 45:
                hint, kind = breaker.consume_intervention()
                self.assertEqual(kind, "zero_progress_shell_hard_warn")
                self.assertIsNotNone(hint)
                assert hint is not None
                self.assertIn("zero_progress_shell_loop", hint)
                self.assertIn("45", hint)
                self.assertIn("60", hint)
            else:
                self.assertIsNone(breaker.pending_hint, f"duplicate hint at turn {turn}")

        hit60 = breaker.observe(_bash_reply("python3 -c 'print(\"probe_step\", 60, 420)'"))
        self.assertIsNotNone(hit60)
        assert hit60 is not None
        self.assertIn("zero_progress_shell_loop", hit60)
        self.assertIn("60", hit60)

    def test_meaningful_progress_resets_while_scratch_writes_and_reads_cannot_evade(self) -> None:
        breaker = _ToolLoopBreaker()

        # 29 varying bash calls + code edit on submission/predictor.py -> resets cleanly, 29 more ok!
        for i in range(1, 30):
            self.assertIsNone(breaker.observe(_bash_reply(f"python3 -c 'x={i}; print(x*x)'")))
        self.assertEqual(breaker.turns_since_progress, 29)
        self.assertIsNone(breaker.observe(_tool_reply(("edit", {"path": "submission/predictor.py"}))))
        self.assertEqual(breaker.turns_since_progress, 0)
        for i in range(30, 59):
            self.assertIsNone(breaker.observe(_bash_reply(f"python3 -c 'y={i}; print(y+1)'")))
        self.assertEqual(breaker.turns_since_progress, 29)
        self.assertIsNone(breaker.pending_hint)

        # Editing modules/ also resets cleanly
        self.assertIsNone(breaker.observe(_tool_reply(("write", {"file_path": "modules/seg_layout/impl.py"}))))
        self.assertEqual(breaker.turns_since_progress, 0)

        # Pure read-only inspection turns (50 reads, 0 bash) never increment or trip
        for i in range(50):
            self.assertIsNone(breaker.observe(_tool_reply(("read", {"path": f"file_{i}.py"}))))
        self.assertEqual(breaker.turns_since_progress, 0)
        self.assertIsNone(breaker.pending_hint)

        # Adversarial: interleaving read(), task_info(), write("tmp/scratch.py"), and [write("tmp/x.py"), bash]
        # MUST NOT reset turns_since_progress; the 60th shell turn STILL trips cleanly!
        for i in range(1, 60):
            if i % 5 == 0:
                self.assertIsNone(breaker.observe(_tool_reply(("read", {"path": "data/profile.md"}))))
            if i % 7 == 0:
                self.assertIsNone(breaker.observe(_tool_reply(("write", {"path": f"tmp/exp_{i}.py"}))))
            if i % 11 == 0:
                hit = breaker.observe(
                    _tool_reply(
                        ("write", {"path": f"tmp/inline_{i}.py"}),
                        ("bash", {"command": f"python3 tmp/inline_{i}.py --run {i}"}),
                    )
                )
            else:
                hit = breaker.observe(_bash_reply(f"python3 -c 'print({i})'"))
            self.assertIsNone(hit, f"unexpected abort at shell turn {i}: {hit}")
            if breaker.pending_hint is not None:
                breaker.consume_intervention()
        hit_final = breaker.observe(_bash_reply("python3 -c 'print(60)'"))
        self.assertIsNotNone(hit_final)
        self.assertIn("zero_progress_shell_loop", str(hit_final))

    def test_post_eval_and_evolver_sessions_get_generous_120_cap_and_reset_on_mcp_tools(self) -> None:
        # 1) Episode after calling evaluate_local -> cap upgrades to 120!
        br_ep = _ToolLoopBreaker()
        self.assertIsNone(br_ep.observe(_tool_reply(("mcp__ecogym__evaluate_local", {}))))
        for i in range(1, 120):
            hit = br_ep.observe(_bash_reply(f"python3 -c 'print(\"post_eval\", {i})'"))
            self.assertIsNone(hit, f"premature post-eval abort at turn {i}: {hit}")
            if i == 60:
                hint, kind = br_ep.consume_intervention()
                self.assertEqual(kind, "zero_progress_shell_warn")
                self.assertIn("120", str(hint))
            elif i == 90:
                hint, kind = br_ep.consume_intervention()
                self.assertEqual(kind, "zero_progress_shell_hard_warn")
                self.assertIn("120", str(hint))
        hit120 = br_ep.observe(_bash_reply("python3 -c 'print(\"post_eval\", 120)'"))
        self.assertIsNotNone(hit120)
        self.assertIn("zero_progress_shell_loop", str(hit120))
        self.assertIn("120", str(hit120))

        # 2) Evolver session auto-detected from request tool schema -> cap is 120 from turn 1,
        # and evolver MCP tools (check_candidate, screen_templates, scaffold_module, train_standalone_model,
        # probe_pretrained_model) + custom trainer .py edits reset streak!
        evolver_req = {
            "tools": [
                {"type": "function", "function": {"name": "bash"}},
                {"type": "function", "function": {"name": "mcp__ecogym__check_candidate"}},
                {"type": "function", "function": {"name": "mcp__ecogym__screen_templates"}},
                {"type": "function", "function": {"name": "mcp__ecogym__scaffold_module"}},
            ],
            "messages": [{"role": "user", "content": "evolve"}],
        }
        br_evo = _ToolLoopBreaker()
        for i in range(1, 70):
            self.assertIsNone(br_evo.observe(_bash_reply(f"ls -d item_{i}"), request=evolver_req))
        self.assertEqual(br_evo.turns_since_progress, 69)
        for tool_name in (
            "mcp__ecogym__check_candidate",
            "mcp__ecogym__screen_templates",
            "mcp__ecogym__scaffold_module",
            "mcp__ecogym__train_standalone_model",
            "mcp__ecogym__probe_pretrained_model",
        ):
            self.assertIsNone(br_evo.observe(_bash_reply(f"ls -d before_{tool_name}"), request=evolver_req))
            self.assertGreater(br_evo.turns_since_progress, 0)
            self.assertIsNone(br_evo.observe(_tool_reply((tool_name, {})), request=evolver_req))
            self.assertEqual(br_evo.turns_since_progress, 0)

        # Custom trainer edit in evolver resets counter too
        self.assertIsNone(br_evo.observe(_bash_reply("ls -d before_trainer"), request=evolver_req))
        self.assertEqual(br_evo.turns_since_progress, 1)
        self.assertIsNone(
            br_evo.observe(_tool_reply(("write", {"path": "train_custom_mlp.py"})), request=evolver_req)
        )
        self.assertEqual(br_evo.turns_since_progress, 0)

    def test_gateway_eval_callback_and_exogenous_outcome_classification_inv10(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evals = {"n": 0}
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "llm.jsonl",
                zero_progress_shell_warn_turns=3,
                zero_progress_shell_hard_warn_turns=5,
                zero_progress_shell_abort_turns=7,
                post_eval_shell_abort_turns=12,
            )
            try:
                gw.set_eval_progress_callback(lambda: evals["n"] > 0, session_kind="episode")
                # Simulate 6 varying bash turns with 0 evals -> not yet aborted; switch evals=1 -> cap becomes 12!
                for i in range(1, 7):
                    gw.record({
                        "path": "/deepseek/chat/completions",
                        "status": 200,
                        "reply": _bash_reply(f"python3 -c 'print({i})'"),
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                    })
                    self.assertFalse(gw.tool_loop_aborted)
                evals["n"] = 1
                # Turn 7 does NOT abort now because eval_progress_callback reports local_evaluations > 0!
                gw.record({
                    "path": "/deepseek/chat/completions",
                    "status": 200,
                    "reply": _bash_reply("python3 -c 'print(7)'"),
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                })
                self.assertFalse(gw.tool_loop_aborted)

                # Fresh zero-eval gateway trips at turn 7 and refuses subsequent calls
                gw2 = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "llm2.jsonl",
                    zero_progress_shell_warn_turns=3,
                    zero_progress_shell_hard_warn_turns=5,
                    zero_progress_shell_abort_turns=7,
                )
                try:
                    for i in range(1, 8):
                        gw2.record({
                            "path": "/deepseek/chat/completions",
                            "status": 200,
                            "reply": _bash_reply(f"python3 -c 'print({i})'"),
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                        })
                    self.assertTrue(gw2.tool_loop_aborted)
                    self.assertIn("zero_progress_shell_loop", gw2.tool_loop_reason)
                    self.assertIn("zero_progress_shell_loop", str(gw2.refusal()))
                    gw_dict = gw2.to_dict()
                    self.assertTrue(gw_dict["tool_loop_aborted"])
                    self.assertIn("zero_progress_shell_loop", gw_dict["tool_loop_reason"])

                    # INV-10 check: outcome.py classifies identically regardless of hidden score Y!
                    ep_rec = {
                        "status": "tool_loop_aborted",
                        "termination_reason": "tool_loop_aborted",
                        "tool_loop_aborted": gw2.tool_loop_aborted,
                        "tool_loop_reason": gw2.tool_loop_reason,
                        "local_evaluations": 0,
                        "submissions": 0,
                        "accepted_submissions": 0,
                    }
                    out_bad = classify_episode_outcome(ep_rec, scored={"start": True, "score": -0.50})
                    out_good = classify_episode_outcome(ep_rec, scored={"start": True, "score": +0.50})
                    self.assertEqual(out_bad, out_good)
                    self.assertTrue(out_bad.tool_loop_aborted)
                    self.assertFalse(out_bad.provider_starved)
                    self.assertEqual(out_bad.status, "tool_loop_aborted")
                    self.assertEqual(out_bad.invalid_reason, "tool_loop_aborted")
                finally:
                    gw2.close()
            finally:
                gw.close()


class TestV43QuadraticProbeModeBPythonCap(unittest.TestCase):
    """[P0/P1 · PF-3 part A] Mode B quadratic_probe Python-only fit cap & bounded wall clock."""

    def test_quadratic_probe_constants_preserve_mode_a_and_extend_mode_b(self) -> None:
        self.assertLessEqual(QUADRATIC_PROBE_WALL_CAP_SECONDS, 45.0)
        self.assertAlmostEqual(QUADRATIC_PROBE_PYTHON_FIT_CAP_SECONDS, 30.0)
        self.assertGreaterEqual(QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS, 90.0)

    @unittest.skipUnless(HAVE_SANDBOX, "requires sandbox runtime")
    def test_mode_b_fit_excludes_model_tool_seconds_from_fit_cap_while_enforcing_py_and_wall_caps(self) -> None:
        clear_quadratic_probe_cache()
        bench = synthetic_bench()
        stream, _ = stage_stream(bench, "calibration_uq")
        spec = predictor_spec(bench)

        class _DelayedTsfmBroker:
            def __init__(self, delay_s: float) -> None:
                self.delay_s = delay_s

            def handle_judge_call(self, method, payload, *, timeout, cancel=None, **kwargs):
                end = time.monotonic() + self.delay_s
                while time.monotonic() < end:
                    if cancel is not None and cancel.is_set():
                        break
                    time.sleep(0.05)
                sp = kwargs["spec"]
                fc = {t: [1.0 for _ in sp["horizons"]] for t in sp["targets"]}
                return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": False}

            def close_session(self, session_id: str) -> int:
                return 0

        # 1) Mode B predictor whose fit() spends ~0.05s Python + 2.4s GPU tool call (> fit_seconds=1.5s!):
        #    MUST SUCCEED because Python fit time < 1.5s and total wall < 90.0s Mode B cap!
        tsfm_prog_code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec, use_raw_history=True)\n"
            "    def forecast(self, history, future=None):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n"
        )
        ctx_ok = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=_DelayedTsfmBroker(2.4),
            tool_call_seconds=300.0,
        )
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            prog = Path(tmp) / "modeb_oof_fit"
            prog.mkdir()
            (prog / "predictor.py").write_text(tsfm_prog_code, encoding="utf-8")

            res = probe_quadratic_scaling(
                prog,
                stream,
                spec,
                RUNTIME,
                limits=Limits(fit_seconds=1.5, forecast_seconds=15.0, total_seconds=180.0),
                step=bench.frame.step,
                model_context=ctx_ok,
            )
            self.assertEqual(res["status"], "ok", res)
            self.assertFalse(res["is_quadratic"])
            self.assertAlmostEqual(res["wall_cap_seconds"], QUADRATIC_PROBE_MODE_B_WALL_CAP_SECONDS, places=1)
            self.assertGreaterEqual(res["model_tool_seconds"], 2.0)
            self.assertLess(res["fit_python_seconds"], 1.5)

            # 2) Pure-Python slow fit (2.5s sleep, 0 GPU calls) with fit_seconds=1.0 MUST STILL hit fit_timeout!
            slow_py_prog = Path(tmp) / "modeb_slow_python_fit"
            slow_py_prog.mkdir()
            (slow_py_prog / "predictor.py").write_text(
                "import time\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        time.sleep(2.5)\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            res_py_to = probe_quadratic_scaling(
                slow_py_prog,
                stream,
                spec,
                RUNTIME,
                limits=Limits(fit_seconds=1.0, forecast_seconds=15.0, total_seconds=180.0),
                step=bench.frame.step,
                model_context=ctx_ok,
            )
            self.assertEqual(res_py_to["status"], "skipped", res_py_to)
            self.assertEqual(res_py_to["short_status"], "fit_timeout")
            self.assertFalse(res_py_to.get("wall_deadline_exceeded", False))

            # 3) Runaway Mode B GPU call bounded cleanly by wall_deadline (never hangs!)
            ctx_hang = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                allowed_models=("chronos3_cov",),
                broker=_DelayedTsfmBroker(10.0),
                tool_call_seconds=300.0,
            )
            t0 = time.monotonic()
            res_wall = probe_quadratic_scaling(
                prog,
                stream,
                spec,
                RUNTIME,
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                step=bench.frame.step,
                model_context=ctx_hang,
                wall_deadline=t0 + 1.8,
            )
            self.assertLessEqual(time.monotonic() - t0, 3.5)
            self.assertEqual(res_wall["status"], "skipped")
            self.assertTrue(res_wall.get("wall_deadline_exceeded"))

            # 4) Mode A (model_context=None) keeps 45.0s wall cap unchanged
            fast_prog = Path(tmp) / "modea_fast"
            fast_prog.mkdir()
            (fast_prog / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
                encoding="utf-8",
            )
            res_modea = probe_quadratic_scaling(
                fast_prog,
                stream,
                spec,
                RUNTIME,
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                step=bench.frame.step,
                model_context=None,
            )
            self.assertEqual(res_modea["status"], "ok")
            self.assertAlmostEqual(res_modea["wall_cap_seconds"], QUADRATIC_PROBE_WALL_CAP_SECONDS, places=1)


class TestV43ModeBRatchetUpgradeGraceAndObservability(unittest.TestCase):
    """[P0/P1 · PF-3 part B] Mode B upgrade_ratchet_eval grace & ratchet_upgrade_outcome logging."""

    def _make_tools(
        self,
        root: Path,
        *,
        model_context: Any | None = None,
        grace_seconds: float = 90.0,
        limits: Limits | None = None,
        require_probes: bool = True,
    ) -> tuple[EpisodeTools, dict[str, Any]]:
        bench = synthetic_bench()
        # Attach a dummy declared probe so require_probes path activates
        bench.task = dc_replace(
            bench.task,
            probes=({"name": "p1", "column": "u", "target": "y", "expected_sign": 1},),
        )
        prog_dir = root / "evals" / "001" / "program"
        prog_dir.mkdir(parents=True, exist_ok=True)
        (prog_dir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
        cand_ev, start_ev = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.35, cand_err_scale=0.25)
        start_info = {
            "n": None,
            "digest": "start-dig",
            "program": str(prog_dir),
            "start": True,
            "healthy": True,
            "local": {"status": "ok", "score": start_ev.score(), "coverage": 1.0, "errors": []},
            "report": {"status": "ok", "score": start_ev.score(), "coverage": 1.0, "origins": 100, "errors": []},
            "evaluation": start_ev,
            "probes": {
                "passed": 1,
                "failed": 0,
                "skipped": 0,
                "evaluated": 1,
                "total": 1,
                "pass_rate": 1.0,
                "all_passed": True,
                "status": "ok",
                "sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
            },
        }
        tools = EpisodeTools(
            bench=bench,
            root=root,
            runtime=_dummy_runtime(root),
            limits=limits or Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
            deadline=time.time() + 60.0,
            usage=lambda: {},
            event=lambda _k, _b: None,
            start=start_info,
            programs=root,
            require_probes=require_probes,
            grace_seconds=grace_seconds,
            model_context=model_context,
        )
        cand = {
            "n": 1,
            "digest": "cand-fast-1",
            "program": str(prog_dir),
            "auto_ratchet": True,
            "local": {"status": "ok", "score": cand_ev.score(), "coverage": 1.0, "fit_seconds": 120.0, "errors": []},
            "local_selection": {"passed": True, "reason": "passed", "delta": 0.1, "unique_evaluations": 1},
            "probes": {
                "passed": 1,
                "failed": 0,
                "skipped": 0,
                "evaluated": 1,
                "total": 1,
                "pass_rate": 1.0,
                "all_passed": True,
                "status": "ok",
                "sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
            },
            "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
            "probe_tier": "fast_eval",
        }
        return tools, cand

    def test_upgrade_ratchet_eval_grants_mode_b_grace_and_records_structured_outcomes(self) -> None:
        self.assertGreaterEqual(MODE_B_RATCHET_UPGRADE_GRACE_SECONDS, 180.0)
        mode_b_ctx = ModelToolsContext(
            config=ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=True),
            allowed_models=("chronos3_cov",),
        )
        ok_n24_probes = {
            "passed": 1,
            "failed": 0,
            "skipped": 0,
            "evaluated": 1,
            "total": 1,
            "pass_rate": 1.0,
            "all_passed": True,
            "status": "ok",
            "sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        }
        timeout_n24_probes = {
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "evaluated": 1,
            "total": 1,
            "pass_rate": 0.0,
            "all_passed": False,
            "status": "error",
            "error": "probe_run_timeout",
            "sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        }
        failed_n24_probes = {
            "passed": 0,
            "failed": 1,
            "skipped": 0,
            "evaluated": 1,
            "total": 1,
            "pass_rate": 0.0,
            "all_passed": False,
            "status": "ok",
            "sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Mode B with default grace=90.0 -> upgrades grace to 180.0 and records "upgraded"
            tools_b, cand_b = self._make_tools(root / "b_ok", model_context=mode_b_ctx, grace_seconds=90.0)
            seen_caps_b: list[float | None] = []

            def _fake_probes_ok(*_a, **kw):
                seen_caps_b.append(kw.get("max_total_seconds"))
                return dict(ok_n24_probes)

            with mock.patch.object(tools_b, "_run_local_probes", side_effect=_fake_probes_ok):
                upgraded = tools_b.upgrade_ratchet_eval(cand_b)
            self.assertIsNotNone(upgraded)
            assert upgraded is not None
            self.assertEqual(seen_caps_b, [MODE_B_RATCHET_UPGRADE_GRACE_SECONDS])
            self.assertEqual(upgraded["probe_tier"], "submit_full")
            self.assertEqual(upgraded["probe_sample_size"], LOCAL_SUBMIT_PROBE_SAMPLE_SIZE)
            self.assertEqual(tools_b.last_ratchet_upgrade_outcome, "upgraded")

            # 2) Mode B bounded cleanly by limits.total_seconds (e.g. 120s) when smaller than 180s
            tools_b_tight, cand_bt = self._make_tools(
                root / "b_tight",
                model_context=mode_b_ctx,
                grace_seconds=90.0,
                limits=Limits(fit_seconds=60.0, forecast_seconds=30.0, total_seconds=120.0),
            )
            seen_caps_tight: list[float | None] = []
            def _fake_probes_tight(*_a: Any, **kw: Any) -> dict[str, Any]:
                seen_caps_tight.append(kw.get("max_total_seconds"))
                return dict(ok_n24_probes)

            with mock.patch.object(tools_b_tight, "_run_local_probes", side_effect=_fake_probes_tight):
                self.assertIsNotNone(tools_b_tight.upgrade_ratchet_eval(cand_bt))
            self.assertEqual(seen_caps_tight, [120.0])

            # 3) Mode A stays at max(60.0, grace_seconds=90.0) = 90.0
            tools_a, cand_a = self._make_tools(root / "a_ok", model_context=None, grace_seconds=90.0)
            seen_caps_a: list[float | None] = []

            def _fake_probes_a(*_a: Any, **kw: Any) -> dict[str, Any]:
                seen_caps_a.append(kw.get("max_total_seconds"))
                return dict(ok_n24_probes)

            with mock.patch.object(tools_a, "_run_local_probes", side_effect=_fake_probes_a):
                self.assertIsNotNone(tools_a.upgrade_ratchet_eval(cand_a))
            self.assertEqual(seen_caps_a, [90.0])
            self.assertEqual(tools_a.last_ratchet_upgrade_outcome, "upgraded")

            # 4) Timeout during n=24 upgrade -> fail-closed None + "timeout_reverted"
            tools_to, cand_to = self._make_tools(root / "b_to", model_context=mode_b_ctx)
            with mock.patch.object(tools_to, "_run_local_probes", return_value=dict(timeout_n24_probes)):
                self.assertIsNone(tools_to.upgrade_ratchet_eval(cand_to))
            self.assertEqual(tools_to.last_ratchet_upgrade_outcome, "timeout_reverted")

            # 5) Genuine n=24 probe failure -> fail-closed None + "probe_failed_reverted"
            tools_pf, cand_pf = self._make_tools(root / "b_pf", model_context=mode_b_ctx)
            with mock.patch.object(tools_pf, "_run_local_probes", return_value=dict(failed_n24_probes)):
                self.assertIsNone(tools_pf.upgrade_ratchet_eval(cand_pf))
            self.assertEqual(tools_pf.last_ratchet_upgrade_outcome, "probe_failed_reverted")

            # 6) Already submit_full (n=24) -> "skipped" (no redundant probe re-run)
            tools_sk, cand_sk = self._make_tools(root / "b_sk", model_context=mode_b_ctx)
            cand_full = {
                **cand_sk,
                "probe_tier": "submit_full",
                "probe_sample_size": LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
                "probes": dict(ok_n24_probes),
            }
            with mock.patch.object(tools_sk, "_run_local_probes") as spy_run:
                res_sk = tools_sk.upgrade_ratchet_eval(cand_full)
            self.assertIs(res_sk, cand_full)
            spy_run.assert_not_called()
            self.assertEqual(tools_sk.last_ratchet_upgrade_outcome, "skipped")

    def test_runner_surfaces_ratchet_upgrade_outcome_and_tool_loop_reason_on_episode_finished(self) -> None:
        bench = synthetic_bench()
        mode_b_ctx = ModelToolsContext(
            config=ModelToolsConfig(model_tools_enabled=True, model_pretrained_enabled=True),
            allowed_models=("chronos3_cov",),
            broker=SimpleNamespace(
                register_http_session=lambda **_kw: {"url": "http://127.0.0.1:1", "token": "t"},
                release_http_session=lambda *_a, **_kw: None,
                close_session=lambda *_a, **_kw: 0,
            ),
        )

        def _run_mocked_episode(
            *,
            mode_b: bool,
            session_status: str,
            term_reason: str,
            tool_loop_aborted: bool = False,
            tool_loop_reason: str = "",
            upgrade_behavior: str = "upgraded",
        ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                ledger_path = tmp_path / "ledger.sqlite3"
                traj_dir = tmp_path / "traj"
                traj_dir.mkdir(parents=True, exist_ok=True)
                rt = _dummy_runtime(tmp_path)
                cand_ev, start_ev = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.35, cand_err_scale=0.25)
                scored_ev, _ = _make_eval_pair(bench, "model_selection", start_err_scale=0.35, cand_err_scale=0.25)
                scored_rep = {
                    "stage": "model_selection",
                    "judge_protocol": "causal_stream/3" if mode_b else "causal_stream/2",
                    "status": "ok",
                    "origins": int(scored_ev.stage.size),
                    "score": float(scored_ev.score()),
                    "interval": [0.1, 0.3],
                    "coverage": 1.0,
                    "cells": scored_ev.cells(),
                    "fit_seconds": 1.0,
                    "seconds": 2.0,
                    "errors": [],
                }
                seen_upgrade_calls: list[dict[str, Any]] = []

                def _fake_starting(b, root, runtime, limits, **kw):
                    pdir = Path(kw["programs"]) / "submissions" / "start" / "program"
                    pdir.mkdir(parents=True, exist_ok=True)
                    (pdir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
                    return {
                        "n": None,
                        "digest": "start-dig",
                        "program": str(pdir),
                        "start": True,
                        "healthy": True,
                        "local": {"status": "ok", "score": start_ev.score(), "coverage": 1.0, "errors": []},
                        "report": {
                            "status": "ok",
                            "score": start_ev.score(),
                            "coverage": 1.0,
                            "origins": 100,
                            "errors": [],
                        },
                        "evaluation": start_ev,
                    }

                def _fake_upgrade(self_t, cand, *, cancel=None, grace_seconds=None):
                    seen_upgrade_calls.append({"grace_seconds": grace_seconds, "digest": cand.get("digest")})
                    if upgrade_behavior == "upgraded":
                        self_t.last_ratchet_upgrade_outcome = "upgraded"
                        return {**cand, "probe_tier": "submit_full", "probe_sample_size": 24}
                    if upgrade_behavior == "timeout_reverted":
                        self_t.last_ratchet_upgrade_outcome = "timeout_reverted"
                        return None
                    if upgrade_behavior == "probe_failed_reverted":
                        self_t.last_ratchet_upgrade_outcome = "probe_failed_reverted"
                        return None
                    self_t.last_ratchet_upgrade_outcome = "skipped"
                    return cand

                def _fake_run_agent(*, root, gateway, on_start, on_close, programs, **_kw):
                    on_start({"dsh": "0.2.2", "profile": "p"})
                    # Seed a passing fast_eval ratchet in programs when simulating timeout ratchet
                    if session_status == "timeout":
                        pdir = programs / "evals" / "001" / "program"
                        pdir.mkdir(parents=True, exist_ok=True)
                        (pdir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
                        fast_cand = {
                            "n": 1,
                            "digest": "fast-ratchet-1",
                            "program": str(pdir),
                            "auto_ratchet": True,
                            "local": {"status": "ok", "score": cand_ev.score(), "coverage": 1.0, "errors": []},
                            "local_selection": {"passed": True, "reason": "passed", "delta": 0.1},
                            "probe_tier": "fast_eval",
                            "probe_sample_size": 10,
                        }
                        # Inject directly onto the live tools instance via closure inspection in patch below
                        _injected_fast_cand[0] = fast_cand
                    if tool_loop_aborted:
                        gateway.tool_loop_aborted = True
                        gateway.tool_loop_reason = tool_loop_reason
                    on_close()
                    return Session(
                        status=session_status,
                        exit_code=0 if session_status == "finished" else 1,
                        killed=(session_status == "timeout"),
                        seconds=10.0,
                        tokens=1000,
                        metered_tokens=1000,
                        llm_calls=5,
                        answered_calls=5,
                        failed_calls=0,
                        refused_calls=1 if (session_status == "timeout" or tool_loop_aborted) else 0,
                        final_text="done",
                        trajectory={"dir": str(traj_dir), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                        upstream_error="",
                        continuations=0,
                        tool_loop_aborted=tool_loop_aborted,
                        tool_loop_reason=tool_loop_reason,
                        termination_reason=term_reason,
                    )

                _injected_fast_cand: list[dict[str, Any] | None] = [None]
                orig_best_passing = EpisodeTools.best_passing_eval

                def _patched_best_passing(self_t):
                    if _injected_fast_cand[0] is not None:
                        return dict(_injected_fast_cand[0])
                    return orig_best_passing(self_t)

                fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw.jsonl")
                try:
                    with (
                        mock.patch.object(runner_mod, "discover_runtime", return_value=rt),
                        mock.patch.object(runner_mod, "ecogym_home", return_value=tmp_path),
                        mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                        mock.patch.object(runner_mod, "starting_program", side_effect=_fake_starting),
                        mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                        mock.patch.object(runner_mod, "judge_steady", return_value=(scored_rep, scored_ev)),
                        mock.patch.object(
                            runner_mod,
                            "_prepare_episode_model_context",
                            return_value=(mode_b_ctx if mode_b else None),
                        ),
                        mock.patch.object(EpisodeTools, "best_passing_eval", _patched_best_passing),
                        mock.patch.object(EpisodeTools, "upgrade_ratchet_eval", _fake_upgrade),
                        mock.patch.object(EpisodeTools, "evaluate_ratchet_snapshot", return_value=None),
                    ):
                        cfg = EpisodeConfig(
                            task=bench.task.id,
                            harness="seed",
                            minutes=5.0,
                            tokens=100_000,
                            require_probes=True,
                            model_tools_enabled=mode_b,
                        )
                        res = run_episode(cfg, ledger_path, bench=bench, model_context=(mode_b_ctx if mode_b else None))
                    with Ledger(ledger_path) as ledger:
                        fin_events = [ev.body for ev in ledger.events() if ev.kind == "episode_finished"]
                    return res, fin_events, seen_upgrade_calls
                finally:
                    fake_gw.close()

        # Case 1: Mode B timeout with upgraded ratchet -> receives >= 180s grace and logs "upgraded"
        _res1, fins1, calls1 = _run_mocked_episode(
            mode_b=True, session_status="timeout", term_reason="wall_timeout", upgrade_behavior="upgraded"
        )
        self.assertEqual(len(calls1), 1)
        self.assertGreaterEqual(float(calls1[0]["grace_seconds"]), MODE_B_RATCHET_UPGRADE_GRACE_SECONDS)
        self.assertLessEqual(float(calls1[0]["grace_seconds"]), LOCAL_PROBE_MAX_TOTAL_SECONDS)
        self.assertEqual(fins1[-1]["ratchet_upgrade_outcome"], "upgraded")
        self.assertEqual(fins1[-1]["stats"]["ratchet_upgrade_outcome"], "upgraded")
        self.assertFalse(fins1[-1]["scored_start"])

        # Case 2: Mode B timeout where upgrade timed out -> reverts to start AND logs "timeout_reverted"
        _res2, fins2, _calls2 = _run_mocked_episode(
            mode_b=True, session_status="timeout", term_reason="wall_timeout", upgrade_behavior="timeout_reverted"
        )
        self.assertEqual(fins2[-1]["ratchet_upgrade_outcome"], "timeout_reverted")
        self.assertEqual(fins2[-1]["stats"]["ratchet_upgrade_outcome"], "timeout_reverted")
        self.assertTrue(fins2[-1]["scored_start"])

        # Case 3: Mode B timeout where n=24 probe failed -> reverts to start AND logs "probe_failed_reverted"
        _res3, fins3, _calls3 = _run_mocked_episode(
            mode_b=True, session_status="timeout", term_reason="wall_timeout", upgrade_behavior="probe_failed_reverted"
        )
        self.assertEqual(fins3[-1]["ratchet_upgrade_outcome"], "probe_failed_reverted")
        self.assertEqual(fins3[-1]["stats"]["ratchet_upgrade_outcome"], "probe_failed_reverted")
        self.assertTrue(fins3[-1]["scored_start"])

        # Case 4: Zero-progress shell loop abort -> surfaces tool_loop_aborted=True + reason + "skipped"
        _res4, fins4, calls4 = _run_mocked_episode(
            mode_b=False,
            session_status="tool_loop_aborted",
            term_reason="tool_loop_aborted",
            tool_loop_aborted=True,
            tool_loop_reason="zero_progress_shell_loop (60 consecutive shell-only turns; cap=60)",
        )
        self.assertEqual(calls4, [])
        self.assertTrue(fins4[-1]["tool_loop_aborted"])
        self.assertIn("zero_progress_shell_loop", fins4[-1]["tool_loop_reason"])
        self.assertIn("zero_progress_shell_loop", fins4[-1]["stats"]["tool_loop_reason"])
        self.assertEqual(fins4[-1]["ratchet_upgrade_outcome"], "skipped")


class TestV43ErrorEliminationTieBreak(unittest.TestCase):
    """[P1 · RC-G] Local selection error-elimination tie-break for delta=0 runtime crash fixes."""

    def test_strong_start_delta_zero_crash_fix_passes_when_start_errors_positive_and_fails_when_zero(self) -> None:
        bench = synthetic_bench()
        # Strong start (skill ~ 0.75 > STRONG_TEMPLATE_STRICT_PRE_FLOOR=0.20) with identical candidate (delta == 0.0)
        cand_uq, start_uq = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.25, cand_err_scale=0.25)
        cand_pre, start_pre = _make_eval_pair(bench, "calibration_pre", start_err_scale=0.25, cand_err_scale=0.25)
        good_probes = {
            "passed": 4,
            "failed": 0,
            "skipped": 0,
            "evaluated": 4,
            "total": 4,
            "pass_rate": 1.0,
            "all_passed": True,
            "status": "ok",
            "active_control_passed": 3,
            "active_control_total": 3,
            "active_control_pass_rate": 1.0,
            "invariance_passed": 1,
            "invariance_total": 1,
            "invariance_pass_rate": 1.0,
        }

        # 1) start_errors=3 -> candidate_errors=0, delta=0.0, full coverage, vr=0, non-degrading probes -> PASS!
        res_fix = walk_forward_selection(
            cand_uq,
            start_uq,
            candidate_pre=cand_pre,
            start_pre=start_pre,
            pre_available=True,
            unique_evals=1,
            candidate_probes=good_probes,
            start_probes=good_probes,
            require_probes=True,
            candidate_errors=0,
            start_errors=3,
            candidate_coverage=1.0,
            candidate_violation_rate=0.0,
            start_violation_rate=0.0,
        )
        self.assertTrue(res_fix["passed"], res_fix)
        self.assertEqual(res_fix["reason"], "error_elimination_tiebreak")
        self.assertTrue(res_fix.get("error_elimination_tiebreak"))
        self.assertEqual(res_fix["start_errors"], 3)
        self.assertEqual(res_fix["candidate_errors"], 0)

        # 2) Strict partial error reduction (3 -> 1) with tiny -5e-5 >= -1e-4 jitter also passes!
        cand_uq_jit, _ = _make_eval_pair(
            bench, "calibration_uq", start_err_scale=0.25, cand_err_scale=0.25004
        )
        cand_pre_jit, _ = _make_eval_pair(
            bench, "calibration_pre", start_err_scale=0.25, cand_err_scale=0.25004
        )
        self.assertGreaterEqual(cand_uq_jit.score() - start_uq.score(), -ERROR_ELIMINATION_SCORE_TOL)
        res_partial = walk_forward_selection(
            cand_uq_jit,
            start_uq,
            candidate_pre=cand_pre_jit,
            start_pre=start_pre,
            pre_available=True,
            candidate_probes=good_probes,
            start_probes=good_probes,
            require_probes=True,
            candidate_errors=1,
            start_errors=3,
            candidate_coverage=1.0,
            candidate_violation_rate=0.0,
            start_violation_rate=0.01,
        )
        self.assertTrue(res_partial["passed"], res_partial)
        self.assertEqual(res_partial["reason"], "error_elimination_tiebreak")

        # 3) CRITICAL ANTI-NOISE CHECK: start_errors == 0 NEVER weakens the 0.003 threshold!
        res_zero_err = walk_forward_selection(
            cand_uq,
            start_uq,
            candidate_pre=cand_pre,
            start_pre=start_pre,
            pre_available=True,
            candidate_probes=good_probes,
            start_probes=good_probes,
            require_probes=True,
            candidate_errors=0,
            start_errors=0,
            candidate_coverage=1.0,
            candidate_violation_rate=0.0,
            start_violation_rate=0.0,
        )
        self.assertFalse(res_zero_err["passed"], res_zero_err)
        self.assertNotEqual(res_zero_err["reason"], "error_elimination_tiebreak")

        # Sub-0.003 positive noise (+0.0015 < 0.003) with start_errors == 0 STILL rejected!
        cand_noise_uq, _ = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.25, cand_err_scale=0.2485)
        cand_noise_pre, _ = _make_eval_pair(bench, "calibration_pre", start_err_scale=0.25, cand_err_scale=0.2485)
        self.assertLess(cand_noise_uq.score() - start_uq.score(), 0.003)
        res_noise = walk_forward_selection(
            cand_noise_uq,
            start_uq,
            candidate_pre=cand_noise_pre,
            start_pre=start_pre,
            pre_available=True,
            candidate_errors=0,
            start_errors=0,
            candidate_coverage=1.0,
        )
        self.assertFalse(res_noise["passed"], res_noise)

    def test_error_elimination_tiebreak_rejects_unsafe_regressions(self) -> None:
        bench = synthetic_bench()
        cand_uq, start_uq = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.25, cand_err_scale=0.25)
        cand_pre, start_pre = _make_eval_pair(bench, "calibration_pre", start_err_scale=0.25, cand_err_scale=0.25)
        good_probes = {
            "passed": 4,
            "failed": 0,
            "skipped": 0,
            "evaluated": 4,
            "total": 4,
            "pass_rate": 1.0,
            "all_passed": True,
            "status": "ok",
            "active_control_passed": 3,
            "active_control_total": 3,
            "active_control_pass_rate": 1.0,
        }
        slightly_worse_probes = {
            "passed": 3,
            "failed": 1,
            "skipped": 0,
            "evaluated": 4,
            "total": 4,
            "pass_rate": 0.90,  # drop=0.10 <= normal 0.15 cap, but degrades probes -> MUST reject tie-break!
            "all_passed": False,
            "status": "ok",
            "active_control_passed": 2,
            "active_control_total": 3,
            "active_control_pass_rate": 0.6667,
        }

        # 1) Same error count (no strict reduction) -> REJECT
        res_same = walk_forward_selection(
            cand_uq, start_uq, candidate_pre=cand_pre, start_pre=start_pre, pre_available=True,
            candidate_errors=2, start_errors=2, candidate_coverage=1.0,
        )
        self.assertFalse(res_same["passed"])

        # 2) Score degraded below -1e-4 (delta ~ -0.002) -> REJECT
        cand_worse_uq, _ = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.25, cand_err_scale=0.253)
        cand_worse_pre, _ = _make_eval_pair(bench, "calibration_pre", start_err_scale=0.25, cand_err_scale=0.253)
        self.assertLess(cand_worse_uq.score() - start_uq.score(), -ERROR_ELIMINATION_SCORE_TOL)
        res_score = walk_forward_selection(
            cand_worse_uq, start_uq, candidate_pre=cand_worse_pre, start_pre=start_pre, pre_available=True,
            candidate_errors=0, start_errors=3, candidate_coverage=1.0,
        )
        self.assertFalse(res_score["passed"])

        # 3) Coverage < 1.0 -> REJECT
        res_cov = walk_forward_selection(
            cand_uq, start_uq, candidate_pre=cand_pre, start_pre=start_pre, pre_available=True,
            candidate_errors=0, start_errors=3, candidate_coverage=0.98,
        )
        self.assertFalse(res_cov["passed"])

        # 4) Violation rate worsened vs start (0.0 -> 0.01) -> REJECT
        res_vr_inc = walk_forward_selection(
            cand_uq, start_uq, candidate_pre=cand_pre, start_pre=start_pre, pre_available=True,
            candidate_errors=0, start_errors=3, candidate_coverage=1.0,
            candidate_violation_rate=0.01, start_violation_rate=0.0,
        )
        self.assertFalse(res_vr_inc["passed"])

        # 5) Violation rate above gate (0.06 > 0.05 even though <= start 0.08) -> REJECT
        res_vr_gate = walk_forward_selection(
            cand_uq, start_uq, candidate_pre=cand_pre, start_pre=start_pre, pre_available=True,
            candidate_errors=0, start_errors=3, candidate_coverage=1.0,
            candidate_violation_rate=0.06, start_violation_rate=0.08,
            max_violation_rate=ERROR_ELIMINATION_MAX_VIOLATION_RATE,
        )
        self.assertFalse(res_vr_gate["passed"])

        # 6) Degrading local probes -> REJECT inside walk_forward_selection AND apply_probe_non_regression_guard
        res_probe_deg = walk_forward_selection(
            cand_uq, start_uq, candidate_pre=cand_pre, start_pre=start_pre, pre_available=True,
            candidate_probes=slightly_worse_probes, start_probes=good_probes, require_probes=False,
            candidate_errors=0, start_errors=3, candidate_coverage=1.0,
        )
        self.assertFalse(res_probe_deg["passed"])

        # Even if probes are checked post-hoc via apply_probe_non_regression_guard, degradation is blocked!
        guarded, _warn = apply_probe_non_regression_guard(
            {"passed": True, "reason": "error_elimination_tiebreak", "error_elimination_tiebreak": True},
            slightly_worse_probes,
            good_probes,
            require_probes=False,
        )
        self.assertFalse(guarded["passed"])
        self.assertEqual(guarded["reason"], "probe_regression_error_tiebreak")

    def test_episode_tools_selection_end_to_end_error_elimination_and_pre_fold_guard(self) -> None:
        bench = synthetic_bench()
        cand_uq, start_uq = _make_eval_pair(bench, "calibration_uq", start_err_scale=0.25, cand_err_scale=0.25)
        cand_pre, start_pre = _make_eval_pair(bench, "calibration_pre", start_err_scale=0.25, cand_err_scale=0.25)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "prog"
            pdir.mkdir()
            (pdir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")

            def _make_ep_tools(start_errs: list[str]) -> EpisodeTools:
                start_info = {
                    "n": None,
                    "digest": "start-dig",
                    "program": str(pdir),
                    "start": True,
                    "healthy": True,
                    "local": {"status": "ok", "score": start_uq.score(), "coverage": 1.0, "errors": list(start_errs)},
                    "report": {
                        "status": "ok",
                        "score": start_uq.score(),
                        "coverage": 1.0,
                        "origins": int(start_uq.stage.size),
                        "errors": list(start_errs),
                    },
                    "evaluation": start_uq,
                    "pre_evaluation": start_pre,
                    "pre_errors": 0,
                }
                return EpisodeTools(
                    bench=bench,
                    root=root,
                    runtime=_dummy_runtime(root),
                    limits=Limits(),
                    deadline=time.time() + 600.0,
                    usage=lambda: {},
                    event=lambda _k, _b: None,
                    start=start_info,
                    programs=root,
                )

            cand_report_clean = {
                "status": "ok",
                "score": cand_uq.score(),
                "coverage": 1.0,
                "origins": int(cand_uq.stage.size),
                "errors": [],
            }
            cand_summary_clean = {"status": "ok", "score": cand_uq.score(), "coverage": 1.0, "errors": []}
            pre_report_clean = {
                "status": "ok",
                "score": cand_pre.score(),
                "coverage": 1.0,
                "origins": int(cand_pre.stage.size),
                "errors": [],
            }

            # 1) Start had latent broadcast crash -> clean candidate accepted via error_elimination_tiebreak!
            tools_err = _make_ep_tools(["ValueError: operands could not be broadcast together with shapes (32,) (33,)"])
            with mock.patch.object(tools_err, "_judge_stage", return_value=(pre_report_clean, cand_pre, False)):
                accepted, sel = tools_err._selection(
                    cand_report_clean, cand_uq, cand_summary_clean, program=pdir, digest="cand-clean", unique_evals=1
                )
            self.assertTrue(accepted)
            self.assertTrue(sel["passed"], sel)
            self.assertEqual(sel["reason"], "error_elimination_tiebreak")
            self.assertTrue(sel.get("error_elimination_tiebreak"))

            # 2) If candidate fixes UQ error but INTRODUCES a new pre-fold error -> REJECT!
            pre_report_broken = {**pre_report_clean, "errors": ["ValueError: new crash in pre_fold"]}
            with mock.patch.object(tools_err, "_judge_stage", return_value=(pre_report_broken, cand_pre, False)):
                _acc2, sel2 = tools_err._selection(
                    cand_report_clean, cand_uq, cand_summary_clean, program=pdir, digest="cand-pre-err", unique_evals=1
                )
            self.assertFalse(sel2["passed"], sel2)

            # 3) Start had 0 errors -> identical delta=0 candidate REJECTED (anti-noise 0.003 intact)!
            tools_clean = _make_ep_tools([])
            with mock.patch.object(tools_clean, "_judge_stage", return_value=(pre_report_clean, cand_pre, False)):
                _acc3, sel3 = tools_clean._selection(
                    cand_report_clean, cand_uq, cand_summary_clean, program=pdir, digest="cand-noop", unique_evals=1
                )
            self.assertFalse(sel3["passed"], sel3)
            self.assertNotEqual(sel3["reason"], "error_elimination_tiebreak")


if __name__ == "__main__":
    unittest.main()
