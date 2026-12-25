"""Regression tests for time budget defaults, stall compensation, wrap-up grace, and workspace auto-ratchet."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.cli import _limits_from_args, _timeouts_from_args, build_parser
from ecogym.episodes.agent import AgentSpec, dsh_patch, dsh_version
from ecogym.episodes.gateway import Gateway, GatewayTimeouts
from ecogym.episodes.judge import Limits
from ecogym.episodes.runner import (
    EpisodeConfig,
    _episode_prompt,
    _follow_up,
    _provider_starved,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import BEST_LOCAL_SELECTION, EpisodeTools
from ecogym.evolution.discovery import DiscoveryStop
from ecogym.evolution.evolver import EvolverSettings, EvolverTools, evolver_follow_up
from ecogym.evolution.loop import EvolveConfig
from ecogym.harness import seed
from ecogym.kernel import clock
from ecogym.service import Service

from .helpers import synthetic_bench


class GenerousDefaultsTests(unittest.TestCase):
    def test_evolve_episode_evolver_and_cli_defaults_are_generous_and_aligned(self):
        cfg = EvolveConfig(suite="demo")
        self.assertEqual(cfg.minutes, 45.0)
        self.assertEqual(cfg.tokens, 5_000_000)
        self.assertEqual(cfg.evolver_minutes, 60.0)
        self.assertEqual(cfg.evolver_tokens, 6_000_000)
        self.assertEqual(cfg.limits, Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0))
        self.assertEqual(
            cfg.timeouts,
            GatewayTimeouts(
                connect_timeout=30.0, upstream_timeout=180.0, stream_timeout=180.0,
                call_timeout=300.0, stream_call_timeout=1200.0,
                wrap_up_grace=180.0, stall_compensation_seconds=900.0,
            ),
        )
        # V31 Pillar 5: Under MIN_STAGE_MINUTES=20.0, default 60 evolver minutes enables 2-stage and 3-stage relay;
        # 35.0 minutes collapses to 1 stage, and 50.0 minutes gives 2 stages for relay_stages=3.
        self.assertEqual(EvolveConfig(suite="demo", relay_stages=2).stages, 2)
        self.assertEqual(EvolveConfig(suite="demo", relay_stages=3).stages, 3)
        self.assertEqual(EvolveConfig(suite="demo", relay_stages=2, evolver_minutes=35.0).stages, 1)
        self.assertEqual(EvolveConfig(suite="demo", relay_stages=3, evolver_minutes=50.0).stages, 2)

        ep_cfg = EpisodeConfig(task="demo")
        self.assertEqual(ep_cfg.minutes, 45.0)
        self.assertEqual(ep_cfg.tokens, 5_000_000)
        self.assertEqual(ep_cfg.timeouts.stream_timeout, 180.0)

        ev_cfg = EvolverSettings()
        self.assertEqual(ev_cfg.minutes, 60.0)
        self.assertEqual(ev_cfg.tokens, 6_000_000)
        self.assertEqual(ev_cfg.timeouts.upstream_timeout, 180.0)

        parser = build_parser()
        args = parser.parse_args(["evolve", "run", "--suite", "demo"])
        self.assertEqual(args.minutes, 45.0)
        self.assertEqual(args.tokens, 5_000_000)
        self.assertEqual(args.evolver_minutes, 60.0)
        self.assertEqual(args.evolver_tokens, 6_000_000)
        self.assertEqual(args.stream_timeout, 180.0)
        self.assertEqual(args.upstream_timeout, 180.0)
        self.assertEqual(args.fit_seconds, 600.0)
        self.assertEqual(args.total_seconds, 1800.0)

        ep_args = parser.parse_args(["episode", "run", "demo"])
        self.assertEqual(ep_args.minutes, 45.0)
        self.assertEqual(ep_args.tokens, 5_000_000)
        self.assertEqual(ep_args.stream_timeout, 180.0)
        self.assertEqual(ep_args.fit_seconds, 600.0)

    def test_configurable_timeout_and_limit_controls_cli_service_gateway_and_legacy_roundtrip(self):
        parser = build_parser()
        custom = parser.parse_args([
            "evolve", "run", "--suite", "demo",
            "--fit-seconds", "900", "--forecast-seconds", "120", "--total-seconds", "2400",
            "--connect-timeout", "45", "--upstream-timeout", "240", "--stream-timeout", "300",
            "--call-timeout", "420", "--stream-call-timeout", "1800",
            "--wrap-up-grace", "240", "--stall-compensation-seconds", "2400",
        ])
        lim = _limits_from_args(custom)
        to = _timeouts_from_args(custom)
        self.assertEqual((lim.fit_seconds, lim.forecast_seconds, lim.total_seconds), (900.0, 120.0, 2400.0))
        self.assertEqual(
            (to.connect_timeout, to.upstream_timeout, to.stream_timeout, to.call_timeout,
             to.stream_call_timeout, to.wrap_up_grace, to.stall_compensation_seconds),
            (45.0, 240.0, 300.0, 420.0, 1800.0, 240.0, 2400.0),
        )

        # Validation rejects invalid timeouts / limits
        with self.assertRaises(ValueError):
            GatewayTimeouts(stream_timeout=0.0)
        with self.assertRaises(ValueError):
            GatewayTimeouts(wrap_up_grace=-1.0)
        with self.assertRaises(ValueError):
            Limits(fit_seconds=0.0)

        # Round-trip & backward compatibility for legacy ledger configs without timeouts
        cfg = EvolveConfig(suite="demo", limits=lim, timeouts=to)
        rt = EvolveConfig.from_dict(cfg.to_dict())
        self.assertEqual(rt.limits, lim)
        self.assertEqual(rt.timeouts, to)
        legacy = EvolveConfig.from_dict({"suite": "demo", "minutes": 10.0, "evolver_minutes": 20.0})
        self.assertEqual(legacy.timeouts, GatewayTimeouts())
        self.assertEqual(legacy.limits, Limits())

        # GatewayTimeouts.apply + dsh_patch dynamic toolCallTimeoutMs & searchTimeoutMs
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "llm.jsonl", deadline=10_000.0).start()
            try:
                to.apply(gw, base_budget=1800.0)
                self.assertEqual(gw.stream_timeout, 300.0)
                self.assertEqual(gw.upstream_timeout, 240.0)
                self.assertEqual(gw.connect_timeout, 45.0)
                self.assertEqual(gw.call_timeout, 420.0)
                self.assertEqual(gw.stream_call_timeout, 1800.0)
                self.assertEqual(gw.grace_seconds, 240.0)
                self.assertEqual(gw.stall_compensation_cap, 900.0)  # min(2400, 0.5 * 1800)

                fake_mcp = SimpleNamespace(port=12345, token="m")
                patch_text = dsh_patch(
                    AgentSpec(model="deepseek-v4-pro"), home=Path(tmp), skills=Path(tmp),
                    gateway=gw, mcp=fake_mcp, tool_call_timeout_ms=3_600_000, search_timeout_ms=180_000,
                )
                self.assertIn("toolCallTimeoutMs: 3600000", patch_text)
                self.assertIn("searchTimeoutMs: 180000", patch_text)
            finally:
                gw.close()

            # Service.catalog exposes all 10 timeout/limit defaults; start_evolution wires them into EvolveConfig
            svc = Service(Path(tmp) / "ledger.sqlite3")
            cat = svc.catalog()
            ed = cat["evolve_defaults"]
            for key, expected in (
                ("minutes", 45.0), ("evolver_minutes", 60.0),
                ("connect_timeout", 30.0), ("upstream_timeout", 180.0), ("stream_timeout", 180.0),
                ("call_timeout", 300.0), ("stream_call_timeout", 1200.0),
                ("wrap_up_grace", 180.0), ("stall_compensation_seconds", 900.0),
                ("fit_seconds", 600.0), ("forecast_seconds", 60.0), ("total_seconds", 1800.0),
            ):
                self.assertEqual(ed[key], expected, msg=f"catalog default mismatch for {key}")

            captured: dict[str, object] = {}

            class _FakeEvo:
                def __init__(self, config, ledger_path):
                    captured["config"] = config

                def start(self, *, label=""):
                    return "evo:fake12345678"

            with (
                patch("ecogym.evolution.Evolution", _FakeEvo),
                patch.object(svc, "_launch", lambda *_a, **_k: None),
                patch("ecogym.task.suite.suite_spec", return_value=SimpleNamespace(repeats=2)),
            ):
                res = svc.start_evolution({
                    "suite": "demo", "minutes": 60, "evolver_minutes": 90,
                    "stream_timeout": 300, "upstream_timeout": 240, "wrap_up_grace": 240,
                    "stall_compensation_seconds": 2400, "fit_seconds": 900, "forecast_seconds": 90,
                    "total_seconds": 2700,
                })
            self.assertEqual(res["run_id"], "evo:fake12345678")
            got = captured["config"]
            assert isinstance(got, EvolveConfig)
            self.assertEqual(got.timeouts.stream_timeout, 300.0)
            self.assertEqual(got.timeouts.upstream_timeout, 240.0)
            self.assertEqual(got.timeouts.wrap_up_grace, 240.0)
            self.assertEqual(got.timeouts.stall_compensation_seconds, 2400.0)
            self.assertEqual(got.limits.fit_seconds, 900.0)
            self.assertEqual(got.limits.forecast_seconds, 90.0)
            self.assertEqual(got.limits.total_seconds, 2700.0)


class StallCompensationAndGraceTests(unittest.TestCase):
    def test_gateway_compensates_recovered_stalls_and_queue_waits_with_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 10_000.0
            gw = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "llm.jsonl",
                deadline=t0 + 600.0, stall_compensation_cap=300.0, grace_seconds=90.0,
            )
            try:
                # 1) Initial answered call with 20s local limiter queue wait
                gw.record(
                    {"status": 200, "queued_seconds": 20.0, "reply": {"message": {"content": "ok"}}},
                    started=t0, ended=t0 + 25.0,
                )
                # Queue wait is compensated without inflating stalled_seconds
                self.assertEqual(gw.stalled_seconds(until=t0 + 30.0), 0.0)
                self.assertAlmostEqual(gw.compensated_seconds(until=t0 + 30.0), 20.0, places=2)
                self.assertAlmostEqual(gw.effective_deadline(t0 + 30.0), t0 + 620.0, places=2)
                self.assertAlmostEqual(gw.stream_deadline(t0 + 30.0), t0 + 710.0, places=2)

                # 2) Transient 502 burst [t0+100, t0+240] then recovered 200 at t0+240 -> +140s
                gw.record({"status": 502, "error": "bad gateway"}, started=t0 + 100.0, ended=t0 + 160.0)
                # While still failing (and answered > 0), live compensation includes ongoing stall
                self.assertAlmostEqual(gw.compensated_seconds(until=t0 + 180.0, include_ongoing=True), 100.0, places=2)
                # Sealed accounting (include_ongoing=False) does NOT credit unrecovered failing tail
                self.assertAlmostEqual(gw.compensated_seconds(until=t0 + 180.0, include_ongoing=False), 20.0, places=2)

                # Provider recovers at t0+240
                gw.record(
                    {"status": 200, "queued_seconds": 0.0, "reply": {"message": {"content": "recovered"}}},
                    started=t0 + 240.0, ended=t0 + 245.0,
                )
                # Both live and sealed now credit 20 + 140 = 160s
                self.assertAlmostEqual(gw.compensated_seconds(until=t0 + 300.0, include_ongoing=True), 160.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(until=t0 + 300.0, include_ongoing=False), 160.0, places=2)
                self.assertAlmostEqual(gw.effective_deadline(t0 + 300.0), t0 + 760.0, places=2)

                # 3) Another large stall hits the 300s hard cap
                gw.record({"status": 503, "error": "overload"}, started=t0 + 300.0, ended=t0 + 400.0)
                gw.record(
                    {"status": 200, "reply": {"message": {"content": "ok2"}}},
                    started=t0 + 550.0, ended=t0 + 555.0,
                )
                # 20 + 140 + 250 = 410s -> capped at 300s
                self.assertAlmostEqual(gw.compensated_seconds(until=t0 + 600.0), 300.0, places=2)
                self.assertAlmostEqual(gw.effective_deadline(t0 + 600.0), t0 + 900.0, places=2)

                # Refusal checks effective_deadline (t0+900), NOT raw deadline (t0+600)
                with patch.object(clock, "now", return_value=t0 + 750.0):
                    self.assertIsNone(gw.refusal())
                with patch.object(clock, "now", return_value=t0 + 901.0):
                    self.assertIn("deadline", gw.refusal() or "")
            finally:
                gw.close()

    def test_dead_provider_with_zero_answers_gets_no_ongoing_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 20_000.0
            gw = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "llm.jsonl",
                deadline=t0 + 600.0, stall_compensation_cap=300.0,
            )
            try:
                gw.record({"status": 502, "error": "down"}, started=t0, ended=t0 + 30.0)
                self.assertEqual(gw.compensated_seconds(until=t0 + 200.0, include_ongoing=True), 0.0)
                self.assertAlmostEqual(gw.effective_deadline(t0 + 200.0), t0 + 600.0, places=2)
            finally:
                gw.close()

    def test_provider_starved_accounts_for_compensated_seconds(self):
        tools_empty = SimpleNamespace(evaluations=0, submissions=[])
        # 400s stalled out of 600s, but 300s was compensated -> 100s uncompensated (< 50% of 600s)
        s_compensated = SimpleNamespace(status="finished", stalled_seconds=400.0, extended_seconds=300.0)
        self.assertIsNone(_provider_starved(s_compensated, tools_empty, 600.0))
        # Uncompensated 400s > 300s -> still infra_failed
        s_starved = SimpleNamespace(status="finished", stalled_seconds=400.0, extended_seconds=0.0)
        self.assertIsNotNone(_provider_starved(s_starved, tools_empty, 600.0))
        # Zero-progress timeout with 200s uncompensated stall (>= 15% of 600s) -> still infra_failed
        s_zero = SimpleNamespace(status="timeout", stalled_seconds=200.0, extended_seconds=0.0)
        self.assertIsNotNone(_provider_starved(s_zero, tools_empty, 600.0))


class ToolsGraceRatchetAndPacingTests(unittest.TestCase):
    def _make_tools(self, root: Path, *, deadline: float, deadline_fn=None, grace_seconds: float = 0.0):
        bench = synthetic_bench()
        sub = root / "work" / "submission"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "predictor.py").write_text(
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        return {t: [float(history[t].iloc[-1])] * len(self.spec['horizons']) "
            "for t in self.spec['targets']}\n",
            encoding="utf-8",
        )
        start_dir = root / "start"
        shutil.copytree(sub, start_dir)
        start_eval = SimpleNamespace(score=lambda: 0.0, stage=bench.stage("calibration_uq"))
        rt = Runtime(
            python=Path(sys.executable),
            python_roots=(Path(sys.prefix),),
            node_root=None,
            dsh=Path("/usr/bin/true"),
        )
        events: list[tuple[str, dict]] = []
        tools = EpisodeTools(
            bench=bench, root=root, runtime=rt, limits=Limits(), deadline=deadline,
            usage=lambda: {"tokens_used": 0, "tokens_left": 100_000},
            event=lambda kind, body: events.append((kind, body)),
            start={"digest": "start-digest", "program": str(start_dir), "healthy": True,
                   "local": {"score": 0.0, "status": "ok", "coverage": 1.0}, "evaluation": start_eval},
            programs=root / "programs", selection_policy=BEST_LOCAL_SELECTION,
            budget_minutes=30.0, deadline_fn=deadline_fn, grace_seconds=grace_seconds,
        )
        return tools, events

    def test_submit_allowed_in_grace_window_while_evaluate_local_enforces_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = clock.now()
            tools, _ = self._make_tools(root, deadline=now - 10.0, grace_seconds=90.0)
            # evaluate_local refuses past deadline
            with self.assertRaisesRegex(Exception, "deadline"):
                tools._run_local("evals")
            # submit succeeds inside grace window (deadline -10s + 90s grace = +80s remaining)
            fake_report = {"status": "ok", "score": 0.15, "coverage": 1.0, "origins": 10,
                           "interval": [0.1, 0.2], "cells": [], "fit_seconds": 0.1, "seconds": 0.2,
                           "errors": [], "stderr": ""}
            fake_eval = SimpleNamespace(score=lambda: 0.15, stage=tools.bench.stage("calibration_uq"))
            with (patch.object(tools, "_judge_stage", return_value=(fake_report, fake_eval, False)),
                  patch.object(tools, "_selection", return_value=(True, {"policy": BEST_LOCAL_SELECTION,
                                                                         "passed": True, "delta": 0.15,
                                                                         "candidate_score": 0.15}))):
                res = tools.submit("final wrap-up submit")
            self.assertTrue(res["accepted"])
            self.assertTrue(res["replaces_start"])

    def test_wrap_up_notice_and_dynamic_deadline_fn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = clock.now()
            live_dl = [now + 600.0]
            tools, _ = self._make_tools(root, deadline=now + 600.0, deadline_fn=lambda: live_dl[0])
            self.assertAlmostEqual(tools.task_info()["minutes_left"], 10.0, delta=0.2)

            # Simulate 3 minutes of stall compensation extending live deadline
            live_dl[0] = now + 780.0
            self.assertAlmostEqual(tools.task_info()["minutes_left"], 13.0, delta=0.2)

            # With a passing submission locked and <= 3 min left, wrap_up_notice fires without rescue_triggered
            tools.submissions.append({
                "n": 1, "digest": "d1", "program": str(root / "p"), "accepted": True,
                "local": {"score": 0.18}, "local_selection": {"passed": True, "candidate_score": 0.18},
            })
            live_dl[0] = now + 120.0
            info = tools.task_info()
            self.assertIn("wrap_up_notice", info)
            self.assertNotIn("budget_rescue", info)
            self.assertFalse(tools.rescue_triggered)

    def test_evaluate_ratchet_snapshot_promotes_passing_and_rejects_failing_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = clock.now()
            tools, events = self._make_tools(root, deadline=now + 600.0)
            tools.close()  # simulate closed session right before timeout workspace check

            ws_dir = root / "programs" / "timeout-workspace" / "program"
            ws_dir.mkdir(parents=True)
            (ws_dir / "predictor.py").write_text("# improved\n", encoding="utf-8")

            good_report = {"status": "ok", "score": 0.22, "coverage": 1.0, "origins": 10,
                           "interval": [0.18, 0.26], "cells": [], "fit_seconds": 0.1, "seconds": 0.2,
                           "errors": [], "stderr": ""}
            good_eval = SimpleNamespace(score=lambda: 0.22, stage=tools.bench.stage("calibration_uq"))
            with (patch.object(tools, "_judge_stage", return_value=(good_report, good_eval, False)),
                  patch.object(tools, "_selection", return_value=(True, {"policy": BEST_LOCAL_SELECTION,
                                                                         "passed": True, "delta": 0.22,
                                                                         "candidate_score": 0.22}))):
                cand = tools.evaluate_ratchet_snapshot(ws_dir, "new-digest-1")
            self.assertIsNotNone(cand)
            assert cand is not None
            self.assertTrue(cand["auto_ratchet"])
            self.assertTrue(cand["auto_workspace_ratchet"])
            self.assertEqual(cand["digest"], "new-digest-1")
            self.assertTrue(any(k == "episode_evaluated" and b.get("auto_workspace_check") for k, b in events))

            # Already-evaluated digest is skipped without redundant judging
            self.assertIsNone(tools.evaluate_ratchet_snapshot(ws_dir, "new-digest-1"))

            # Failing snapshot returns None safely
            bad_report = {"status": "error", "score": -1.0, "coverage": 0.0, "origins": 0,
                          "interval": [0.0, 0.0], "cells": [], "fit_seconds": 0.0, "seconds": 0.1,
                          "errors": ["err"], "stderr": "boom"}
            with (patch.object(tools, "_judge_stage", return_value=(bad_report, good_eval, False)),
                  patch.object(tools, "_selection", return_value=(False, {"policy": BEST_LOCAL_SELECTION,
                                                                          "passed": False,
                                                                          "reason": "invalid_submission"}))):
                self.assertIsNone(tools.evaluate_ratchet_snapshot(ws_dir, "bad-digest-2"))


class PromptFollowUpEvolverAndCacheTests(unittest.TestCase):
    def test_episode_prompt_targets_weak_start_and_preserves_strong_start(self):
        weak = _episode_prompt({"healthy": True, "local": {"score": 0.0}})
        self.assertIn("前 1/3 时间", weak)
        strong = _episode_prompt({"healthy": True, "local": {"score": 0.18}})
        self.assertNotIn("前 1/3 时间", strong)
        self.assertIn("前 3 次不同代码检验无额外 Ladder 抬升", strong)
        self.assertIn("keep_start", strong)

    def test_follow_up_respects_dynamic_deadline_and_avoids_rushed_continuation(self):
        now = clock.now()
        tools = SimpleNamespace(
            evaluations=1, fresh_evaluations=1, submissions=[{"n": 1, "accepted": True, "local": {"score": 0.15}}],
            best_local=lambda: {"n": 1, "local": {"score": 0.15}},
            final=lambda: {"n": 1, "local": {"score": 0.15}, "local_selection": {"walk_forward_score": 0.15}},
            scored_text=lambda: "第 1 次提交",
            selection_policy=BEST_LOCAL_SELECTION,
        )
        # 3 minutes left with a passing submission already locked -> do NOT force rushed continuation
        ask_short = _follow_up(tools, deadline=now + 180.0, minutes=10.0)
        self.assertIsNone(ask_short(1, "done"))

        # With stall compensation extending live deadline to +6 min -> continuation proceeds cleanly
        ask_extended = _follow_up(tools, deadline=now + 180.0, minutes=10.0, deadline_fn=lambda: now + 360.0)
        msg = ask_extended(1, "done")
        self.assertIsNotNone(msg)
        self.assertIn("6.0 分钟", msg or "")

    def test_evolver_tools_follow_up_and_discovery_stop_honor_deadline_fn(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECOGYM_HOME": tmp}):
            root = Path(tmp)
            bench = synthetic_bench()
            h = seed()
            now = clock.now()
            live_dl = [now + 900.0]
            et = EvolverTools(
                root=root, incumbent=h, names=("a",), tag="t", smoke=bench,
                runtime=Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),),
                                node_root=None, dsh=Path("/usr/bin/true")),
                limits=Limits(), forbidden=(), deadline=now + 600.0,
                usage=dict, event=lambda *_: None, generation=1,
                deadline_fn=lambda: live_dl[0],
            )
            self.assertAlmostEqual(et.task_info()["minutes_left"], 15.0, delta=0.2)

            ask = evolver_follow_up(deadline=now + 60.0, minutes=20.0, widest=("ep1", "ep2"),
                                    deadline_fn=lambda: now + 900.0)
            self.assertIsNotNone(ask(1, "done"))

            stop = DiscoveryStop(now - 5.0, None, deadline_fn=lambda: now + 60.0)
            self.assertFalse(stop.is_set())

    def test_dsh_version_caches_by_binary_stat(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "dsh-fake"
            fake_bin.write_text("#!/bin/sh\necho 0.2.9\n", encoding="utf-8")
            with patch("ecogym.episodes.agent.subprocess.run") as run_mock:
                run_mock.return_value = SimpleNamespace(stdout="0.2.9\n")
                self.assertEqual(dsh_version(fake_bin, {}), "0.2.9")
                self.assertEqual(dsh_version(fake_bin, {}), "0.2.9")
                self.assertEqual(run_mock.call_count, 1)


class WebUiTimeBudgetTests(unittest.TestCase):
    def test_client_js_time_presets_migration_slow_model_warning_and_episode_display(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available on PATH")
        client_js = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
  removeItem: (k) => storage.delete(k),
};
let stateIdx = 0, states = [], refIdx = 0, refs = [], runEffects = false, pendingEffects = [];
const resetHooks = () => { stateIdx = 0; states = []; refIdx = 0; refs = []; pendingEffects = []; };
const rerenderReset = () => { stateIdx = 0; refIdx = 0; pendingEffects = []; };
const React = {
  Fragment: Symbol("Fragment"), Component: class {},
  createElement: (type, props, ...children) => ({ type, props: props || {}, children: children.flat() }),
  useState: (init) => {
    const idx = stateIdx++;
    if (!(idx in states)) states[idx] = typeof init === "function" ? init() : init;
    return [states[idx], (v) => { states[idx] = typeof v === "function" ? v(states[idx]) : v; }];
  },
  useEffect: (fn) => { if (runEffects) pendingEffects.push(fn); },
  useMemo: (fn) => fn(),
  useRef: (v) => {
    const idx = refIdx++;
    if (!(idx in refs)) refs[idx] = { current: v };
    return refs[idx];
  },
  useCallback: (fn) => fn,
};
let mockFetchHandler = async () => ({
  ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}), text: async () => "{}",
});
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage,
  },
  document: {
    hidden: false,
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  localStorage, URLSearchParams,
  fetch: (...args) => mockFetchHandler(...args),
  setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {},
  console,
  Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Error, Promise, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { NewEvolutionForm, ConfigCard, EpisodePage, EpisodeList, SAVED }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  if (typeof node === "object") {
    if (typeof node.type === "function") {
      return renderText(node.type({ ...(node.props || {}), children: node.children }));
    }
    return renderText(node.children);
  }
  return "";
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  if (typeof node.type === "function") {
    findAll(node.type({ ...(node.props || {}), children: node.children }), pred, out);
  } else if (node.children) {
    findAll(node.children, pred, out);
  }
  return out;
};

const catalog = {
  suites: [{
    id: "greenhouse.wide.climate@2", title: "GH", train: ["t1", "t2"], holdout_tasks: 1,
    repeats: 2, recommended: true, gates: { min_delta: 0.005, confidence: 0.9, task_cap: 0.03 },
  }],
  evolve_defaults: {
    harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 45, tokens: 5000000,
    model: null, evolver_minutes: 60, evolver_tokens: 6000000, evolver_model: "deepseek-v4-pro",
    evolver_models: [], concurrency: 4, retries: 1, outage_minutes: 120, auto_resume: true,
    check_adoptions: false, method_research: "autonomous", local_selection: "walk_forward/1",
    template_fast_track: false, auto_fast_track: true, early_prune: false, use_prior_runs: false,
    relay_stages: 1, relay_batch: 0, relay_candidates: 0,
    connect_timeout: 30, upstream_timeout: 180, stream_timeout: 180, call_timeout: 300,
    stream_call_timeout: 1200, wrap_up_grace: 180, stall_compensation_seconds: 900,
    fit_seconds: 600, forecast_seconds: 60, total_seconds: 1800,
  },
  models: { providers: [] },
};

(async () => {
  // 1) Stale schema (< 6) resets cleanly to recommended defaults (45/60 min & timeout defaults)
  localStorage.setItem(exp.SAVED, JSON.stringify({
    _schema: 3, minutes: 10, evolver_minutes: 20, tokens: 3000000, evolver_tokens: 4000000,
    model: "token-plan/Sage-S2.1-Flash",
  }));
  resetHooks();
  let tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  let vals = states.find((s) => s && typeof s === "object" && "minutes" in s);
  assert.strictEqual(vals.minutes, 45);
  assert.strictEqual(vals.evolver_minutes, 60);
  assert.strictEqual(vals.stream_timeout, 180);
  assert.strictEqual(vals.fit_seconds, 600);
  assert.strictEqual(vals.tokens, 5000000);
  assert.strictEqual(vals.evolver_tokens, 6000000);

  // Explicit generous current-schema values (45/60) are preserved
  localStorage.setItem(exp.SAVED, JSON.stringify({
    _schema: 6, minutes: 45, evolver_minutes: 60, model: "token-plan/Sage-S2.1-Flash",
  }));
  resetHooks();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  vals = states.find((s) => s && typeof s === "object" && "minutes" in s);
  assert.strictEqual(vals.minutes, 45);
  assert.strictEqual(vals.evolver_minutes, 60);

  // 2) Slow-model warning appears when Sage is paired with 20 min, and clears after clicking 45/60 preset;
  //    timeout controls render in the form and ConfigCard renders configured timeouts & limits.
  localStorage.setItem(exp.SAVED, JSON.stringify({
    _schema: 6, minutes: 20, evolver_minutes: 45, model: "token-plan/Sage-S2.1-Flash",
  }));
  resetHooks();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  let txt = renderText(tree);
  assert(txt.includes("单步推理较慢"), txt);
  assert(txt.includes("超时与容错参数：LLM 流式/首字节超时"), txt);
  const timeoutToggle = findAll(
    tree,
    (n) => n.type === "summary" || (n.type === "button" && renderText(n).includes("超时与容错参数"))
  )[0];
  if (timeoutToggle && typeof timeoutToggle.props?.onClick === "function") {
    timeoutToggle.props.onClick({ preventDefault: () => {} });
    rerenderReset();
    tree = exp.NewEvolutionForm({ go: () => {}, catalog });
    txt = renderText(tree);
    assert(txt.includes("流式输出静音超时（秒）"), txt);
    assert(txt.includes("预测程序 fit 超时（秒）"), txt);
  }
  const cfgTxt = renderText(exp.ConfigCard({
    go: () => {}, catalog,
    view: {
      config: {
        ...catalog.evolve_defaults,
        timeouts: { upstream_timeout: 240, stream_timeout: 300, call_timeout: 420,
                    stream_call_timeout: 1800, wrap_up_grace: 240, stall_compensation_seconds: 2400 },
        limits: { fit_seconds: 900, forecast_seconds: 90, total_seconds: 2700 },
      },
      suite: { train: ["t1"] },
    },
  }));
  assert(cfgTxt.includes("流静音 300"), cfgTxt);
  assert(cfgTxt.includes("fit 900 / forecast 90 / 总计 2700"), cfgTxt);
  const deepBtn = findAll(
    tree,
    (n) => (n.type === "button" || typeof n.type === "function")
      && typeof n.props?.onClick === "function"
      && renderText(n).includes("深度（45 / 60 分）")
  )[0];
  assert(deepBtn, "Expected 45/60 preset button");
  deepBtn.props.onClick();
  rerenderReset();
  tree = exp.NewEvolutionForm({ go: () => {}, catalog });
  vals = states.find((s) => s && typeof s === "object" && "minutes" in s);
  assert.strictEqual(Number(vals.minutes), 45);
  assert.strictEqual(Number(vals.evolver_minutes), 60);
  assert(!renderText(tree).includes("单步推理较慢"));

  // 3) EpisodePage displays extended_seconds and auto_workspace_ratchet
  const epPayload = {
    episode: "ep:demo", task_id: "t1", status: "timeout", model: "token-plan/Sage-S2.1-Flash",
    started_at: "2026-12-04T16:21:00Z", minutes: 30,
    harness: { digest: "abcdef123456", name: "seed" },
    scored: { status: "ok", score: 0.14, interval: [0.1, 0.18], origins: 100, n: 2,
              auto_ratchet: true, auto_workspace_ratchet: true, cells: [] },
    finished: { status: "timeout", seconds: 1980, tokens: 600000, llm_calls: 40, extended_seconds: 180 },
    evaluations: [], submissions: [], notes: [], questions: [],
  };
  mockFetchHandler = async () => ({
    ok: true, status: 200,
    headers: { get: () => "application/json" },
    json: async () => epPayload,
    text: async () => JSON.stringify(epPayload),
  });
  resetHooks();
  runEffects = true;
  exp.EpisodePage({ id: "ep:demo", go: () => {}, catalog });
  for (const fx of pendingEffects) fx();
  await new Promise((r) => setTimeout(r, 15));
  runEffects = false;
  rerenderReset();
  const epTree = exp.EpisodePage({ id: "ep:demo", go: () => {}, catalog });
  const epTxt = renderText(epTree);
  assert(epTxt.includes("上游卡顿补偿"), epTxt);
  assert(epTxt.includes("超时工作区自动保底"), epTxt);
  process.exit(0);
})().catch((err) => { console.error(err); process.exit(1); });
"""
        done = subprocess.run([node, "-e", script, str(client_js)], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, msg=f"stderr:\n{done.stderr}\nstdout:\n{done.stdout}")


if __name__ == "__main__":
    unittest.main()
