"""Regression tests for V14 evolution-core fixes (P0-4, P1-5, P1-7)."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.cli import build_parser, cmd_evolve_run
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelCache, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.broker import ModelBroker, _ResidentWorker
from ecogym.episodes.tools import (
    builtin_submission_audit,
    detect_tsfm_latency_kill_switch,
    find_tsfm_latency_kill_switch_fn,
    find_tsfm_latency_kill_switch_in_files,
)
from ecogym.evolution.evolver import EvolverSettings, EvolverTools, run_evolver, template_warnings
from ecogym.evolution.experience import _has_zero_model_tool_telemetry
from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot
from ecogym.evolution.pareto import extract_model_families, filter_families_by_runtime_telemetry
from ecogym.evolution.relay import select_finalists
from ecogym.evolution.verify import verify_holdout
from ecogym.harness import EFFORTS, resolve
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench


class EpisodeReasoningEffortTests(unittest.TestCase):
    """P0-4: episode_reasoning_effort override across EvolveConfig, loop, CLI, and Service."""

    def test_evolve_config_validation_and_roundtrip(self) -> None:
        default_cfg = EvolveConfig(suite="s")
        self.assertIsNone(default_cfg.episode_reasoning_effort)

        for effort in EFFORTS:
            cfg = EvolveConfig(suite="s", episode_reasoning_effort=f" {effort.upper()} ")
            self.assertEqual(cfg.episode_reasoning_effort, effort)
            restored = EvolveConfig.from_dict(cfg.to_dict())
            self.assertEqual(restored.episode_reasoning_effort, effort)

        # Empty string normalizes to None; missing key in legacy dict defaults to None
        self.assertIsNone(EvolveConfig(suite="s", episode_reasoning_effort="  ").episode_reasoning_effort)
        self.assertIsNone(EvolveConfig.from_dict({"suite": "s"}).episode_reasoning_effort)

        # "medium" and unknown/non-string values MUST be rejected (DSH rejects "medium")
        for bad in ("medium", "med", "ultra", 123, True):
            with self.assertRaises(ValueError):
                EvolveConfig(suite="s", episode_reasoning_effort=bad)  # type: ignore[arg-type]

    def test_loop_threads_episode_reasoning_effort_without_changing_evolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench = synthetic_bench()
            suite = SimpleNamespace(
                id="synthetic", train=[bench.task.id], digest="suite",
                gates=SimpleNamespace(test="t", confidence=0.95), tasks=lambda _: [bench.task],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(
                    EvolveConfig(
                        suite="synthetic", repeats=1, retries=1, concurrency=1,
                        episode_reasoning_effort="low",
                    ),
                    Path(tmp) / "ledger.sqlite3",
                )
            evo.benches[bench.task.id] = bench
            harness = SimpleNamespace(
                digest="seed", name="seed", agent=SimpleNamespace(model=None, reasoning_effort="high")
            )
            captured_configs = []

            def fake_run(config, *args, **kwargs):
                captured_configs.append(config)
                return {
                    "episode": "ep:ok", "status": "finished", "score": 0.2, "predictions": None,
                    "scored": {}, "submissions": 1, "local_evaluations": 1,
                    "tokens": 500, "metered_tokens": 100, "seconds": 10.0,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run), \
                 patch.object(evo, "_gate", return_value=None):
                evo._episode("evo:p04", 0, harness, "incumbent", None, bench.task, 0,
                             Snapshot(0, {bench.task.id: None}), "plan", 0)
            self.assertEqual(len(captured_configs), 1)
            self.assertEqual(captured_configs[0].reasoning_effort, "low")
            # Default EvolverSettings remains unaffected ("high")
            self.assertEqual(EvolverSettings().reasoning_effort, "high")

    def test_cli_flag_and_resume_preserve_episode_reasoning_effort(self) -> None:
        parser = build_parser()
        parsed = parser.parse_args(["evolve", "run", "--suite", "demo", "--episode-reasoning-effort", "low"])
        self.assertEqual(parsed.episode_reasoning_effort, "low")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["evolve", "run", "--suite", "demo", "--episode-reasoning-effort", "medium"])

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            seen_configs: list[EvolveConfig] = []

            class FakeEvolution:
                def __init__(self, config: EvolveConfig, _ledger: Path, *, on_event=None) -> None:
                    seen_configs.append(config)
                    self.config = config
                    self.tasks = [SimpleNamespace(id="t0")]
                    self.suite = SimpleNamespace(gates=SimpleNamespace(test="t", confidence=0.95))

                def start(self, *, label: str = "") -> str:
                    with Ledger(ledger_path) as ledger:
                        ledger.append("evo:cli1", "evolve_started", {
                            "label": label,
                            "config": self.config.to_dict(),
                            "suite": {"id": "demo", "train": ["t0"], "digest": "sd"},
                            "seed": {"digest": "seed12345678", "name": "seed"},
                        })
                    return "evo:cli1"

                def view(self, _run_id: str) -> dict:
                    return {"seed": {"digest": "seed12345678", "name": "seed"}}

                def run(self, _run_id: str) -> dict:
                    return {
                        "seed": "seed12345678", "final": "seed12345678",
                        "adoptions": 0, "episodes": 1, "tokens": 0,
                    }

            args = parser.parse_args([
                "evolve", "run", "--suite", "demo", "--episode-reasoning-effort", "low",
                "--ledger", str(ledger_path), "--json",
            ])
            fake_suite = SimpleNamespace(repeats=1)
            with patch("ecogym.evolution.Evolution", FakeEvolution), \
                 patch("ecogym.task.suite.suite_spec", return_value=fake_suite), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = cmd_evolve_run(args)
            self.assertEqual(rc, 0)
            self.assertEqual(seen_configs[-1].episode_reasoning_effort, "low")

            # Resume reads saved episode_reasoning_effort from evolve_started config
            resume_args = parser.parse_args([
                "evolve", "run", "--resume", "evo:cli1", "--ledger", str(ledger_path), "--json",
            ])
            with patch("ecogym.evolution.Evolution", FakeEvolution), \
                 patch("ecogym.evolution.loop._preflight_model_tools"), \
                 patch("ecogym.evolution.loop.claim_resume"), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc2 = cmd_evolve_run(resume_args)
            self.assertEqual(rc2, 0)
            self.assertEqual(seen_configs[-1].episode_reasoning_effort, "low")

    def test_service_accepts_valid_and_rejects_medium_episode_reasoning_effort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            svc = Service(ledger_path)
            defaults = svc.catalog()["evolve_defaults"]
            self.assertIn("episode_reasoning_effort", defaults)
            self.assertIsNone(defaults["episode_reasoning_effort"])

            bench = synthetic_bench()
            suite = SimpleNamespace(
                id="synthetic", title="Synthetic", train=[bench.task.id], holdout=[], repeats=1,
                digest="sd", gates=SuiteGates(test="t", confidence=0.95), tasks=lambda _: [bench.task],
            )
            fake_seed = SimpleNamespace(
                digest="seed12345678", name="seed", summary="seed",
                agent=SimpleNamespace(model="deepseek-chat", reasoning_effort="high"),
                root=Path(tmp),
            )

            with patch("ecogym.task.suite.suite_spec", return_value=suite), \
                 patch("ecogym.evolution.loop.suite_spec", return_value=suite), \
                 patch("ecogym.evolution.loop.resolve", return_value=fake_seed), \
                 patch("ecogym.evolution.loop.behavior_digest", return_value="beh:seed"), \
                 patch("ecogym.evolution.loop.providers.check"), \
                 patch("ecogym.evolution.loop.providers.probe"), \
                 patch.object(svc, "_launch"):
                started = svc.start_evolution({"suite": "synthetic", "episode_reasoning_effort": "low"})
                with Ledger(ledger_path) as ledger:
                    ev = ledger.events(started["run_id"])[0]
                self.assertEqual(ev.body["config"]["episode_reasoning_effort"], "low")

                with self.assertRaises(ApiError) as caught:
                    svc.start_evolution({"suite": "synthetic", "episode_reasoning_effort": "medium"})
                self.assertEqual(caught.exception.status, 400)


class ZeroEvalTimeoutRetryTests(unittest.TestCase):
    """P1-5: extend degenerate_zero to naive-start zero-eval/zero-sub timeout 0-score episodes with effort step-down."""

    def _make_evo(self, tmp: str, *, episode_reasoning_effort: str | None = None, retries: int = 2):
        bench = synthetic_bench()
        suite = SimpleNamespace(
            id="synthetic", train=[bench.task.id], digest="suite",
            gates=SimpleNamespace(test="t", confidence=0.95), tasks=lambda _: [bench.task],
        )
        with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
            evo = Evolution(
                EvolveConfig(
                    suite="synthetic", repeats=1, retries=retries, concurrency=1,
                    episode_reasoning_effort=episode_reasoning_effort,
                ),
                Path(tmp) / "ledger.sqlite3",
            )
        evo.benches[bench.task.id] = bench
        return evo, bench

    def test_v13_digilog_zero_eval_timeout_retries_once_with_stepped_down_effort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, bench = self._make_evo(tmp)
            harness = SimpleNamespace(
                digest="f9e5523d34ec", name="seed",
                agent=SimpleNamespace(model="token-plan/Sage-S2.1-Flash", reasoning_effort="high"),
            )
            seen: list[tuple[int, str | None]] = []

            def fake_run(config, *args, **kwargs):
                seen.append((config.context["attempt"], config.reasoning_effort))
                if len(seen) == 1:
                    # Exact V13 ep:ad9d1c9943e9 failure profile: timeout, exit_code=1, 0 evals, 0 subs, score=0.0
                    return {
                        "episode": "ep:ad9d1c9943e9", "status": "timeout", "exit_code": 1,
                        "score": 0.0, "predictions": None,
                        "scored": {"start": True, "auto_workspace_ratchet": False, "auto_ratchet": False},
                        "local_evaluations": 0, "submissions": 0,
                        "tool_loop_aborted": False, "token_budget_refused": False,
                        "tokens": 2047253, "metered_tokens": 819566, "seconds": 4570.6,
                    }
                return {
                    "episode": "ep:retry-ok", "status": "finished", "exit_code": 0,
                    "score": 0.19, "predictions": None,
                    "scored": {"start": False, "auto_workspace_ratchet": False, "auto_ratchet": False},
                    "local_evaluations": 2, "submissions": 1,
                    "tool_loop_aborted": False, "token_budget_refused": False,
                    "tokens": 1100000, "metered_tokens": 400000, "seconds": 1800.0,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run), \
                 patch.object(evo, "_gate", return_value=None):
                entry = evo._episode("evo:v13", 0, harness, "incumbent", None, bench.task, 0,
                                     Snapshot(0, {bench.task.id: None}), "plan", 0)
            self.assertEqual(seen, [(0, None), (1, "low")])
            self.assertEqual(entry["status"], "finished")
            self.assertEqual(entry["score"], 0.19)
            self.assertEqual(entry["degenerate_reruns"], 1)

    def test_zero_eval_timeout_step_down_from_max_and_bounded_to_one_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, bench = self._make_evo(tmp, episode_reasoning_effort="max", retries=3)
            harness = SimpleNamespace(
                digest="seed", name="seed", agent=SimpleNamespace(model=None, reasoning_effort="high")
            )
            seen: list[tuple[int, str | None]] = []

            def fake_run(config, *args, **kwargs):
                seen.append((config.context["attempt"], config.reasoning_effort))
                return {
                    "episode": f"ep:{len(seen)}", "status": "timeout", "exit_code": 1,
                    "score": 0.0, "predictions": None,
                    "scored": {"start": True, "auto_workspace_ratchet": False, "auto_ratchet": False},
                    "local_evaluations": 0, "submissions": 0,
                    "tool_loop_aborted": False, "token_budget_refused": False,
                    "tokens": 1000, "metered_tokens": 200, "seconds": 60.0,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run), \
                 patch.object(evo, "_gate", return_value=None):
                entry = evo._episode("evo:v13", 0, harness, "incumbent", None, bench.task, 0,
                                     Snapshot(0, {bench.task.id: None}), "plan", 0)
            self.assertEqual(seen, [(0, "max"), (1, "high")])
            self.assertEqual(entry["degenerate_reruns"], 1)

    def test_zero_eval_timeout_does_not_retry_strong_template_or_nonzero_evals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evo, bench = self._make_evo(tmp)
            harness = SimpleNamespace(
                digest="cand123", name="g1a", agent=SimpleNamespace(model=None, reasoning_effort="high")
            )

            # Case 0 (zero-eval timeout on strong template) shares unified retry-once policy with
            # tool_loop_aborted (no score <= 0.0 cutoff); nonzero evals / finished / ratchet never retry.
            retry_case = {
                "status": "timeout", "exit_code": 1, "local_evaluations": 0, "submissions": 0, "score": 0.18,
                "scored": {"start": True},
            }
            retry_calls: list[int] = []

            def fake_retry_run(config, *args, **kwargs):
                retry_calls.append(config.context["attempt"])
                return {
                    "episode": f"ep:retry{len(retry_calls)}", "predictions": None,
                    "tool_loop_aborted": False, "token_budget_refused": False,
                    "tokens": 100, "metered_tokens": 50, "seconds": 10.0,
                    **retry_case,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_retry_run), \
                 patch.object(evo, "_gate", return_value=None):
                retry_entry = evo._episode("evo:v13", 1, harness, "candidate", "a", bench.task, 0,
                                           Snapshot(0, {bench.task.id: None}), "plan", 0)
            self.assertEqual(retry_calls, [0, 1])
            self.assertEqual(retry_entry.get("degenerate_reruns"), 1)

            cases = [
                # Timeout WITH an accepted submission (scored.start=False) does NOT retry
                {"status": "timeout", "exit_code": 1, "local_evaluations": 1, "submissions": 1,
                 "accepted_submissions": 1, "score": 0.12, "scored": {"start": False}},
                # Clean finished exit_code=0 with local evaluation (or kept_start) does NOT retry
                {"status": "finished", "exit_code": 0, "local_evaluations": 1, "submissions": 0, "score": 0.0,
                 "scored": {"start": True}},
                # Workspace ratchet already picked up an edit
                {"status": "timeout", "exit_code": 1, "local_evaluations": 0, "submissions": 0, "score": 0.0,
                 "scored": {"start": False, "auto_workspace_ratchet": True}},
            ]
            for idx, payload in enumerate(cases):
                calls = []

                def fake_run(config, *args, _idx=idx, _payload=payload, _calls=calls, **kwargs):
                    _calls.append(config.context["attempt"])
                    return {
                        "episode": f"ep:case{_idx}", "predictions": None,
                        "tool_loop_aborted": False, "token_budget_refused": False,
                        "tokens": 100, "metered_tokens": 50, "seconds": 10.0,
                        **_payload,
                    }

                with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run), \
                     patch.object(evo, "_gate", return_value=None):
                    entry = evo._episode("evo:v13", 1, harness, "candidate", "a", bench.task, 0,
                                         Snapshot(0, {bench.task.id: None}), "plan", 0)
                self.assertEqual(calls, [0], f"case {idx} should not retry")
                self.assertNotIn("degenerate_reruns", entry)


class EvolverRetryLogPreservationTests(unittest.TestCase):
    """P1-7: _run_evolver_session retry evolver_finished events preserve activity and final_text."""

    def test_retry_evolver_finished_preserves_activity_and_truncated_final_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench = synthetic_bench()
            suite = SimpleNamespace(
                id="synthetic", train=[bench.task.id], digest="suite",
                gates=SimpleNamespace(test="t", confidence=0.95), tasks=lambda _: [bench.task],
            )
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="synthetic", repeats=1, concurrency=1), ledger_path)
            evo.benches[bench.task.id] = bench

            rich_activity = {"sessions": 1, "tool_calls": {"read": 5, "bash": 3}, "skills": {}}
            long_text = "A" * 4500 + "END_MARKER"
            outcomes = [
                {
                    "session": {
                        "status": "timeout", "seconds": 900.0, "tokens": 50000, "metered_tokens": 25000,
                        "llm_calls": 10, "answered_calls": 10, "failed_calls": 0, "stalled_seconds": 0.0,
                        "trajectory": {"dir": "/tmp/traj1"}, "activity": rich_activity,
                        "final_text": long_text, "upstream_error": "",
                    },
                    "candidates": [],
                },
                {
                    "session": {
                        "status": "finished", "seconds": 300.0, "tokens": 20000, "metered_tokens": 10000,
                        "llm_calls": 4, "answered_calls": 4, "failed_calls": 0, "stalled_seconds": 0.0,
                        "trajectory": {"dir": "/tmp/traj2"}, "activity": {"sessions": 1},
                        "final_text": "proposed ok", "upstream_error": "",
                    },
                    "candidates": [{"name": "a", "status": "proposed"}],
                },
            ]

            with patch("ecogym.evolution.loop.run_evolver", side_effect=lambda **_: outcomes.pop(0)), \
                 patch.object(evo, "_gate", return_value=None):
                out = evo._run_evolver_session(
                    "evo:p17", 1, SimpleNamespace(digest="seed"), {"rounds": []}, Snapshot(0, {}),
                    settings=EvolverSettings(model="deepseek-v4-pro", reasoning_effort="high", minutes=15.0),
                )
            self.assertEqual(out["session"]["status"], "finished")
            with Ledger(ledger_path) as ledger:
                retry_events = [ev.body for ev in ledger.events("evo:p17") if ev.kind == "evolver_finished"]
            self.assertEqual(len(retry_events), 1)
            self.assertTrue(retry_events[0].get("rerun"))
            self.assertEqual(retry_events[0]["activity"], rich_activity)
            self.assertEqual(len(retry_events[0]["final_text"]), 4000)
            self.assertTrue(retry_events[0]["final_text"].endswith("END_MARKER"))


class V14FinalDeliveryAuditTests(unittest.TestCase):
    """Regression tests for final V14 delivery audit fixes across broker, worker, AST, relay, pareto, verify, UI."""

    def test_resident_worker_lock_acquisition_respects_cancel_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker = _ResidentWorker(Path(sys.executable), "cpu", Path(tmp))
            worker._lock.acquire()
            try:
                cancel = threading.Event()
                threading.Timer(0.15, cancel.set).start()
                t0 = time.monotonic()
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    worker.call({"op": "ping"}, timeout=30.0, cancel=cancel)
                self.assertLess(time.monotonic() - t0, 2.0)

                t1 = time.monotonic()
                with self.assertRaises(TimeoutError):
                    worker.call({"op": "ping"}, timeout=1.0)
                self.assertLess(time.monotonic() - t1, 2.5)
            finally:
                worker._lock.release()

    def test_tabpfn_v2_and_25_default_ignore_pretraining_limits_and_allow_override(self) -> None:
        from ecogym.episodes.models import worker_main

        seen: list[dict] = []

        class _FakeModelVersion:
            V2 = "v2"

        class _FakeTabPFN:
            def __init__(
                self,
                *,
                device: str = "cpu",
                random_state: int = 0,
                ignore_pretraining_limits: bool = False,
            ) -> None:
                self.device = device
                self.random_state = random_state
                self.ignore_pretraining_limits = ignore_pretraining_limits
                seen.append({
                    "device": device,
                    "random_state": random_state,
                    "ignore_pretraining_limits": ignore_pretraining_limits,
                })

            @classmethod
            def create_default_for_version(cls, version, **overrides):
                del version
                return cls(**overrides)

            def fit(self, x, y):
                del x, y
                return self

            def predict(self, x):
                return np.zeros(len(x), dtype=np.float32)

        rng = np.random.default_rng(7)
        x_tr = rng.normal(size=(10, 3))
        y_tr = rng.normal(size=10)
        fake_mod = types.SimpleNamespace(TabPFNRegressor=_FakeTabPFN)
        fake_const = types.SimpleNamespace(ModelVersion=_FakeModelVersion)
        with patch.dict(sys.modules, {"tabpfn": fake_mod, "tabpfn.constants": fake_const}):
            worker_main._fit_tabular_estimator("tabpfn_v2", x_tr, y_tr, device="cpu", config={}, seed=1)
            worker_main._fit_tabular_estimator(
                "tabpfn_v2", x_tr, y_tr, device="cpu", config={"ignore_pretraining_limits": False}, seed=2
            )
            worker_main._fit_tabular_estimator("tabpfn_25", x_tr, y_tr, device="cpu", config={}, seed=3)

        self.assertTrue(seen[0]["ignore_pretraining_limits"])
        self.assertFalse(seen[1]["ignore_pretraining_limits"])
        self.assertTrue(seen[2]["ignore_pretraining_limits"])

    def test_unified_tsfm_kill_switch_ast_handles_else_nested_avg_and_post_increment(self) -> None:
        safe_else = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._calls = 0
        self._use_tsfm = True
        self._post = 0.0

    def forecast(self, history):
        t0 = time.monotonic()
        res = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        dt = time.monotonic() - t0
        self._calls += 1
        if self._calls == 1:
            self._warmed = True
        else:
            self._post += dt
            if dt > 2.0:
                self._use_tsfm = False
        return res
"""
        safe_nested = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._calls = 0
        self._use_tsfm = True

    def forecast(self, history):
        t0 = time.monotonic()
        res = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        dt = time.monotonic() - t0
        self._calls += 1
        if self._calls >= 2:
            if dt > 2.0:
                self._use_tsfm = False
        return res
"""
        bad_avg_var = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._calls = 0
        self._total = 0.0
        self._use_tsfm = True

    def forecast(self, history):
        t0 = time.monotonic()
        res = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        self._total += time.monotonic() - t0
        self._calls += 1
        avg = self._total / self._calls
        if avg > 2.5:
            self._use_tsfm = False
        return res
"""
        bad_post_inc_ge1 = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._calls = 0
        self._use_tsfm = True

    def forecast(self, history):
        t0 = time.monotonic()
        res = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        dt = time.monotonic() - t0
        self._calls += 1
        if self._calls >= 1 and dt > 2.5:
            self._use_tsfm = False
        return res
"""
        # Static AST kill-switch heuristics retired; runtime black-box tsfm_dropoff telemetry replaces them.
        self.assertIsNone(detect_tsfm_latency_kill_switch(safe_else))
        self.assertIsNone(detect_tsfm_latency_kill_switch(safe_nested))
        self.assertIsNone(find_tsfm_latency_kill_switch_fn(bad_avg_var))
        self.assertIsNone(find_tsfm_latency_kill_switch_fn(bad_post_inc_ge1))

        rep_ok = {
            "t0": {"status": "ok", "score": 0.2, "coverage": 1.0, "seconds": 1.0, "cells": [], "tsfm_dropoff": False}
        }
        rep_drop = {
            "t0": {
                "status": "ok", "score": 0.2, "coverage": 1.0, "seconds": 1.0, "cells": [],
                "tsfm_dropoff": True, "tsfm_first_step_calls": 1,
            }
        }
        ref = {"t0": {"status": "ok", "score": 0.1}}
        w_ok = template_warnings(rep_ok, ref, main="t0", mode_b=True)
        w_drop = template_warnings(rep_drop, ref, main="t0", mode_b=True)
        self.assertFalse(any("TSFM" in w for w in w_ok), w_ok)
        self.assertTrue(any("TSFM" in w and "forecast_tsfm" in w for w in w_drop), w_drop)

    def test_judge_template_stage_propagates_total_seconds_cap_to_model_context_warmup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            tpl = root / "tpl"
            tpl.mkdir()
            (tpl / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            mctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True),
                allowed_models=("chronos3_cov",),
                tool_call_seconds=300.0,
                warmup_call_seconds=600.0,
            )
            tools = EvolverTools.__new__(EvolverTools)
            tools.limits = Limits(fit_seconds=600.0, forecast_seconds=180.0, total_seconds=900.0)
            tools.runtime = SimpleNamespace()
            tools.workers = 1
            tools.cancel = None
            tools._judge_cancel = None
            tools._lock = threading.Lock()
            tools._shared_judged = {}
            tools._shared_evals = {}
            tools._partial_evals = {}
            tools._local_evals = {}
            tools.model_context = mctx
            tools.benches = [bench]
            tools.smoke = bench
            tools.others = []

            captured: list[tuple[Limits, ModelToolsContext]] = []

            def fake_judge(_bench, _program, _stage, _runtime, *, limits, cancel=None, model_context=None):
                del cancel
                captured.append((limits, model_context))
                return (
                    {"status": "ok", "score": 0.1, "coverage": 1.0, "seconds": 1.0, "errors": [], "stderr": "",
                     "cells": []},
                    None,
                )

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                tools._judge_template_stage(
                    tpl,
                    root / "out",
                    stage="calibration_uq",
                    benches=[bench],
                    cache={},
                    prefix="p",
                    total_seconds_cap=240.0,
                )

            self.assertEqual(len(captured), 1)
            lim_got, ctx_got = captured[0]
            self.assertEqual(lim_got.total_seconds, 240.0)
            self.assertEqual(ctx_got.tool_call_seconds, 240.0)
            self.assertEqual(ctx_got.warmup_call_seconds, 240.0)
            # Parent context must remain untouched
            self.assertEqual(mctx.tool_call_seconds, 300.0)
            self.assertEqual(mctx.warmup_call_seconds, 600.0)

    def test_select_finalists_blocks_partial_coverage_crash_candidate(self) -> None:
        stages = [
            {
                "stage": 1,
                "tasks": ["t0", "t1", "t2", "t3"],
                "candidates": [
                    {"name": "r1_partial", "label": "g1r1a", "digest": "d_partial", "behavior": "b_partial"},
                    {"name": "r1_solid", "label": "g1r1b", "digest": "d_solid", "behavior": "b_solid"},
                ],
                "ranking": [
                    {
                        "name": "r1_partial", "label": "g1r1a", "digest": "d_partial",
                        "beats_incumbent": False, "paired": 1, "better": 1, "total_tasks": 4,
                        "mean_delta": 0.080, "win_rate": 1.0,
                        "task_deltas": [{"task": "t0", "incumbent": 0.10, "candidate": 0.18, "delta": 0.080}],
                    },
                    {
                        "name": "r1_solid", "label": "g1r1b", "digest": "d_solid",
                        "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                        "mean_delta": 0.015, "win_rate": 1.0,
                        "task_deltas": [
                            {"task": f"t{i}", "incumbent": 0.10, "candidate": 0.115, "delta": 0.015}
                            for i in range(4)
                        ],
                    },
                ],
            }
        ]
        chosen = select_finalists(stages, limit=2)
        self.assertEqual([c["digest"] for c in chosen], ["d_solid"])

    def test_pareto_telemetry_unwraps_smoke_tasks_and_folds_scalar_casts(self) -> None:
        smoke_nested = {
            "seconds": 5.0,
            "tasks": {
                "t0": {"status": "ok", "score": 0.2, "model_tool_seconds": 0.0,
                       "model_cache_hits": 0, "model_cache_misses": 0},
                "t1": {"status": "ok", "score": 0.3, "model_tool_seconds": 0.0,
                       "model_cache_hits": 0, "model_cache_misses": 0},
            },
        }
        filtered = filter_families_by_runtime_telemetry(
            {"linear_ridge", "tsfm_foundation", "tabfm_foundation", "standalone_artifact"},
            smoke_nested,
        )
        self.assertEqual(filtered, frozenset({"linear_ridge"}))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "predictor.py").write_text(
                'CONFIG = {"use_trees": False, "tree_weight": 0.0, "tsfm_model": ""}\n'
                "class Predictor:\n"
                "    def fit(self, history):\n"
                '        if bool(CONFIG["use_trees"]) or float(CONFIG["tree_weight"]) > 0.0:\n'
                "            import lightgbm\n"
                "            self.m = lightgbm.LGBMRegressor()\n"
                '        if len(str(CONFIG["tsfm_model"])) > 0:\n'
                "            import ecogym_models\n"
                '            ecogym_models.forecast_tsfm("chronos3_cov", history, {})\n'
                "    def forecast(self, history):\n"
                "        import numpy as np\n"
                "        return np.linalg.solve([[1.0]], [1.0])\n",
                encoding="utf-8",
            )
            fams = extract_model_families(td, require_used=True)
            self.assertEqual(fams, frozenset({"linear_ridge"}))

    def test_verify_holdout_and_episode_cli_preserve_reasoning_effort(self) -> None:
        parser = build_parser()
        ep_args = parser.parse_args(["episode", "run", "demo.task", "--reasoning-effort", "low"])
        self.assertEqual(ep_args.reasoning_effort, "low")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["episode", "run", "demo.task", "--reasoning-effort", "medium"])

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            bench = synthetic_bench()
            cfg = EvolveConfig(suite="synthetic", repeats=1, retries=0, concurrency=1, episode_reasoning_effort="low")
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:vh1", "evolve_started", {
                    "label": "vh",
                    "config": cfg.to_dict(),
                    "suite": {"id": "synthetic", "train": [bench.task.id], "holdout": [bench.task.id], "digest": "sd"},
                    "seed": {"digest": "seed1234", "name": "seed"},
                })
                ledger.append("evo:vh1", "evolve_finished", {
                    "seed": "seed1234", "final": "final5678", "adoptions": 1, "episodes": 1, "tokens": 0,
                })
            suite = SimpleNamespace(
                id="synthetic",
                digest="sd",
                train=[bench.task.id],
                holdout=[bench.task.id],
                gates=SuiteGates(test="t", confidence=0.95),
                tasks=lambda kind: [bench.task],
            )
            seen_efforts: list[str | None] = []

            def fake_run(ep_cfg, *_args, **_kwargs):
                seen_efforts.append(ep_cfg.reasoning_effort)
                return {
                    "episode": f"ep:vh:{len(seen_efforts)}",
                    "status": "finished",
                    "score": 0.15,
                    "predictions": None,
                    "scored": {"interval": [0.1, 0.2], "status": "ok"},
                }

            with patch.dict(os.environ, {"ECOGYM_HOME": tmp}), \
                 patch("ecogym.evolution.verify.suite_spec", return_value=suite), \
                 patch("ecogym.evolution.verify.task_spec", return_value=bench.task), \
                 patch("ecogym.evolution.verify.Bench.open", return_value=bench), \
                 patch("ecogym.evolution.verify._audit_version_artifacts", return_value=[]), \
                 patch("ecogym.evolution.verify.run_episode", side_effect=fake_run), \
                 patch("ecogym.evolution.verify._compare", return_value={"delta": 0.0, "reason": "ok"}):
                verify_holdout(ledger_path, "evo:vh1")
            self.assertEqual(seen_efforts, ["low", "low"])

    def test_client_js_fallback_includes_tabpfn_v2(self) -> None:
        client_js = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        text = client_js.read_text(encoding="utf-8")
        self.assertIn('id: "tabpfn_v2"', text)

    def test_colab_v14_notebook_contracts_ast_and_tarball_sha(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        nb_path = repo_root / "colab" / "EcologyRSI_Colab_V14_Final_L4.ipynb"
        if not nb_path.is_file():
            self.skipTest("Colab V14 notebook absent")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        self.assertGreaterEqual(len(cells), 5)
        for idx, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx}.py")

        c2 = "".join(cells[2]["source"])
        c3 = "".join(cells[3]["source"])
        c4 = "".join(cells[4]["source"])
        # Cell 2 uses valid probe_capabilities(device='auto', refresh=True)
        self.assertIn("probe_capabilities(device='auto', refresh=True)", c2)
        self.assertNotIn("probe_capabilities(device='auto', force=True)", c2)
        # Cell 3 uses word-boundary 429 check and clears stale URLs on tunnel failure
        self.assertNotIn('"429" in txt', c3)
        self.assertIn("Too Many Requests", c3)
        self.assertIn('globals()["_CURRENT_WEB_URL"] = ""', c3)
        # Cell 4 force-resumes non-active "running" runs across Colab VM hostname changes & tracks active/verifying
        self.assertIn('latest.get("stale")', c4)
        self.assertIn('latest_status == "running"', c4)
        self.assertIn('"stopped"', c4)
        self.assertIn('if item.get("active") or item.get("verifying"):', c4)
        self.assertNotIn('not item.get("stale")', c4)
        self.assertIn("rounds_finished", c4)

        tar_path = repo_root / "dist" / "ecogym-src-v14-final.tar.gz"
        if tar_path.is_file():
            m = re.search(r'EXPECTED_SRC_SHA\s*=\s*"([0-9a-f]{64})"', c2)
            self.assertIsNotNone(m, "EXPECTED_SRC_SHA missing in Cell 2")
            assert m is not None
            actual_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
            self.assertEqual(m.group(1), actual_sha)

    def test_broker_warmup_circuit_breaker_respects_timeout_scale_and_lock_waits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(Path(tmp) / "cache"),
                artifacts=ArtifactStore(Path(tmp) / "arts"),
            )
            try:
                spec = {"targets": ["y"], "horizons": [1]}
                common = {
                    "stage": "calibration_uq",
                    "columns": ["y"],
                    "fit_time": np.arange(10),
                    "fit_values": np.ones((10, 1)),
                    "stage_time": np.arange(10, 12),
                    "stage_values": np.ones((2, 1)),
                    "step": "1h",
                    "spec": spec,
                }
                mode = {"kind": "lock_timeout"}

                def fake_wcall(_op, _meta, _in_arrays=None, **kw):
                    if mode["kind"] == "lock_timeout":
                        raise TimeoutError(
                            "model worker op 'forecast_tsfm' timed out waiting for worker lock after 2.0s"
                        )
                    if float(kw.get("timeout", 600.0)) <= 240.0:
                        raise TimeoutError("model worker op 'forecast_tsfm' timed out after 240.0s")
                    return {"guard": {}}, {"forecasts": np.ones((2, 1, 1))}

                broker._worker_call_with_arrays = fake_wcall  # type: ignore[method-assign]

                # 1. Lock-wait timeout MUST NOT poison circuit breaker even for the same timeout.
                with self.assertRaises(TimeoutError):
                    broker.warmup_stage_tsfm("chronos3_univar", timeout=240.0, **common)
                self.assertEqual(broker._warmup_failures, {})

                # 2. Short-cap probe timeout trips circuit breaker ONLY for <=240s, never 600s.
                mode["kind"] = "cap_timeout"
                with self.assertRaises(TimeoutError):
                    broker.warmup_stage_tsfm("chronos3_univar", timeout=240.0, **common)
                with self.assertRaises(RuntimeError) as ctx:
                    broker.warmup_stage_tsfm("chronos3_univar", timeout=200.0, **common)
                self.assertIn("circuit breaker", str(ctx.exception))

                # Full 600s warmup bypasses shorter 240s probe failure and clears failure record on success.
                res = broker.warmup_stage_tsfm("chronos3_univar", timeout=600.0, **common)
                self.assertFalse(res["cache_hit"])
                self.assertEqual(res["forecasts"].shape, (2, 1, 1))
                self.assertEqual(broker._warmup_failures, {})

                # 3. _warmup_key_lock honors deadline instead of blocking indefinitely.
                held = threading.Event()
                release = threading.Event()

                def holder() -> None:
                    with broker._warmup_key_lock(("root", "key_wait")):
                        held.set()
                        release.wait(timeout=5.0)

                t = threading.Thread(target=holder, daemon=True)
                t.start()
                self.assertTrue(held.wait(timeout=2.0))
                t0 = time.monotonic()
                try:
                    with (
                        self.assertRaises(TimeoutError),
                        broker._warmup_key_lock(("root", "key_wait"), deadline=time.monotonic() + 0.35),
                    ):
                        pass
                    self.assertLess(time.monotonic() - t0, 2.0)
                finally:
                    release.set()
                    t.join(timeout=2.0)
            finally:
                broker.close()

    def test_evolver_disables_discovery_when_web_search_disabled_even_for_deepseek(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ledger_path = td / "ledger.sqlite3"
            Ledger(ledger_path).close()
            bench = synthetic_bench()
            suite = SimpleNamespace(
                id="synthetic",
                digest="sd",
                train=[bench.task.id],
                holdout=[],
                gates=SuiteGates(test="t", confidence=0.95),
                tasks=lambda _kind: [bench.task],
            )
            discover_called = {"n": 0}

            def fake_discover(*_a, **_kw):
                discover_called["n"] += 1
                raise AssertionError("_discover_methods must not run when ECOGYM_DISABLE_WEB_SEARCH=1")

            fake_session = SimpleNamespace(
                status="finished", seconds=1.0, tokens=10, metered_tokens=10,
                llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0,
                final_text="done", trajectory={"dir": str(td / "traj")}, activity={},
                upstream_error="", continuations=0, asleep_seconds=0.0, stalled_seconds=0.0,
                queued_seconds=0.0, lost_seconds=0.0, extended_seconds=0.0, unsettled=0,
                degenerate_aborts=0, token_budget_refused=False, tool_loop_aborted=False,
                exit_code=0, killed=False, to_dict=lambda: {"status": "finished", "activity": {}},
            )
            fake_runtime = SimpleNamespace(
                python=Path(sys.executable), python_roots=(), dsh=Path("/bin/true"),
                node_root=Path("/usr"), model_python=None, model_python_roots=(),
            )
            with patch.dict(
                os.environ,
                {
                    "ECOGYM_HOME": str(td / "home"),
                    "ECOGYM_SCRATCH": str(td / "scratch"),
                    "ECOGYM_DISABLE_WEB_SEARCH": "1",
                    "DEEPSEEK_API_KEY": "sk-test-12345678901234567890",
                },
            ), patch("ecogym.evolution.evolver.discover_runtime", return_value=fake_runtime), \
                 patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)), \
                 patch("ecogym.evolution.evolver.build_data_atlas", return_value=SimpleNamespace(
                     discovery_bullets=(), markdown="", summary_lines=(),
                 )), \
                 patch("ecogym.evolution.evolver._discover_methods", side_effect=fake_discover), \
                 patch("ecogym.evolution.evolver.run_agent", return_value=fake_session):
                incumbent = resolve("seed")
                view = {
                    "run_id": "evo:ds1",
                    "config": {"method_research": "autonomous", "use_prior_runs": False},
                    "suite": {"id": "synthetic", "train": [bench.task.id]},
                    "seed": {"digest": incumbent.digest, "name": "seed"},
                    "incumbent": incumbent.digest,
                    "rounds": [],
                    "adoptions": [],
                    "screens": [],
                    "notes": [],
                }
                out = run_evolver(
                    run_id="evo:ds1",
                    generation=1,
                    incumbent=incumbent,  # type: ignore[arg-type]
                    suite=suite,  # type: ignore[arg-type]
                    tasks=[bench.task],
                    benches={bench.task.id: bench},
                    view=view,
                    ledger_path=ledger_path,
                    settings=EvolverSettings(model="deepseek-chat", minutes=10.0, tokens=100_000, candidates=1),
                    repeats=1,
                    episode_minutes=10.0,
                    episode_tokens=100_000,
                    model="deepseek-chat",
                    limits=Limits(),
                    method_research="autonomous",
                )
            self.assertEqual(discover_called["n"], 0)
            mr = out.get("method_research") or {}
            self.assertFalse(mr.get("web_search"))
            self.assertEqual((mr.get("discovery") or {}).get("status"), "search_unavailable")

    def test_tsfm_guard_handles_zero_indexed_step1_and_cross_module_helpers(self) -> None:
        safe_early_ret = (
            "import time, ecogym_models\n"
            "class Predictor:\n"
            "    def forecast(self, history):\n"
            "        t0 = time.monotonic()\n"
            '        res = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec)\n'
            "        dt = time.monotonic() - t0\n"
            "        if self._tsfm_calls == 0:\n"
            "            self._tsfm_calls += 1\n"
            "            return res\n"
            "        if dt > 5.0:\n"
            "            self._use_tsfm = False\n"
            "        return res\n"
        )
        safe_elif = (
            "import time, ecogym_models\n"
            "class Predictor:\n"
            "    def forecast(self, history):\n"
            "        t0 = time.monotonic()\n"
            '        res = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec)\n'
            "        dt = time.monotonic() - t0\n"
            "        if self._tsfm_calls == 0:\n"
            "            self._tsfm_calls += 1\n"
            "        elif dt > 5.0:\n"
            "            self._use_tsfm = False\n"
            "        return res\n"
        )
        self.assertIsNone(find_tsfm_latency_kill_switch_fn(safe_early_ret))
        self.assertIsNone(find_tsfm_latency_kill_switch_fn(safe_elif))

        cross_files = {
            "ecotk/tsfm.py": (
                "import ecogym_models\n"
                "def query_tsfm(history, spec):\n"
                '    return ecogym_models.forecast_tsfm("chronos3_cov", history, spec)\n'
            ),
            "predictor.py": (
                "import time\n"
                "from ecotk.tsfm import query_tsfm\n"
                "class Predictor:\n"
                "    def forecast(self, history):\n"
                "        t0 = time.monotonic()\n"
                "        res = query_tsfm(history, self.spec)\n"
                "        dt = time.monotonic() - t0\n"
                "        self._tot += dt\n"
                "        self._calls += 1\n"
                "        if self._tot / self._calls > 2.5:\n"
                "            self._use_tsfm = False\n"
                "        return res\n"
            ),
        }
        # Static AST cross-module kill-switch detection retired; runtime black-box tsfm_dropoff catches it
        # identically regardless of module splitting or obfuscation.
        self.assertEqual(find_tsfm_latency_kill_switch_in_files(cross_files), [])
        drop_rep = {
            "status": "ok", "coverage": 1.0, "score": 0.2, "seconds": 1.0,
            "cells": [{"cell": "c0", "skill": 0.2}],
            "tsfm_dropoff": True, "tsfm_first_step_calls": 2,
        }
        audit_warns = builtin_submission_audit(drop_rep, {})
        self.assertTrue(any("forecast_tsfm" in w and "熔断" in w for w in audit_warns), audit_warns)
        tpl_warns = template_warnings(
            {"t0": drop_rep},
            {"t0": {"status": "ok", "coverage": 1.0, "score": 0.1, "seconds": 1.0}},
            main="t0",
            mode_b=True,
        )
        self.assertTrue(any("forecast_tsfm" in w and "熔断" in w for w in tpl_warns), tpl_warns)

    def test_experience_zero_telemetry_unwraps_nested_tasks_and_pareto_folds_not_boolop(self) -> None:
        nested_with_status = {
            "status": "ok",
            "tasks": {
                "t0": {"status": "ok", "model_tool_seconds": 0.0, "model_cache_hits": 0, "model_cache_misses": 0},
            },
        }
        self.assertTrue(_has_zero_model_tool_telemetry(nested_with_status))
        self.assertEqual(
            filter_families_by_runtime_telemetry({"linear_ridge", "tsfm_foundation"}, nested_with_status),
            frozenset({"linear_ridge"}),
        )

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / "predictor.py").write_text(
                'CONFIG = {"use_trees": False}\n'
                "class Predictor:\n"
                "    def fit(self, history):\n"
                '        if not (len(history) > 10 and CONFIG["use_trees"]):\n'
                "            return None\n"
                "        import lightgbm\n"
                "        self.m = lightgbm.LGBMRegressor()\n"
                "    def forecast(self, history):\n"
                "        import numpy as np\n"
                "        return np.linalg.solve([[1.0]], [1.0])\n",
                encoding="utf-8",
            )
            self.assertEqual(extract_model_families(td, require_used=True), frozenset({"linear_ridge"}))

    def test_select_finalists_overlapping_stages_without_explicit_stage_tasks(self) -> None:
        # Overlapping stages without explicit stage_rec["tasks"] must not double-count total_tasks.
        stages_overlap = [
            {
                "stage": 1,
                "candidates": [{"name": "a", "label": "g1r1a", "digest": "da", "behavior": "ba"}],
                "ranking": [{
                    "name": "a", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                    "mean_delta": 0.02,
                    "task_deltas": [{"task": f"t{i}", "incumbent": 0.1, "delta": 0.02} for i in range(4)],
                }],
            },
            {
                "stage": 2,
                "candidates": [{"name": "a2", "label": "g1r1a", "digest": "da", "behavior": "ba",
                                "carried_leader": True}],
                "ranking": [{
                    "name": "a2", "beats_incumbent": True, "paired": 4, "better": 4, "total_tasks": 4,
                    "mean_delta": 0.02,
                    "task_deltas": [{"task": f"t{i}", "incumbent": 0.1, "delta": 0.02} for i in range(4)],
                }],
            },
        ]
        chosen = select_finalists(stages_overlap, limit=2)
        self.assertEqual([c["digest"] for c in chosen], ["da"])

        # Partial 1/4 crash candidate without explicit stage_rec["tasks"] is STILL rejected.
        stages_partial = [{
            "stage": 1,
            "candidates": [{"name": "p", "label": "g1r1p", "digest": "dp", "behavior": "bp"}],
            "ranking": [{
                "name": "p", "beats_incumbent": False, "paired": 1, "better": 1, "total_tasks": 4,
                "mean_delta": 0.08,
                "task_deltas": [{"task": "t0", "incumbent": 0.1, "delta": 0.08}],
            }],
        }]
        self.assertEqual(select_finalists(stages_partial, limit=2), [])

    def test_tabpfn_25_cpu_fallback_updates_backend_and_reuses_cpu_for_remaining_columns(self) -> None:
        from ecogym.episodes.models import worker_main

        seen_devices: list[str] = []

        class FakeTabPFNRegressor:
            def __init__(self, device="auto", random_state=0, ignore_pretraining_limits=False):
                self.device = device
                self.random_state = random_state
                self.ignore_pretraining_limits = ignore_pretraining_limits
                seen_devices.append(device)

            def fit(self, X, y):
                del X, y
                if self.device == "cuda":
                    raise RuntimeError("CUDA OOM")
                return self

            def predict(self, X):
                return np.zeros(X.shape[0], dtype=np.float32)

        fake_mod = types.ModuleType("tabpfn")
        fake_mod.TabPFNRegressor = FakeTabPFNRegressor  # type: ignore[attr-defined]

        x = np.ones((12, 3), dtype=np.float64)
        y = np.ones((12, 2), dtype=np.float64)
        with patch.dict(sys.modules, {"tabpfn": fake_mod}):
            entry = worker_main._fit_tabular_estimator("tabpfn_25", x, y, device="cuda", config={}, seed=0)
        self.assertEqual(entry["backend"], "tabpfn:cpu")
        # Col 0 fails on cuda -> falls back to cpu; col 1 goes straight to cpu without failing on cuda again.
        self.assertEqual(seen_devices, ["cuda", "cpu", "cpu"])


class V14LiveAuditFollowupFixesTests(unittest.TestCase):
    """Regression tests for fixes derived from the V9-V14 day-by-day & live V14 audit."""

    def test_tabpfn_v2_default_kv_cache_and_graceful_fallback(self) -> None:
        from ecogym.episodes.models import worker_main

        attempts: list[tuple[str, str | None]] = []

        class _MV:
            V2 = "v2"

        class _FakeTabPFN:
            def __init__(self, device="cpu", random_state=0, ignore_pretraining_limits=False, fit_mode=None):
                self.device = device
                self.fit_mode = fit_mode
                self.ignore_pretraining_limits = ignore_pretraining_limits
                attempts.append((device, fit_mode))

            @classmethod
            def create_default_for_version(cls, version, **kwargs):
                assert version == "v2"
                return cls(**kwargs)

            def fit(self, X, y):
                del X, y
                if self.device == "cuda" and self.fit_mode == "fit_with_cache":
                    raise RuntimeError("KV cache OOM")
                return self

            def predict(self, X):
                return np.zeros(X.shape[0], dtype=np.float32)

        fake_mod = types.ModuleType("tabpfn")
        fake_mod.TabPFNRegressor = _FakeTabPFN  # type: ignore[attr-defined]
        fake_const = types.ModuleType("tabpfn.constants")
        fake_const.ModelVersion = _MV  # type: ignore[attr-defined]

        x = np.ones((16, 4), dtype=np.float64)
        y = np.ones((16, 2), dtype=np.float64)
        # 1) When fit_with_cache succeeds (on CPU here), kv_cache=True is reported.
        with patch.dict(sys.modules, {"tabpfn": fake_mod, "tabpfn.constants": fake_const}):
            entry_ok = worker_main._fit_tabular_estimator("tabpfn_v2", x, y, device="cpu", config={}, seed=0)
        self.assertEqual(entry_ok["backend"], "tabpfn_v2:cpu")
        self.assertTrue(entry_ok["kv_cache"])
        self.assertEqual(attempts, [("cpu", "fit_with_cache"), ("cpu", "fit_with_cache")])

        # 2) When fit_with_cache OOMs on cuda, falls back to default fit_mode on cuda (NOT cpu),
        # and remaining columns skip repeating the failed fit_with_cache attempt.
        attempts.clear()
        with patch.dict(sys.modules, {"tabpfn": fake_mod, "tabpfn.constants": fake_const}):
            entry_fb = worker_main._fit_tabular_estimator("tabpfn_v2", x, y, device="cuda", config={}, seed=0)
        self.assertEqual(entry_fb["backend"], "tabpfn_v2:cuda")
        self.assertFalse(entry_fb["kv_cache"])
        self.assertEqual(attempts, [("cuda", "fit_with_cache"), ("cuda", None), ("cuda", None)])

        # 3) Explicit caller fit_mode override is respected.
        attempts.clear()
        with patch.dict(sys.modules, {"tabpfn": fake_mod, "tabpfn.constants": fake_const}):
            entry_ov = worker_main._fit_tabular_estimator(
                "tabpfn_v2", x, y[:, :1], device="cuda", config={"fit_mode": "low_memory"}, seed=0
            )
        self.assertEqual(attempts, [("cuda", "low_memory")])
        self.assertFalse(entry_ov["kv_cache"])

    def test_judge_shim_request_inline_arrays_zero_disk_and_nan_safe(self) -> None:
        import importlib.util

        from ecogym.episodes.models.broker import _decode_inline_arrays
        from ecogym.episodes.models.client_shim import JUDGE_IPC_DIR_ENV, JUDGE_RPC_ENV, install_judge_shim

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shim_path = install_judge_shim(root)
            ipc_dir = root / "fresh_ipc"
            seen_payloads: list[dict] = []

            class _FakeRpc(types.ModuleType):
                def call(self, method, payload):
                    seen_payloads.append({"method": method, "payload": payload})
                    # Validate strict RFC JSON serialization (allow_nan=False) as predictor_runner.py does
                    wire = json.dumps(payload, allow_nan=False).encode("utf-8")
                    assert len(wire) < 2048
                    if "arrays_inline" in payload:
                        decoded = _decode_inline_arrays(payload["arrays_inline"])
                        x_arr = decoded["X_test"]
                        assert np.isnan(x_arr[0, 1]) and x_arr[0, 0] == 1.5
                        return {
                            "ok": True,
                            "result": {
                                "predictions_inline": [0.25],
                                "shape": [1],
                                "dtype": "float64",
                            },
                        }
                    # Fallback .npz path for ±inf
                    assert "ipc_file" in payload
                    return {
                        "ok": True,
                        "result": {"predictions_inline": [0.5], "shape": [1], "dtype": "float64"},
                    }

            spec = importlib.util.spec_from_file_location("_test_inline_req_shim", shim_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            fake_rpc = _FakeRpc("_ecogym_judge_rpc")
            env = {JUDGE_RPC_ENV: "1", JUDGE_IPC_DIR_ENV: str(ipc_dir)}
            with patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}), patch.dict(os.environ, env, clear=False):
                out_nan = mod.predict_tabular("h1", np.array([[1.5, np.nan, -2.0]], dtype=np.float64))
                self.assertEqual(out_nan.tolist(), [0.25])
                self.assertIn("arrays_inline", seen_payloads[0]["payload"])
                self.assertNotIn("ipc_file", seen_payloads[0]["payload"])
                # Zero disk I/O: ipc_dir was not even created for inline request + inline response!
                self.assertFalse(ipc_dir.exists())

                # ±inf falls back cleanly to .npz ipc_file
                out_inf = mod.predict_tabular("h1", np.array([[1.5, np.inf, -2.0]], dtype=np.float64))
                self.assertEqual(out_inf.tolist(), [0.5])
                self.assertIn("ipc_file", seen_payloads[1]["payload"])

            # Broker rejects forbidden object dtype in arrays_inline
            with self.assertRaises(ValueError):
                _decode_inline_arrays({"X_test": {"data": ["a"], "shape": [1], "dtype": "object"}})

    def test_unbatched_tabular_predict_ast_guardrail(self) -> None:
        from ecogym.episodes.tools import builtin_submission_audit, find_unbatched_tabular_predict_in_files
        from ecogym.evolution.evolver import template_warnings

        # Static AST unbatched-tabular heuristic was retired in favor of runtime telemetry
        # (tabular_calls / stage_steps > target_count), which is invariant to helper wrapping.
        self.assertEqual(find_unbatched_tabular_predict_in_files({"predictor.py": "pass\n"}), [])
        unbatched_rep = {
            "status": "ok", "coverage": 1.0, "score": 0.2, "seconds": 1.0,
            "cells": [{"cell": "t0@1", "skill": 0.2}, {"cell": "t1@1", "skill": 0.2}],
            "tabular_calls": 60, "stage_steps": 10, "target_count": 2,
        }
        batched_rep = {
            "status": "ok", "coverage": 1.0, "score": 0.2, "seconds": 1.0,
            "cells": [{"cell": "t0@1", "skill": 0.2}, {"cell": "t1@1", "skill": 0.2}],
            "tabular_calls": 20, "stage_steps": 10, "target_count": 2,
        }
        audit_warns = builtin_submission_audit(unbatched_rep, {})
        self.assertTrue(any("predict_tabular_batch" in w for w in audit_warns), audit_warns)
        self.assertEqual(builtin_submission_audit(batched_rep, {}), [])

        ev_warns = template_warnings({"t0": unbatched_rep}, {"t0": {"status": "ok", "score": 0.1}}, main="t0")
        self.assertTrue(any("predict_tabular_batch" in w for w in ev_warns), ev_warns)

    def test_tool_loop_breaker_distinct_multiline_python_scripts_not_aborted(self) -> None:
        from ecogym.episodes.gateway import _ToolLoopBreaker

        def _bash(cmd: str) -> dict:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }

        header = (
            "python3 - <<'PY'\n"
            "import json, math, pathlib\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from sklearn.linear_model import Ridge\n"
            "df = pd.read_parquet('data/visible.parquet')\n"
        )
        self.assertGreater(len(header), 160)
        breaker = _ToolLoopBreaker(repeat_threshold=10, noop_threshold=6)
        # 15 distinct Python EDA/ablation heredocs sharing an identical >160-char header must NOT trip.
        for idx in range(15):
            script = f"{header}print('exp_{idx}', float(df.iloc[:, {idx % 3}].mean() + {idx * 0.1}))\nPY"
            self.assertIsNone(breaker.observe(_bash(script)))

        # Repeating the exact same long script 10 times STILL trips Rule 1.
        same_script = f"{header}print('stuck')\nPY"
        hit = None
        for _ in range(10):
            hit = breaker.observe(_bash(same_script))
        self.assertIsNotNone(hit)

    def test_auto_fast_track_saturated_floor_covers_mid_score_strong_templates(self) -> None:
        from ecogym.evolution.loop import (
            AUTO_FAST_TRACK_DEFAULT_MIN_DELTA,
            AUTO_FAST_TRACK_MIN_KEEP,
            _auto_fast_track_status,
        )

        self.assertEqual(AUTO_FAST_TRACK_MIN_KEEP, 0.60)
        self.assertEqual(AUTO_FAST_TRACK_DEFAULT_MIN_DELTA, 0.005)

        def _round(gen: int, kept: int, total: int, tpl: float, over: float) -> dict:
            eps = [
                {
                    "episode": f"ep:g{gen}-{i}",
                    "harness": "inc1",
                    "role": "incumbent",
                    "task": f"t{i % 4}",
                    "status": "finished",
                    "score": tpl + over,
                    "predictions": f"/tmp/g{gen}-{i}.npz",
                    "score_status": "ok",
                    "scored_start": i < kept,
                    "fast_track": False,
                }
                for i in range(total)
            ]
            tasks = {
                f"t{i}": {"template": {"status": "ok", "score": tpl}, "episode_over_template": over}
                for i in range(4)
            }
            return {
                "generation": gen,
                "finished": True,
                "incumbent": "inc1",
                "incumbent_after": "inc1",
                "plan": {"fast_track": False},
                "episodes": eps,
                "template_attribution": {"arms": {"incumbent": {"harness": "inc1", "tasks": tasks}}},
            }

        # Mirrors V11 Greenhouse G5: 11/16 (69%) kept, tpl=0.1872, over=+0.0003 -> triggers VOI fast-track!
        ok_mid, reason_mid = _auto_fast_track_status(
            {"incumbent": "inc1", "rounds": [_round(5, 11, 16, 0.1872, 0.0003)]}
        )
        self.assertTrue(ok_mid)
        self.assertIn("内循环已饱和", reason_mid)

        # Score-scale-independent VOI: when agents genuinely beat a weak template (+0.012 >= min_delta),
        # stay in agent mode; when agents lose (-0.002 < min_delta) with 75% keep, VOI fast-tracks cleanly.
        ok_weak_gain, _ = _auto_fast_track_status({"incumbent": "inc1", "rounds": [_round(2, 12, 16, 0.12, +0.012)]})
        self.assertFalse(ok_weak_gain)
        ok_weak_sat, _ = _auto_fast_track_status({"incumbent": "inc1", "rounds": [_round(2, 12, 16, 0.12, -0.002)]})
        self.assertTrue(ok_weak_sat)

    def test_sse_keepalive_and_empty_delta_pings_do_not_prevent_idle_timeout(self) -> None:
        import contextlib
        import http.client
        import http.server
        import threading
        import time

        from ecogym.episodes.gateway import Gateway

        stop_evt = threading.Event()

        class _KeepaliveOnlyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # Emit one real token, then stall while emitting only SSE keepalive comments & empty deltas.
                first = b'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
                with contextlib.suppress(OSError):
                    self.wfile.write(first)
                    self.wfile.flush()
                while not stop_evt.is_set():
                    time.sleep(0.05)
                    try:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{}}]}\n\n')
                        self.wfile.flush()
                    except OSError:
                        break

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _KeepaliveOnlyHandler)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(stop_evt.set)
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "llm.jsonl",
                upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                upstream_timeout=5.0,
                stream_timeout=0.35,
                call_timeout=5.0,
                stream_call_timeout=10.0,
            ).start()
            self.addCleanup(gw.close)
            t0 = time.monotonic()
            conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/deepseek/v1/chat/completions",
                    body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}),
                    headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                with contextlib.suppress(http.client.IncompleteRead, OSError):
                    resp.read()
            finally:
                conn.close()
                stop_evt.set()
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.5, "keepalive-only SSE stream must abort at stream_timeout, not hang")
            self.assertEqual(gw.failed, 1)
            self.assertIn("idle timeout", gw.last_failure or "")

    def test_reused_keepalive_write_timeout_retries_once_on_fresh_socket(self) -> None:
        import http.client
        import http.server
        import threading

        from ecogym.episodes.gateway import Gateway

        class _OkHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                payload = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "llm.jsonl",
                upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
            ).start()
            self.addCleanup(gw.close)

            # Inject a half-open pooled connection whose write (request) raises TimeoutError.
            class _DeadWriteConn:
                sock = None

                def request(self, *args, **kwargs):
                    raise TimeoutError("The write operation timed out")

                def close(self) -> None:
                    pass

            pool_key = ("http", "127.0.0.1", upstream.server_address[1], "")
            gw._pool.release(pool_key, _DeadWriteConn())  # type: ignore[arg-type]

            conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
            try:
                conn.request(
                    "POST",
                    "/deepseek/v1/chat/completions",
                    body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
                    headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
            finally:
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertEqual(body["choices"][0]["message"]["content"], "ok")
            self.assertEqual(gw.answered, 1)
            self.assertEqual(gw.failed, 0)

    def test_tool_loop_breaker_paginated_reads_allowed_but_identical_reads_caught(self) -> None:
        from ecogym.episodes.gateway import _ToolLoopBreaker

        def _read(offset: int) -> dict:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps(
                                    {"file_path": "/workspace/data/notes.md", "offset": offset, "limit": 100}
                                ),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }

        breaker = _ToolLoopBreaker(repeat_threshold=10, noop_threshold=6)
        for page in range(15):
            self.assertIsNone(breaker.observe(_read(page * 100 + 1)))

        hit = None
        for _ in range(10):
            hit = breaker.observe(_read(1))
        self.assertIsNotNone(hit)

    def test_unbatched_tabular_ast_guardrail_precision_and_recall_edge_cases(self) -> None:
        from ecogym.episodes.tools import find_unbatched_tabular_predict_in_files

        # FP guard 1: clean batched TabPFN wrapper outside loop + sklearn ridge helper inside nested loop
        clean_coexist = (
            "import numpy as np\n"
            "import ecogym_models\n"
            "class _TabPFNWrap:\n"
            "    def predict(self, X): return ecogym_models.predict_tabular(self.h, X)\n"
            "class Predictor:\n"
            "    def _ridge_fallback(self, model, x): return model.predict(x)\n"
            "    def forecast(self, history):\n"
            "        tp = self.tab_wrap.predict(np.zeros((4, 8)))\n"
            "        out = {}\n"
            "        for ti, t in enumerate(self.targets):\n"
            "            out[t] = [\n"
            "                0.5 * tp[ti] + 0.5 * self._ridge_fallback(self.ridge[t][h], self._x(t, h))\n"
            "                for h in self.horizons\n"
            "            ]\n"
            "        return out\n"
        )
        self.assertEqual(find_unbatched_tabular_predict_in_files({"predictor.py": clean_coexist}), [])

        # FP guard 2: 1-level horizon loop with batched (n_targets, F) + unrelated scaler.reshape(1, -1)
        clean_horizon = (
            "import numpy as np\n"
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def forecast(self, history):\n"
            "        out = {t: [] for t in self.targets}\n"
            "        for h in self.horizons:\n"
            "            x0 = self.scaler.transform(self._meta(h).reshape(1, -1))\n"
            "            X_batch = np.vstack([self._feat(t, h, x0) for t in self.targets])\n"
            "            preds = ecogym_models.predict_tabular(self.handles[h], X_batch)\n"
            "            for i, t in enumerate(self.targets): out[t].append(float(preds[i]))\n"
            "        return out\n"
        )
        self.assertEqual(find_unbatched_tabular_predict_in_files({"predictor.py": clean_horizon}), [])

        # FN fix 1: nested dict/list comprehension calling predict_tabular per (t, h)
        bad_comp = (
            "import numpy as np\n"
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def forecast(self, history):\n"
            "        return {\n"
            "            t: [float(ecogym_models.predict_tabular(self.handles[h], np.array([self._feat(t, h)]))[0])\n"
            "                for h in self.horizons]\n"
            "            for t in self.targets\n"
            "        }\n"
        )
        # Static AST unbatched-tabular detection retired; runtime telemetry handles both comprehensions & wrappers.
        self.assertEqual(find_unbatched_tabular_predict_in_files({"predictor.py": bad_comp}), [])
        from ecogym.episodes.tools import runtime_blackbox_warnings

        self.assertTrue(
            runtime_blackbox_warnings({"tabular_calls": 30, "stage_steps": 10, "target_count": 2})
        )
        self.assertEqual(
            runtime_blackbox_warnings({"tabular_calls": 20, "stage_steps": 10, "target_count": 2}),
            [],
        )

    def test_inline_ipc_validation_wire_cap_and_handle_judge_call_error_envelope(self) -> None:
        import importlib.util

        from ecogym.episodes.models.artifacts import ArtifactStore
        from ecogym.episodes.models.broker import ModelBroker, _decode_inline_arrays
        from ecogym.episodes.models.cache import ModelCache
        from ecogym.episodes.models.client_shim import JUDGE_IPC_DIR_ENV, JUDGE_RPC_ENV, install_judge_shim

        for bad_dtype in ("complex128", "complex64", "object", "not_a_dtype"):
            with self.assertRaises(ValueError):
                _decode_inline_arrays({"X_test": {"data": [1], "shape": [1], "dtype": bad_dtype}})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                # Malformed arrays_inline must return an error envelope (never raise uncaught out of handle_judge_call).
                resp = broker.handle_judge_call(
                    "predict_tabular",
                    {"handle": "h1", "arrays_inline": {"X_test": {"data": [1], "shape": [1], "dtype": "complex128"}}},
                    session_id="s1",
                    ipc_dir=root / "ipc",
                    stage="model_selection",
                    columns=("t0",),
                    fit_time=np.arange(4, dtype=np.int64),
                    fit_values=np.zeros((4, 1)),
                    stage_time=np.arange(4, 6, dtype=np.int64),
                    stage_values=np.zeros((2, 1)),
                    step="1h",
                    spec={"targets": ["t0"], "horizons": [1]},
                    position=0,
                )
                self.assertFalse(resp["ok"])
                self.assertIn("unsupported inline array dtype", str(resp["error"]))
            finally:
                broker.close()

            # Oversized metadata + small array falls back to .npz so wire JSON stays strictly < 2048 B.
            shim_path = install_judge_shim(root)
            seen: list[dict] = []

            class _FakeRpc(types.ModuleType):
                def call(self, method, payload):
                    seen.append(payload)
                    self.wire_len = len(json.dumps(payload, allow_nan=False).encode("utf-8"))
                    return {"ok": True, "result": {"handle": "h_big"}}

            spec = importlib.util.spec_from_file_location("_test_wire_cap_shim", shim_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            fake_rpc = _FakeRpc("_ecogym_judge_rpc")
            env = {JUDGE_RPC_ENV: "1", JUDGE_IPC_DIR_ENV: str(root / "ipc_wire")}
            big_cfg = {f"param_{i}": "v" * 40 for i in range(32)}
            with patch.dict(sys.modules, {"_ecogym_judge_rpc": fake_rpc}), patch.dict(os.environ, env, clear=False):
                h = mod.fit_tabular("builtin_ridge_mlp", np.ones((4, 4)), np.ones((4,)), config=big_cfg)
            self.assertEqual(h, "h_big")
            self.assertIn("ipc_file", seen[0])
            self.assertNotIn("arrays_inline", seen[0])
            self.assertLess(fake_rpc.wire_len, 2048)

            # Exercise empty (0, 4), 0-d scalar, float32+NaN, int64, and bool inline round-trips.
            for arr in (
                np.zeros((0, 4), dtype=np.float64),
                np.array(3.25, dtype=np.float64),
                np.array([[1.5, np.nan]], dtype=np.float32),
                np.array([[1, 2, 3]], dtype=np.int64),
                np.array([[True, False]], dtype=np.bool_),
            ):
                enc = mod._try_encode_inline_arrays({"x": arr})
                self.assertIsNotNone(enc)
                dec = _decode_inline_arrays(enc)["x"]
                self.assertEqual(dec.shape, arr.shape)
                self.assertEqual(dec.dtype, arr.dtype)
                self.assertTrue(np.array_equal(dec, arr, equal_nan=True))

    def test_tabpfn_kv_cache_flag_false_on_partial_column_fallback(self) -> None:
        from ecogym.episodes.models import worker_main

        class _MV:
            V2 = "v2"

        class _PartialKVTabPFN:
            fit_calls = 0

            def __init__(self, device="cpu", random_state=0, ignore_pretraining_limits=False, fit_mode=None):
                self.fit_mode = fit_mode

            @classmethod
            def create_default_for_version(cls, version, **kwargs):
                return cls(**kwargs)

            def fit(self, X, y):
                type(self).fit_calls += 1
                # Col 0 succeeds with fit_with_cache; col 1 OOMs with fit_with_cache and falls back.
                if type(self).fit_calls == 2 and self.fit_mode == "fit_with_cache":
                    raise RuntimeError("OOM on second target")
                return self

            def predict(self, X):
                return np.zeros(X.shape[0], dtype=np.float32)

        fake_mod = types.ModuleType("tabpfn")
        fake_mod.TabPFNRegressor = _PartialKVTabPFN  # type: ignore[attr-defined]
        fake_const = types.ModuleType("tabpfn.constants")
        fake_const.ModelVersion = _MV  # type: ignore[attr-defined]

        x = np.ones((12, 3), dtype=np.float64)
        y = np.ones((12, 2), dtype=np.float64)
        with patch.dict(sys.modules, {"tabpfn": fake_mod, "tabpfn.constants": fake_const}):
            entry = worker_main._fit_tabular_estimator("tabpfn_v2", x, y, device="cuda", config={}, seed=0)
        self.assertEqual(entry["backend"], "tabpfn_v2:cuda")
        self.assertFalse(entry["kv_cache"])


class TestV14OvernightAuditFixes(unittest.TestCase):
    """Regression tests for P0/P1 bottlenecks uncovered in the 2026-12-15 overnight V14 live audit."""

    def test_standalone_tabular_no_nan_bridge_robust_scale_and_probe_parity(self) -> None:
        import importlib.util
        import math

        from ecogym.domains import load_domains
        from ecogym.episodes.models.worker_main import BuiltinRidgeMLPModel
        from ecogym.evaluation.harness import Bench
        from ecogym.evolution.evolver import EvolverTools, calibration_fit_prefix_data
        from ecogym.task.spec import task_spec
        from ecogym.task.suite import suite_spec

        # 1. Synthetic episodic NaN-gap + flat plateau jump: zero cross-gap samples, bounded y in [-5, 5],
        #    and shared-target one-hot distinguishes targets cleanly.
        t0 = np.concatenate([
            np.full(10, 100.0),
            np.array([100.0, 105.0, 110.0, 120.0]),
            np.array([np.nan, np.nan]),
            np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
        ])
        t1 = np.concatenate([
            np.full(10, 5.0),
            np.array([5.0, 4.5, 4.0, 3.5]),
            np.array([np.nan, np.nan]),
            np.array([50.0, 49.0, 48.0, 47.0, 46.0, 45.0]),
        ])
        ex0 = np.linspace(0.0, 1.0, len(t0))
        vals = np.column_stack([t0, t1, ex0])
        item = {
            "task_id": "synth_ep",
            "stage": "calibration_fit_prefix",
            "columns": ("t0", "t1", "ex0"),
            "values": vals,
            "spec": {"targets": ["t0", "t1"], "horizons": [1, 2]},
        }
        payload, ci, schema = EvolverTools._prepare_standalone_train_data(
            [item], is_sequence=False, feature_schema={}
        )
        self.assertTrue(ci)
        X, y = payload["X_train"], payload["y_train"]
        self.assertEqual(schema["shared_targets"], ["t0", "t1"])
        self.assertEqual(schema["shared_exog"], ["ex0"])
        self.assertIn("target_scales", schema)
        self.assertGreater(schema["global_target_scale"], 0.0)
        # 9 base lag features + 2 target one-hot + 2 * 1 shared_exog = 13
        self.assertEqual(X.shape[1], 9 + 2 + 2)
        self.assertTrue(np.all(np.isfinite(X)))
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertLessEqual(float(np.max(np.abs(y))), 5.0)
        self.assertLessEqual(float(np.max(np.abs(X))), 10.0)

        # Verify generated probe template aligns feature shapes for both known and unseen targets & clips dz.
        with tempfile.TemporaryDirectory() as td:
            tpl_dir = Path(td) / "tpl"
            EvolverTools._render_artifact_probe_template(
                tpl_dir,
                "a" * 64,
                "tabular_regressor",
                "art_test",
                is_sequence=False,
                channel_independent=True,
                feature_schema=schema,
            )
            seen_shapes: list[tuple[int, ...]] = []
            fake_em = types.ModuleType("ecogym_models")

            def _fake_pred(digest, data):
                arr = np.asarray(data["X_test"], dtype=np.float64)
                seen_shapes.append(arr.shape)
                # Return huge +999 to verify probe clips dz to [-5, 5]
                return np.full(arr.shape[0], 999.0, dtype=np.float64)

            fake_em.predict_artifact = _fake_pred  # type: ignore[attr-defined]
            spec_mod = importlib.util.spec_from_file_location("_test_probe_tpl", tpl_dir / "predictor.py")
            assert spec_mod is not None and spec_mod.loader is not None
            mod = importlib.util.module_from_spec(spec_mod)

            class _FakeCol:
                def __init__(self, arr):
                    self._arr = np.asarray(arr, dtype=np.float64)

                def to_numpy(self, dtype=np.float64, copy=False):
                    return np.asarray(self._arr, dtype=dtype)

            class _FakeFrame:
                def __init__(self, data):
                    self._d = {k: _FakeCol(v) for k, v in data.items()}
                    self.columns = list(data.keys())

                def __len__(self):
                    return len(next(iter(self._d.values()))._arr)

                def __getitem__(self, key):
                    return self._d[key]

            with patch.dict(sys.modules, {"ecogym_models": fake_em}):
                spec_mod.loader.exec_module(mod)
                pred = mod.Predictor({"targets": ["t0", "unseen_target"], "horizons": [1, 2]})
                hist = _FakeFrame({"t0": t0[-5:], "unseen_target": t1[-5:], "ex0": ex0[-5:]})
                out = pred.forecast(hist)
            self.assertEqual(seen_shapes, [(4, X.shape[1])])
            self.assertEqual(len(out["t0"]), 2)
            self.assertEqual(len(out["unseen_target"]), 2)
            # Clipped dz <= 5.0 * scale, nowhere near +999 * scale
            self.assertLess(out["t0"][0] - float(t0[-1]), 100.0)

        # 2. Real microcosm.community@1 prefix: y stays bounded [-5, 5] and BuiltinRidgeMLP achieves positive skill.
        load_domains()
        suite = suite_spec("microcosm.community@1")
        benches = [Bench.open(task_spec(tid)) for tid in suite.train]
        prefix_items = [calibration_fit_prefix_data(b) for b in benches]
        mc_payload, _, mc_schema = EvolverTools._prepare_standalone_train_data(
            prefix_items, is_sequence=False, feature_schema={}
        )
        mc_x, mc_y = mc_payload["X_train"], mc_payload["y_train"]
        self.assertLessEqual(float(np.max(np.abs(mc_y))), 5.0)
        self.assertLess(float(np.std(mc_y)), 2.5)
        self.assertEqual(len(mc_schema["shared_targets"]), 4)
        mdl = BuiltinRidgeMLPModel(seed=0)
        mdl.fit(mc_x, mc_y)
        # Spot-check calibration_uq on the first microcosm task for positive skill (was -6.58 before fix).
        b0 = benches[0]
        st = b0.stage("calibration_uq")
        cols = list(b0.frame.columns.keys())
        col_idx = {c: i for i, c in enumerate(cols)}
        vals0 = np.column_stack([b0.frame.columns[c] for c in cols])
        sh_ex = mc_schema["shared_exog"]
        sh_t = mc_schema.get("target_onehot_names") or mc_schema["shared_targets"]
        t_scales = mc_schema["target_scales"]
        g_scale = mc_schema["global_target_scale"]
        ex_med = np.asarray(mc_schema["exog_med"], dtype=np.float64)
        ex_std = np.asarray(mc_schema["exog_std"], dtype=np.float64)
        ex_idx = [col_idx[c] for c in sh_ex]
        se_model, se_base = 0.0, 0.0
        for o in np.searchsorted(b0.frame.time, st.origins.time):
            o = int(o)
            cur = np.where(np.isfinite(vals0[o, ex_idx]), vals0[o, ex_idx], ex_med)
            prv = np.where(np.isfinite(vals0[max(0, o - 1), ex_idx]), vals0[max(0, o - 1), ex_idx], cur)
            ex_tail = np.concatenate([
                np.clip((cur - ex_med) / ex_std, -10.0, 10.0),
                np.clip((cur - prv) / ex_std, -10.0, 10.0),
            ])
            for t_name in b0.task.target_names:
                ser = vals0[: o + 1, col_idx[t_name]]
                sf = 0.20 * float(t_scales.get(t_name, g_scale))
                for h in b0.task.horizons:
                    if o + h >= len(vals0) or not np.isfinite(vals0[o : o + h + 1, col_idx[t_name]]).all():
                        continue
                    built = EvolverTools._channel_lag_features(ser, o, h, scale_floor=sf)
                    assert built is not None
                    f, last, sc = built
                    oh = np.zeros(len(sh_t), dtype=np.float64)
                    if t_name in sh_t:
                        oh[sh_t.index(t_name)] = 1.0
                    row = np.concatenate([f, oh, ex_tail])[None, :]
                    dz = max(-5.0, min(5.0, float(np.asarray(mdl.predict(row)).ravel()[0])))
                    y_true = float(vals0[o + h, col_idx[t_name]])
                    se_model += (last + dz * sc - y_true) ** 2
                    se_base += (last - y_true) ** 2
        self.assertGreater(1.0 - math.sqrt(se_model / se_base), 0.05)

    def test_auto_fast_track_saturated_gain_cap_and_slow_template_stall_guard(self) -> None:
        from ecogym.evolution.loop import (
            AUTO_FAST_TRACK_DEFAULT_MIN_DELTA,
            FAST_TRACK_STALL_RESET,
            Evolution,
            EvolveConfig,
            _auto_fast_track_status,
            _recent_fast_track_median_seconds,
        )

        self.assertEqual(AUTO_FAST_TRACK_DEFAULT_MIN_DELTA, 0.005)

        def _agent_round(gen: int, inc: str, kept: int, total: int, tpl: float, over: float) -> dict:
            eps = [
                {
                    "role": "incumbent", "harness": inc, "task": f"t{i % 8}", "status": "finished",
                    "score": tpl + over, "scored_start": i < kept, "fast_track": False,
                    "predictions": f"p{i}.npz", "score_status": "ok",
                }
                for i in range(total)
            ]
            tattr = {
                "arms": {
                    "incumbent": {
                        "harness": inc,
                        "tasks": {
                            f"t{i}": {"template": {"status": "ok", "score": tpl}, "episode_over_template": over}
                            for i in range(8)
                        },
                    }
                }
            }
            return {
                "generation": gen, "finished": True, "incumbent": inc, "incumbent_after": inc,
                "episodes": eps, "template_attribution": tattr,
            }

        def _ft_round(gen: int, inc: str, seconds: float | None) -> dict:
            eps = [
                {
                    "role": "incumbent", "harness": inc, "task": f"t{i}", "status": "finished",
                    "score": 0.4573, "fast_track": True, "predictions": f"ft{i}.npz", "score_status": "ok",
                    **({"seconds": seconds} if seconds is not None else {}),
                }
                for i in range(8)
            ]
            return {
                "generation": gen, "finished": True, "incumbent": inc, "incumbent_after": inc,
                "adopted": None, "plan": {"fast_track": True}, "episodes": eps,
            }

        # V14_GH_L4 G3/G4 saturation (+0.0023 on 0.2455 template, 69% kept) now enters fast-track!
        gh_view = {"incumbent": "gh_g1a", "rounds": [_agent_round(3, "gh_g1a", 11, 16, 0.2455, 0.0023)]}
        ok_gh, note_gh = _auto_fast_track_status(gh_view)
        self.assertTrue(ok_gh)
        self.assertIn("内循环已饱和", note_gh)

        # V9 Microcosm G6 (+0.0037 mean over template with cross-task variance -> UCB > 0.005) stays in agent mode.
        mc_g6_round = _agent_round(6, "mc_g5a", 12, 16, 0.4153, 0.0037)
        mc_g6_tasks = mc_g6_round["template_attribution"]["arms"]["incumbent"]["tasks"]
        for i, (_, tentry) in enumerate(sorted(mc_g6_tasks.items())):
            tentry["episode_over_template"] = 0.0037 + (0.006 if i % 2 == 0 else -0.006)
        mc_g6 = {"incumbent": "mc_g5a", "rounds": [mc_g6_round]}
        self.assertFalse(_auto_fast_track_status(mc_g6)[0])

        # V14_MC_L4 G6: 3 unadopted fast-track rounds on a slow template (1873s vs 2100s episode budget)
        # MUST suppress suicidal full-episode stall-reset probe!
        slow_rounds = [_agent_round(1, "mc_g2a", 16, 16, 0.4573, 0.0)] + [
            _ft_round(g, "mc_g2a", 1873.0) for g in range(3, 3 + FAST_TRACK_STALL_RESET)
        ]
        slow_view = {"incumbent": "mc_g2a", "rounds": slow_rounds}
        self.assertAlmostEqual(_recent_fast_track_median_seconds(slow_view) or 0.0, 1873.0)
        ok_slow, note_slow = _auto_fast_track_status(slow_view, max_episode_seconds=2100.0)
        self.assertTrue(ok_slow)
        self.assertIn("优先优化模板推理速度", note_slow)

        evo = Evolution.__new__(Evolution)
        evo.config = EvolveConfig(suite="s", generations=12, minutes=35.0, auto_fast_track=True)
        self.assertTrue(evo._fast_track_regime(6, slow_view))
        self.assertTrue(evo._fast_track(6, [{"template_only": True}], slow_view))

        # Fast template (18s vs 2100s budget) still honors FAST_TRACK_STALL_RESET normally!
        fast_rounds = [_agent_round(1, "mc_g2a", 16, 16, 0.4573, 0.0)] + [
            _ft_round(g, "mc_g2a", 18.0) for g in range(3, 3 + FAST_TRACK_STALL_RESET)
        ]
        fast_view = {"incumbent": "mc_g2a", "rounds": fast_rounds}
        self.assertFalse(_auto_fast_track_status(fast_view, max_episode_seconds=2100.0)[0])
        self.assertFalse(evo._fast_track_regime(6, fast_view))

        # Missing timing records never block normal FAST_TRACK_STALL_RESET.
        notime_rounds = [_agent_round(1, "mc_g2a", 16, 16, 0.4573, 0.0)] + [
            _ft_round(g, "mc_g2a", None) for g in range(3, 3 + FAST_TRACK_STALL_RESET)
        ]
        self.assertIsNone(_recent_fast_track_median_seconds({"incumbent": "mc_g2a", "rounds": notime_rounds}))
        self.assertFalse(
            _auto_fast_track_status({"incumbent": "mc_g2a", "rounds": notime_rounds}, max_episode_seconds=2100.0)[0]
        )

    def test_broker_unified_rpc_dispatch_judge_and_http_parity(self) -> None:
        from ecogym.episodes.models.artifacts import ArtifactStore
        from ecogym.episodes.models.broker import ModelBroker, _encode_npz_b64, _HttpSession
        from ecogym.episodes.models.cache import ModelCache
        from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                allowed_models=("builtin_ridge_mlp",),
                cache=broker.cache,
                artifacts=broker.artifacts,
            )
            try:
                # 1. list_available parity
                j_res = broker.handle_judge_call(
                    "list_available", {}, session_id="s_j", ipc_dir=root / "ipc",
                    stage="calibration_uq", columns=("y",), fit_time=np.arange(4),
                    fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6), stage_values=np.ones((2, 1)),
                    step="1h", spec={"targets": ["y"], "horizons": [1]}, position=0, context=ctx,
                )
                sess = _HttpSession(context=ctx, cancel=None, session_id="s_h")
                code, h_res = broker._dispatch_http_rpc({"method": "list_available", "payload": {}}, sess)
                self.assertTrue(j_res["ok"])
                self.assertEqual(code, 200)
                self.assertEqual(j_res["result"], h_res["result"])

                # 2. PermissionError parity on disallowed model
                j_deny = broker.handle_judge_call(
                    "fit_tabular",
                    {"model_id": "lightgbm", "arrays_inline": {
                        "X_train": {"shape": [2, 2], "dtype": "float64", "data": [[1.0, 2.0], [3.0, 4.0]]},
                        "y_train": {"shape": [2], "dtype": "float64", "data": [1.0, 2.0]},
                    }},
                    session_id="s_j", ipc_dir=root / "ipc", stage="calibration_uq", columns=("y",),
                    fit_time=np.arange(4), fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6),
                    stage_values=np.ones((2, 1)), step="1h", spec={"targets": ["y"], "horizons": [1]},
                    position=0, context=ctx,
                )
                b64 = _encode_npz_b64({"X_train": np.ones((2, 2)), "y_train": np.ones((2,))})
                code_d, h_deny = broker._dispatch_http_rpc(
                    {"method": "fit_tabular", "payload": {"model_id": "lightgbm"}, "arrays_npz_b64": b64}, sess
                )
                self.assertFalse(j_deny["ok"])
                self.assertIn("PermissionError", j_deny["error"])
                self.assertEqual(code_d, 403)
                self.assertFalse(h_deny["ok"])

                # 3. Happy-path fit_tabular + predict_tabular + predict_tabular_batch parity
                x_tr = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]], dtype=np.float64)
                y_tr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
                x_te = np.array([[1.5, 2.5], [2.5, 3.5]], dtype=np.float64)
                j_fit = broker.handle_judge_call(
                    "fit_tabular",
                    {"model_id": "builtin_ridge_mlp", "arrays_inline": {
                        "X_train": {"shape": list(x_tr.shape), "dtype": "float64", "data": x_tr.tolist()},
                        "y_train": {"shape": list(y_tr.shape), "dtype": "float64", "data": y_tr.tolist()},
                    }},
                    session_id="s_j", ipc_dir=root / "ipc", stage="calibration_uq", columns=("y",),
                    fit_time=np.arange(4), fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6),
                    stage_values=np.ones((2, 1)), step="1h", spec={"targets": ["y"], "horizons": [1]},
                    position=0, context=ctx,
                )
                self.assertTrue(j_fit["ok"])
                jh = j_fit["result"]["handle"]
                j_pred = broker.handle_judge_call(
                    "predict_tabular",
                    {"handle": jh, "arrays_inline": {
                        "X_test": {"shape": list(x_te.shape), "dtype": "float64", "data": x_te.tolist()},
                    }},
                    session_id="s_j", ipc_dir=root / "ipc", stage="calibration_uq", columns=("y",),
                    fit_time=np.arange(4), fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6),
                    stage_values=np.ones((2, 1)), step="1h", spec={"targets": ["y"], "horizons": [1]},
                    position=0, context=ctx,
                )
                self.assertTrue(j_pred["ok"])
                j_batch = broker.handle_judge_call(
                    "predict_tabular_batch",
                    {"handles": [jh], "arrays_inline": {
                        "X_0": {"shape": list(x_te.shape), "dtype": "float64", "data": x_te.tolist()},
                    }},
                    session_id="s_j", ipc_dir=root / "ipc", stage="calibration_uq", columns=("y",),
                    fit_time=np.arange(4), fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6),
                    stage_values=np.ones((2, 1)), step="1h", spec={"targets": ["y"], "horizons": [1]},
                    position=0, context=ctx,
                )
                self.assertTrue(j_batch["ok"])
                code_f, h_fit = broker._dispatch_http_rpc(
                    {
                        "method": "fit_tabular",
                        "payload": {"model_id": "builtin_ridge_mlp"},
                        "arrays_npz_b64": _encode_npz_b64({"X_train": x_tr, "y_train": y_tr}),
                    },
                    sess,
                )
                self.assertEqual(code_f, 200)
                hh = h_fit["result"]["handle"]
                code_p, h_pred = broker._dispatch_http_rpc(
                    {
                        "method": "predict_tabular",
                        "payload": {"handle": hh},
                        "arrays_npz_b64": _encode_npz_b64({"X_test": x_te}),
                    },
                    sess,
                )
                self.assertEqual(code_p, 200)
                self.assertIn("arrays_npz_b64", h_pred)
                code_b, h_batch = broker._dispatch_http_rpc(
                    {
                        "method": "predict_tabular_batch",
                        "payload": {"handles": [hh]},
                        "arrays_npz_b64": _encode_npz_b64({"X_0": x_te}),
                    },
                    sess,
                )
                self.assertEqual(code_b, 200)
                self.assertEqual(h_batch["result"]["count"], 1)
                from ecogym.episodes.models.broker import _decode_npz_b64
                h_p_arr = _decode_npz_b64(h_pred["arrays_npz_b64"])["predictions"]
                h_b_arr = _decode_npz_b64(h_batch["arrays_npz_b64"])["pred_0"]
                j_p_arr = np.asarray(j_pred["result"]["predictions_inline"], dtype=np.float64)
                j_b_arr = np.asarray(j_batch["result"]["predictions_inline_batch"][0]["data"], dtype=np.float64)
                np.testing.assert_allclose(j_p_arr, h_p_arr, atol=1e-9)
                np.testing.assert_allclose(j_b_arr, h_b_arr, atol=1e-9)
                np.testing.assert_allclose(j_p_arr, j_b_arr, atol=1e-9)

                # 4. Unknown method parity
                j_unk = broker.handle_judge_call(
                    "no_such_rpc", {}, session_id="s_j", ipc_dir=root / "ipc",
                    stage="calibration_uq", columns=("y",), fit_time=np.arange(4),
                    fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6), stage_values=np.ones((2, 1)),
                    step="1h", spec={"targets": ["y"], "horizons": [1]}, position=0, context=ctx,
                )
                code_u, h_unk = broker._dispatch_http_rpc({"method": "no_such_rpc", "payload": {}}, sess)
                self.assertFalse(j_unk["ok"])
                self.assertEqual(code_u, 400)
                self.assertFalse(h_unk["ok"])

                # 5. Missing array key, ArtifactError, and cancelled session parity across transports
                code_mk, h_mk = broker._dispatch_http_rpc(
                    {"method": "predict_tabular", "payload": {"handle": hh}}, sess
                )
                self.assertEqual(code_mk, 400)
                self.assertFalse(h_mk["ok"])
                code_ae, h_ae = broker._dispatch_http_rpc(
                    {"method": "load_artifact_tensors", "payload": {"digest": "0" * 64}}, sess
                )
                self.assertEqual(code_ae, 400)
                self.assertFalse(h_ae["ok"])
                j_ae = broker.handle_judge_call(
                    "load_artifact_tensors", {"digest": "0" * 64}, session_id="s_j", ipc_dir=root / "ipc",
                    stage="calibration_uq", columns=("y",), fit_time=np.arange(4),
                    fit_values=np.ones((4, 1)), stage_time=np.arange(4, 6), stage_values=np.ones((2, 1)),
                    step="1h", spec={"targets": ["y"], "horizons": [1]}, position=0, context=ctx,
                )
                self.assertFalse(j_ae["ok"])
                cancel_ev = threading.Event()
                cancel_ev.set()
                sess_c = _HttpSession(context=ctx, cancel=cancel_ev, session_id="s_hc")
                code_c, h_c = broker._dispatch_http_rpc(
                    {
                        "method": "fit_tabular",
                        "payload": {"model_id": "builtin_ridge_mlp"},
                        "arrays_npz_b64": _encode_npz_b64({"X_train": x_tr, "y_train": y_tr}),
                    },
                    sess_c,
                )
                self.assertEqual(code_c, 503)
                self.assertFalse(h_c["ok"])
            finally:
                broker.close()

    def test_standalone_tabular_affine_invariance_1step_nan_tail_and_diurnal_seasonality(self) -> None:
        import importlib.util
        import math

        from ecogym.episodes.models.worker_main import BuiltinRidgeMLPModel
        from ecogym.evolution.evolver import EvolverTools

        # 1. Exact shift invariance under +1000 additive offset
        rng = np.random.default_rng(0)
        t_raw = np.sin(np.linspace(0.0, 20.0, 80)) * 2.0 + rng.normal(0.0, 0.2, 80)
        t_shift = t_raw + 1000.0
        base_item = {
            "task_id": "shift_t",
            "stage": "calibration_fit_prefix",
            "columns": ("y",),
            "spec": {"targets": ["y"], "horizons": [1, 6]},
        }
        p_raw, _, _ = EvolverTools._prepare_standalone_train_data(
            [{**base_item, "values": t_raw[:, None]}], is_sequence=False, feature_schema={}
        )
        p_sh, _, s_sh = EvolverTools._prepare_standalone_train_data(
            [{**base_item, "values": t_shift[:, None]}], is_sequence=False, feature_schema={}
        )
        np.testing.assert_allclose(p_raw["X_train"], p_sh["X_train"], atol=1e-9)
        np.testing.assert_allclose(p_raw["y_train"], p_sh["y_train"], atol=1e-9)

        # 2. Isolated 1-step NaNs in continuous h=24 series do not wipe out training data,
        #    while >=2-step NaN gaps still strictly block cross-segment samples.
        n_c = 400
        t_cont = 20.0 + 5.0 * np.sin(2.0 * np.pi * np.arange(n_c) / 24.0)
        t_cont[np.arange(15, n_c, 20)] = np.nan
        p_cont, _, _ = EvolverTools._prepare_standalone_train_data(
            [{
                "task_id": "cont_h24",
                "stage": "calibration_fit_prefix",
                "columns": ("y",),
                "values": t_cont[:, None],
                "spec": {"targets": ["y"], "horizons": [24], "season_steps": 24},
            }],
            is_sequence=False,
            feature_schema={},
        )
        self.assertGreater(len(p_cont["y_train"]), 300)

        # 3. Probe template handles trailing NaN without collapsing anchor to 0.0,
        #    and diurnal seasonal series (season_steps=24) flips to positive skill vs baseline.
        n_d = 1440
        t_idx = np.arange(n_d, dtype=np.float64)
        hr = t_idx % 24.0
        rad = np.clip(
            np.maximum(0.0, np.sin((hr - 6.0) * np.pi / 12.0)) * 400.0 + rng.normal(0.0, 15.0, n_d), 0.0, None
        )
        ex1 = 12.0 + 4.0 * np.sin(2.0 * np.pi * (hr - 9.0) / 24.0) + rng.normal(0.0, 0.5, n_d)
        c0 = np.full(n_d, 20.0)
        c1 = np.full(n_d, 78.0)
        c2 = np.full(n_d, 650.0)
        for i in range(1, n_d):
            c0[i] = (
                0.78 * c0[i - 1]
                + 0.22 * (18.0 + 0.015 * rad[i - 1] + 0.25 * ex1[i - 1])
                + rng.normal(0.0, 0.35)
            )
            c1[i] = np.clip(
                0.80 * c1[i - 1]
                + 0.20 * (85.0 - 0.03 * rad[i - 1] - 0.6 * (c0[i - 1] - 20.0))
                + rng.normal(0.0, 1.2),
                30.0,
                99.0,
            )
            c2[i] = np.clip(
                0.82 * c2[i - 1] + 0.18 * (750.0 - 0.45 * rad[i - 1]) + rng.normal(0.0, 18.0),
                350.0,
                1500.0,
            )
        vals = np.column_stack([c0, c1, c2, rad, ex1])
        cols = ("c0", "c1", "c2", "rad", "ex1")
        split = 900
        d_payload, _, d_schema = EvolverTools._prepare_standalone_train_data(
            [{
                "task_id": "diurnal",
                "stage": "calibration_fit_prefix",
                "columns": cols,
                "values": vals[:split],
                "spec": {"targets": ["c0", "c1", "c2"], "horizons": [1, 6, 24], "season_steps": 24},
            }],
            is_sequence=False,
            feature_schema={},
        )
        self.assertEqual(d_schema["season_steps"], 24)
        self.assertIn(6, d_schema["seasonal_horizons"])
        # 13 seasonal lag features + 3 target one-hot + 2*2 shared exog = 20
        self.assertEqual(d_payload["X_train"].shape[1], 13 + 3 + 4)
        mdl = BuiltinRidgeMLPModel(seed=0)
        mdl.fit(d_payload["X_train"], d_payload["y_train"])

        class _Col:
            def __init__(self, arr):
                self._a = np.asarray(arr, dtype=np.float64)

            def to_numpy(self, dtype=np.float64, copy=False):
                return np.asarray(self._a, dtype=dtype)

        class _Frame:
            def __init__(self, data):
                self._d = {k: _Col(v) for k, v in data.items()}
                self.columns = list(data)

            def __len__(self):
                return len(next(iter(self._d.values()))._a)

            def __getitem__(self, k):
                return self._d[k]

        with tempfile.TemporaryDirectory() as td:
            tpl_nan = Path(td) / "tpl_nan"
            EvolverTools._render_artifact_probe_template(
                tpl_nan, "a" * 64, "tabular_regressor", "art_nan", feature_schema=s_sh
            )
            fake_zero = types.ModuleType("ecogym_models")
            fake_zero.predict_artifact = lambda _d, data: np.zeros(len(data["X_test"]), dtype=np.float64)  # type: ignore[attr-defined]
            sm = importlib.util.spec_from_file_location("_probe_nan_reg", tpl_nan / "predictor.py")
            assert sm is not None and sm.loader is not None
            mod = importlib.util.module_from_spec(sm)
            with patch.dict(sys.modules, {"ecogym_models": fake_zero}):
                sm.loader.exec_module(mod)
                out_nan = mod.Predictor({"targets": ["y"], "horizons": [1]}).forecast(
                    _Frame({"y": np.array([1000.0, 1001.0, 1002.0, np.nan])})
                )
            self.assertAlmostEqual(out_nan["y"][0], 1002.0, places=6)

            tpl_d = Path(td) / "tpl_d"
            EvolverTools._render_artifact_probe_template(
                tpl_d, "b" * 64, "tabular_regressor", "art_d", feature_schema=d_schema
            )
            fake_d = types.ModuleType("ecogym_models")
            fake_d.predict_artifact = lambda _d, data: mdl.predict(data["X_test"])  # type: ignore[attr-defined]
            sm2 = importlib.util.spec_from_file_location("_probe_diurnal_reg", tpl_d / "predictor.py")
            assert sm2 is not None and sm2.loader is not None
            mod2 = importlib.util.module_from_spec(sm2)
            with patch.dict(sys.modules, {"ecogym_models": fake_d}):
                sm2.loader.exec_module(mod2)
                pred2 = mod2.Predictor({"targets": ["c0", "c1", "c2"], "horizons": [1, 6, 24]})
                se_m = {(tn, h): 0.0 for tn in ("c0", "c1", "c2") for h in (1, 6, 24)}
                se_b = {(tn, h): 0.0 for tn in ("c0", "c1", "c2") for h in (1, 6, 24)}
                for o in range(split, n_d - 24, 3):
                    out = pred2.forecast(_Frame({c: vals[: o + 1, i] for i, c in enumerate(cols)}))
                    for ti, tn in enumerate(("c0", "c1", "c2")):
                        for hi, h in enumerate((1, 6, 24)):
                            y_t = vals[o + h, ti]
                            ref = vals[o + h - 24, ti] if h in d_schema["seasonal_horizons"] else vals[o, ti]
                            se_m[(tn, h)] += (out[tn][hi] - y_t) ** 2
                            se_b[(tn, h)] += (ref - y_t) ** 2
            skills = [1.0 - math.sqrt(se_m[k] / se_b[k]) for k in se_m]
            self.assertGreater(sum(skills) / len(skills), 0.02)

    def test_recent_fast_track_median_seconds_handles_all_timeout_and_avoids_stale_harness_leak(self) -> None:
        from ecogym.evolution.loop import (
            FAST_TRACK_STALL_RESET,
            _auto_fast_track_status,
            _recent_fast_track_median_seconds,
        )

        # 1. 100%-timeout slow incumbent (usable=False) alongside fast candidate (15s, usable=True):
        #    MUST report incumbent's 2100s timeout duration (NOT candidate's 15s!) and block stall reset.
        agent_r1 = {
            "generation": 1,
            "finished": True,
            "incumbent": "slow_h",
            "incumbent_after": "slow_h",
            "episodes": [
                {
                    "role": "incumbent", "harness": "slow_h", "task": f"t{i % 8}", "status": "finished",
                    "score": 0.45, "scored_start": True, "fast_track": False,
                    "predictions": f"p{i}.npz", "score_status": "ok",
                }
                for i in range(16)
            ],
        }
        timeout_ft_rounds = [
            {
                "generation": g,
                "finished": True,
                "incumbent": "slow_h",
                "incumbent_after": "slow_h",
                "adopted": None,
                "plan": {"fast_track": True},
                "episodes": [
                    *[
                        {
                            "role": "incumbent", "harness": "slow_h", "task": f"t{i}",
                            "status": "timeout", "budget_seconds": 2100.0, "fast_track": True,
                        }
                        for i in range(8)
                    ],
                    *[
                        {
                            "role": "candidate", "harness": "fast_c", "task": f"t{i}",
                            "status": "finished", "seconds": 15.0, "score": 0.44,
                            "fast_track": True, "predictions": f"c{i}.npz", "score_status": "ok",
                        }
                        for i in range(8)
                    ],
                ],
            }
            for g in range(2, 2 + FAST_TRACK_STALL_RESET)
        ]
        view_to = {"incumbent": "slow_h", "rounds": [agent_r1, *timeout_ft_rounds]}
        self.assertAlmostEqual(_recent_fast_track_median_seconds(view_to) or 0.0, 2100.0)
        ok_to, note_to = _auto_fast_track_status(view_to, max_episode_seconds=2100.0)
        self.assertTrue(ok_to)
        self.assertIn("优先优化模板推理速度", note_to)

        # 2. Incumbent switched to new_fast_h (no fast-track timing records yet):
        #    MUST NOT inherit old_slow_h's 1800s from an earlier fast-track round!
        old_slow_ft = {
            "generation": 2,
            "finished": True,
            "incumbent": "old_slow_h",
            "incumbent_after": "old_slow_h",
            "adopted": None,
            "plan": {"fast_track": True},
            "episodes": [
                {
                    "role": "incumbent", "harness": "old_slow_h", "task": f"t{i}", "status": "finished",
                    "seconds": 1800.0, "score": 0.4, "fast_track": True,
                    "predictions": f"o{i}.npz", "score_status": "ok",
                }
                for i in range(8)
            ],
        }
        new_fast_agent = {
            "generation": 3,
            "finished": True,
            "incumbent": "old_slow_h",
            "incumbent_after": "new_fast_h",
            "adopted": "a",
            "episodes": [
                {
                    "role": "candidate", "harness": "new_fast_h", "task": f"t{i % 8}", "status": "finished",
                    "score": 0.46, "scored_start": True, "fast_track": False,
                    "predictions": f"n{i}.npz", "score_status": "ok",
                }
                for i in range(16)
            ],
        }
        new_notime_ft = [
            {
                "generation": g,
                "finished": True,
                "incumbent": "new_fast_h",
                "incumbent_after": "new_fast_h",
                "adopted": None,
                "plan": {"fast_track": True},
                "episodes": [
                    {
                        "role": "incumbent", "harness": "new_fast_h", "task": f"t{i}", "status": "finished",
                        "score": 0.46, "fast_track": True, "predictions": f"f{i}.npz", "score_status": "ok",
                    }
                    for i in range(8)
                ],
            }
            for g in range(4, 4 + FAST_TRACK_STALL_RESET)
        ]
        view_sw = {"incumbent": "new_fast_h", "rounds": [old_slow_ft, new_fast_agent, *new_notime_ft]}
        self.assertIsNone(_recent_fast_track_median_seconds(view_sw))
        self.assertFalse(_auto_fast_track_status(view_sw, max_episode_seconds=2100.0)[0])

    def test_worker_main_gbdt_fit_save_load_predict_roundtrip_and_multitarget_rejection(self) -> None:
        from ecogym.episodes.models import worker_main

        saved_calls: list[tuple[str, str, str | None]] = []

        class _FakeBooster:
            def __init__(self, bias: float) -> None:
                self.bias = bias

            def save_model(self, path: str) -> None:
                saved_calls.append(("lgb", Path(path).name, None))
                Path(path).write_text(json.dumps({"bias": self.bias}), encoding="utf-8")

        class _FakeLGBReg:
            def __init__(self, n_estimators: int = 300, **kwargs: object) -> None:
                self.n_estimators = n_estimators
                self.best_iteration_ = 20
                self.bias = 0.0
                self.booster_ = _FakeBooster(0.0)

            def fit(self, X: np.ndarray, y: np.ndarray, eval_set: object = None, callbacks: object = None) -> None:
                self.bias = float(np.mean(y))
                self.booster_ = _FakeBooster(self.bias)

            def predict(self, X: np.ndarray) -> np.ndarray:
                return np.full(X.shape[0], self.bias, dtype=np.float64)

        class _FakeLGBBooster:
            def __init__(self, model_file: str) -> None:
                self.bias = float(json.loads(Path(model_file).read_text(encoding="utf-8"))["bias"])

            def predict(self, X: np.ndarray) -> np.ndarray:
                return np.full(X.shape[0], self.bias, dtype=np.float64)

        class _FakeXGBReg:
            def __init__(self, n_estimators: int = 300, early_stopping_rounds: int | None = None, **kw: object) -> None:
                self.n_estimators = n_estimators
                self.best_iteration = 19
                self.bias = 0.0

            def fit(self, X: np.ndarray, y: np.ndarray, eval_set: object = None, verbose: bool = False) -> None:
                self.bias = float(np.mean(y))

            def save_model(self, path: str) -> None:
                saved_calls.append(("xgb", Path(path).name, None))
                Path(path).write_text(json.dumps({"bias": self.bias}), encoding="utf-8")

            def load_model(self, path: str) -> None:
                self.bias = float(json.loads(Path(path).read_text(encoding="utf-8"))["bias"])

            def predict(self, X: np.ndarray) -> np.ndarray:
                return np.full(X.shape[0], self.bias, dtype=np.float64)

        class _FakeCBReg:
            def __init__(self, iterations: int = 400, **kw: object) -> None:
                self.iterations = iterations
                self.bias = 0.0

            def fit(
                self, X: np.ndarray, y: np.ndarray, eval_set: object = None,
                early_stopping_rounds: int | None = None, verbose: bool = False,
            ) -> None:
                self.bias = float(np.mean(y))

            def get_best_iteration(self) -> int:
                return 24

            def save_model(self, path: str, format: str = "cbm") -> None:
                saved_calls.append(("cb", Path(path).name, format))
                Path(path).write_text(json.dumps({"bias": self.bias}), encoding="utf-8")

            def load_model(self, path: str, format: str = "cbm") -> None:
                self.bias = float(json.loads(Path(path).read_text(encoding="utf-8"))["bias"])

            def predict(self, X: np.ndarray) -> np.ndarray:
                return np.full(X.shape[0], self.bias, dtype=np.float64)

        fake_lgb = types.ModuleType("lightgbm")
        fake_lgb.LGBMRegressor = _FakeLGBReg  # type: ignore[attr-defined]
        fake_lgb.Booster = _FakeLGBBooster  # type: ignore[attr-defined]
        fake_lgb.early_stopping = lambda n, verbose=False: ("es", n)  # type: ignore[attr-defined]
        fake_xgb = types.ModuleType("xgboost")
        fake_xgb.XGBRegressor = _FakeXGBReg  # type: ignore[attr-defined]
        fake_cb = types.ModuleType("catboost")
        fake_cb.CatBoostRegressor = _FakeCBReg  # type: ignore[attr-defined]

        rng = np.random.default_rng(7)
        X = rng.normal(size=(80, 4))
        y1 = np.full(80, 2.5, dtype=np.float64)
        y2 = np.column_stack([y1, y1 + 1.0])
        X_te = rng.normal(size=(5, 4))

        with (
            patch.dict(sys.modules, {"lightgbm": fake_lgb, "xgboost": fake_xgb, "catboost": fake_cb}),
            tempfile.TemporaryDirectory() as td,
        ):
            for trainer, ext in (("lightgbm", "model.lgb"), ("xgboost", "model.ubj"), ("catboost", "model.cbm")):
                out_dir = Path(td) / trainer
                res = worker_main._save_standalone_artifact(
                    trainer, "tabular_regressor", {"X_train": X, "y_train": y1},
                    output_dir=out_dir, device="cpu", config={}, seed=0,
                )
                self.assertEqual(res["weights_filename"], ext)
                self.assertEqual(res["backend"], trainer)
                loaded = worker_main._load_artifact_model_cached(
                    Path(res["weights_path"]), {"trainer": trainer, "config": res["config"]}, "cpu"
                )
                pred = np.asarray(loaded["model"].predict(X_te), dtype=np.float64)
                np.testing.assert_allclose(pred, np.full(5, 2.5), atol=1e-9)
                # Multi-target 2D GBDT standalone save must raise ValueError cleanly
                with self.assertRaises(ValueError):
                    worker_main._save_standalone_artifact(
                        trainer, "tabular_regressor", {"X_train": X, "y_train": y2},
                        output_dir=Path(td) / f"{trainer}_2d", device="cpu", config={}, seed=0,
                    )
        self.assertEqual(
            saved_calls,
            [("lgb", "model.lgb", None), ("xgb", "model.ubj", None), ("cb", "model.cbm", "cbm")],
        )

    def test_search_searxng_and_cooldown_helpers_unified(self) -> None:
        from ecogym.episodes import search

        search.clear_search_state()
        self.assertFalse(search.is_backend_cooled_down("searxng", now=10.0))
        search.mark_backend_rate_limited("searxng", cooldown=60.0, now=10.0)
        self.assertTrue(search.is_backend_cooled_down("searxng", now=50.0))
        self.assertFalse(search.is_backend_cooled_down("searxng", now=71.0))

        fake_payload = json.dumps({
            "results": [
                {
                    "url": "https://example.org/paper1",
                    "title": "Seasonal Forecasting",
                    "content": "Causal diurnal residual model",
                    "publishedDate": "2026-01-15T12:00:00Z",
                }
            ]
        }).encode("utf-8")
        with patch.object(search, "_http_fetch", return_value=(200, fake_payload)):
            res = search._search_searxng("seasonal", "https://sx.local", timeout=5.0)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].backend, "searxng")
        self.assertEqual(res[0].page_age, "2026-01-15")
        self.assertTrue(res[0].snippet.startswith("[SearXNG]"))

    def test_screen_templates_passes_late_session_total_seconds_cap_to_judge(self) -> None:
        from ecogym.evolution.evolver import SCREEN_RESERVE, EvolverTools
        from ecogym.kernel import clock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            var_dir = work / "variants" / "v1"
            var_dir.mkdir(parents=True)
            (var_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")

            tools = EvolverTools.__new__(EvolverTools)
            tools.root = root
            tools.work = work
            tools.workers = 1
            tools.cancel = None
            tools._lock = threading.Lock()
            tools._screen_lock = threading.Lock()
            tools._counter = 0
            tools._screened = 0.0
            tools._variant_seconds = []
            tools._judged = {}
            tools._judged_pre = {}
            tools._shared_judged = None
            tools.incumbent = None
            tools.generation = 1
            tools.relay_stage = None
            tools.event = lambda *a, **kw: None  # type: ignore[method-assign]
            tools.stagnant_rounds = 0
            tools.paradigm_switch_slots = set()
            tools.opened = clock.now()
            tools.deadline = tools.opened + SCREEN_RESERVE + 120.0
            tools._deadline_fn = None

            seen_caps: list[float | None] = []

            class _FakeTask:
                id = "t0"

            class _FakeBench:
                task = _FakeTask()
                digest = "d0"

            fake_benches = [_FakeBench()]
            tools._open = lambda: None  # type: ignore[method-assign]
            tools._all_benches = lambda: fake_benches  # type: ignore[method-assign]
            tools._fast_benches = lambda: fake_benches  # type: ignore[method-assign]
            tools._task_group_map = lambda benches=None: {}  # type: ignore[method-assign]
            tools._incumbent_template_digest = lambda: "inc0"  # type: ignore[method-assign]
            tools._record_screen = lambda *a, **kw: None  # type: ignore[method-assign]
            tools.incumbent_smoke = lambda benches=None: {"t0": {"score": 0.1, "status": "ok", "coverage": 1.0}}  # type: ignore[method-assign]
            tools.incumbent_pre_smoke = lambda benches=None: {}  # type: ignore[method-assign]
            tools._get_cached_evals = lambda *a, **kw: {}  # type: ignore[method-assign]
            tools._is_stage_cached = lambda *a, **kw: False  # type: ignore[method-assign]
            tools._clock_hint = lambda **kw: {"minutes_left": 5.0}  # type: ignore[method-assign]

            def _fake_judge(template, folder, *, benches=None, max_workers=None, total_seconds_cap=None, **kw):
                seen_caps.append(total_seconds_cap)
                return {"t0": {"status": "ok", "score": 0.12, "coverage": 1.0, "cells": {}}}

            tools._judge_template = _fake_judge  # type: ignore[method-assign]
            with patch("ecogym.evolution.evolver.calibration_pre_stage", return_value=None):
                out = tools.screen_templates(["v1"], scope="full")
            self.assertEqual(len(seen_caps), 1)
            self.assertIsNotNone(seen_caps[0])
            assert seen_caps[0] is not None
            self.assertGreaterEqual(seen_caps[0], 30.0)
            self.assertLessEqual(seen_caps[0], 125.0)
            self.assertEqual(out["variants"][0]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
