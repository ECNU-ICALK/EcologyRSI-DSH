"""Regression tests for fixes addressing the 2026-12-01 episode review findings."""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ecogym.episodes.agent import install_shims, session_env
from ecogym.episodes.gateway import Gateway, _client_disconnected, _UpstreamLimiter
from ecogym.episodes.judge import HOST_SENSITIVE, Limits, judge_steady, score_usable
from ecogym.episodes.runner import _final_program, _follow_up
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    DEFAULT_LOCAL_SELECTION,
    SINGLE_WINDOW_SELECTION,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    builtin_submission_audit,
    instruction_warnings,
)
from ecogym.evolution import verify
from ecogym.evolution.ensemble import ensemble_scores
from ecogym.evolution.evidence import contrast_pairs, episode_summary, overview, triage
from ecogym.evolution.evolver import EvolverTools
from ecogym.evolution.loop import Evolution, EvolveConfig, _recent_template_keep_rate, usable
from ecogym.evolution.relay import rank_stage_candidates
from ecogym.harness import Harness, fork, seed
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.task.suite import SuiteGates, SuiteSpec

from .helpers import synthetic_bench, synthetic_task


class JudgeUsabilityAndSteadyTests(unittest.TestCase):
    def test_score_usable_and_judge_steady_retry_semantics(self):
        self.assertTrue(score_usable(None))
        self.assertTrue(score_usable("ok"))
        self.assertTrue(score_usable("error"))
        for status in HOST_SENSITIVE:
            self.assertFalse(score_usable(status))
            self.assertFalse(score_usable(status, None))
            self.assertTrue(score_usable(status, True))
            self.assertTrue(score_usable(status, {"status": status}))

        calls = []

        def flaky(*args, **kwargs):
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                first = {"status": "timeout", "coverage": 0.4, "score": -0.683,
                         "fit_seconds": 5.0, "seconds": 600.0}
                return first, "e1"
            return {"status": "ok", "coverage": 1.0, "score": 0.266, "fit_seconds": 3.0, "seconds": 12.0}, "e2"

        report, ev = judge_steady(None, Path("."), "model_selection", None, judge=flaky)
        self.assertEqual(len(calls), 2)
        self.assertEqual(report["status"], "ok")
        self.assertAlmostEqual(report["score"], 0.266)
        self.assertEqual(report["rejudged"]["status"], "timeout")
        self.assertEqual(ev, "e2")

        # Confirmed persistent timeout gets rejudged metadata so score_usable accepts it
        calls.clear()

        def always_slow(*args, **kwargs):
            calls.append(1)
            return {"status": "timeout", "coverage": 0.2, "score": -0.8, "fit_seconds": 300.0, "seconds": 600.0}, "e"

        report2, _ = judge_steady(None, Path("."), "model_selection", None, judge=always_slow)
        self.assertEqual(len(calls), 2)
        self.assertIn("rejudged", report2)
        self.assertTrue(score_usable(report2["status"], report2.get("rejudged")))

    def test_loop_usable_and_recover_episodes_exclude_unconfirmed_host_sensitive(self):
        good = {"status": "finished", "score": 0.266, "predictions": "p.npz", "score_status": "ok"}
        unconfirmed = {"status": "finished", "score": -0.683, "predictions": "p.npz", "score_status": "timeout"}
        confirmed = {"status": "finished", "score": -0.683, "predictions": "p.npz",
                     "score_status": "timeout", "score_rejudged": True}
        legacy = {"status": "finished", "score": 0.2, "predictions": "p.npz"}

        self.assertTrue(usable(good))
        self.assertFalse(usable(unconfirmed))
        self.assertTrue(usable(confirmed))
        self.assertTrue(usable(legacy))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            traj = root / "traj"
            traj.mkdir()
            (traj / "p.npz").write_bytes(b"npz")
            with Ledger(ledger_path) as ledger:
                for ep, task_id, st, sc in (("ep:bad", "t1", "timeout", -0.683), ("ep:good", "t2", "ok", 0.266)):
                    ledger.append(ep, "episode_started", {
                        "task_id": task_id, "harness": {"digest": "h1"},
                        "context": {"evolution": "evo:rec", "generation": 0, "round_plan": "plan-1",
                                    "role": "incumbent", "candidate": None, "replicate": 0, "attempt": 0},
                    })
                    ledger.append(ep, "episode_scored", {
                        "status": st, "score": sc, "coverage": 1.0 if st == "ok" else 0.3,
                        "predictions": "p.npz", "predictions_digest": "d1", "program_digest": "pd1", "start": True,
                    })
                    ledger.append(ep, "episode_finished", {
                        "status": "finished", "seconds": 50.0, "tokens": 100, "trajectory": {"dir": str(traj)},
                    })

            t1 = synthetic_task(id="t1")
            t2 = synthetic_task(id="t2")
            suite = SuiteSpec(id="s", title="s", train=("t1", "t2"), holdout=(), gates=SuiteGates())
            with (patch("ecogym.evolution.loop.suite_spec", return_value=suite),
                  patch("ecogym.task.suite.task_spec", side_effect=lambda ref: t1 if ref == "t1" else t2)):
                evo = Evolution(EvolveConfig(suite="s", generations=1), ledger_path)
            snap = SimpleNamespace(guidance={"t1": "", "t2": ""})
            with patch.object(evo, "_evaluation", return_value=object()):
                recovered, _ = evo._recover_episodes("evo:rec", 0, "plan-1", snap)
            self.assertNotIn(("h1", "incumbent", None, "t1", 0), recovered)
            self.assertIn(("h1", "incumbent", None, "t2", 0), recovered)

    def test_evidence_relay_ensemble_and_verify_exclude_unconfirmed_judge_timeouts(self):
        # Construct an overview/triage/contrasts scenario matching evo:173a8ea6a062
        view = {
            "run_id": "evo:test",
            "incumbent": "h1",
            "seed": {"digest": "h1", "name": "seed"},
            "config": {"local_selection": WALK_FORWARD_SELECTION},
            "rounds": [{
                "generation": 0,
                "finished": True,
                "incumbent": "h1",
                "candidates": [],
                "episodes": [
                    {"episode": "ep:ok1", "task": "t1", "harness": "h1", "role": "incumbent",
                     "status": "finished", "score": 0.266, "score_status": "ok", "scored_start": True,
                     "predictions": "a.npz"},
                    {"episode": "ep:to1", "task": "t1", "harness": "h1", "role": "incumbent",
                     "status": "finished", "score": -0.683, "score_status": "timeout", "scored_start": True,
                     "predictions": "b.npz"},
                ],
            }],
        }
        records = {
            "ep:ok1": {
                "episode": "ep:ok1", "task_id": "t1", "status": "finished", "harness": {"digest": "h1"},
                "start": {"local": {"score": 0.20, "cells": [{"cell": "y@1", "skill": 0.20}]}},
                "scored": {"score": 0.266, "status": "ok", "start": True, "coverage": 1.0,
                           "cells": [{"cell": "y@1", "skill": 0.266}]},
                "finished": {"status": "finished", "seconds": 100.0, "tokens": 5000},
                "evaluations": [], "submissions": [], "notes": [], "questions": [],
            },
            "ep:to1": {
                "episode": "ep:to1", "task_id": "t1", "status": "finished", "harness": {"digest": "h1"},
                "start": {"local": {"score": 0.20, "cells": [{"cell": "y@1", "skill": 0.20}]}},
                "scored": {"score": -0.683, "status": "timeout", "start": True, "coverage": 0.2,
                           "cells": [{"cell": "y@1", "skill": -0.683}]},
                "finished": {"status": "finished", "seconds": 100.0, "tokens": 5000},
                "evaluations": [], "submissions": [], "notes": [], "questions": [],
            },
        }
        ov = overview(view, records, ["t1"], {"h1": "seed"})
        self.assertIn("+0.266", ov)
        self.assertNotIn("-0.683", ov)
        self.assertIn("另有 1 个回合因裁判超时或崩溃且未经复判确认", ov)

        tr = triage(view, records, {"h1": "seed"})
        self.assertIn("排除未复判裁判异常 1", tr)
        self.assertEqual(contrast_pairs(view, records), [])

        # episode_summary shows both hidden & local skills side-by-side and warns on unconfirmed timeout
        summary_ok = episode_summary(records["ep:ok1"], role="第 0 代，在任")
        self.assertIn("隐藏期技能", summary_ok)
        self.assertIn("本地技能", summary_ok)
        self.assertIn("+0.200", summary_ok)
        summary_to = episode_summary(records["ep:to1"], role="第 0 代，在任")
        self.assertIn("未经复判确认", summary_to)

        # relay.rank_stage_candidates skips unconfirmed timeout
        ranked = rank_stage_candidates(
            [{"name": "a", "digest": "ha", "label": "g1a"}],
            [
                {"role": "incumbent", "task": "t1", "status": "finished", "score": 0.266, "score_status": "ok"},
                {"role": "incumbent", "task": "t1", "status": "finished", "score": -0.683, "score_status": "timeout"},
                {"role": "candidate", "candidate": "a", "harness": "ha", "task": "t1",
                 "status": "finished", "score": 0.276, "score_status": "ok"},
            ],
            [SimpleNamespace(id="t1")],
        )
        self.assertAlmostEqual(ranked[0]["mean_delta"], 0.010, places=4)

        # ensemble_scores skips unconfirmed timeout (only 1 usable episode -> no ensemble pair)
        self.assertEqual(ensemble_scores(view, lambda tid: None), {})

        # verify.latest_programs skips unconfirmed timeout
        self.assertEqual(verify.latest_programs(view, "h1")["t1"], ["ep:ok1"])


class StallAccountingTests(unittest.TestCase):
    def test_inflight_and_queued_calls_counted_without_double_counting(self):
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "llm.jsonl.gz", deadline=clock.now() + 600)
            try:
                t0 = 1000.0
                # Reproduces ep:35ac72847a97: 300s idle-timeout failure + 66s queue abort at deadline
                gw.record(
                    {"path": "/deepseek/v1/chat/completions", "model": "sage",
                     "status": 502, "seconds": 300.0, "error": "stream idle timeout"},
                    started=t0, ended=t0 + 300.0,
                )
                gw.record(
                    {"path": "/deepseek/v1/chat/completions", "model": "sage",
                     "status": 429, "seconds": 66.0, "queued_seconds": 66.0,
                     "error": "session ended while waiting for an upstream slot",
                     "aborted_in_queue": True},
                    started=t0 + 300.0, ended=t0 + 366.0,
                )
                # Overlapping in-flight pre-first-byte call closed at deadline [t0+330, t0+380]
                gw.record(
                    {"path": "/deepseek/v1/chat/completions", "model": "sage",
                     "status": 499, "seconds": 50.0, "error": "client closed before first byte",
                     "aborted_by_close": True},
                    started=t0 + 330.0, ended=t0 + 380.0,
                )
                # Union of [t0, t0+380] (failing run to until) + [t0+300, t0+366] + [t0+330, t0+380] = 380.0s
                self.assertAlmostEqual(gw.stalled_seconds(until=t0 + 380.0), 380.0, places=1)
                self.assertEqual(gw.failed, 3)
                self.assertEqual(gw.calls, 3)

                # Separate gateway where a 200 answered call precedes a queue-aborted call:
                # stalled_seconds counts the exact 66s queue wait while failing stays False
                gw2 = Gateway(key=None, token="tok", log_path=Path(tmp) / "llm2.jsonl.gz", deadline=clock.now() + 600)
                try:
                    gw2.record(
                        {"status": 200, "reply": {"message": {"content": "ok"}}},
                        started=t0, ended=t0 + 5.0,
                    )
                    gw2.record(
                        {"status": 429, "seconds": 66.0, "queued_seconds": 66.0,
                         "error": "session ended while waiting for an upstream slot",
                         "aborted_in_queue": True},
                        started=t0 + 10.0, ended=t0 + 76.0,
                    )
                    self.assertAlmostEqual(gw2.stalled_seconds(until=t0 + 100.0), 66.0, places=1)
                    self.assertFalse(gw2.failing)
                finally:
                    gw2.close()
            finally:
                gw.close()

    def test_aborted_by_close_with_zero_duration_keeps_zero_stall_and_not_failing(self):
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "llm.jsonl.gz", deadline=clock.now() + 600)
            try:
                gw.record(
                    {"path": "/deepseek/v1/chat/completions", "model": "m",
                     "status": 499, "seconds": 0.0, "aborted_by_close": True},
                    started=100.0, ended=100.0,
                )
                self.assertEqual(gw.stalled_seconds(until=200.0), 0.0)
                self.assertFalse(gw.failing)
            finally:
                gw.close()

    def test_client_disconnected_and_limiter_abort(self):
        a, b = socket.socketpair()
        try:
            self.assertFalse(_client_disconnected(a))
            b.close()
            # Give kernel a brief moment to deliver FIN
            time.sleep(0.02)
            self.assertTrue(_client_disconnected(a))
        finally:
            a.close()
            b.close()

        lim = _UpstreamLimiter(max_inflight=1, min_inflight=1)
        self.assertTrue(lim.acquire(lambda: False))
        aborted = threading.Event()
        timer = threading.Timer(0.05, aborted.set)
        timer.start()
        try:
            self.assertFalse(lim.acquire(aborted.is_set))
        finally:
            timer.cancel()
            lim.release(ok=True)


class AutoRatchetAndTimeAwarenessTests(unittest.TestCase):
    def test_auto_ratchet_works_for_finished_session_and_triage_skips_auto_ratchet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_dir = root / "evals" / "001"
            eval_dir.mkdir(parents=True)
            (eval_dir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
            fake_tools = SimpleNamespace(
                final=lambda: None,
                best_passing_eval=lambda: {
                    "n": 1, "digest": "abc", "program": str(eval_dir), "auto_ratchet": True,
                    "local": {"score": 0.161}, "local_selection": {"passed": True, "delta": 0.161},
                },
                start_program=root / "start",
            )
            chosen = _final_program(fake_tools, root / "work", root / "traj", allow_ratchet=True)
            self.assertTrue(chosen["auto_ratchet"])
            self.assertEqual(chosen["program"], str(eval_dir))

        # triage() must not flag auto_ratchet episodes as "过门槛未交"
        view = {
            "run_id": "evo:r", "incumbent": "h1", "seed": {"digest": "h1"},
            "rounds": [{
                "generation": 0, "finished": True, "candidates": [],
                "episodes": [{"episode": "ep:r1", "task": "t1", "harness": "h1", "role": "incumbent",
                              "status": "finished", "score": 0.14, "score_status": "ok", "scored_start": False}],
            }],
        }
        records = {
            "ep:r1": {
                "episode": "ep:r1", "task_id": "t1", "harness": {"digest": "h1"},
                "start": {"local": {"score": 0.0}},
                "scored": {"score": 0.14, "status": "ok", "start": False, "auto_ratchet": True, "n": 1, "cells": []},
                "finished": {"status": "finished", "seconds": 120.0, "tokens": 2000},
                "evaluations": [{"n": 1, "local": {"score": 0.16}, "local_selection": {"passed": True}}],
                "submissions": [], "notes": [], "questions": [],
            },
        }
        tr = triage(view, records, {"h1": "seed"})
        self.assertNotIn("过门槛未交", tr)

    def test_episode_tools_minutes_left_fresh_evals_and_pacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            work = root / "work"
            sub = work / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8")
            start = root / "start"
            shutil.copytree(sub, start)
            now = clock.now()
            tools = EpisodeTools(
                bench=bench, root=root,
                runtime=Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),),
                                node_root=None, dsh=Path("/usr/bin/true")),
                limits=Limits(), deadline=now + 600.0,
                usage=lambda: {"tokens": 100, "token_budget": 100_000},
                event=lambda kind, data: None,
                start={"digest": "d-start", "program": str(start), "accepted": True,
                       "local": {"score": 0.20, "status": "ok", "coverage": 1.0,
                                 "cells": [{"cell": "y@1", "skill": 0.20}]}},
                programs=root / "traj",
                selection_policy=WALK_FORWARD_SELECTION,
            )
            info = tools.task_info()
            self.assertIn("minutes_left", info)
            self.assertGreater(info["minutes_left"], 9.0)

            note_res = tools.note("finding", "observed strong lag-1")
            self.assertIn("minutes_left", note_res)

            q_res = tools.ask_expert("should we use radiation?")
            self.assertIn("minutes_left", q_res)

            # _pacing_notice at >=75% elapsed must NOT urge sub-threshold submit
            tools.opened = now - 500.0
            tools.deadline = now + 100.0
            notice = tools._pacing_notice()
            self.assertTrue(notice)
            self.assertNotIn("可 submit 记录该思路", notice)

            # _follow_up reports remaining minutes accurately and stops if a continuation only did cached evals
            tools.fresh_evaluations = 0
            tools.evaluations = 3
            ask = _follow_up(tools, deadline=clock.now() + 300.0, minutes=10.0)
            msg = ask(1, "stopped early")
            self.assertIsNotNone(msg)
            assert msg is not None
            self.assertIn("5.0 分钟", msg)
            self.assertIn("0 份不同代码", msg)
            self.assertIn("不必从头重读 TASK.md", msg)
            # Incrementing evaluations without fresh_evaluations (cached eval) stops further continuations
            tools.evaluations += 1
            self.assertIsNone(ask(2, "only ran cached eval"))

    def test_evolver_tools_minutes_left_and_late_reminders(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECOGYM_HOME": tmp}):
            root = Path(tmp)
            bench = synthetic_bench()
            h = seed()
            (root / "work" / "candidates" / "a").mkdir(parents=True)
            fork(h, root / "work" / "candidates" / "a")
            (root / "work" / "proposals").mkdir(parents=True)
            (root / "work" / "proposals" / "a.md").write_text("# a\n", encoding="utf-8")
            now = clock.now()
            et = EvolverTools(
                root=root, incumbent=h, names=("a",), tag="t", smoke=bench,
                runtime=Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),),
                                node_root=None, dsh=Path("/usr/bin/true")),
                limits=Limits(), forbidden=(), deadline=now + 120.0,
                usage=lambda: {"tokens": 0, "token_budget": 100_000},
                event=lambda kind, data: None, generation=1,
            )
            et.opened = now - 880.0  # 12% left (< REMIND_SHARE=30%)
            note_res = et.note("finding", "checked")
            self.assertIn("minutes_left", note_res)
            self.assertIn("reminders", note_res)
            q_res = et.ask_expert("domain check?")
            self.assertIn("minutes_left", q_res)
            info = et.task_info()
            self.assertIn("minutes_left", info)
            self.assertIn("reminders", info)


class SandboxFrictionTests(unittest.TestCase):
    def test_install_shims_and_session_env_pythonpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work" / "submission").mkdir(parents=True)
            rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),),
                         node_root=None, dsh=Path("/usr/bin/true"))
            # Empty system_path forces all three shims (timeout, md5sum, nproc) to be installed
            shim_dir = install_shims(root, rt, system_path="")
            self.assertIsNotNone(shim_dir)
            assert shim_dir is not None
            for name in ("timeout", "md5sum", "nproc"):
                self.assertTrue((shim_dir / name).is_file())
                self.assertTrue(os.access(shim_dir / name, os.X_OK))

            # nproc returns positive integer
            out = subprocess.check_output([str(shim_dir / "nproc")], text=True).strip()
            self.assertGreaterEqual(int(out), 1)

            # md5sum matches hashlib.md5
            sample = root / "sample.txt"
            sample.write_bytes(b"hello-ecogym\n")
            md5_out = subprocess.check_output([str(shim_dir / "md5sum"), str(sample)], text=True).strip()
            expected = hashlib.md5(b"hello-ecogym\n").hexdigest()
            self.assertTrue(md5_out.startswith(expected))

            # timeout passes through normal exit and returns 124 on expiry
            ok_run = subprocess.run([str(shim_dir / "timeout"), "5", sys.executable, "-c", "print('ok')"],
                                    capture_output=True, text=True)
            self.assertEqual(ok_run.returncode, 0)
            self.assertEqual(ok_run.stdout.strip(), "ok")

            slow_run = subprocess.run([str(shim_dir / "timeout"), "0.2", sys.executable, "-c",
                                       "import time; time.sleep(5)"],
                                      capture_output=True, text=True)
            self.assertEqual(slow_run.returncode, 124)

            # session_env puts shims AFTER system dirs and sets PYTHONPATH to work/submission
            fake_gw = SimpleNamespace(token="tok", base_url="http://127.0.0.1:9999/deepseek")
            env = session_env(root, rt, fake_gw)
            self.assertEqual(env["PYTHONPATH"], str(root / "work" / "submission"))
            path_parts = env["PATH"].split(":")
            if (root / "shims").is_dir():
                self.assertEqual(path_parts[-1], str(root / "shims"))


class RuleContradictionAndFastTrackTests(unittest.TestCase):
    def test_builtin_submission_audit_flags_cell_zeroing_and_scalar_only_on_strong_template(self):
        summary = {"status": "ok", "score": 0.21, "coverage": 1.0,
                   "cells": {"rh@6": {"skill": 0.0}, "t@1": {"skill": 0.30}}}
        start_cells = {"rh@6": {"skill": 0.318}, "t@1": {"skill": 0.28}}
        warns = builtin_submission_audit(
            summary, {"delta": 0.01},
            start_cells=start_cells, start_score=0.20, scalar_only=True,
        )
        blob = "\n".join(warns)
        self.assertIn("rh@6", blob)
        self.assertIn("逐格" if "逐格" in blob else "置零", blob)
        self.assertIn("数值常数", blob)

        # Weak template (start_score=0.0) should NOT trigger scalar-only warning
        weak_warns = builtin_submission_audit(
            {"status": "ok", "score": 0.12, "coverage": 1.0, "cells": {"t@1": {"skill": 0.12}}},
            {"delta": 0.12},
            start_cells={"t@1": {"skill": 0.0}}, start_score=0.0, scalar_only=True,
        )
        self.assertFalse(any("数值常数" in w for w in weak_warns))

    def test_instruction_warnings_catches_contradictions_and_seed_is_clean(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ECOGYM_HOME": tmp}):
            # Built-in seed harness must produce ZERO warnings under every selection policy
            s = seed()
            self.assertEqual(instruction_warnings(s.root, local_selection=WALK_FORWARD_SELECTION), [])
            self.assertEqual(instruction_warnings(s.root, local_selection=DEFAULT_LOCAL_SELECTION), [])
            self.assertEqual(instruction_warnings(s.root, local_selection=SINGLE_WINDOW_SELECTION), [])

            hdir = Path(tmp) / "bad-harness"
            fork(s, hdir)
            (hdir / "instructions.md").write_text(
                "# 规则\n只有最后一次已接受提交才会被评分。\n没有提交记为 0 分。\n",
                encoding="utf-8",
            )
            (hdir / "memory").mkdir(exist_ok=True)
            (hdir / "memory" / "lessons.md").write_text(
                "- 对本地检验为负的格采用逐格置零，改为纯基线（最稳）。\n",
                encoding="utf-8",
            )
            (hdir / "skills" / "forecast-experiments" / "SKILL.md").write_text(
                "---\nname: forecast-experiments\ndescription: exp\n---\n"
                "任何建模之前，先让朴素基线通过 `evaluate_local` 并 `submit` 一次。\n",
                encoding="utf-8",
            )
            warns = instruction_warnings(hdir, local_selection=WALK_FORWARD_SELECTION)
            self.assertEqual(len(warns), 4)
            joined = "\n".join(warns)
            self.assertIn("最后一次已接受提交", joined)
            self.assertIn("未提交记为 0", joined)
            self.assertIn("逐格置零", joined)
            self.assertIn("evaluate_local 并 submit", joined)

            # triage() surfaces incumbent contradictions even before scored episodes exist
            bad_harness = Harness.load(hdir)
            view = {
                "run_id": "evo:w", "incumbent": bad_harness.digest, "seed": {"digest": bad_harness.digest},
                "config": {"local_selection": WALK_FORWARD_SELECTION}, "rounds": [],
            }
            tr = triage(view, {}, {bad_harness.digest: "bad"}, harnesses={bad_harness.digest: bad_harness})
            self.assertIn("在任版本说明/经验存在规则矛盾", tr)

    def test_recent_template_keep_rate_uses_gen0_and_relay_stages(self):
        # Generation 0 with 8/8 template keep (and 1 unconfirmed timeout ignored) -> 1.0
        gen0_view = {
            "rounds": [{
                "generation": 0, "finished": True,
                "episodes": [
                    {"status": "finished", "score": 0.25, "score_status": "ok",
                     "scored_start": True, "predictions": "p.npz"}
                    for _ in range(8)
                ] + [
                    {"status": "finished", "score": -0.68, "score_status": "timeout",
                     "scored_start": False, "predictions": "p.npz"},
                ],
            }]
        }
        self.assertAlmostEqual(_recent_template_keep_rate(gen0_view), 1.0, places=4)

        # Round whose final episodes are fast-tracked falls back to its relay_stages agent episodes
        relay_view = {
            "rounds": [{
                "generation": 1, "finished": True,
                "episodes": [{"fast_track": True, "status": "finished", "score": 0.25, "scored_start": True}],
                "relay_stages": [
                    {"stage": 1, "episodes": [
                        {"status": "finished", "score": 0.25, "score_status": "ok",
                         "scored_start": True, "predictions": "p.npz"}
                        for _ in range(5)
                    ]},
                    {"stage": 2, "episodes": [
                        {"status": "finished", "score": 0.25, "score_status": "ok",
                         "scored_start": True, "predictions": "p.npz"}
                        for _ in range(4)
                    ] + [
                        {"status": "finished", "score": 0.27, "score_status": "ok",
                         "scored_start": False, "predictions": "p.npz"},
                    ]},
                ],
            }]
        }
        self.assertAlmostEqual(_recent_template_keep_rate(relay_view), 0.9, places=4)


if __name__ == "__main__":
    unittest.main()
