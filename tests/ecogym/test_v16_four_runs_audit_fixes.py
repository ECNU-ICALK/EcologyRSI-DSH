"""Regression tests for all fixes derived from the 4-run live V16 forensic audit (2026-12-17)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import AgentSpec, Cancelled
from ecogym.episodes.judge import Evaluation, Limits, Run, report_of, timestamps
from ecogym.episodes.runner import CONTINUE_PROVIDER_STALL_SHARE, _follow_up
from ecogym.episodes.search import (
    clear_search_state,
    execute_hybrid_search,
    search_hf_hub,
    search_pypi,
)
from ecogym.episodes.tools import (
    LADDER_FREE_EVALS,
    LOCAL_STAGE,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
    summarize_local_probes,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import SuiteGates, evaluate_probe_gate
from ecogym.evolution.evolver import (
    FAST_SCREEN_PROBE_SAMPLE_SIZE,
    FULL_PROBE_SAMPLE_SIZE,
    LOCAL_COLLAPSE_THRESHOLD,
    EvolverTools,
    _CompositeCancel,
    _dynamic_context_length,
    _is_transient_probe_summary,
    _observed_incumbent_episode_probe_rate,
)
from ecogym.evolution.loop import Evolution, EvolveConfig
from ecogym.evolution.relay import MIN_STAGE_MINUTES, effective_stage_minutes
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome

from .helpers import synthetic_bench


def _make_eval_for_scale(bench: Bench, stage_name: str, scale: float) -> Evaluation:
    stg = bench.stage(stage_name)
    pred = stg.baseline + scale * (stg.observed - stg.baseline)
    return Evaluation(Genome(f"g{scale:.3f}"), stg, pred, np.zeros(len(stg.cells), dtype=int))


def _ok_report(bench: Bench, ev: Evaluation) -> dict:
    return report_of(bench, ev, Run(np.empty(0), "ok", [], 0.01, 0.02, ""))


class V16FourRunsAuditFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_search_state()

    def tearDown(self) -> None:
        clear_search_state()

    def test_naive_incumbent_probe_floor_caps_runaway_obs_rate_and_preserves_calibration(self) -> None:
        # Single unified evaluate_probe_gate replaced the separate _naive_incumbent_probe_floor branch:
        gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)

        # 1) Low naive incumbent (0.34 < 0.70) -> calibrated floor min(0.70, max(0.50, 0.32)) = 0.50
        v_low_ok = evaluate_probe_gate(
            {"t0": {"probe_status": "passed", "probe_pass_rate": 0.55}},
            gates,
            incumbent_pass_rate=0.34,
        )
        self.assertTrue(v_low_ok.passed, v_low_ok)
        v_low_bad = evaluate_probe_gate(
            {"t0": {"probe_status": "passed", "probe_pass_rate": 0.40}},
            gates,
            incumbent_pass_rate=0.34,
        )
        self.assertFalse(v_low_bad.passed)
        self.assertIn("probe_gate_failed", v_low_bad.reason)
        self.assertAlmostEqual(v_low_bad.required_pass_rate or 0.0, 0.50, places=4)

        # 2) Strong incumbent (0.90 >= 0.70) -> non-regression floor max(0.70, 0.90 - 0.02) = 0.88
        v_reg = evaluate_probe_gate(
            {"t0": {"probe_status": "passed", "probe_pass_rate": 0.80}},
            gates,
            incumbent_pass_rate=0.90,
        )
        self.assertFalse(v_reg.passed)
        self.assertIn("probe_gate_failed", v_reg.reason)
        self.assertAlmostEqual(v_reg.required_pass_rate or 0.0, 0.88, places=4)
        v_pass = evaluate_probe_gate(
            {"t0": {"probe_status": "passed", "probe_pass_rate": 0.89}},
            gates,
            incumbent_pass_rate=0.90,
        )
        self.assertTrue(v_pass.passed, v_pass)

    def test_screen_templates_fast_runs_probes_upgrades_cache_and_flags_collapse(self) -> None:
        base_bench = synthetic_bench()
        probe_task = replace(
            base_bench.task,
            probes=(
                {
                    "name": "p1",
                    "column": "u",
                    "delta": 1.0,
                    "target": "y",
                    "expected_sign": 1,
                    "horizons": (1, 2),
                },
            ),
        )
        bench = Bench(
            probe_task,
            base_bench.frame,
            optimization=tuple(base_bench.partitions.intervals["model_selection"].keys()),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_root = root / "inc"
            (inc_root / "template").mkdir(parents=True)
            (inc_root / "template" / "predictor.py").write_text("# inc\n", encoding="utf-8")
            inc = SimpleNamespace(
                root=inc_root,
                digest="inc_dig",
                name="seed",
                agent=AgentSpec(model="deepseek-chat"),
            )
            et = EvolverTools(
                root=root / "evo",
                incumbent=inc,  # type: ignore[arg-type]
                names=("a",),
                tag="t",
                smoke=bench,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *a, **kw: None,
                generation=1,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
            )
            v_bad = et.work / "variants" / "v_bad"
            v_bad.mkdir(parents=True)
            (v_bad / "predictor.py").write_text("# bad\n", encoding="utf-8")

            seen_probe_calls: list[tuple[str, int]] = []

            def fake_judge_program(b, program, stage, runtime, limits, **kwargs):
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                scale = -0.45 if "# bad" in src else 0.0
                ev = _make_eval_for_scale(b, stage, scale)
                return _ok_report(b, ev), ev

            def fake_probe_runner(b, program, stage, runtime, *, sample_size=32, **kwargs):
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                tag = "bad" if "# bad" in src else "inc"
                seen_probe_calls.append((tag, int(sample_size)))
                if tag == "inc":
                    return {
                        "probe_status": "passed",
                        "probe_passed": True,
                        "probe_pass_rate": 0.90,
                        "failed_probes": [],
                        "probe_count": 1,
                    }
                return {
                    "probe_status": "failed",
                    "probe_passed": False,
                    "probe_pass_rate": 0.0,
                    "failed_probes": ["p1"],
                    "probe_count": 1,
                }

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge_program),
                patch("ecogym.evolution.evolver.run_program_counterfactual_probes", side_effect=fake_probe_runner),
            ):
                fast_out = et.screen_templates(["v_bad"], scope="fast")
                # Both v_bad AND uncached incumbent run lightweight 16-sample probes during scope="fast" (NOT 32!)
                self.assertEqual(
                    sorted(seen_probe_calls),
                    [("bad", FAST_SCREEN_PROBE_SAMPLE_SIZE), ("inc", FAST_SCREEN_PROBE_SAMPLE_SIZE)],
                )
                seen_probe_calls.clear()
                row = fast_out["variants"][0]
                self.assertIn("probe_warning", row)
                self.assertIn("collapse_warning", row)
                self.assertLess(float(row["mean"]), LOCAL_COLLAPSE_THRESHOLD)
                self.assertAlmostEqual(float(row["probes"]["pass_rate"]), 0.0, places=4)
                self.assertIn("探针", fast_out["note"])
                self.assertIn("塌陷", fast_out["note"])

                # Now run scope="full" (sample_size=32): MUST upgrade BOTH 16-sample cache entries to 32!
                full_out = et.screen_templates(["v_bad"], scope="full")
                self.assertEqual(
                    sorted(seen_probe_calls),
                    [("bad", FULL_PROBE_SAMPLE_SIZE), ("inc", FULL_PROBE_SAMPLE_SIZE)],
                )
                self.assertAlmostEqual(float(full_out["variants"][0]["probes"]["pass_rate"]), 0.0, places=4)

                # Running scope="fast" again now hits the 32-sample cache with ZERO extra probe call!
                et.screen_templates(["v_bad"], scope="fast")
                self.assertEqual(
                    sorted(seen_probe_calls),
                    [("bad", FULL_PROBE_SAMPLE_SIZE), ("inc", FULL_PROBE_SAMPLE_SIZE)],
                )

                # Legacy cached dict without "sample_size" also hits cache cleanly
                for entry_map in et._judged.values():
                    for rep in entry_map.values():
                        if isinstance(rep.get("probes"), dict):
                            rep["probes"].pop("sample_size", None)
                if isinstance(et._incumbent_probes, dict):
                    for rep in et._incumbent_probes.values():
                        rep.pop("sample_size", None)
                et.screen_templates(["v_bad"], scope="full")
                self.assertEqual(
                    sorted(seen_probe_calls),
                    [("bad", FULL_PROBE_SAMPLE_SIZE), ("inc", FULL_PROBE_SAMPLE_SIZE)],
                )

    def test_gen0_persists_incumbent_probes_in_episodes_finished_and_gen1_reads_them(self) -> None:
        bench = synthetic_bench()
        probe_task = replace(
            bench.task,
            probes=(
                {"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite"
            ev_obj = _make_eval_for_scale(bench, "model_selection", 0.2)
            pred_path = root / "scored.npz"
            from ecogym.episodes.judge import save_predictions

            save_predictions(pred_path, bench, ev_obj)

            evo = object.__new__(Evolution)
            evo.ledger_path = ledger_path
            evo.tasks = [probe_task]
            evo.benches = {
                probe_task.id: Bench(
                    probe_task,
                    bench.frame,
                    optimization=tuple(bench.partitions.intervals["model_selection"].keys()),
                )
            }
            evo.suite = SimpleNamespace(
                id="test.suite@1",
                digest="suite_dig_1",
                gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
                train=(probe_task.id,),
            )
            evo.config = EvolveConfig(suite="test.suite@1", generations=2, repeats=1, reuse_incumbent=False)
            evo.cancel = threading.Event()
            evo.listeners = []
            evo.method_registry = None
            evo._active_run_id = "evo:gen0probe"
            evo._model_ctx = None
            evo._start_cache = None
            evo._ensure_model_context = lambda *a, **kw: None
            evo._notify = lambda *a, **kw: None
            evo._record_template_attribution = lambda *a, **kw: None

            logged_events: list[tuple[str, dict]] = []

            def fake_log(run_id: str, kind: str, body: dict) -> None:
                logged_events.append((kind, json.loads(json.dumps(body))))

            evo._log = fake_log

            with Ledger(ledger_path) as ledger:
                ledger.append("ecogym", "init", {"ok": True})

            inc_dir = root / "inc_harness"
            inc_dir.mkdir(parents=True)
            (inc_dir / "harness.toml").write_text('name = "seed"\n', encoding="utf-8")
            fake_inc = SimpleNamespace(
                digest="inc_" + "a" * 60,
                name="seed",
                summary="seed",
                agent=AgentSpec(model="deepseek-chat"),
                root=inc_dir,
            )

            prefetch_calls: list[tuple[int, int]] = []

            def fake_prefetch(run_id, generation, candidates, entries, incumbent_harness=None):
                prefetch_calls.append((generation, len(candidates)))
                for e in entries:
                    e["probes"] = {
                        "probe_status": "passed",
                        "probe_pass_rate": 0.8125,
                        "probe_passed": True,
                        "failed_probes": [],
                    }
                return {(probe_task.id, "prog_1"): entries[0]["probes"]}

            evo._prefetch_round_v2_metadata = fake_prefetch
            evo._episodes = lambda run_id, gen, jobs, snap, plan_id, **kw: [
                {
                    "role": "incumbent",
                    "candidate": None,
                    "harness": fake_inc.digest,
                    "task": probe_task.id,
                    "replicate": 0,
                    "status": "finished",
                    "score": 0.25,
                    "predictions": str(pred_path),
                    "program_digest": "prog_1",
                    "answered_calls": 5,
                    "episode": "ep:gen0_1",
                }
            ]

            view = {
                "run": "evo:gen0probe",
                "seed": {"digest": fake_inc.digest, "name": "seed"},
                "rounds": [],
            }
            state = SimpleNamespace(generation=0, incumbent=fake_inc.digest, frontier=[])
            with patch("ecogym.evolution.loop.resolve", return_value=fake_inc):
                evo._round("evo:gen0probe", view, state)

            # Prefetch ran once for Gen 0 BEFORE episodes_finished was logged
            self.assertEqual(prefetch_calls, [(0, 0)])
            ep_fin = next(body for kind, body in logged_events if kind == "episodes_finished")
            self.assertIn("probes", ep_fin["episodes"][0])
            self.assertAlmostEqual(ep_fin["episodes"][0]["probes"]["probe_pass_rate"], 0.8125, places=4)

            # And Gen 1 _observed_incumbent_episode_probe_rate reads it cleanly!
            gen1_view = {
                "rounds": [
                    {
                        "generation": 0,
                        "finished": True,
                        "episodes": ep_fin["episodes"],
                    }
                ]
            }
            obs_rate = _observed_incumbent_episode_probe_rate(gen1_view, fake_inc.digest)
            self.assertIsNotNone(obs_rate)
            self.assertAlmostEqual(obs_rate or 0.0, 0.8125, places=4)

    def test_degenerate_tool_loop_retries_even_on_positive_start_template_score(self) -> None:
        bench = synthetic_bench()
        evo = object.__new__(Evolution)
        evo.ledger_path = Path("/tmp/unused.sqlite")
        evo.suite = SimpleNamespace(gates=SuiteGates())
        evo.benches = {bench.task.id: bench}
        evo.config = EvolveConfig(suite="s", retries=1, minutes=45.0)
        evo.cancel = threading.Event()
        evo.listeners = []
        evo._notify = lambda *a, **kw: None
        evo._ensure_model_context = lambda *a, **kw: None
        evo._gate = lambda *a, **kw: None
        evo._start_cache = None

        harness = SimpleNamespace(
            digest="h_strong",
            name="strong",
            agent=AgentSpec(model="token-plan/Sage-S2.1-Flash", reasoning_effort="high"),
        )
        attempts: list[dict] = []

        def fake_run_episode(cfg, ledger_path, **kw):
            attempts.append({"effort": cfg.reasoning_effort})
            if len(attempts) == 1:
                # Replays run1 ep:4c43bd172dee: 67s echo loop on strong template (score=+0.145 > 0, evals=0, subs=0)
                return {
                    "episode": "ep:loop_abort",
                    "status": "finished",
                    "score": 0.145,
                    "predictions": "/tmp/p1.npz",
                    "scored": {"start": True, "predictions_digest": "d1", "digest": "p1"},
                    "tokens": 50000,
                    "metered_tokens": 50000,
                    "seconds": 66.9,
                    "local_evaluations": 0,
                    "submissions": 0,
                    "tool_loop_aborted": True,
                    "token_budget_refused": False,
                    "answered_calls": 18,
                    "llm_calls": 18,
                }
            return {
                "episode": "ep:recovered",
                "status": "finished",
                "score": 0.245,
                "predictions": "/tmp/p2.npz",
                "scored": {"start": False, "predictions_digest": "d2", "digest": "p2"},
                "tokens": 200000,
                "metered_tokens": 200000,
                "seconds": 900.0,
                "local_evaluations": 3,
                "submissions": 1,
                "tool_loop_aborted": False,
                "token_budget_refused": False,
                "answered_calls": 40,
                "llm_calls": 40,
            }

        snap = SimpleNamespace(until=0, guidance={bench.task.id: "g0"})
        with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run_episode):
            entry = evo._episode(
                "evo:r1", 6, harness, "candidate", "r1b", bench.task, 0, snap, "plan1", 0
            )
        self.assertEqual(len(attempts), 2)
        self.assertEqual(entry["episode"], "ep:recovered")
        self.assertEqual(entry["degenerate_reruns"], 1)
        self.assertAlmostEqual(entry["score"], 0.245, places=4)

        # Control: V26 closed TLA retry/reuse partition — real work preserved via submissions>=1 or
        # auto_workspace_ratchet=True must NOT be discarded by retry; submissions=0 without ratchet retries.
        attempts.clear()

        def fake_run_episode_with_eval(cfg, ledger_path, **kw):
            attempts.append({})
            return {
                "episode": "ep:did_work",
                "status": "finished",
                "score": 0.210,
                "predictions": "/tmp/p3.npz",
                "scored": {"start": False, "predictions_digest": "d3", "digest": "p3", "auto_workspace_ratchet": True},
                "tokens": 200000,
                "metered_tokens": 200000,
                "seconds": 1800.0,
                "local_evaluations": 2,
                "submissions": 0,
                "tool_loop_aborted": True,
                "token_budget_refused": False,
                "answered_calls": 30,
                "llm_calls": 30,
            }

        with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run_episode_with_eval):
            entry2 = evo._episode(
                "evo:r1", 6, harness, "candidate", "r1b", bench.task, 0, snap, "plan1", 0
            )
        self.assertEqual(len(attempts), 1)
        self.assertEqual(entry2["episode"], "ep:did_work")

    def test_follow_up_stops_when_passing_submission_locked_and_provider_stalling(self) -> None:
        self.assertEqual(CONTINUE_PROVIDER_STALL_SHARE, 0.25)
        now = clock.now()
        tools_with_sub = SimpleNamespace(
            evaluations=2,
            fresh_evaluations=2,
            submissions=[{"n": 1, "accepted": True, "local": {"score": 0.24}, "local_selection": {"passed": True}}],
            best_local=lambda: {"n": 1, "local": {"score": 0.24}},
            final=lambda: {"n": 1, "local": {"score": 0.24}, "local_selection": {"passed": True}},
            start={"healthy": True, "local": {"score": 0.05}},
            _unique_eval_scores=[("d1", 0.10), ("d2", 0.24)],
            scored_text=lambda: "第 1 次提交",
            selection_policy=WALK_FORWARD_SELECTION,
        )
        # Provider actively stalling -> do NOT launch Session 2 when passing submission is already locked!
        ask_stalling = _follow_up(
            tools_with_sub,  # type: ignore[arg-type]
            deadline=now + 1800.0,
            minutes=45.0,
            provider_stalled_fn=lambda: True,
        )
        self.assertIsNone(ask_stalling(1, "已提交锁定"))

        # Healthy provider -> still issues follow-up prompt when real gain & budget remain
        ask_healthy = _follow_up(
            tools_with_sub,  # type: ignore[arg-type]
            deadline=now + 1800.0,
            minutes=45.0,
            provider_stalled_fn=lambda: False,
        )
        self.assertIsNotNone(ask_healthy(1, "已提交锁定"))

        # No passing submission yet -> stalling guard does not abort unsubmitted work prematurely
        tools_no_sub = SimpleNamespace(
            evaluations=1,
            fresh_evaluations=1,
            submissions=[],
            best_local=lambda: None,
            final=lambda: None,
            start={"healthy": True, "local": {"score": 0.0}},
            _unique_eval_scores=[("d1", 0.01)],
            scored_text=lambda: "起始程序",
            selection_policy=WALK_FORWARD_SELECTION,
        )
        ask_nosub = _follow_up(
            tools_no_sub,  # type: ignore[arg-type]
            deadline=now + 1800.0,
            minutes=45.0,
            provider_stalled_fn=lambda: True,
        )
        self.assertIsNotNone(ask_nosub(1, "仍在调优"))

    def test_probe_guard_fails_closed_on_skipped_low_budget_and_ratchet_enforces_probes(self) -> None:
        # 1) Replay run4 ep:64cd3223154c: skipped_low_budget against 100% start template MUST fail closed!
        sel = {"passed": True, "reason": "passed"}
        low_budget_probes = {"status": "skipped_low_budget", "evaluated": 0, "pass_rate": None, "total": 14}
        start_probes = {"status": "passed", "evaluated": 14, "passed": 14, "pass_rate": 1.0, "total": 14}
        guarded, warn = apply_probe_non_regression_guard(
            sel, low_budget_probes, start_probes, require_probes=True
        )
        self.assertFalse(guarded["passed"])
        self.assertEqual(guarded["reason"], "probe_unverified_low_budget")
        self.assertIsNotNone(warn)

        # When require_probes=False or calibrated min_probe_pass_rate=0.0 with start_pr==0.0, stays non-blocking;
        # strict mode (min_probe_pass_rate=None) fails closed on skipped_low_budget.
        g_noreq, _ = apply_probe_non_regression_guard(
            sel, low_budget_probes, start_probes, require_probes=False
        )
        self.assertTrue(g_noreq["passed"])
        g_naive, _ = apply_probe_non_regression_guard(
            sel,
            low_budget_probes,
            {"status": "failed", "evaluated": 14, "pass_rate": 0.0},
            require_probes=True,
            min_probe_pass_rate=0.0,
        )
        self.assertTrue(g_naive["passed"])
        g_strict_zero, _ = apply_probe_non_regression_guard(
            sel,
            low_budget_probes,
            {"status": "failed", "evaluated": 14, "pass_rate": 0.0},
            require_probes=True,
            min_probe_pass_rate=None,
        )
        self.assertFalse(g_strict_zero["passed"])
        self.assertEqual(g_strict_zero["reason"], "probe_unverified_low_budget")

        # When start_probes ALSO skipped_low_budget (start_pr is None), MUST STILL fail closed!
        g_unknown_start, w_unk = apply_probe_non_regression_guard(
            sel, low_budget_probes, low_budget_probes, require_probes=True
        )
        self.assertFalse(g_unknown_start["passed"])
        self.assertEqual(g_unknown_start["reason"], "probe_unverified_low_budget")
        self.assertIsNotNone(w_unk)

        # Replay run2 ep:6c73ede21200: status="error" (probe_run_fit_timeout, pass_rate=None) MUST fail closed!
        err_probes = {
            "status": "error",
            "error": "probe_run_fit_timeout",
            "evaluated": 0,
            "pass_rate": None,
            "total": 14,
        }
        g_err, w_err = apply_probe_non_regression_guard(sel, err_probes, start_probes, require_probes=True)
        self.assertFalse(g_err["passed"])
        self.assertEqual(g_err["reason"], "probe_eval_error")
        self.assertEqual(g_err["probe_error"], "probe_run_fit_timeout")
        self.assertIn("probe_run_fit_timeout", w_err or "")

        # Recovering an invalid/missing start template STILL fails closed on probe error / unverified probes
        g_recover, _ = apply_probe_non_regression_guard(
            {"passed": True, "reason": "recover_invalid_start"}, err_probes, None, require_probes=True
        )
        self.assertFalse(g_recover["passed"])
        self.assertEqual(g_recover["reason"], "probe_eval_error")

        # 2) Post-timeout evaluate_ratchet_snapshot with require_probes=True runs probes after close() & deadline!
        base_bench = synthetic_bench()
        probe_task = replace(
            base_bench.task,
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        bench = Bench(
            probe_task,
            base_bench.frame,
            optimization=tuple(base_bench.partitions.intervals["model_selection"].keys()),
        )
        start_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.10)
        cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.25)
        start_pre = start_uq
        cand_pre = cand_uq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_prog = root / "start" / "program"
            ws_prog = root / "ws" / "program"
            start_prog.mkdir(parents=True)
            ws_prog.mkdir(parents=True)
            (start_prog / "predictor.py").write_text("# start\n", encoding="utf-8")
            (ws_prog / "predictor.py").write_text("# ws\n", encoding="utf-8")

            start = {
                "digest": "start-dig",
                "program": str(start_prog),
                "healthy": True,
                "local": {"score": 0.10, "status": "ok"},
                "evaluation": start_uq,
                "probes": {"status": "passed", "evaluated": 1, "passed": 1, "pass_rate": 1.0, "total": 1},
            }
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                deadline=clock.now() - 30.0,  # already past deadline (timeout!)
                usage=dict,
                event=lambda *_: None,
                start=start,
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
            )
            tools.close()  # simulate close_tools() before evaluate_ratchet_snapshot

            def fake_judge(b, program, stage, runtime, limits, **kw):
                if stage == LOCAL_STAGE:
                    return _ok_report(b, cand_uq), cand_uq
                if str(program) == str(start_prog):
                    return _ok_report(b, start_pre), start_pre
                return _ok_report(b, cand_pre), cand_pre

            # Case A: timeout workspace breaks probes (0%) -> blocked!
            with (
                patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge),
                patch(
                    "ecogym.episodes.tools.run_local_counterfactual_probes",
                    return_value={"status": "failed", "evaluated": 1, "passed": 0, "failed": 1, "pass_rate": 0.0},
                ),
            ):
                blocked = tools.evaluate_ratchet_snapshot(ws_prog, "ws-bad-probes", cancel=None)
            self.assertIsNone(blocked)

            # Case B: timeout workspace preserves probes (100%) -> accepted!
            with (
                patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge),
                patch(
                    "ecogym.episodes.tools.run_local_counterfactual_probes",
                    return_value={"status": "passed", "evaluated": 1, "passed": 1, "failed": 0, "pass_rate": 1.0},
                ),
            ):
                ok_ratchet = tools.evaluate_ratchet_snapshot(ws_prog, "ws-good-probes", cancel=None)
            self.assertIsNotNone(ok_ratchet)
            assert ok_ratchet is not None
            self.assertTrue(ok_ratchet["auto_workspace_ratchet"])

            # 3) _run_local_probes adapts fit_seconds headroom from summary["fit_seconds"] (fixes run2 fit_timeout!)
            seen_limits: list[Limits] = []

            def capture_probe_limits(*args, limits=None, **kw):
                assert limits is not None
                seen_limits.append(limits)
                return {"status": "passed", "evaluated": 1, "passed": 1, "failed": 0, "pass_rate": 1.0}

            tools_live = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start=start,
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
            )
            with patch("ecogym.episodes.tools.run_local_counterfactual_probes", side_effect=capture_probe_limits):
                tools_live._run_local_probes(ws_prog, "heavy-fit-dig", cand_uq, {"status": "ok", "fit_seconds": 79.7})
                tools_live._run_local_probes(ws_prog, "fast-fit-dig", cand_uq, {"status": "ok", "fit_seconds": 1.2})
            self.assertEqual(len(seen_limits), 2)
            # Heavy 79.7s model gets generous fit headroom (~134.55s > 79.7s, NOT capped at 30s!)
            self.assertGreater(seen_limits[0].fit_seconds, 120.0)
            self.assertGreater(seen_limits[0].total_seconds, seen_limits[0].fit_seconds)
            # Fast 1.2s model keeps lightweight 30s fit / 60s total limits
            self.assertAlmostEqual(seen_limits[1].fit_seconds, 30.0, places=1)
            self.assertAlmostEqual(seen_limits[1].total_seconds, 60.0, places=1)

            # 4) submit() surfaces clear Chinese detail for probe_eval_error and probe_unverified_low_budget
            tools_live._local_probe_cache["err-sub-dig"] = err_probes
            with (
                patch.object(
                    tools_live,
                    "_run_local",
                    return_value=(
                        1,
                        "err-sub-dig",
                        ws_prog,
                        {"status": "ok", "coverage": 1.0, "score": 0.25},
                        True,
                        {"passed": True, "reason": "passed", "candidate_score": 0.25},
                    ),
                ),
                patch.object(tools_live, "_audit_submission", return_value=([], None)),
            ):
                sub_res = tools_live.submit("try heavy model")
            self.assertFalse(sub_res["replaces_start"])
            self.assertEqual(sub_res["local_selection"]["reason"], "probe_eval_error")
            self.assertIn("probe_run_fit_timeout", sub_res["verdict"])

    def test_actionable_local_probe_warnings_and_strong_ladder_free_evals(self) -> None:
        raw_rep = {
            "summary": {"total": 2, "passed": 1, "failed": 1, "skipped": 0},
            "probes": [
                {
                    "name": "dilution_to_synwsp",
                    "column": "dilution_event",
                    "target": "log_synwsp",
                    "expected_sign": -1,
                    "median_delta": -0.0021,
                    "compliance_rate": 0.5,
                    "status": "failed",
                    "reason": "failed_horizons:1",
                    "horizons": {
                        1: {"n": 8, "passed": False, "compliance_rate": 0.25},
                        2: {"n": 8, "passed": True, "compliance_rate": 0.75},
                    },
                }
            ],
        }
        compact = summarize_local_probes(raw_rep, sample_size=8)
        self.assertIsNotNone(compact)
        assert compact is not None
        fp = compact["failed_probes"][0]
        self.assertEqual(fp["observed_sign"], -1)
        self.assertEqual(fp["expected_sign"], -1)
        self.assertEqual(fp["reason"], "failed_horizons:1")
        self.assertEqual(fp["failed_horizons"], [1])

        # Verify evaluate_local formats actionable compliance/median/horizon detail & respects strong-start free_evals=5
        bench = synthetic_bench()
        start_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.20)
        cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.22)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("# v1\n", encoding="utf-8")
            start_prog = root / "start" / "program"
            start_prog.mkdir(parents=True)
            (start_prog / "predictor.py").write_text("# start\n", encoding="utf-8")
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start-dig",
                    "program": str(start_prog),
                    "healthy": True,
                    "local": {"score": 0.20, "status": "ok"},
                    "evaluation": start_uq,
                },
                selection_policy=WALK_FORWARD_SELECTION,
            )
            # Continuous SE-scaled Ladder keeps uniform LADDER_FREE_EVALS (3) with no 0.15 score cliff
            self.assertEqual(tools._ladder_free_evals(), LADDER_FREE_EVALS)

            # Seed 1 prior unique eval -> next eval is #2 (< LADDER_FREE_EVALS -> NO Ladder warning!)
            tools._unique_eval_digests.update({"old1": 1})
            with (
                patch.object(
                    tools,
                    "_run_local_with_eval",
                    return_value=(
                        2,
                        "new2",
                        sub_dir,
                        {"status": "ok", "coverage": 1.0, "score": 0.22},
                        True,
                        {"passed": True, "reason": "passed", "candidate_score": 0.22},
                        cand_uq,
                    ),
                ),
                patch.object(tools, "_run_local_probes", return_value=compact),
                patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                tools._unique_eval_digests["new2"] = 2
                out3 = tools.evaluate_local()
            warns3 = "\n".join(out3.get("audit_warnings") or ())
            self.assertIn("合规率 50%", warns3)
            self.assertIn("失败步 h=1", warns3)
            self.assertNotIn("Ladder", warns3)

            # At unique_evals == 5 (>= LADDER_FREE_EVALS) -> Ladder warning triggers with "前 3 次免费"
            tools._unique_eval_digests.update({"new3": 3, "new4": 4, "new5": 5})
            with (
                patch.object(
                    tools,
                    "_run_local_with_eval",
                    return_value=(
                        5,
                        "new5",
                        sub_dir,
                        {"status": "ok", "coverage": 1.0, "score": 0.22},
                        True,
                        {"passed": True, "reason": "passed", "candidate_score": 0.22},
                        cand_uq,
                    ),
                ),
                patch.object(tools, "_run_local_probes", return_value=None),
                patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                out5 = tools.evaluate_local()
            warns5 = "\n".join(out5.get("audit_warnings") or ())
            self.assertIn(f"前 {LADDER_FREE_EVALS} 次免费", warns5)

            # Weak start also uses uniform LADDER_FREE_EVALS = 3
            tools.start["local"]["score"] = 0.05
            self.assertEqual(tools._ladder_free_evals(), LADDER_FREE_EVALS)

    def test_track2_custom_artifact_template_passes_exact_step_time_and_ctx96(self) -> None:
        # _dynamic_context_length derives context length from season_steps & horizons (hourly 24 -> 96)
        dyn_hourly = _dynamic_context_length([{"horizons": (1, 6, 24), "season_steps": 24}])
        self.assertEqual(dyn_hourly, 96)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t2_dir = root / "t2"
            t1_dir = root / "t1"
            EvolverTools._render_custom_artifact_probe_template(
                t2_dir,
                alias="my_t2",
                artifact_digest="d" * 64,
                kind="custom_model",
                context_length=96,
                include_values_alias=True,
            )
            EvolverTools._render_custom_artifact_probe_template(
                t1_dir,
                alias="my_t1",
                artifact_digest="e" * 64,
                kind="onnx_model",
                context_length=48,
                include_values_alias=False,
            )
            t2_src = (t2_dir / "predictor.py").read_text(encoding="utf-8")
            t1_src = (t1_dir / "predictor.py").read_text(encoding="utf-8")
            self.assertIn("'time': t_arr", t2_src)
            self.assertIn("'history_len': np.array([len(history)], dtype=np.int64)", t2_src)
            self.assertIn("CONTEXT_LENGTH = 96", t2_src)
            # Track-1 ONNX stays strictly minimal (only history_tail, context_length=48)
            self.assertNotIn("'time':", t1_src)
            self.assertIn("CONTEXT_LENGTH = 48", t1_src)

            # Execute the rendered Track-2 Predictor.forecast() against synthetic DatetimeIndex-like frames for 1h & 1d
            captured_payloads: list[dict] = []

            class FakeIdx:
                def __init__(self, asi8: np.ndarray) -> None:
                    self.asi8 = asi8

            class FakeFrame:
                def __init__(self, vals: np.ndarray, asi8: np.ndarray, cols: list[str]) -> None:
                    self._vals = vals
                    self.index = FakeIdx(asi8)
                    self.columns = cols
                    self.iloc = self

                def __len__(self) -> int:
                    return int(self._vals.shape[0])

                def __getitem__(self, key):
                    if isinstance(key, slice):
                        return FakeFrame(self._vals[key], self.index.asi8[key], self.columns)
                    if isinstance(key, str):
                        col_arr = self._vals[:, self.columns.index(key)]
                        return SimpleNamespace(
                            to_numpy=lambda dtype=float, copy=False: np.asarray(col_arr, dtype=dtype)
                        )
                    if isinstance(key, list):
                        idxs = [self.columns.index(c) for c in key]
                        return FakeFrame(self._vals[:, idxs], self.index.asi8, key)
                    raise TypeError(key)

                def to_numpy(self, dtype=float, copy=False):
                    return np.asarray(self._vals, dtype=dtype)

            fake_models_mod = SimpleNamespace(
                predict_artifact=lambda alias, payload, spec: (
                    captured_payloads.append(payload) or {"y@1": 1.0}
                )
            )
            ns: dict = {}
            with patch.dict("sys.modules", {"ecogym_models": fake_models_mod}):
                exec(compile(t2_src, str(t2_dir / "predictor.py"), "exec"), ns)
                for step in ("1h", "1d", "1D"):
                    steps = np.arange(47100, 47220, dtype=np.int64)
                    step_norm = step.lower()
                    asi8 = timestamps(steps, step_norm).astype("datetime64[ns]").astype(np.int64)
                    frame = FakeFrame(np.ones((len(steps), 2)), asi8, ["y", "u"])
                    pred = ns["Predictor"](
                        {"targets": ["y"], "horizons": [1], "step": step, "columns": [{"name": "y"}, {"name": "u"}]}
                    )
                    pred.forecast(frame)
                    got = captured_payloads[-1]
                    self.assertEqual(got["history_tail"].shape, (96, 2))
                    self.assertEqual(got["values"].shape, (96, 2))
                    self.assertTrue(np.array_equal(got["time"], steps[-96:]))
                    self.assertEqual(int(got["history_len"][0]), 120)

                # RangeIndex / integer index (HAS .asi8 in real pandas!) must NOT be misparsed as ns timestamps!
                class RangeLikeIdx:
                    def __init__(self, n: int) -> None:
                        self.dtype = np.dtype("int64")
                        self.asi8 = np.arange(n, dtype=np.int64)

                class TypedFakeFrame(FakeFrame):
                    def __init__(self, vals: np.ndarray, idx_obj, cols: list[str]) -> None:
                        self._vals = vals
                        self.index = idx_obj
                        self.columns = cols
                        self.iloc = self

                    def __getitem__(self, key):
                        if isinstance(key, slice):
                            sub_idx = SimpleNamespace(
                                dtype=self.index.dtype,
                                asi8=self.index.asi8[key],
                                tz=getattr(self.index, "tz", None),
                            )
                            if hasattr(self.index, "to_numpy"):
                                raw_np = self.index.to_numpy()[key]
                                sub_idx.to_numpy = lambda dtype=None, _a=raw_np: (
                                    _a.astype(dtype) if dtype is not None else _a
                                )
                            return TypedFakeFrame(self._vals[key], sub_idx, self.columns)
                        if isinstance(key, list):
                            idxs = [self.columns.index(c) for c in key]
                            return TypedFakeFrame(self._vals[:, idxs], self.index, key)
                        return super().__getitem__(key)

                pred_rng = ns["Predictor"](
                    {"targets": ["y"], "horizons": [1], "step": "1h", "columns": [{"name": "y"}, {"name": "u"}]}
                )
                rng_frame = TypedFakeFrame(np.ones((120, 2)), RangeLikeIdx(120), ["y", "u"])
                pred_rng.forecast(rng_frame)
                self.assertTrue(np.array_equal(captured_payloads[-1]["time"], np.arange(24, 120, dtype=np.int64)))

                # Pandas 3.0 datetime64[us] DatetimeIndex must convert cleanly without 1000x ns-division bug!
                us_steps = np.arange(47100, 47220, dtype=np.int64)
                us_arr = timestamps(us_steps, "1h").astype("datetime64[us]")
                us_idx = SimpleNamespace(
                    dtype=us_arr.dtype,
                    asi8=us_arr.astype(np.int64),
                    tz=None,
                    to_numpy=lambda dtype=None: us_arr.astype(dtype) if dtype is not None else us_arr,
                )
                us_frame = TypedFakeFrame(np.ones((120, 2)), us_idx, ["y", "u"])
                pred_rng.forecast(us_frame)
                self.assertTrue(np.array_equal(captured_payloads[-1]["time"], us_steps[-96:]))

    def test_huggingface_and_pypi_neutral_zero_key_search_backends(self) -> None:
        # 1) Default free web_search does NOT hit HuggingFace or PyPI (decoupled into explicit MCP tools)
        seen_default_urls: list[str] = []
        req_acad = {
            "model": "m",
            "messages": [{"role": "user", "content": "Perform a web search for the query: penman monteith"}],
        }
        with patch(
            "ecogym.episodes.search._http_fetch",
            side_effect=lambda u, **kw: (seen_default_urls.append(u) or (200, b"{}")),
        ):
            execute_hybrid_search(
                request_body=req_acad,
                request_bytes=json.dumps(req_acad).encode("utf-8"),
                mode="free",
            )
        self.assertFalse(any("huggingface.co" in u or "pypi.org" in u for u in seen_default_urls), seen_default_urls)

        # Structured search_hf_hub filters private & zero-signal entries and formats repo metadata cleanly
        hf_calls: list[str] = []
        hf_payload = json.dumps(
            [
                {"id": "private-org/secret", "private": True, "downloads": 9999},
                {
                    "id": "empty/zero-stub",
                    "downloads": 0,
                    "likes": 0,
                    "pipeline_tag": "time-series-forecasting",
                },
                {
                    "id": "acme-lab/tsfm-small",
                    "downloads": 54321,
                    "likes": 120,
                    "pipeline_tag": "time-series-forecasting",
                    "library_name": "uni2ts",
                    "tags": ["license:apache-2.0", "pytorch", "covariates"],
                    "lastModified": "2026-05-01T12:00:00Z",
                },
            ]
        ).encode("utf-8")

        with patch(
            "ecogym.episodes.search._http_fetch",
            side_effect=lambda url, **kw: (hf_calls.append(url) or (200, hf_payload)),
        ):
            res_hf = search_hf_hub("acme", pipeline_tag="time-series-forecasting", timeout=5.0)
        self.assertEqual(len(hf_calls), 1)
        self.assertIn("pipeline_tag=time-series-forecasting", hf_calls[0])
        # Private repo is filtered out; public entries (including acme-lab/tsfm-small) are returned cleanly
        self.assertFalse(any("private-org/secret" in r.url for r in res_hf))
        acme = next(r for r in res_hf if r.url == "https://huggingface.co/acme-lab/tsfm-small")
        self.assertIn("hf_repo_id=acme-lab/tsfm-small", acme.snippet)
        self.assertIn("license:apache-2.0", acme.snippet)
        self.assertEqual(acme.backend, "huggingface")
        res_hf = [acme]

        # 2) Structured search_pypi resolves exact package_name, handles 404 cleanly, and raises on 429
        pypi_ok = json.dumps(
            {
                "info": {
                    "name": "acme-ts",
                    "version": "1.2.3",
                    "summary": "Causal multivariate forecaster",
                    "license": "Apache-2.0",
                    "requires_python": ">=3.10",
                },
                "urls": [{"upload_time_iso_8601": "2026-06-10T00:00:00Z"}],
            }
        ).encode("utf-8")

        def fake_pypi_fetch(url: str, **kw):
            if "/acme-ts/json" in url:
                return 200, pypi_ok
            return 404, b"not found"

        with patch("ecogym.episodes.search._http_fetch", side_effect=fake_pypi_fetch):
            res_py = search_pypi(package_name="acme-ts", timeout=5.0)
        self.assertEqual(len(res_py), 1)
        self.assertEqual(res_py[0].url, "https://pypi.org/project/acme-ts/")
        self.assertIn("pypi_package=acme-ts", res_py[0].snippet)
        self.assertIn("acme-ts==1.2.3", res_py[0].snippet)

        with (
            patch("ecogym.episodes.search._http_fetch", return_value=(429, b"rate limit")),
            self.assertRaises(RuntimeError),
        ):
            search_pypi(package_name="acme-ts", timeout=5.0)

        # 3) Integration in execute_hybrid_search priority order
        req_body = {
            "model": "m",
            "messages": [{"role": "user", "content": "Perform a web search for the query: acme-ts"}],
        }
        outcome = execute_hybrid_search(
            request_body=req_body,
            request_bytes=json.dumps(req_body).encode("utf-8"),
            mode="free",
            free_backends={
                "huggingface": lambda q: [res_hf[0]],
                "pypi": lambda q: [res_py[0]],
            },
        )
        self.assertEqual(outcome.status, 200)
        self.assertEqual(outcome.backends_succeeded, ["huggingface", "pypi"])

    def test_effective_stage_minutes_front_loads_stage1_within_total_and_min_budget(self) -> None:
        # 2 stages with front_load=True (85m -> 47.6 + 37.4 = 85.0)
        s1 = effective_stage_minutes(85.0, 2, 1, front_load=True)
        s2 = effective_stage_minutes(85.0, 2, 2, front_load=True)
        self.assertGreater(s1, s2)
        self.assertAlmostEqual(s1 + s2, 85.0, places=1)
        self.assertGreaterEqual(s2, MIN_STAGE_MINUTES)

        # V31 Pillar 5: MIN_STAGE_MINUTES = 20.0 -> tight 2-stage budget is 40m (20.0 + 20.0),
        # sub-minimum 30m splits equally (15.0 + 15.0), and 60m front-loads cleanly (33.6 + 26.4 = 60.0)!
        self.assertEqual(effective_stage_minutes(40.0, 2, 1, front_load=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(40.0, 2, 2, front_load=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(30.0, 2, 1, front_load=True), 15.0)
        self.assertEqual(effective_stage_minutes(30.0, 2, 2, front_load=True), 15.0)

        # 3 stages with front_load=True (130m -> 54.6 + 37.7 + 37.7 = 130.0; tight 60m -> 20.0 each)
        t1 = effective_stage_minutes(130.0, 3, 1, front_load=True)
        t2 = effective_stage_minutes(130.0, 3, 2, front_load=True)
        t3 = effective_stage_minutes(130.0, 3, 3, front_load=True)
        self.assertGreater(t1, t2)
        self.assertEqual(t2, t3)
        self.assertAlmostEqual(t1 + t2 + t3, 130.0, places=1)
        self.assertGreaterEqual(t2, MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(60.0, 3, 1, front_load=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(60.0, 3, 2, front_load=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(60.0, 3, 3, front_load=True), MIN_STAGE_MINUTES)

        # front_load=False keeps exact equal split
        self.assertEqual(effective_stage_minutes(85.0, 2, 1, front_load=False), 42.5)
        self.assertEqual(effective_stage_minutes(85.0, 2, 2, front_load=False), 42.5)

    def test_fast_screen_incumbent_probes_stay_subset_scoped_and_step_delta_normalizes_1d(self) -> None:
        # 1) Multi-bench suite (2 tasks in same dataset): fast_benches picks 1 representative;
        #    screen_templates(scope="fast") MUST probe incumbent ONLY on that 1 fast bench at 16 samples,
        #    NOT all benches at 32 samples!
        base_bench = synthetic_bench()
        t1 = replace(
            base_bench.task,
            id="synth.ds1.a@1",
            dataset="ds1",
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        t2 = replace(
            base_bench.task,
            id="synth.ds1.b@1",
            dataset="ds1",
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        opt = tuple(base_bench.partitions.intervals["model_selection"].keys())
        b1 = Bench(t1, base_bench.frame, optimization=opt)
        b2 = Bench(t2, base_bench.frame, optimization=opt)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_root = root / "inc"
            (inc_root / "template").mkdir(parents=True)
            (inc_root / "template" / "predictor.py").write_text("# inc\n", encoding="utf-8")
            inc = SimpleNamespace(
                root=inc_root,
                digest="inc_dig",
                name="seed",
                agent=AgentSpec(model="deepseek-chat"),
            )
            et = EvolverTools(
                root=root / "evo",
                incumbent=inc,  # type: ignore[arg-type]
                names=("a",),
                tag="t",
                smoke=b1,
                others=(b2,),
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *a, **kw: None,
                generation=1,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
            )
            v1 = et.work / "variants" / "v1"
            v1.mkdir(parents=True)
            (v1 / "predictor.py").write_text("# v1\n", encoding="utf-8")

            probed_inc: list[tuple[str, int]] = []

            def fake_judge(b, program, stage, runtime, limits, **kwargs):
                ev = _make_eval_for_scale(b, stage, 0.15)
                return _ok_report(b, ev), ev

            def fake_probes(b, program, stage, runtime, *, sample_size=32, **kwargs):
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                if "# inc" in src:
                    probed_inc.append((b.task.id, int(sample_size)))
                return {
                    "probe_status": "passed",
                    "probe_passed": True,
                    "probe_pass_rate": 0.90,
                    "failed_probes": [],
                    "probe_count": 1,
                }

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch("ecogym.evolution.evolver.run_program_counterfactual_probes", side_effect=fake_probes),
            ):
                et.screen_templates(["v1"], scope="fast")
                # Only the 1 fast representative bench was probed on incumbent at sample_size=16!
                self.assertEqual(probed_inc, [(t1.id, FAST_SCREEN_PROBE_SAMPLE_SIZE)])
                # Later full _incumbent_probe_summaries() upgrades b1 (16->32) and fills b2 (32)
                full_ref = et._incumbent_probe_summaries()
                self.assertEqual(sorted(full_ref.keys()), [t1.id, t2.id])
                self.assertEqual(
                    sorted(probed_inc),
                    sorted([
                        (t1.id, FAST_SCREEN_PROBE_SAMPLE_SIZE),
                        (t1.id, FULL_PROBE_SAMPLE_SIZE),
                        (t2.id, FULL_PROBE_SAMPLE_SIZE),
                    ]),
                )

        # 2) predictor_runner._step_delta normalizes lowercase "1d" -> "1D" to avoid pandas 3.x Pandas4Warning
        runner_path = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "episodes" / "predictor_runner.py"
        runner_src = runner_path.read_text(encoding="utf-8")
        seen_raw: list[str] = []

        class FakeTimedelta:
            def __init__(self, val) -> None:
                seen_raw.append(str(val))
                self.val = val

            def __gt__(self, other) -> bool:
                return True

        fake_pd = SimpleNamespace(Timedelta=FakeTimedelta, notna=lambda x: True)
        # Extract and exec just _step_delta cleanly without running top-level fd dup side effects
        import ast

        mod_ast = ast.parse(runner_src)
        fn_node = next(n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "_step_delta")
        mini_mod = ast.Module(body=[fn_node], type_ignores=[])
        ns = {"contextlib": __import__("contextlib"), "pd": fake_pd, "np": np}
        exec(compile(mini_mod, "<_step_delta>", "exec"), ns)
        ns["_step_delta"]({"step": "1d"}, None)
        self.assertEqual(seen_raw[0], "1D")

    def test_local_probes_skip_insufficient_fit_budget_and_never_poison_start_cache(self) -> None:
        base_bench = synthetic_bench()
        probe_task = replace(
            base_bench.task,
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        bench = Bench(
            probe_task,
            base_bench.frame,
            optimization=tuple(base_bench.partitions.intervals["model_selection"].keys()),
        )
        start_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.10)
        cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.25)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_prog = root / "start" / "program"
            ws_prog = root / "ws" / "program"
            start_prog.mkdir(parents=True)
            ws_prog.mkdir(parents=True)
            (start_prog / "predictor.py").write_text("# start\n", encoding="utf-8")
            (ws_prog / "predictor.py").write_text("# ws\n", encoding="utf-8")

            # 1) left=25s (> 15s) but obs_fit=40s: MUST skip as skipped_low_budget with ZERO probe calls
            #    and MUST NOT poison _local_probe_cache or start["probes"]!
            start = {
                "digest": "heavy-start-dig",
                "program": str(start_prog),
                "healthy": True,
                "local": {"score": 0.10, "status": "ok", "fit_seconds": 40.0},
                "evaluation": start_uq,
            }
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                deadline=clock.now() + 25.0,
                usage=dict,
                event=lambda *_: None,
                start=start,
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
                min_probe_pass_rate=0.70,
            )
            with patch("ecogym.episodes.tools.run_local_counterfactual_probes") as mock_probe:
                res_low = tools._start_local_probes()
                mock_probe.assert_not_called()
            self.assertIsNotNone(res_low)
            assert res_low is not None
            self.assertEqual(res_low["status"], "skipped_low_budget")
            self.assertNotIn("heavy-start-dig", tools._local_probe_cache)
            self.assertNotIn("probes", start)

            # While start_probes is skipped_low_budget/error, low cand_pr (0.286) MUST fail closed,
            # whereas in calibrated mode (min_probe_pass_rate=0.70) high cand_pr (0.9286 >= 0.85) stays allowed
            # and strict mode (min_probe_pass_rate=None) requires 1.0.
            low_cand = {"status": "failed", "evaluated": 14, "passed": 4, "failed": 10, "pass_rate": 0.2857}
            hi_cand = {"status": "failed", "evaluated": 14, "passed": 13, "failed": 1, "pass_rate": 0.9286}
            g_low, w_low = apply_probe_non_regression_guard(
                {"passed": True, "reason": "passed"}, low_cand, res_low, require_probes=True, min_probe_pass_rate=0.70
            )
            self.assertFalse(g_low["passed"])
            self.assertEqual(g_low["reason"], "probe_unverified_low_budget")
            self.assertIsNotNone(w_low)
            g_hi, _ = apply_probe_non_regression_guard(
                {"passed": True, "reason": "passed"}, hi_cand, res_low, require_probes=True, min_probe_pass_rate=0.70
            )
            self.assertTrue(g_hi["passed"])
            g_hi_strict, _ = apply_probe_non_regression_guard(
                {"passed": True, "reason": "passed"}, hi_cand, res_low, require_probes=True, min_probe_pass_rate=None
            )
            self.assertFalse(g_hi_strict["passed"])

            # 2) Even if a transient "error" occurs at higher budget, it MUST NOT be cached in
            #    _local_probe_cache or start["probes"]!
            tools.deadline = clock.now() + 180.0
            transient_err = {
                "status": "error",
                "error": "probe_run_fit_timeout",
                "evaluated": 0,
                "pass_rate": None,
                "total": 1,
            }
            with patch("ecogym.episodes.tools.run_local_counterfactual_probes", return_value=transient_err):
                res_err = tools._start_local_probes()
            self.assertIsNotNone(res_err)
            assert res_err is not None
            self.assertEqual(res_err["status"], "error")
            self.assertNotIn("heavy-start-dig", tools._local_probe_cache)
            self.assertNotIn("probes", start)

            # Guard fails closed if start_probes is error & cand_pr=0.286
            g_start_err, _ = apply_probe_non_regression_guard(
                {"passed": True, "reason": "passed"}, low_cand, transient_err, require_probes=True
            )
            self.assertFalse(g_start_err["passed"])
            self.assertEqual(g_start_err["reason"], "probe_eval_error")

            # 3) Post-timeout evaluate_ratchet_snapshot(ignore_deadline=True) MUST re-run start probes
            #    with full adaptive fit headroom (75s > 40s), recover start_pr=1.0, and block cand_pr=0.286!
            #    Also verify even pre-poisoned start["probes"]={"status":"error"} is ignored and recovered.
            start["probes"] = dict(transient_err)
            tools.deadline = clock.now() - 30.0
            tools.close()

            seen_probe_calls: list[tuple[str, float]] = []

            def fake_judge(b, program, stage, runtime, limits, **kw):
                if stage == LOCAL_STAGE:
                    return _ok_report(b, cand_uq), cand_uq
                return _ok_report(b, start_uq if str(program) == str(start_prog) else cand_uq), (
                    start_uq if str(program) == str(start_prog) else cand_uq
                )

            def fake_probes(b, program, runtime, *, limits=None, **kw):
                assert limits is not None
                is_start = Path(program) == start_prog
                seen_probe_calls.append(("start" if is_start else "cand", float(limits.fit_seconds)))
                if is_start:
                    return {"status": "passed", "evaluated": 14, "passed": 14, "failed": 0, "pass_rate": 1.0}
                return dict(low_cand)

            with (
                patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge),
                patch("ecogym.episodes.tools.run_local_counterfactual_probes", side_effect=fake_probes),
            ):
                blocked = tools.evaluate_ratchet_snapshot(ws_prog, "ws-low-pr", cancel=None)
            self.assertIsNone(blocked)
            start_calls = [fit_s for role, fit_s in seen_probe_calls if role == "start"]
            self.assertEqual(len(start_calls), 1)
            self.assertGreaterEqual(start_calls[0], 70.0)
            self.assertEqual(start["probes"]["status"], "passed")
            self.assertAlmostEqual(start["probes"]["pass_rate"], 1.0, places=4)

            # Subsequent ratchet snapshot with strong probes hits cached start_pr=1.0 (0 extra start calls) & passes
            seen_probe_calls.clear()

            def fake_probes_good(b, program, runtime, *, limits=None, **kw):
                is_start = Path(program) == start_prog
                seen_probe_calls.append(("start" if is_start else "cand", float(limits.fit_seconds)))
                return dict(hi_cand)

            with (
                patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge),
                patch("ecogym.episodes.tools.run_local_counterfactual_probes", side_effect=fake_probes_good),
            ):
                accepted = tools.evaluate_ratchet_snapshot(ws_prog, "ws-hi-pr", cancel=None)
            self.assertIsNotNone(accepted)
            self.assertEqual([role for role, _ in seen_probe_calls], ["cand"])

    def test_evolver_transient_probe_errors_are_never_cached_and_retry_at_higher_budget(self) -> None:
        base_bench = synthetic_bench()
        t1 = replace(
            base_bench.task,
            id="synth.ds1.a@1",
            dataset="ds1",
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        t2 = replace(
            base_bench.task,
            id="synth.ds2.b@1",
            dataset="ds2",
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        opt = tuple(base_bench.partitions.intervals["model_selection"].keys())
        b1 = Bench(t1, base_bench.frame, optimization=opt)
        b2 = Bench(t2, base_bench.frame, optimization=opt)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_root = root / "inc"
            (inc_root / "template").mkdir(parents=True)
            (inc_root / "template" / "predictor.py").write_text("# inc\n", encoding="utf-8")
            inc = SimpleNamespace(
                root=inc_root,
                digest="inc_dig",
                name="seed",
                agent=AgentSpec(model="deepseek-chat"),
            )
            shared_judged: dict = {}
            et = EvolverTools(
                root=root / "evo",
                incumbent=inc,  # type: ignore[arg-type]
                names=("a",),
                tag="t",
                smoke=b1,
                others=(b2,),
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *a, **kw: None,
                generation=1,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
                shared_judged=shared_judged,
            )
            v1 = et.work / "variants" / "v1"
            v1.mkdir(parents=True)
            (v1 / "predictor.py").write_text("# v1\n", encoding="utf-8")

            judge_calls: list[tuple[str, str]] = []
            probe_calls: list[tuple[str, str, int, float]] = []

            def fake_judge(b, program, stage, runtime, limits, **kwargs):
                tag = "v1" if "# v1" in (Path(program) / "predictor.py").read_text(encoding="utf-8") else "inc"
                judge_calls.append((tag, b.task.id))
                ev = _make_eval_for_scale(b, stage, 0.20)
                return _ok_report(b, ev), ev

            def fake_probes(b, program, stage, runtime, *, limits=None, sample_size=32, **kwargs):
                assert limits is not None
                tag = "v1" if "# v1" in (Path(program) / "predictor.py").read_text(encoding="utf-8") else "inc"
                cap = float(limits.total_seconds)
                probe_calls.append((tag, b.task.id, int(sample_size), cap))
                # Under tight total_seconds_cap <= 25s: t1 returns probe_status="error", t2 raises exception!
                if cap <= 25.0:
                    if b.task.id == t1.id:
                        return {
                            "total": 1,
                            "evaluated": 1,
                            "passed_count": 0,
                            "failed_count": 1,
                            "skipped_count": 0,
                            "probe_passed": False,
                            "probe_pass_rate": 0.0,
                            "probe_status": "error",
                            "failed_probes": ["probe_run_fit_timeout"],
                        }
                    raise RuntimeError("tight cap timeout")
                # Incumbent t2 fails legitimately (probe_status="failed") to verify real failures ARE cached
                if tag == "inc" and b.task.id == t2.id:
                    return {
                        "total": 1,
                        "evaluated": 1,
                        "passed_count": 0,
                        "failed_count": 1,
                        "skipped_count": 0,
                        "probe_passed": False,
                        "probe_pass_rate": 0.0,
                        "probe_status": "failed",
                        "failed_probes": ["p1"],
                    }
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

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch("ecogym.evolution.evolver.run_program_counterfactual_probes", side_effect=fake_probes),
            ):
                # 1) Tight-cap fresh evaluation of v1: returns probe_status="error" (no sample_size) to caller,
                #    keeps ok judge reports cached, and strips transient error probes from _judged/_shared_judged!
                rep_tight = et._judge_template(
                    v1,
                    et.root / "checks" / "v1-tight",
                    benches=[b1, b2],
                    total_seconds_cap=20.0,
                    run_probes=True,
                    probe_sample_size=FAST_SCREEN_PROBE_SAMPLE_SIZE,
                )
                self.assertEqual(rep_tight[t1.id]["probes"]["probe_status"], "error")
                self.assertEqual(rep_tight[t2.id]["probes"]["probe_status"], "error")
                self.assertNotIn("sample_size", rep_tight[t1.id]["probes"])
                self.assertNotIn("sample_size", rep_tight[t2.id]["probes"])
                for store_map in (et._judged, shared_judged):
                    for cached_reps in store_map.values():
                        self.assertNotIn("probes", cached_reps[t1.id])
                        self.assertNotIn("probes", cached_reps[t2.id])

                # 2) Subsequent uncapped call at SAME sample_size=16 MUST hit judge cache (0 extra judge calls)
                #    and RETRY probes on BOTH tasks, then cache valid 16-sample probes!
                judge_calls.clear()
                probe_calls.clear()
                rep_retry = et._judge_template(
                    v1,
                    et.root / "checks" / "v1-retry",
                    benches=[b1, b2],
                    total_seconds_cap=None,
                    run_probes=True,
                    probe_sample_size=FAST_SCREEN_PROBE_SAMPLE_SIZE,
                )
                self.assertEqual(judge_calls, [])
                self.assertEqual(
                    sorted((tid, sz) for _, tid, sz, _ in probe_calls),
                    [(t1.id, FAST_SCREEN_PROBE_SAMPLE_SIZE), (t2.id, FAST_SCREEN_PROBE_SAMPLE_SIZE)],
                )
                self.assertEqual(rep_retry[t1.id]["probes"]["probe_status"], "passed")
                self.assertEqual(rep_retry[t2.id]["probes"]["probe_status"], "passed")
                self.assertEqual(rep_retry[t1.id]["probes"]["sample_size"], FAST_SCREEN_PROBE_SAMPLE_SIZE)

                # 3) Tight-cap upgrade (16 -> 32) returns error to caller but preserves valid 16-sample cache
                #    so a later uncapped 32-sample call STILL retries!
                probe_calls.clear()
                rep_upg_err = et._judge_template(
                    v1,
                    et.root / "checks" / "v1-upg-err",
                    benches=[b1, b2],
                    total_seconds_cap=20.0,
                    run_probes=True,
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                )
                self.assertEqual(rep_upg_err[t1.id]["probes"]["probe_status"], "error")
                probe_calls.clear()
                rep_upg_ok = et._judge_template(
                    v1,
                    et.root / "checks" / "v1-upg-ok",
                    benches=[b1, b2],
                    total_seconds_cap=None,
                    run_probes=True,
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                )
                self.assertEqual(
                    sorted((tid, sz) for _, tid, sz, _ in probe_calls),
                    [(t1.id, FULL_PROBE_SAMPLE_SIZE), (t2.id, FULL_PROBE_SAMPLE_SIZE)],
                )
                self.assertEqual(rep_upg_ok[t1.id]["probes"]["probe_status"], "passed")
                self.assertEqual(rep_upg_ok[t1.id]["probes"]["sample_size"], FULL_PROBE_SAMPLE_SIZE)

                # 4) _incumbent_probe_summaries under tight cap does NOT cache error probes in _incumbent_probes,
                #    and retries cleanly on uncapped full call; genuine probe_status="failed" IS cached!
                probe_calls.clear()
                inc_tight = et._incumbent_probe_summaries(
                    benches=[b1, b2],
                    probe_sample_size=FAST_SCREEN_PROBE_SAMPLE_SIZE,
                    total_seconds_cap=20.0,
                )
                self.assertEqual(inc_tight, {})
                self.assertEqual(et._incumbent_probes, {})

                probe_calls.clear()
                inc_full = et._incumbent_probe_summaries(
                    benches=[b1, b2],
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                    total_seconds_cap=None,
                )
                self.assertEqual(inc_full[t1.id]["probe_status"], "passed")
                self.assertEqual(inc_full[t2.id]["probe_status"], "failed")
                self.assertEqual(
                    sorted((tid, sz) for _, tid, sz, _ in probe_calls),
                    [(t1.id, FULL_PROBE_SAMPLE_SIZE), (t2.id, FULL_PROBE_SAMPLE_SIZE)],
                )
                # Repeat full call hits cache with ZERO extra probe runs (even for genuine probe_status="failed"!)
                probe_calls.clear()
                inc_cached = et._incumbent_probe_summaries(
                    benches=[b1, b2],
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                    total_seconds_cap=None,
                )
                self.assertEqual(probe_calls, [])
                self.assertEqual(inc_cached[t2.id]["probe_status"], "failed")

    def test_search_rejects_academic_slash_phrases_and_parses_non_hf_urls_cleanly(self) -> None:
        # 1) Empty structured search calls make ZERO HTTP calls
        with patch("ecogym.episodes.search._http_fetch") as mock_http:
            self.assertEqual(search_hf_hub(), [])
            self.assertEqual(search_pypi(), [])
            mock_http.assert_not_called()

        # 2) Structured search_hf_hub rejects invalid repo_id traversal/slash phrases with ZERO HTTP calls
        with patch("ecogym.episodes.search._http_fetch") as mock_bad_hf:
            for bad_rid in ("../etc/passwd", "a/b/c", "bad repo"):
                with self.assertRaises(ValueError):
                    search_hf_hub(repo_id=bad_rid, timeout=5.0)
            mock_bad_hf.assert_not_called()

        hf_exact = json.dumps(
            {"id": "acme-lab/tsfm-small", "downloads": 0, "likes": 0, "pipeline_tag": "time-series-forecasting"}
        ).encode("utf-8")
        urls_ex: list[str] = []
        with patch(
            "ecogym.episodes.search._http_fetch",
            side_effect=lambda url, **kw: (urls_ex.append(url) or (200, hf_exact)),
        ):
            res_ex = search_hf_hub(repo_id="acme-lab/tsfm-small", timeout=5.0)
        self.assertEqual(urls_ex, ["https://huggingface.co/api/models/acme-lab/tsfm-small"])
        self.assertEqual([r.url for r in res_ex], ["https://huggingface.co/acme-lab/tsfm-small"])

        # 3) Structured search_pypi rejects invalid package names and resolves valid ones cleanly
        with self.assertRaises(ValueError):
            search_pypi(package_name="../bad", timeout=5.0)
        pypi_urls: list[str] = []
        with patch(
            "ecogym.episodes.search._http_fetch",
            side_effect=lambda url, **kw: (
                pypi_urls.append(url)
                or (
                    200,
                    json.dumps(
                        {"info": {"name": "acme-ts", "version": "1.0.0", "summary": "Tool"}, "urls": []}
                    ).encode("utf-8"),
                )
            ),
        ):
            res_py_url = search_pypi(package_name="acme-ts", timeout=5.0)
        self.assertEqual(pypi_urls, ["https://pypi.org/pypi/acme-ts/json"])
        self.assertEqual(len(res_py_url), 1)
        self.assertEqual(res_py_url[0].url, "https://pypi.org/project/acme-ts/")

    def test_submit_grace_period_probe_budget_walk_forward_null_start_and_error_short_circuit(self) -> None:
        base_bench = synthetic_bench()
        probe_task = replace(
            base_bench.task,
            probes=({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},),
        )
        bench = Bench(
            probe_task,
            base_bench.frame,
            optimization=tuple(base_bench.partitions.intervals["model_selection"].keys()),
        )
        start_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.10)
        cand_uq = _make_eval_for_scale(bench, LOCAL_STAGE, 0.25)

        # 1) walk_forward_selection with require_probes=True fails closed on candidate error even when start_probes=None
        wf_err = walk_forward_selection(
            cand_uq,
            start_uq,
            pre_available=False,
            candidate_probes={"status": "error", "error": "probe_run_fit_timeout", "evaluated": 1, "pass_rate": 0.0},
            start_probes=None,
            require_probes=True,
        )
        self.assertFalse(wf_err["passed"])
        self.assertEqual(wf_err["reason"], "probe_eval_error")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_prog = root / "start" / "program"
            sub_dir = root / "work" / "submission"
            start_prog.mkdir(parents=True)
            sub_dir.mkdir(parents=True)
            (start_prog / "predictor.py").write_text("# start\n", encoding="utf-8")
            (sub_dir / "predictor.py").write_text("# cand\n", encoding="utf-8")

            # 2) submit() during wrap-up grace (deadline passed by 10s, grace=180s) runs probes cleanly & admits pass
            tools_grace = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                deadline=clock.now() - 10.0,
                grace_seconds=180.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "start-dig",
                    "program": str(start_prog),
                    "healthy": True,
                    "local": {"score": 0.10, "status": "ok", "fit_seconds": 1.0},
                    "evaluation": start_uq,
                    "probes": {"status": "passed", "evaluated": 1, "passed": 1, "pass_rate": 1.0, "total": 1},
                },
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
            )
            probe_runs: list[float] = []
            with (
                patch.object(
                    tools_grace,
                    "_run_local",
                    return_value=(
                        1,
                        "grace-pass-dig",
                        sub_dir,
                        {"status": "ok", "coverage": 1.0, "score": 0.25, "fit_seconds": 1.0},
                        True,
                        {"passed": True, "reason": "passed", "candidate_score": 0.25},
                    ),
                ),
                patch(
                    "ecogym.episodes.tools.run_local_counterfactual_probes",
                    side_effect=lambda *a, limits=None, **kw: (
                        probe_runs.append(float(limits.fit_seconds))
                        or {"status": "passed", "evaluated": 1, "passed": 1, "pass_rate": 1.0, "total": 1}
                    ),
                ),
                patch.object(tools_grace, "_audit_submission", return_value=([], None)),
            ):
                res_grace = tools_grace.submit("wrap-up submission")
            self.assertEqual(len(probe_runs), 1)
            self.assertTrue(res_grace["replaces_start"])
            self.assertEqual(res_grace["local_selection"]["reason"], "passed")

            # When remaining grace itself is < 15s (e.g. deadline - 170s, grace = 180s), submit() still skips safely
            tools_grace.deadline = clock.now() - 170.0
            probe_runs.clear()
            with (
                patch.object(
                    tools_grace,
                    "_run_local",
                    return_value=(
                        2,
                        "grace-low-dig",
                        sub_dir,
                        {"status": "ok", "coverage": 1.0, "score": 0.25, "fit_seconds": 1.0},
                        True,
                        {"passed": True, "reason": "passed", "candidate_score": 0.25},
                    ),
                ),
                patch("ecogym.episodes.tools.run_local_counterfactual_probes") as mock_low,
                patch.object(tools_grace, "_audit_submission", return_value=([], None)),
            ):
                res_grace_low = tools_grace.submit("almost expired grace")
                mock_low.assert_not_called()
            self.assertFalse(res_grace_low["replaces_start"])
            self.assertEqual(res_grace_low["local_selection"]["reason"], "probe_unverified_low_budget")

            # 3) _apply_local_probe_guard does NOT run expensive _start_local_probes when candidate already errored,
            #    and _start_local_probes falls back to start["report"]["fit_seconds"] when missing from start["local"]
            tools_err = EpisodeTools(
                bench=bench,
                root=root,
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(fit_seconds=600.0, forecast_seconds=60.0, total_seconds=1800.0),
                deadline=clock.now() + 25.0,
                usage=dict,
                event=lambda *_: None,
                start={
                    "digest": "heavy-rep-start",
                    "program": str(start_prog),
                    "healthy": True,
                    "local": {"score": 0.10, "status": "ok"},
                    "report": {"status": "ok", "fit_seconds": 40.0},
                    "evaluation": start_uq,
                },
                selection_policy=WALK_FORWARD_SELECTION,
                require_probes=True,
            )
            with patch("ecogym.episodes.tools.run_local_counterfactual_probes") as mock_start_probe:
                sel_err, _ = tools_err._apply_local_probe_guard(
                    {"passed": True, "reason": "passed"},
                    {"status": "error", "error": "probe_run_fit_timeout", "pass_rate": 0.0},
                    accepted=True,
                )
                # Also verify _start_local_probes sees report["fit_seconds"]=40.0 and skips at left=25s!
                res_start_skip = tools_err._start_local_probes()
                mock_start_probe.assert_not_called()
            self.assertFalse(sel_err["passed"])
            self.assertEqual(sel_err["reason"], "probe_eval_error")
            self.assertIsNotNone(res_start_skip)
            assert res_start_skip is not None
            self.assertEqual(res_start_skip["status"], "skipped_low_budget")

    def test_evolver_budget_event_probe_cancel_and_subset_full_cache_propagation(self) -> None:
        self.assertTrue(_is_transient_probe_summary({}))
        base_bench = synthetic_bench()
        probe_def = ({"name": "p1", "column": "u", "delta": 1.0, "target": "y", "expected_sign": 1, "horizons": (1,)},)
        t1 = replace(base_bench.task, id="synth.ds1.a@1", dataset="ds1", probes=probe_def)
        t2 = replace(base_bench.task, id="synth.ds2.b@1", dataset="ds2", probes=probe_def)
        opt = tuple(base_bench.partitions.intervals["model_selection"].keys())
        b1 = Bench(t1, base_bench.frame, optimization=opt)
        b2 = Bench(t2, base_bench.frame, optimization=opt)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc_root = root / "inc"
            (inc_root / "template").mkdir(parents=True)
            (inc_root / "template" / "predictor.py").write_text("# inc\n", encoding="utf-8")
            inc = SimpleNamespace(
                root=inc_root, digest="inc_dig", name="seed", agent=AgentSpec(model="deepseek-chat")
            )
            shared_judged: dict = {}
            et = EvolverTools(
                root=root / "evo",
                incumbent=inc,  # type: ignore[arg-type]
                names=("a",),
                tag="t",
                smoke=b1,
                others=(b2,),
                runtime=SimpleNamespace(),  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=dict,
                event=lambda *a, **kw: None,
                generation=1,
                suite_gates=SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02),
                shared_judged=shared_judged,
            )
            v1 = et.work / "variants" / "v1"
            v1.mkdir(parents=True)
            (v1 / "predictor.py").write_text("# v1\n", encoding="utf-8")

            def fake_judge(b, program, stage, runtime, limits, **kwargs):
                ev = _make_eval_for_scale(b, stage, 0.20)
                return _ok_report(b, ev), ev

            # 1) budget_event firing during run_program_counterfactual_probes (both fresh and cache-hit backfill)
            #    MUST return transient probe_status="error" without crashing with Cancelled or poisoning caches!
            budget_ev = threading.Event()
            comp_cancel = _CompositeCancel(None, budget_ev)

            def fake_probe_budget_cancel(b, program, stage, runtime, **kwargs):
                budget_ev.set()
                raise Cancelled("probe budget expired")

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch(
                    "ecogym.evolution.evolver.run_program_counterfactual_probes",
                    side_effect=fake_probe_budget_cancel,
                ),
            ):
                rep_fresh = et._judge_template(
                    v1,
                    et.root / "checks" / "fresh-bcap",
                    benches=[b1, b2],
                    cancel_override=comp_cancel,
                    budget_event=budget_ev,
                    run_probes=True,
                )
                self.assertEqual(rep_fresh[t1.id]["probes"]["probe_status"], "error")
                self.assertEqual(rep_fresh[t2.id]["probes"]["probe_status"], "error")
                for cached_map in (et._judged, shared_judged):
                    for entry in cached_map.values():
                        self.assertNotIn("probes", entry[t1.id])
                        self.assertNotIn("probes", entry[t2.id])

                # Cache-hit backfill path with budget_event also fails closed without raising Cancelled
                budget_ev.clear()
                rep_fill = et._judge_template(
                    v1,
                    et.root / "checks" / "fill-bcap",
                    benches=[b1, b2],
                    cancel_override=comp_cancel,
                    budget_event=budget_ev,
                    run_probes=True,
                )
                self.assertEqual(rep_fill[t1.id]["probes"]["probe_status"], "error")

            # Real parent cancellation STILL propagates Cancelled
            parent_cancel = threading.Event()
            parent_cancel.set()
            et._judge_cancel = parent_cancel
            try:
                with (
                    patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                    patch(
                        "ecogym.evolution.evolver.run_program_counterfactual_probes",
                        side_effect=Cancelled("parent cancelled"),
                    ),
                    self.assertRaises(Cancelled),
                ):
                    et._judge_template(
                        v1,
                        et.root / "checks" / "parent-cancel",
                        benches=[b1, b2],
                        cancel_override=_CompositeCancel(parent_cancel, budget_ev),
                        budget_event=budget_ev,
                        run_probes=True,
                    )
            finally:
                et._judge_cancel = None

            # 2) Subset backfill at sample_size=32 propagates into full-suite cache without re-running b1,
            #    and a later sample_size=16 subset call NEVER downgrades cached sample_size=32 probes!
            probe_runs: list[tuple[str, int]] = []

            def fake_probe_ok(b, program, stage, runtime, *, sample_size=32, **kwargs):
                probe_runs.append((b.task.id, int(sample_size)))
                return {
                    "probe_status": "passed",
                    "probe_passed": True,
                    "probe_pass_rate": 1.0,
                    "failed_probes": [],
                }

            with (
                patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge),
                patch("ecogym.evolution.evolver.run_program_counterfactual_probes", side_effect=fake_probe_ok),
            ):
                et._judge_template(
                    v1,
                    et.root / "checks" / "sub-32",
                    benches=[b1],
                    run_probes=True,
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                )
                self.assertEqual(probe_runs, [(t1.id, FULL_PROBE_SAMPLE_SIZE)])
                probe_runs.clear()
                rep_full = et._judge_template(
                    v1,
                    et.root / "checks" / "full-32",
                    benches=[b1, b2],
                    run_probes=True,
                    probe_sample_size=FULL_PROBE_SAMPLE_SIZE,
                )
                # Only b2 needed probing because b1's 32-sample probe propagated into the full-suite cache!
                self.assertEqual(probe_runs, [(t2.id, FULL_PROBE_SAMPLE_SIZE)])
                self.assertEqual(rep_full[t1.id]["probes"]["sample_size"], FULL_PROBE_SAMPLE_SIZE)
                self.assertEqual(rep_full[t2.id]["probes"]["sample_size"], FULL_PROBE_SAMPLE_SIZE)

                # Subsequent 16-sample call hits 32-sample cache with 0 extra probe calls and preserves sample_size=32
                probe_runs.clear()
                rep_fast = et._judge_template(
                    v1,
                    et.root / "checks" / "sub-16",
                    benches=[b1],
                    run_probes=True,
                    probe_sample_size=FAST_SCREEN_PROBE_SAMPLE_SIZE,
                )
                self.assertEqual(probe_runs, [])
                self.assertEqual(rep_fast[t1.id]["probes"]["sample_size"], FULL_PROBE_SAMPLE_SIZE)

    def test_search_handles_backticks_cjk_punctuation_digit_owners_and_intent_slash_phrases(self) -> None:
        # Structured search_hf_hub handles digit-leading owners cleanly via repo_id, and search_pypi handles
        # PEP-503 package name normalization and candidate query tokens without prose scraping.
        for rid in ("amazon/chronos-2", "01-ai/Yi-34B"):
            payload = json.dumps(
                {"id": rid, "downloads": 5000, "likes": 40, "pipeline_tag": "time-series-forecasting"}
            ).encode("utf-8")
            seen_urls: list[str] = []
            with patch(
                "ecogym.episodes.search._http_fetch",
                side_effect=lambda u, _s=seen_urls, _p=payload, **kw: (_s.append(u) or (200, _p)),
            ):
                res = search_hf_hub(repo_id=rid, timeout=5.0)
            self.assertEqual(seen_urls, [f"https://huggingface.co/api/models/{rid}"])
            self.assertEqual([r.url for r in res], [f"https://huggingface.co/{rid}"])

        uni2ts_pypi_ok = json.dumps(
            {
                "info": {
                    "name": "uni2ts",
                    "version": "2.0.0",
                    "summary": "Unified Training of Universal Time Series Forecasting Transformers",
                    "license": "Apache-2.0",
                },
                "urls": [{"upload_time_iso_8601": "2026-06-01T00:00:00Z"}],
            }
        ).encode("utf-8")
        seen_py: list[str] = []
        with patch(
            "ecogym.episodes.search._http_fetch",
            side_effect=lambda u, **kw: (seen_py.append(u) or (200, uni2ts_pypi_ok)),
        ):
            res_py = search_pypi(package_name="uni2ts", timeout=5.0)
        self.assertEqual(seen_py, ["https://pypi.org/pypi/uni2ts/json"])
        self.assertEqual([r.url for r in res_py], ["https://pypi.org/project/uni2ts/"])

        # Empty / invalid URLs are rejected cleanly instead of scraping arbitrary prose words
        with patch("ecogym.episodes.search._http_fetch") as mock_hf_only_pypi:
            with self.assertRaises(ValueError):
                search_pypi(package_name="https://huggingface.co/amazon/chronos-2", timeout=5.0)
            mock_hf_only_pypi.assert_not_called()


if __name__ == "__main__":
    unittest.main()
