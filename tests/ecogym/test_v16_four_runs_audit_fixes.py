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

from ecogym.episodes.agent import AgentSpec
from ecogym.episodes.judge import Evaluation, Limits, Run, report_of, timestamps
from ecogym.episodes.runner import CONTINUE_PROVIDER_STALL_SHARE, _follow_up
from ecogym.episodes.search import (
    _search_huggingface,
    _search_pypi,
    clear_search_state,
    execute_hybrid_search,
)
from ecogym.episodes.tools import (
    LADDER_FREE_EVALS,
    LADDER_STRONG_FREE_EVALS,
    LOCAL_STAGE,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
    summarize_local_probes,
)
from ecogym.evaluation.harness import Bench
from ecogym.evaluation.suite import SuiteGates
from ecogym.evolution.evolver import (
    CUSTOM_TRACK2_DEFAULT_CONTEXT_LENGTH,
    FAST_SCREEN_PROBE_SAMPLE_SIZE,
    FULL_PROBE_SAMPLE_SIZE,
    LOCAL_COLLAPSE_THRESHOLD,
    NAIVE_PROBE_FLOOR_EXTRA_CAP,
    EvolverTools,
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
        et = object.__new__(EvolverTools)
        et.suite_gates = SuiteGates(require_probes=True, min_probe_pass_rate=0.70, probe_regression_tol=0.02)
        ref_naive = {"t0": {"status": "ok", "coverage": 1.0, "score": 0.0}}
        ref_strong = {"t0": {"status": "ok", "coverage": 1.0, "score": 0.25}}
        ref_probes = {"t0": {"probe_status": "passed", "probe_pass_rate": 0.34}}

        # 1) No observed episode probe rate -> fallback floor min_pr - 0.05 = 0.65 (override_inc_rate stays None)
        et.incumbent_episode_probe_rate = None
        inc_r, req_f = et._naive_incumbent_probe_floor(ref_naive, ref_probes)
        self.assertIsNone(inc_r)
        self.assertAlmostEqual(req_f or 0.0, 0.65, places=4)

        # 2) Moderate observed rate (0.75) -> 0.75 - 0.02 = 0.73 (below cap 0.75)
        et.incumbent_episode_probe_rate = 0.75
        inc_r2, req_f2 = et._naive_incumbent_probe_floor(ref_naive, ref_probes)
        self.assertAlmostEqual(inc_r2 or 0.0, 0.75, places=4)
        self.assertAlmostEqual(req_f2 or 0.0, 0.73, places=4)

        # 3) High observed rate (0.85, 0.95) -> capped at min_pr + NAIVE_PROBE_FLOOR_EXTRA_CAP (0.75)
        for high_obs in (0.85, 0.95):
            et.incumbent_episode_probe_rate = high_obs
            inc_rh, req_fh = et._naive_incumbent_probe_floor(ref_naive, ref_probes)
            expected_floor = 0.70 + NAIVE_PROBE_FLOOR_EXTRA_CAP
            self.assertAlmostEqual(req_fh or 0.0, expected_floor, places=4)
            self.assertAlmostEqual(inc_rh or 0.0, expected_floor + 0.02, places=4)

        # 4) Non-naive incumbent (score 0.25) -> returns (None, None) so relative floor applies
        et.incumbent_episode_probe_rate = 0.90
        self.assertEqual(et._naive_incumbent_probe_floor(ref_strong, ref_probes), (None, None))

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
            et._incumbent_probe_cache = {
                probe_task.id: {"probe_status": "passed", "probe_pass_rate": 0.90, "sample_size": 32}
            }

            seen_probe_samples: list[int] = []

            def fake_judge_program(b, program, stage, runtime, limits, **kwargs):
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                scale = -0.45 if "# bad" in src else 0.0
                ev = _make_eval_for_scale(b, stage, scale)
                return _ok_report(b, ev), ev

            def fake_probe_runner(b, program, stage, runtime, *, sample_size=32, **kwargs):
                seen_probe_samples.append(int(sample_size))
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
                # Incumbent smoke ran probes once (FULL=32) or used cache, and v_bad ran with FAST=16
                self.assertIn(FAST_SCREEN_PROBE_SAMPLE_SIZE, seen_probe_samples)
                seen_probe_samples.clear()
                row = fast_out["variants"][0]
                self.assertIn("probe_warning", row)
                self.assertIn("collapse_warning", row)
                self.assertLess(float(row["mean"]), LOCAL_COLLAPSE_THRESHOLD)
                self.assertAlmostEqual(float(row["probes"]["pass_rate"]), 0.0, places=4)
                self.assertIn("探针", fast_out["note"])
                self.assertIn("塌陷", fast_out["note"])

                # Now run scope="full" (sample_size=32): MUST upgrade 16-sample cache entry instead of reusing it!
                full_out = et.screen_templates(["v_bad"], scope="full")
                self.assertEqual(seen_probe_samples, [FULL_PROBE_SAMPLE_SIZE])
                self.assertAlmostEqual(float(full_out["variants"][0]["probes"]["pass_rate"]), 0.0, places=4)

                # Running scope="fast" again now hits the 32-sample cache with ZERO extra probe call!
                et.screen_templates(["v_bad"], scope="fast")
                self.assertEqual(seen_probe_samples, [FULL_PROBE_SAMPLE_SIZE])

                # Legacy cached dict without "sample_size" also hits cache cleanly
                for entry_map in et._judged.values():
                    for rep in entry_map.values():
                        if isinstance(rep.get("probes"), dict):
                            rep["probes"].pop("sample_size", None)
                et.screen_templates(["v_bad"], scope="full")
                self.assertEqual(seen_probe_samples, [FULL_PROBE_SAMPLE_SIZE])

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

        # Control: if local_evaluations > 0 and score > 0, tool_loop_aborted must NOT discard real work
        attempts.clear()

        def fake_run_episode_with_eval(cfg, ledger_path, **kw):
            attempts.append({})
            return {
                "episode": "ep:did_work",
                "status": "finished",
                "score": 0.210,
                "predictions": "/tmp/p3.npz",
                "scored": {"start": False, "predictions_digest": "d3", "digest": "p3"},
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

        # When require_probes=False or start_pr==0.0, stays non-blocking
        g_noreq, _ = apply_probe_non_regression_guard(
            sel, low_budget_probes, start_probes, require_probes=False
        )
        self.assertTrue(g_noreq["passed"])
        g_naive, _ = apply_probe_non_regression_guard(
            sel, low_budget_probes, {"status": "failed", "evaluated": 14, "pass_rate": 0.0}, require_probes=True
        )
        self.assertTrue(g_naive["passed"])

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
            self.assertEqual(tools._ladder_free_evals(), LADDER_STRONG_FREE_EVALS)

            # Seed 2 prior unique evals -> next eval is #3 (still < 5 on strong start -> NO Ladder warning!)
            tools._unique_eval_digests.update({"old1": 1, "old2": 2})
            with (
                patch.object(
                    tools,
                    "_run_local_with_eval",
                    return_value=(
                        3,
                        "new3",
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
                tools._unique_eval_digests["new3"] = 3
                out3 = tools.evaluate_local()
            warns3 = "\n".join(out3.get("audit_warnings") or ())
            self.assertIn("合规率 50%", warns3)
            self.assertIn("失败步 h=1", warns3)
            self.assertNotIn("Ladder", warns3)

            # At unique_evals == 5 on strong start -> Ladder warning triggers with "前 5 次免费"
            tools._unique_eval_digests.update({"new4": 4, "new5": 5})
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
            self.assertIn(f"前 {LADDER_STRONG_FREE_EVALS} 次免费", warns5)

            # Weak start (< 0.15) keeps LADDER_FREE_EVALS = 3
            tools.start["local"]["score"] = 0.05
            self.assertEqual(tools._ladder_free_evals(), LADDER_FREE_EVALS)

    def test_track2_custom_artifact_template_passes_exact_step_time_and_ctx96(self) -> None:
        self.assertEqual(CUSTOM_TRACK2_DEFAULT_CONTEXT_LENGTH, 96)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t2_dir = root / "t2"
            t1_dir = root / "t1"
            EvolverTools._render_custom_artifact_probe_template(
                t2_dir,
                alias="my_t2",
                artifact_digest="d" * 64,
                kind="custom_model",
                context_length=CUSTOM_TRACK2_DEFAULT_CONTEXT_LENGTH,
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
                for step in ("1h", "1d"):
                    steps = np.arange(47100, 47220, dtype=np.int64)
                    asi8 = timestamps(steps, step).astype("datetime64[ns]").astype(np.int64)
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

    def test_huggingface_and_pypi_neutral_zero_key_search_backends(self) -> None:
        # 1) HuggingFace API parser & fallback from 2-word to 1-word non-generic token
        hf_calls: list[str] = []
        hf_payload = json.dumps(
            [
                {"id": "private-org/secret", "private": True, "downloads": 9999},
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

        def fake_hf_fetch(url: str, **kw):
            hf_calls.append(url)
            if len(hf_calls) == 1:
                return 200, b"[]"
            return 200, hf_payload

        with patch("ecogym.episodes.search._http_fetch", side_effect=fake_hf_fetch):
            res_hf = _search_huggingface("tsfm acme multivariate covariates forecasting", timeout=5.0)
        self.assertEqual(len(hf_calls), 2)
        self.assertEqual(len(res_hf), 1)
        self.assertEqual(res_hf[0].url, "https://huggingface.co/acme-lab/tsfm-small")
        self.assertIn("hf_repo_id=acme-lab/tsfm-small", res_hf[0].snippet)
        self.assertIn("license:apache-2.0", res_hf[0].snippet)
        self.assertEqual(res_hf[0].backend, "huggingface")

        # 2) PyPI API parser skips pure non-software queries with zero HTTP calls
        with patch("ecogym.episodes.search._http_fetch") as mock_http:
            self.assertEqual(_search_pypi("evapotranspiration stomatal conductance flux", timeout=5.0), [])
            mock_http.assert_not_called()

        # PyPI resolves valid packages, ignores 404s cleanly, and raises on 429 for cooldown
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
            res_py = _search_pypi("python package acme-ts missingpkg forecasting", timeout=5.0)
        self.assertEqual(len(res_py), 1)
        self.assertEqual(res_py[0].url, "https://pypi.org/project/acme-ts/")
        self.assertIn("pypi_package=acme-ts", res_py[0].snippet)
        self.assertIn("acme-ts==1.2.3", res_py[0].snippet)

        with (
            patch("ecogym.episodes.search._http_fetch", return_value=(429, b"rate limit")),
            self.assertRaises(RuntimeError),
        ):
            _search_pypi("pip install acme-ts", timeout=5.0)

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

        # Tight 2-stage budget (30m -> 15.0 + 15.0, respects MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(30.0, 2, 1, front_load=True), MIN_STAGE_MINUTES)
        self.assertEqual(effective_stage_minutes(30.0, 2, 2, front_load=True), MIN_STAGE_MINUTES)

        # 3 stages with front_load=True (90m -> 37.8 + 26.1 + 26.1 = 90.0)
        t1 = effective_stage_minutes(90.0, 3, 1, front_load=True)
        t2 = effective_stage_minutes(90.0, 3, 2, front_load=True)
        t3 = effective_stage_minutes(90.0, 3, 3, front_load=True)
        self.assertGreater(t1, t2)
        self.assertEqual(t2, t3)
        self.assertAlmostEqual(t1 + t2 + t3, 90.0, places=1)
        self.assertGreaterEqual(t2, MIN_STAGE_MINUTES)

        # front_load=False keeps exact equal split
        self.assertEqual(effective_stage_minutes(85.0, 2, 1, front_load=False), 42.5)
        self.assertEqual(effective_stage_minutes(85.0, 2, 2, front_load=False), 42.5)


if __name__ == "__main__":
    unittest.main()
