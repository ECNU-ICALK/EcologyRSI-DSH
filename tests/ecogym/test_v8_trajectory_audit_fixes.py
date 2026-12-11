"""Regression tests for framework issues uncovered by the 2026-12-10 V8 trajectory-by-trajectory audit."""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.agent import Cancelled, Session
from ecogym.episodes.judge import Limits, calibration_pre_stage
from ecogym.episodes.runner import (
    NO_SUBMISSION_TIMEOUT_LOST_SHARE,
    NO_SUBMISSION_TIMEOUT_STALL_SHARE,
    _provider_starved,
)
from ecogym.episodes.tools import (
    SMALL_WINDOW_ORIGINS_REF,
    WALK_FORWARD_PRE_NOISE_FLOOR,
    WALK_FORWARD_SMALL_WINDOW_LOSS_CAP,
    WALK_FORWARD_WINDOW_LOSS_CAP,
    _effective_window_loss_cap,
    walk_forward_selection,
)
from ecogym.evaluation.harness import Evaluation, Genome
from ecogym.evolution.discovery import discover_methods, include_discovery
from ecogym.evolution.evolver import PARADIGM_SWITCH_MAX_ERR_CORR, EvolverSettings, EvolverTools
from ecogym.harness import seed
from ecogym.kernel import clock

from .helpers import synthetic_bench, synthetic_frame, synthetic_task


def _make_eval_for_gains(stage, gains: tuple[float, float, float], name: str = "cand") -> Evaluation:
    windows = [np.isin(stage.blocks, blks) for blks in np.array_split(np.unique(stage.blocks), 3)]
    errors = np.ones(stage.size)
    for mask, gain in zip(windows, gains, strict=True):
        errors[mask] = (1.0 - gain) if gain >= 0 else 1.0 / (1.0 + gain)
    return Evaluation(Genome(name), stage, stage.observed - errors, np.zeros(len(stage.cells), dtype=int))


class V8TrajectoryAuditFixesTests(unittest.TestCase):
    def test_provider_starved_catches_high_stall_no_submission_timeout_after_max_compensation(self) -> None:
        # Exact V8 Greenhouse Gen 2 Stage 2 pattern (ep:e43d3ca245c2 / ep:5778e762dce7 / ep:141097fd7336):
        # 2700s budget, 1662s stalled + 71s queued = 1733s lost (64.2%), 900s max compensation -> 833s uncompensated
        # (30.8%), timed out with 2 rejected evals and 0 passing submissions -> MUST be infra_failed!
        s_starved_timeout = Session(
            status="timeout", exit_code=0, killed=True, seconds=3661.8,
            tokens=1_369_412, metered_tokens=200_000, llm_calls=41, answered_calls=31, failed_calls=10,
            refused_calls=1, final_text="", trajectory={}, activity={},
            stalled_seconds=1662.3, queued_seconds=70.9, lost_seconds=1733.2, extended_seconds=900.0,
        )
        tools_rejected_evals = SimpleNamespace(evaluations=2, submissions=[], best_passing_eval=lambda: None)
        diag = _provider_starved(s_starved_timeout, tools_rejected_evals, 2700.0)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertIn("without a passing submission", diag)

        # A real EpisodeTools with non-empty submissions whose final() is None (every draft failed replaces_start)
        # MUST still be caught as infra_failed when provider-starved to timeout!
        tools_failed_sub = SimpleNamespace(
            evaluations=2,
            submissions=[{"n": 1, "replaces_start": False}],
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        self.assertIsNotNone(_provider_starved(s_starved_timeout, tools_failed_sub, 2700.0))

        # If the episode actually secured a passing submission (final() non-None or mock without final) or passing eval:
        tools_passing_final = SimpleNamespace(
            evaluations=2,
            submissions=[{"n": 1, "replaces_start": True}],
            final=lambda: {"n": 1},
            best_passing_eval=lambda: None,
        )
        self.assertIsNone(_provider_starved(s_starved_timeout, tools_passing_final, 2700.0))

        tools_with_sub = SimpleNamespace(evaluations=2, submissions=[{"n": 1}], best_passing_eval=lambda: None)
        self.assertIsNone(_provider_starved(s_starved_timeout, tools_with_sub, 2700.0))

        tools_with_passing_eval = SimpleNamespace(evaluations=2, submissions=[], best_passing_eval=lambda: {"n": 1})
        self.assertIsNone(_provider_starved(s_starved_timeout, tools_with_passing_eval, 2700.0))

        # Finished cleanly (not timeout) with uncompensated < 50% stays valid.
        s_finished = replace(s_starved_timeout, status="finished", killed=False)
        self.assertIsNone(_provider_starved(s_finished, tools_rejected_evals, 2700.0))

        # Light stall (e.g. 17% stalled with 1 eval) stays valid.
        s_light = Session(
            status="timeout", exit_code=0, killed=True, seconds=1200.0,
            tokens=1000, metered_tokens=500, llm_calls=10, answered_calls=9, failed_calls=1,
            refused_calls=0, final_text="", trajectory={}, activity={},
            stalled_seconds=201.0, queued_seconds=0.0, lost_seconds=201.0, extended_seconds=0.0,
        )
        self.assertIsNone(_provider_starved(s_light, tools_rejected_evals, 1200.0))
        self.assertEqual(NO_SUBMISSION_TIMEOUT_STALL_SHARE, 0.25)
        self.assertEqual(NO_SUBMISSION_TIMEOUT_LOST_SHARE, 0.45)

    def test_walk_forward_small_window_cap_scaling_and_bounded_pre_noise_tolerance(self) -> None:
        # 1) Small-window scaling formula: unchanged at >=35 origins/window, 1/sqrt(n) scaled below 35, capped at 0.045.
        self.assertEqual(_effective_window_loss_cap([{"origins": 51}, {"origins": 52}, {"origins": 51}]),
                         WALK_FORWARD_WINDOW_LOSS_CAP)
        self.assertEqual(_effective_window_loss_cap([{"origins": True}, {"origins": False}]),
                         WALK_FORWARD_WINDOW_LOSS_CAP)
        small_cap = _effective_window_loss_cap([{"origins": 18}, {"origins": 18}, {"origins": 18}])
        expected_18 = round(WALK_FORWARD_WINDOW_LOSS_CAP * math.sqrt(SMALL_WINDOW_ORIGINS_REF / 18.0), 4)
        self.assertAlmostEqual(small_cap, expected_18, places=4)
        self.assertGreater(small_cap, 0.030)
        self.assertLessEqual(_effective_window_loss_cap([{"origins": 4}, {"origins": 4}, {"origins": 4}]),
                             WALK_FORWARD_SMALL_WINDOW_LOSS_CAP)

        # 2) Bounded pre_fold noise tolerance on real V8 scenario:
        #    strong uq (+0.08 >= 2*0.02) and strong two-fold mean (+0.035 >= 0.02) with tiny pre dip (-0.010 >= -0.015)
        #    PASSES with pre_noise_tolerated=True, while deep pre regression (-0.030) or weak wf_delta is STILL blocked!
        bench = synthetic_bench(frame=synthetic_frame(days=120))
        uq_stage = replace(bench.stage("calibration_uq"), observed=bench.stage("calibration_uq").baseline + 1.0)
        pre_built = calibration_pre_stage(bench)
        assert pre_built is not None
        _, pre_raw = pre_built
        pre_stage = replace(pre_raw, observed=pre_raw.baseline + 1.0)

        start_uq = Evaluation(Genome("s-uq"), uq_stage, uq_stage.observed - np.ones(uq_stage.size),
                              np.zeros(len(uq_stage.cells), dtype=int))
        start_pre = Evaluation(Genome("s-pre"), pre_stage, pre_stage.observed - np.ones(pre_stage.size),
                               np.zeros(len(pre_stage.cells), dtype=int))
        strong_uq = _make_eval_for_gains(uq_stage, (0.08, 0.08, 0.08), "strong-uq")
        mild_uq = _make_eval_for_gains(uq_stage, (0.025, 0.025, 0.025), "mild-uq")

        # pre_delta ≈ -0.010 (error = 1 / 0.990 = 1.0101 -> skill = -0.010)
        tiny_pre_dip = Evaluation(Genome("tiny-dip"), pre_stage,
                                  pre_stage.observed - np.full(pre_stage.size, 1.0 / 0.990),
                                  np.zeros(len(pre_stage.cells), dtype=int))
        deep_pre_dip = Evaluation(Genome("deep-dip"), pre_stage,
                                  pre_stage.observed - np.full(pre_stage.size, 1.0 / 0.970),
                                  np.zeros(len(pre_stage.cells), dtype=int))

        res_rescued = walk_forward_selection(strong_uq, start_uq, candidate_pre=tiny_pre_dip, start_pre=start_pre)
        self.assertTrue(res_rescued["passed"], res_rescued)
        self.assertTrue(res_rescued.get("pre_noise_tolerated"))
        self.assertGreaterEqual(res_rescued["pre_delta"], WALK_FORWARD_PRE_NOISE_FLOOR)

        # Mild uq (+0.025 < 2*0.02) with same tiny pre dip MUST still be blocked!
        res_mild = walk_forward_selection(mild_uq, start_uq, candidate_pre=tiny_pre_dip, start_pre=start_pre)
        self.assertFalse(res_mild["passed"])
        self.assertEqual(res_mild["reason"], "pre_fold_regression")

        # Deep pre regression (-0.030 < -0.015) even with strong uq (+0.08) MUST still be blocked!
        res_deep = walk_forward_selection(strong_uq, start_uq, candidate_pre=deep_pre_dip, start_pre=start_pre)
        self.assertFalse(res_deep["passed"])
        self.assertEqual(res_deep["reason"], "pre_fold_regression")

        # 3) selection_rule_text and submit() rejection verdict reflect effective_window_loss_cap accurately!
        from ecogym.episodes.tools import WALK_FORWARD_SELECTION, EpisodeTools, selection_rule_text

        rule_txt = selection_rule_text(WALK_FORWARD_SELECTION)
        self.assertIn(f"-{WALK_FORWARD_SMALL_WINDOW_LOSS_CAP:g}", rule_txt)
        self.assertIn(f"{WALK_FORWARD_PRE_NOISE_FLOOR:+.3g}", rule_txt)

        # Verify submit() verdict displays scaled effective_window_loss_cap (0.0349), not hardcoded 0.025
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            ep_tools = EpisodeTools(
                bench=bench, root=root, runtime=SimpleNamespace(), limits=Limits(),
                deadline=clock.now() + 600, usage=dict,
                event=lambda *_: None, selection_policy=WALK_FORWARD_SELECTION,
            )
            ep_tools.start = {"healthy": True, "local": {"score": 0.10}}
            fake_sel = {
                "policy": WALK_FORWARD_SELECTION, "passed": False, "reason": "window_loss_above_cap",
                "delta": 0.03, "candidate_score": 0.13, "effective_margin": 0.02,
                "effective_mean_margin": 0.015, "effective_window_loss_cap": 0.0349,
            }
            fake_summary = {
                "status": "ok", "score": 0.13, "interval": [0.13, 0.13], "coverage": 1.0,
                "cells": {}, "fit_seconds": 0.1, "seconds": 0.2, "errors": [],
            }
            with (
                patch.object(
                    ep_tools,
                    "_run_local",
                    return_value=(1, "a" * 64, sub_dir, fake_summary, True, fake_sel),
                ),
                patch.object(ep_tools, "_audit_submission", return_value=([], None)),
            ):
                verdict_res = ep_tools.submit("test small window cap")
            self.assertIn("0.0349", verdict_res["verdict"])
            self.assertNotIn("0.025", verdict_res["verdict"])

    def test_discovery_auth_abort_clamps_phantom_deadline_stall(self) -> None:
        # Exact V8 Gen 1 discovery bug: 10.7s search-401 fast-abort previously extrapolated stalled_seconds=1071s
        # to the full 18-minute discovery deadline and polluted the main builder evolver session via include_discovery.
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "disc"
            traj = Path(tmp) / "traj"
            traj.mkdir(parents=True)
            fake_gw = SimpleNamespace(on_call=None, stall_compensation_cap=0.0, grace_seconds=0.0,
                                      tool_call_timeout_ms=0)

            def fake_run_agent(**kwargs):
                # Simulate 2 HTTP 401 search calls hitting gateway.on_call, triggering DiscoveryStop abort in 10.7s,
                # while agent.py extrapolated stalled_seconds to full 18-min deadline (1071.0s).
                fake_gw.on_call({"path": "/anthropic/v1/messages", "status": 401})
                fake_gw.on_call({"path": "/anthropic/v1/messages", "status": 401})
                sess = Session(
                    status="stopped", exit_code=0, killed=True, seconds=10.7,
                    tokens=9054, metered_tokens=5540, llm_calls=7, answered_calls=2, failed_calls=5,
                    refused_calls=0, final_text="", trajectory={}, activity={"web_queries": ["q1"]},
                    stalled_seconds=1071.0, queued_seconds=0.0, lost_seconds=1071.0, extended_seconds=0.0,
                    upstream_error="401: invalid api key",
                )
                err = Cancelled("aborted on search auth")
                err.session = sess
                raise err

            settings = EvolverSettings(model="deepseek-chat", minutes=60.0, tokens=6_000_000)
            handoff, disc_sess = discover_methods(
                root=root, trajectory=traj, runtime=SimpleNamespace(), settings=settings,
                tasks=[bench.task], benches={bench.task.id: bench}, limits=Limits(),
                started=clock.now(), cancel=None, observe_search=lambda _: None,
                make_gateway_fn=lambda *a, **kw: fake_gw, run_agent_fn=fake_run_agent,
            )
            self.assertTrue(handoff.get("search_auth_failed"))
            self.assertLessEqual(disc_sess.stalled_seconds, 10.7)
            self.assertLessEqual(disc_sess.lost_seconds, 10.7)

            builder = Session(
                status="finished", exit_code=0, killed=False, seconds=1200.0,
                tokens=100_000, metered_tokens=50_000, llm_calls=20, answered_calls=20, failed_calls=0,
                refused_calls=0, final_text="", trajectory={}, activity={},
                stalled_seconds=0.0, queued_seconds=0.0, lost_seconds=0.0, extended_seconds=0.0,
            )
            include_discovery(builder, disc_sess)
            self.assertLessEqual(builder.stalled_seconds, 10.7)
            self.assertLessEqual(builder.lost_seconds, 10.7)

            # Single-strike 401 clean exit (no Cancelled raised, yet gateway.failing extrapolated stall) also clamps!
            root2 = Path(tmp) / "disc2"
            traj2 = Path(tmp) / "traj2"
            traj2.mkdir(parents=True)
            fake_gw2 = SimpleNamespace(on_call=None, stall_compensation_cap=0.0, grace_seconds=0.0,
                                       tool_call_timeout_ms=0)

            def fake_run_clean_401(**kwargs):
                fake_gw2.on_call({"path": "/anthropic/v1/messages", "status": 401})
                return Session(
                    status="finished", exit_code=0, killed=False, seconds=12.4,
                    tokens=4000, metered_tokens=2000, llm_calls=3, answered_calls=2, failed_calls=1,
                    refused_calls=0, final_text="", trajectory={}, activity={},
                    stalled_seconds=980.0, queued_seconds=0.0, lost_seconds=980.0, extended_seconds=0.0,
                    upstream_error="401: invalid api key",
                )

            handoff2, disc_sess2 = discover_methods(
                root=root2, trajectory=traj2, runtime=SimpleNamespace(), settings=settings,
                tasks=[bench.task], benches={bench.task.id: bench}, limits=Limits(),
                started=clock.now(), cancel=None, observe_search=lambda _: None,
                make_gateway_fn=lambda *a, **kw: fake_gw2, run_agent_fn=fake_run_clean_401,
            )
            self.assertTrue(handoff2.get("search_auth_failed"))
            self.assertLessEqual(disc_sess2.stalled_seconds, 12.4)
            self.assertLessEqual(disc_sess2.lost_seconds, 12.4)

    def test_screen_templates_exposes_cache_transparency_and_early_corr_warnings(self) -> None:
        b1 = synthetic_bench(task=synthetic_task(id="syn.a@1"), frame=synthetic_frame(days=90))
        b2 = synthetic_bench(task=synthetic_task(id="syn.b@1"), frame=synthetic_frame(days=92))
        inc = seed()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            for vname, marker in (("v_clone1", "CLONE1"), ("v_clone2", "CLONE2"), ("v_inc_like", "INCLIKE")):
                vdir = work / "variants" / vname
                vdir.mkdir(parents=True)
                (vdir / "predictor.py").write_text(f"# {marker}\nclass Predictor:\n    pass\n", encoding="utf-8")
            tools = EvolverTools(
                root=root, incumbent=inc, names=("a", "b"), tag="v8audit", runtime=None,
                smoke=b1, others=[b2], limits=Limits(), forbidden=(), deadline=clock.now() + 600,
                usage=dict, event=lambda *_: None, generation=2, stagnant_rounds=1,
            )

            def fake_judge(bench, program, stage_name, runtime, limits, *, work=None, cancel=None):
                src = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                stg = bench.stage(stage_name)
                rng = np.random.default_rng(7)
                noise = rng.normal(0.0, 0.05, size=stg.observed.shape)
                if "CLONE1" in src:
                    pred = stg.observed - 0.85 * (stg.observed - stg.baseline) + noise
                    score = 0.12
                elif "CLONE2" in src:
                    pred = stg.observed - 0.84 * (stg.observed - stg.baseline) + noise
                    score = 0.125
                elif "INCLIKE" in src:
                    pred = stg.baseline.copy() + 1e-4  # virtually identical error vector to incumbent!
                    score = 0.0001
                else:
                    pred = stg.baseline.copy()
                    score = 0.0
                ev = Evaluation(Genome("g"), stg, pred, np.zeros(len(stg.cells), dtype=int))
                rep = {
                    "status": "ok", "score": score, "coverage": 1.0, "origins": int(stg.size),
                    "interval": [score, score], "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "",
                    "cells": [{"cell": c.key, "skill": score, "rmse": 1.0, "baseline_rmse": 1.0, "n": int(stg.size)}
                              for c in stg.cells],
                    "forecast_digest": f"fd-{score}",
                }
                return rep, ev

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                first = tools.screen_templates(["v_clone1", "v_clone2", "v_inc_like"], scope="full")
                by_name = {v["name"]: v for v in first["variants"]}
                # 1) First run is not cached and includes 12-char template_digest
                self.assertFalse(by_name["v_clone1"]["cached"])
                self.assertEqual(len(by_name["v_clone1"]["template_digest"]), 12)
                # 2) Stagnation early warning on variant with err_corr >= PARADIGM_SWITCH_MAX_ERR_CORR
                self.assertGreaterEqual(by_name["v_inc_like"]["err_corr"], PARADIGM_SWITCH_MAX_ERR_CORR)
                self.assertIn("停滞期高相关预警", by_name["v_inc_like"].get("novelty_warning", ""))
                # 3) Pairwise high-corr warning surfaces BEFORE check_candidate
                high_pairs = first.get("high_corr_pairs", [])
                self.assertTrue(any(set(p["pair"]) == {"v_clone1", "v_clone2"} for p in high_pairs))
                self.assertIn("变体间高相关提醒", first["note"])

                # 4) Re-screening unchanged variant directory surfaces explicit cache hit & reminder
                second = tools.screen_templates(["v_clone1"], scope="full")
                self.assertTrue(second["variants"][0]["cached"])
                self.assertEqual(second.get("cache_hit_variants"), ["v_clone1"])
                self.assertIn("缓存提示", second["note"])


if __name__ == "__main__":
    unittest.main()
