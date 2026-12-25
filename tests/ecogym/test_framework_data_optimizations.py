"""Regression and edge-case tests for framework optimizations derived from real evolution data analysis.

Covers four empirical bottlenecks found across evo:bf0c6c988b25, evo:51e9a76935a2, and ledger.sqlite3:
1. Signed-rank Bonferroni cliff protection in intra-generation relay promotion (``effective_relay_finalists``).
2. Functional orthogonality escape hatch for textual ``HARD_OVERLAP_EDITS`` & ``dead_end_problems`` when
   distinct ML/time-series model families share common feature/profile scaffolding relative to a naive seed.
3. Severe local template runtime hard guard (``TEMPLATE_HARD_MAX_LOCAL_SECONDS``) rejecting O(T²) timeout-prone
   templates during ``check_candidate`` before wasting hidden episodes.
4. Web search auth-failure circuit breaker (``prior_search_broken`` + ``DiscoveryStop`` + ``discovery_follow_up``
   + ``run_evolver``) preventing repeated doomed HTTP 401/403 search attempts across stages and generations.
"""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ecogym.episodes.agent import AgentSpec, Cancelled, Session
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.judge import Limits
from ecogym.episodes.runner import _follow_up
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.suite import SuiteDecision, adjusted_confidence, signed_rank_critical, signed_rank_interval
from ecogym.evolution.discovery import (
    DiscoveryStop,
    discover_methods,
    discovery_follow_up,
    method_guidance,
    prior_search_broken,
)
from ecogym.evolution.evolver import (
    HARD_DEAD_END_OVERLAP,
    HARD_OVERLAP_EDITS,
    TEMPLATE_HARD_MAX_LOCAL_SECONDS,
    EvolverSettings,
    EvolverTools,
    copy_tree,
    run_evolver,
    template_warnings,
)
from ecogym.evolution.loop import AUTO_FAST_TRACK_KEEP, Evolution, EvolveConfig
from ecogym.evolution.pareto import extract_model_families
from ecogym.evolution.relay import effective_relay_finalists, select_finalists
from ecogym.harness import seed
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger

from .helpers import synthetic_bench, synthetic_frame, synthetic_task

_BASE_TASK = synthetic_bench().task


def _fake_task(task_id: str, dataset: str):
    return replace(_BASE_TASK, id=task_id, dataset=dataset)


def _fake_harness(name: str, digest: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        digest=digest,
        summary=f"summary {name}",
        agent=AgentSpec(model="deepseek-chat"),
        root=Path("/tmp"),
    )


def _write_scaffolding_predictor(path: Path, *, mode: str) -> None:
    """Create a predictor sharing ~40 identical lines of profile scaffolding with distinct model families/outputs."""

    shared = "\n".join(
        [
            "from __future__ import annotations",
            "import numpy as np",
            "import pandas as pd",
            "",
            "def _shared_profile_scaffold(history: pd.DataFrame, target: str) -> float:",
            "    vals = pd.to_numeric(history[target], errors='coerce').dropna().to_numpy(dtype=float)",
            "    if vals.size == 0:",
            "        return 0.0",
            "    last = float(vals[-1])",
            "    w1 = float(np.mean(vals[-min(6, vals.size):]))",
            "    w2 = float(np.mean(vals[-min(12, vals.size):]))",
            "    w3 = float(np.mean(vals[-min(24, vals.size):]))",
            "    w4 = float(np.mean(vals[-min(48, vals.size):]))",
            "    d1 = last - w1",
            "    d2 = last - w2",
            "    d3 = last - w3",
            "    d4 = last - w4",
            "    blend = 0.4 * w1 + 0.3 * w2 + 0.2 * w3 + 0.1 * w4",
            "    scale = float(np.std(vals[-min(24, vals.size):])) + 1e-6",
            "    z1 = np.clip(d1 / scale, -3.0, 3.0)",
            "    z2 = np.clip(d2 / scale, -3.0, 3.0)",
            "    z3 = np.clip(d3 / scale, -3.0, 3.0)",
            "    z4 = np.clip(d4 / scale, -3.0, 3.0)",
            "    adj = 0.05 * (z1 + 0.5 * z2 + 0.25 * z3 + 0.1 * z4)",
            "    return float(blend + adj)",
            "",
        ]
    )
    if mode == "ridge":
        tail = "\n".join(
            [
                "from sklearn.linear_model import Ridge",
                "class Predictor:",
                "    def fit(self, history, task):",
                "        self.targets = [t['name'] for t in task['targets']]",
                "        self.horizons = list(task['horizons'])",
                "        self.model = Ridge(alpha=1.0)",
                "    def forecast(self, history, origin):",
                "        out = {}",
                "        for t in self.targets:",
                "            base = _shared_profile_scaffold(history, t)",
                "            last = float(history[t].iloc[-1])",
                "            for h in self.horizons:",
                "                out[f'{t}@{h}'] = 0.7 * last + 0.3 * base",
                "        return out",
            ]
        )
    elif mode == "ridge_clone":
        tail = "\n".join(
            [
                "from sklearn.linear_model import Ridge",
                "class Predictor:",
                "    def fit(self, history, task):",
                "        self.targets = [t['name'] for t in task['targets']]",
                "        self.horizons = list(task['horizons'])",
                "        self.model = Ridge(alpha=1.05)",
                "    def forecast(self, history, origin):",
                "        out = {}",
                "        for t in self.targets:",
                "            base = _shared_profile_scaffold(history, t)",
                "            last = float(history[t].iloc[-1])",
                "            for h in self.horizons:",
                "                out[f'{t}@{h}'] = 0.701 * last + 0.299 * base",
                "        return out",
            ]
        )
    elif mode == "extratrees":
        tail = "\n".join(
            [
                "from sklearn.ensemble import ExtraTreesRegressor",
                "class Predictor:",
                "    def fit(self, history, task):",
                "        self.targets = [t['name'] for t in task['targets']]",
                "        self.horizons = list(task['horizons'])",
                "        self.model = ExtraTreesRegressor(n_estimators=5, random_state=0)",
                "    def forecast(self, history, origin):",
                "        out = {}",
                "        for t in self.targets:",
                "            base = _shared_profile_scaffold(history, t)",
                "            vals = history[t].to_numpy(dtype=float)",
                "            slope = float(vals[-1] - vals[-2]) if len(vals) >= 2 else 0.0",
                "            for h in self.horizons:",
                "                out[f'{t}@{h}'] = base - 0.8 * slope * (1.0 if h == 1 else -0.5)",
                "        return out",
            ]
        )
    else:
        raise ValueError(mode)
    path.write_text(shared + "\n" + tail + "\n", encoding="utf-8")


class RelaySignedRankPowerCapLoopTests(unittest.TestCase):
    def test_relay_loop_caps_finalists_on_n8_signed_rank_to_avoid_bonferroni_cliff(self) -> None:
        tasks = [
            _fake_task("c0", "cucumber"),
            _fake_task("c1", "cucumber"),
            _fake_task("c2", "cucumber"),
            _fake_task("c3", "cucumber"),
            _fake_task("t0", "tomato"),
            _fake_task("t1", "tomato"),
            _fake_task("t2", "tomato"),
            _fake_task("t3", "tomato"),
        ]
        suite = SimpleNamespace(
            id="synthetic.wide.sr8",
            title="Synthetic N=8 Signed-Rank",
            train=[t.id for t in tasks],
            holdout=[],
            digest="suite-sr8",
            gates=SimpleNamespace(
                test="signed_rank", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()
            ),
            tasks=lambda _: list(tasks),
        )
        harnesses = {
            "seed": _fake_harness("seed", "seed"),
            **{f"h_r1{c}": _fake_harness(f"r1{c}", f"h_r1{c}") for c in "abcd"},
            **{f"h_r2{c}": _fake_harness(f"r2{c}", f"h_r2{c}") for c in "abcd"},
        }
        scores = {
            "seed": 0.10,
            "h_r1a": 0.13,
            "h_r1b": 0.15,
            "h_r1c": 0.12,
            "h_r1d": 0.11,
            "h_r2a": 0.18,
            "h_r2b": 0.17,
            "h_r2c": 0.16,
            "h_r2d": 0.19,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            # User configured candidates=4, relay_stages=2 on an N=8 signed_rank suite (exact evo:bf0c6c988b25 setup)
            config = EvolveConfig(
                suite=suite.id, generations=1, candidates=4, repeats=1,
                concurrency=2, relay_stages=2, relay_candidates=0, relay_batch=4, evolver_minutes=70,
            )
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:sr8", "evolve_started", {
                    "config": config.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh:seed", "name": "seed"},
                })
                ledger.append("evo:sr8", "round_started", {
                    "generation": 0, "incumbent": "seed", "guidance": {t.id: None for t in tasks},
                })
                ledger.append("evo:sr8", "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                         "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                         "score": scores["seed"], "predictions": str(root / f"g0-{t.id}.npz")}
                        for t in tasks
                    ],
                })
                ledger.append(
                    "evo:sr8", "round_finished", {"generation": 0, "incumbent": "seed", "outcome": "baseline"}
                )

            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(config, ledger_path)

            evolver_calls: list[dict] = []
            compare_confs: list[float] = []

            def fake_run_evolver(**kwargs):
                tag = kwargs.get("stage_tag") or ""
                evolver_calls.append({
                    "stage_tag": tag,
                    "candidates_requested": kwargs["settings"].candidates,
                    "relay_note": kwargs.get("relay_note") or "",
                })
                prefix = "h_r1" if tag == "-r1" else "h_r2"
                cands = [
                    {"name": c, "status": "proposed", "ok": True, "digest": f"{prefix}{c}",
                     "harness": harnesses[f"{prefix}{c}"], "summary": f"{prefix}{c}", "proposal": "p" * 100,
                     "agent": asdict(harnesses[f"{prefix}{c}"].agent), "changes": [], "problems": [], "warnings": []}
                    for c in "abcd"
                ]
                return {
                    "session": {"status": "finished", "seconds": 5.0, "tokens": 1000, "metered_tokens": 500,
                                "llm_calls": 2, "answered_calls": 2, "failed_calls": 0, "final_text": "ok"},
                    "candidates": cands,
                }

            def fake_episode(run_id, generation, harness, role, name, task, replicate, snapshot, plan_id,
                             first_attempt, *, relay_stage=None):
                return {
                    "episode": f"ep:{role}-{name}-{task.id}-{relay_stage}", "task": task.id,
                    "harness": harness.digest, "role": role, "candidate": name, "replicate": replicate,
                    "guidance": snapshot.guidance[task.id], "status": "finished", "score": scores[harness.digest],
                    "predictions": str(root / "p.npz"), "predictions_digest": "sha",
                    "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
                }

            def fake_compare(pairs, gates, meta, confidence=0.95, **_kw):
                compare_confs.append(confidence)
                return SuiteDecision(
                    adopted=True, reason="improved", delta=0.09, interval=(0.05, 0.12),
                    confidence=confidence, task_confidence=0.95, basis="tasks_signed_rank",
                    tasks=tuple({"task": p.task, "delta": 0.09, "candidate": 0.19, "incumbent": 0.10,
                                 "interval": [0.05, 0.12], "replicates": [1, 1], "reason": "better"} for p in pairs),
                    cells={},
                )

            with patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get), \
                    patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"), \
                    patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver), \
                    patch("ecogym.evolution.loop.compare_suite", side_effect=fake_compare), \
                    patch.object(evo, "_measurement", return_value="m1"), \
                    patch.object(evo, "_episode", side_effect=fake_episode), \
                    patch.object(evo, "_evaluation", return_value=object()), \
                    patch.object(evo, "_record_template_attribution"):
                view = evo.view("evo:sr8")
                evo._round("evo:sr8", view, evo.state(view))

            # Relay stages STILL explore full 4 candidates per stage
            self.assertEqual([c["candidates_requested"] for c in evolver_calls], [4, 4])
            # Relay brief informs evolver of the power-preserving cap from 4 -> 1 on N<=8
            self.assertIn("从配置的 4 自动收紧至 1", evolver_calls[0]["relay_note"])
            # Final gate promoted 1 finalist -> one-sided confidence 0.95 (c=5), preserving full adoption power!
            final_view = evo.view("evo:sr8")
            round1 = final_view["rounds"][-1]
            self.assertEqual(len(round1["candidates"]), 1)
            self.assertEqual([c["digest"] for c in round1["candidates"]], ["h_r2d"])
            self.assertEqual(compare_confs, [adjusted_confidence(0.95, 1)])


class FunctionalOrthogonalityAndRuntimeGuardTests(unittest.TestCase):
    def _make_tools(self, ws: Path, bench, *, dead_ends=(), stagnant_rounds: int = 0, limits: Limits | None = None):
        inc = seed()
        (ws / "work" / "candidates").mkdir(parents=True, exist_ok=True)
        (ws / "work" / "proposals").mkdir(parents=True, exist_ok=True)
        for name in ("a", "b"):
            copy_tree(inc.root, ws / "work" / "candidates" / name)
            (ws / "work" / "proposals" / f"{name}.md").write_text(
                f"# 候选 {name}\n\n## 改动\n共享剖面骨架上的不同模型族对比实验，验证正交性放行与克隆拦截。\n" * 3,
                encoding="utf-8",
            )
        return EvolverTools(
            root=ws, incumbent=inc, names=("a", "b"), tag="orth", smoke=bench,
            runtime=SimpleNamespace(), limits=limits or Limits(), forbidden=(),
            deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
            generation=2, stagnant_rounds=stagnant_rounds, dead_ends=dead_ends,
        )

    def _mock_judge_eval(self, bench, predicted: np.ndarray, *, seconds: float = 2.0):
        stage = bench.stage("calibration_uq")
        ev = Evaluation(SimpleNamespace(digest="mock"), stage, predicted, np.zeros(len(stage.cells), dtype=int))
        report = {
            "status": "ok", "coverage": 1.0, "score": ev.score(), "fit_seconds": 0.2, "seconds": seconds,
            "errors": [], "stderr": "", "cells": ev.cells(), "forecast_digest": f"fd-{float(predicted.sum()):.6f}",
        }
        return report, ev

    def test_functional_orthogonality_allows_distinct_models_blocks_clones_and_resists_stale_cache(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage("calibration_uq")
        rng = np.random.default_rng(7)
        actual = stage.observed
        noise_a = rng.normal(0.0, 1.0, size=actual.shape)
        noise_b = rng.normal(0.0, 1.0, size=actual.shape)
        pred_inc = actual + 2.0 * rng.normal(0.0, 1.0, size=actual.shape)
        pred_ridge = actual + 0.5 * noise_a
        pred_clone = actual + 0.5 * noise_a + 0.001 * noise_b  # err_corr > 0.9999 with pred_ridge!
        pred_et = actual + 0.5 * noise_b  # err_corr ~ 0.0 with pred_ridge!

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tools = self._make_tools(ws, bench, stagnant_rounds=1)
            cand_a = ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            cand_b = ws / "work" / "candidates" / "b" / "template" / "predictor.py"
            _write_scaffolding_predictor(cand_a, mode="ridge")
            _write_scaffolding_predictor(cand_b, mode="extratrees")

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "ExtraTreesRegressor" in src:
                    return self._mock_judge_eval(b, pred_et)
                if "alpha=1.05" in src:
                    return self._mock_judge_eval(b, pred_clone)
                if "Ridge" in src:
                    return self._mock_judge_eval(b, pred_ridge)
                return self._mock_judge_eval(b, pred_inc)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res_a = tools.check_candidate("a")
                self.assertTrue(res_a["ok"], res_a)
                # Confirm textual overlap is genuinely >= HARD_OVERLAP_EDITS (65%)!
                edits = {n: tools._current_edits(n) for n in ("a", "b")}
                raw_share, _ = tools._overlap_score("b", "a", edits)
                self.assertGreaterEqual(raw_share, HARD_OVERLAP_EDITS)

                # Candidate b (ExtraTrees) shares scaffolding with a (Ridge), yet err_corr ~ 0 & distinct family:
                # check_candidate allows it with an informational warning instead of hard-rejecting!
                res_b = tools.check_candidate("b")
                self.assertTrue(res_b["ok"], res_b)
                self.assertTrue(any("功能正交模型，已放行" in w for w in res_b["warnings"]), res_b["warnings"])

                # V31 Pillar 2: raw textual overlap_problems is demoted to soft warning (similar()),
                # while functional clonal twins (err_corr >= 0.999, tiny gap, rms_dist <= 0.01) STILL hard-block!
                _write_scaffolding_predictor(cand_b, mode="ridge_clone")
                all_edits_spoof = {n: tools._current_edits(n) for n in ("a", "b")}
                self.assertEqual(tools.overlap_problems("b", all_edits_spoof), [])
                self.assertTrue(tools.similar("b", all_edits_spoof))

                # Checking clonal b caches its clonal evals (err_corr > 0.999) -> STILL HARD-REJECTED!
                res_clone = tools.check_candidate("b")
                self.assertFalse(res_clone["ok"])
                self.assertTrue(any("停滞期预测克隆硬拦截" in p for p in res_clone["problems"]), res_clone["problems"])

                # Restore orthogonal ExtraTrees on b, re-check, and verify collect() keeps BOTH a and b!
                _write_scaffolding_predictor(cand_b, mode="extratrees")
                self.assertTrue(tools.check_candidate("b")["ok"])
                collected = tools.collect()
                self.assertEqual([c["status"] for c in collected], ["proposed", "proposed"])

            # Separate session: collect() MUST still reject near-clonal pair even without interactive check_candidate
            ws2 = Path(tmp) / "s2"
            tools2 = self._make_tools(ws2, bench, stagnant_rounds=1)
            _write_scaffolding_predictor(ws2 / "work" / "candidates" / "a" / "template" / "predictor.py", mode="ridge")
            _write_scaffolding_predictor(
                ws2 / "work" / "candidates" / "b" / "template" / "predictor.py", mode="ridge_clone"
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                collected_clone = tools2.collect()
                self.assertEqual([c["status"] for c in collected_clone], ["proposed", "duplicate"])

    def test_dead_end_problems_allows_new_model_family_but_blocks_same_family_repeat(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            shared_lines = {f"template/predictor.py:line_{i}" for i in range(40)}
            dead = [{
                "label": "g1d",
                "same_run": True,
                "delta": -0.015,
                "reason": "below_practical_delta",
                "lines": shared_lines,
                "summary": "ridge baseline",
                "mechanisms": ["linear_residual_model"],
                "families": ["linear_ridge"],
            }]
            tools = self._make_tools(ws, bench, dead_ends=dead, stagnant_rounds=1)
            new_mine = set(list(shared_lines)[:35]) | {"template/predictor.py:extra_1", "template/predictor.py:extra_2"}
            self.assertGreaterEqual(len(new_mine & shared_lines) / len(new_mine), HARD_DEAD_END_OVERLAP)
            # V31 Pillar 2: raw line-overlap dead_end_problems is demoted to dead_end_warnings
            # (functional clones are blocked by _rejected_prediction_twin_problem instead)
            self.assertEqual(tools.dead_end_problems("a", mine=new_mine, cand_families={"linear_ridge"}), [])
            self.assertTrue(tools.dead_end_warnings("a", mine=new_mine, cand_families={"linear_ridge"}))
            probs_new = tools.dead_end_problems("a", mine=new_mine, cand_families={"linear_ridge", "hist_gbdt"})
            self.assertEqual(probs_new, [])

    def test_severe_local_template_runtime_hard_guard_and_healthy_ml_allowance(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage("calibration_uq")
        rng = np.random.default_rng(11)
        pred_slow = stage.observed + 0.1 * rng.normal(0.0, 1.0, size=stage.observed.shape)
        pred_ml = stage.observed + 0.1 * rng.normal(0.0, 1.0, size=stage.observed.shape)
        pred_inc = stage.observed + 0.5 * rng.normal(0.0, 1.0, size=stage.observed.shape)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tools = self._make_tools(ws, bench, limits=Limits(total_seconds=1800.0))
            cand_a = ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            cand_b = ws / "work" / "candidates" / "b" / "template" / "predictor.py"
            _write_scaffolding_predictor(cand_a, mode="ridge")
            _write_scaffolding_predictor(cand_b, mode="extratrees")

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                if "ExtraTreesRegressor" in src:
                    # 35s healthy ML template -> warning only, MUST pass!
                    return self._mock_judge_eval(b, pred_ml, seconds=35.0)
                if "Ridge" in src:
                    # 381.8s O(T^2) slow template -> exceeds TEMPLATE_HARD_MAX_LOCAL_SECONDS (300s) -> HARD REJECTED!
                    return self._mock_judge_eval(b, pred_slow, seconds=TEMPLATE_HARD_MAX_LOCAL_SECONDS + 81.8)
                return self._mock_judge_eval(b, pred_inc, seconds=1.0)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                res_slow = tools.check_candidate("a")
                self.assertFalse(res_slow["ok"])
                self.assertEqual(res_slow["status"], "invalid")
                self.assertTrue(any("耗时严重超限" in p for p in res_slow["problems"]), res_slow["problems"])

                res_ml = tools.check_candidate("b")
                self.assertTrue(res_ml["ok"], res_ml)
                self.assertTrue(any("本地检验耗时偏长" in w for w in res_ml["warnings"]), res_ml["warnings"])


class WebSearchAuthCircuitBreakerTests(unittest.TestCase):
    def test_prior_search_broken_detects_auth_failure_and_ignores_working_search(self) -> None:
        # Exact evo:bf0c6c988b25 G1 failure pattern: attempted=5, http_200=0, 401 auth error
        broken_view = {
            "rounds": [{
                "generation": 1,
                "relay_stages": [{
                    "stage": 1,
                    "evolver": {
                        "upstream_error": "",
                        "method_research": {
                            "search_responses": {"attempted": 5, "http_200": 0},
                            "discovery": {
                                "session": {
                                    "upstream_error": (
                                        '401: {"error":{"type":"authentication_error",'
                                        '"message":"Authentication Fails"}}'
                                    ),
                                },
                            },
                        },
                    },
                }],
            }],
        }
        broken, reason = prior_search_broken(broken_view)
        self.assertTrue(broken)
        self.assertIn("鉴权失败", reason)

        # Explicit auth_failed counter also trips immediately
        broken_cnt, _ = prior_search_broken({
            "rounds": [{
                "evolver": {
                    "method_research": {"search_responses": {"attempted": 1, "http_200": 0, "auth_failed": 1}},
                },
            }],
        })
        self.assertTrue(broken_cnt)

        # If any session achieved http_200 > 0, never trip the breaker
        healthy_view = {
            "rounds": [{
                "evolver": {
                    "upstream_error": "401 transient",
                    "method_research": {"search_responses": {"attempted": 3, "http_200": 1, "auth_failed": 1}},
                },
            }],
        }
        self.assertEqual(prior_search_broken(healthy_view), (False, ""))

        # Repeated 0-of-4 failures without auth text also trip the breaker
        dead_view = {
            "rounds": [{"evolver": {"method_research": {"search_responses": {"attempted": 4, "http_200": 0}}}}],
        }
        self.assertTrue(prior_search_broken(dead_view)[0])

    def test_discovery_stop_and_follow_up_abort_on_auth_failures(self) -> None:
        lock = threading.Lock()
        ask = discovery_follow_up(
            deadline=clock.now() + 300.0, minutes=5.0, records=[], lock=lock,
            search_abort_fn=lambda: True,
        )
        self.assertIsNone(ask(1, "no records"))

        stop = DiscoveryStop(clock.now() + 300.0, None, abort_fn=lambda: True)
        self.assertTrue(stop.is_set())

        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "disc"
            traj = Path(tmp) / "traj"
            traj.mkdir()

            class FakeGateway:
                def __init__(self):
                    self.on_call = None
                    self.tool_call_timeout_ms = 0
                    self.grace_seconds = 60.0
                    self.stall_compensation_cap = 60.0

            gw = FakeGateway()
            seen_follow_up_results: list[str | None] = []

            def fake_run_agent(*, cancel, follow_up, **_kwargs):
                # Simulate two 401 search calls hitting gateway.on_call
                gw.on_call({"path": "/anthropic/v1/messages", "status": 401})
                seen_follow_up_results.append(follow_up(1, "auth failed"))
                self.assertFalse(cancel.is_set())
                gw.on_call({"path": "/anthropic/v1/messages", "status": 401})
                self.assertTrue(cancel.is_set())
                sess = Session(
                    status="finished", seconds=12.0, tokens=100, metered_tokens=50,
                    llm_calls=2, answered_calls=0, failed_calls=2, refused_calls=0, unsettled=0,
                    exit_code=0, killed=False, final_text="", trajectory={}, activity={},
                )
                err = Cancelled("auth abort")
                err.session = sess
                raise err

            handoff, session = discover_methods(
                root=root, trajectory=traj, runtime=SimpleNamespace(),
                settings=EvolverSettings(minutes=10.0, tokens=100_000, model="deepseek-chat"),
                tasks=[bench.task], benches={bench.task.id: bench}, limits=Limits(),
                started=clock.now(), cancel=None, observe_search=lambda _: None,
                make_gateway_fn=lambda *a, **k: gw, run_agent_fn=fake_run_agent,
            )
            self.assertEqual(seen_follow_up_results, [None])
            self.assertTrue(handoff.get("search_auth_failed"))
            self.assertEqual(session.status, "stopped")

        guidance = method_guidance(
            "autonomous", generation=2, registry=None, search=False, view={"rounds": []},
            search_skip_reason="前序鉴权失败。",
        )
        self.assertIn("前序鉴权失败", guidance)
        self.assertIn("请不要重复调用 `web_search`", guidance)

    def test_run_evolver_disables_web_search_and_discovery_after_prior_auth_failure(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        inc = seed()
        broken_view = {
            "run_id": "evo:authbreak",
            "seed": {"digest": inc.digest, "name": inc.name},
            "incumbent": inc.digest,
            "config": {"generations": 3, "use_prior_runs": False},
            "rounds": [{
                "generation": 1, "finished": True, "outcome": "kept", "incumbent": inc.digest,
                "episodes": [], "candidates": [],
                "relay_stages": [{
                    "stage": 1,
                    "evolver": {
                        "method_research": {
                            "search_responses": {"attempted": 5, "http_200": 0, "auth_failed": 5},
                        },
                    },
                }],
            }],
        }
        captured: dict[str, object] = {}

        class FakeGateway:
            has_deepseek = True
            token_budget = 100_000
            tool_call_timeout_ms = 0
            grace_seconds = 60.0
            stall_compensation_cap = 60.0
            on_call = None

            def __init__(self, *_a, deadline=0.0, **_k):
                self.deadline = deadline

            def usage(self):
                return {}

            def effective_deadline(self):
                return self.deadline

        def fake_run_agent(*, root, agent, **_kwargs):
            captured["web_search"] = agent.web_search
            captured["method_research_md"] = (root / "work" / "METHOD_RESEARCH.md").read_text(encoding="utf-8")
            return Session(
                status="finished", seconds=5.0, tokens=100, metered_tokens=50,
                llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0, unsettled=0,
                exit_code=0, killed=False, final_text="ok", trajectory={}, activity={},
            )

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path):
                pass
            discover_mock = Mock()
            suite = SimpleNamespace(
                id="s", title="S", train=[bench.task.id], holdout=[],
                gates=SimpleNamespace(
                    test="signed_rank", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()
                ),
            )
            with patch("ecogym.evolution.evolver.make_gateway", FakeGateway), \
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace()), \
                    patch("ecogym.evolution.evolver._discover_methods", discover_mock), \
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_run_agent), \
                    patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)), \
                    patch("ecogym.evolution.evolver.version_diversity", return_value={"err_corr_vs_incumbent": {}}), \
                    patch("ecogym.evolution.evolver.write_evidence", return_value={"widest": None}):
                outcome = run_evolver(
                    run_id="evo:authbreak", generation=2, incumbent=inc, suite=suite,
                    tasks=[bench.task], benches={bench.task.id: bench}, view=broken_view,
                    ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=15.0, tokens=100_000, model="deepseek-chat"),
                    repeats=1, episode_minutes=10.0, episode_tokens=100_000, model="deepseek-chat",
                    limits=Limits(), method_research="autonomous",
                )
        discover_mock.assert_not_called()
        self.assertFalse(captured["web_search"])
        self.assertIn("鉴权失败", str(captured["method_research_md"]))
        self.assertFalse(outcome["method_research"]["search_available"])


class RealSnapshotReplayTests(unittest.TestCase):
    def test_evo_bf0c6c988b25_counterfactual_adopts_gen1_and_detects_broken_search(self) -> None:
        snap = Path.home() / ".ecogym" / "colab-backups" / "evo-bf0c6c988b25-live.json"
        try:
            has_snap = snap.is_file()
        except OSError:
            has_snap = False
        if not has_snap:
            self.skipTest("local colab backup snapshot not present")
        data = json.loads(snap.read_text(encoding="utf-8"))
        n_tasks = len(data["suite"]["train"])
        gates = data["gates"]
        eff_limit = effective_relay_finalists(
            data["config"]["candidates"], tasks=n_tasks, test=gates["test"], confidence=gates["confidence"],
        )
        self.assertEqual(eff_limit, 1)
        gen1 = data["rounds"][1]
        chosen = select_finalists(gen1["relay_stages"], limit=eff_limit)
        self.assertEqual([c["relay_origin"]["label"] for c in chosen], ["g1r2a"])
        # Verify counterfactual Gen 1 adoption under one-sided k=1 (c=5) vs original k=4
        g1a = next(c for c in gen1["candidates"] if c["digest"] == chosen[0]["digest"])
        gains = np.array([t["delta"] for t in g1a["decision"]["tasks"]], dtype=float)
        tail_1 = 1.0 - adjusted_confidence(gates["confidence"], len(chosen))
        self.assertEqual(signed_rank_critical(n_tasks, tail_1), 5)
        lo_1, _ = signed_rank_interval(gains, tail_1)
        self.assertGreater(lo_1, 0.0)
        # Verify prior_search_broken trips on Gen 1's 401 search failure
        broken, _ = prior_search_broken({"rounds": [gen1]})
        self.assertTrue(broken)


class ReviewHardeningRegressionTests(unittest.TestCase):
    def _mock_judge_eval(
        self, bench, predicted: np.ndarray, *, seconds: float = 2.0, status: str = "ok"
    ) -> tuple[dict, Evaluation | None]:
        stage = bench.stage("calibration_uq")
        ev = Evaluation(SimpleNamespace(digest="mock"), stage, predicted, np.zeros(len(stage.cells), dtype=int))
        ok = status == "ok"
        report = {
            "status": status,
            "coverage": 1.0 if ok else 0.0,
            "score": ev.score() if ok else None,
            "fit_seconds": 0.2,
            "seconds": seconds,
            "errors": [] if ok else [status],
            "stderr": "",
            "cells": ev.cells() if ok else [],
            "forecast_digest": f"fd-{float(predicted.sum()):.6f}" if ok else "",
        }
        return report, (ev if ok else None)

    def test_effective_relay_finalists_matches_compare_suite_t_fallback_and_episodes_per_round(self) -> None:
        # For N=3..4 at 95% one-sided (and N=3..6 at 99% one-sided), signed_rank_critical(N, tail) == -1
        # even at k=1, so compare_suite falls back to tasks_t and relay must NOT cap finalists to 1!
        for n in (3, 4):
            self.assertEqual(effective_relay_finalists(4, tasks=n, test="signed_rank", confidence=0.95), 4)
        for n in (3, 4, 5, 6):
            self.assertEqual(effective_relay_finalists(4, tasks=n, test="signed_rank", confidence=0.99), 4)
        # N=5..8 at 95% one-sided: signed_rank_critical(N, 0.05/k) >= ceil(N/2) -> caps to 1;
        # N=8 at 90% one-sided smoothly allows k=3 (no hardcoded N<=8 cliff)
        for n in (5, 6, 7, 8):
            self.assertEqual(effective_relay_finalists(4, tasks=n, test="signed_rank", confidence=0.95), 1)
        self.assertEqual(effective_relay_finalists(4, tasks=8, test="signed_rank", confidence=0.90), 3)
        # N=10 at 99% one-sided: c(1)=5 >= 5, c(2)=3 < 5 -> 1; N=11 at 99% one-sided: c(1)=7 >= 6, c(2)=5 < 6 -> 1
        self.assertEqual(effective_relay_finalists(4, tasks=10, test="signed_rank", confidence=0.99), 1)
        self.assertEqual(effective_relay_finalists(4, tasks=11, test="signed_rank", confidence=0.99), 1)
        # Invalid confidence returns requested unchanged
        self.assertEqual(effective_relay_finalists(4, tasks=8, test="signed_rank", confidence=1.0), 4)
        self.assertEqual(effective_relay_finalists(4, tasks=8, test="signed_rank", confidence=0.0), 4)

        # EvolveConfig.episodes_per_round reflects capped 1 finalist on N<=8 when gate test is passed
        # (V31 Pillar 5: MIN_STAGE_MINUTES=20.0 -> 35m collapses to 1 stage, 60m enables 2 stages)
        self.assertEqual(EvolveConfig(suite="s", candidates=4, repeats=2, relay_stages=2, evolver_minutes=35).stages, 1)
        self.assertEqual(EvolveConfig(suite="s", candidates=4, repeats=2, relay_stages=2, evolver_minutes=60).stages, 2)
        cfg = EvolveConfig(suite="s", candidates=4, repeats=2, relay_stages=2, evolver_minutes=70)
        self.assertEqual(cfg.episodes_per_round(8), (16, 8 * 2 * 5 + 2 * 4 * 4))
        self.assertEqual(
            cfg.episodes_per_round(8, test="signed_rank", confidence=0.95),
            (16, 8 * 2 * 2 + 2 * 4 * 4),
        )

    def test_non_template_clone_cannot_bypass_via_template_orthogonality_and_check_matches_collect(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        stage = bench.stage("calibration_uq")
        rng = np.random.default_rng(19)
        pred_inc = stage.observed + 2.0 * rng.normal(0.0, 1.0, size=stage.observed.shape)
        pred_a = stage.observed + 0.4 * rng.normal(0.0, 1.0, size=stage.observed.shape)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            inc = seed()
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            shared_inst = "\n".join(f"- rule line {i}: careful workflow check {i}" for i in range(60))
            for nm in ("a", "b"):
                copy_tree(inc.root, ws / "work" / "candidates" / nm)
                (ws / "work" / "proposals" / f"{nm}.md").write_text("# cand\n" + "detail " * 40, encoding="utf-8")
            # Step 1: Candidate a edits instructions.md (60 lines) + orthogonal template while b is untouched
            inst_a = ws / "work" / "candidates" / "a" / "instructions.md"
            inst_a.write_text(inst_a.read_text(encoding="utf-8") + "\n" + shared_inst + "\n", encoding="utf-8")
            tpl_a = ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            tpl_a.write_text(tpl_a.read_text(encoding="utf-8") + "\n# orthogonal mod a\n", encoding="utf-8")

            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="nontpl", smoke=bench,
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
            )

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                return self._mock_judge_eval(b, pred_a if "# orthogonal mod a" in src else pred_inc)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                self.assertTrue(tools.check_candidate("a")["ok"])
                # Step 2: Candidate b keeps naive incumbent template untouched and clones a's 60 lines of instructions.
                # Cold-start prose-only guard hard-blocks b in check_candidate & collect() (and similar() warns).
                inst_b = ws / "work" / "candidates" / "b" / "instructions.md"
                inst_b.write_text(inst_b.read_text(encoding="utf-8") + "\n" + shared_inst + "\n", encoding="utf-8")
                rb = tools.check_candidate("b")
                self.assertFalse(rb["ok"], rb)
                self.assertTrue(any("冷启动纯文稿拦截" in p for p in rb["problems"]), rb["problems"])
                self.assertTrue(any("新增或改动的行有" in w for w in rb["warnings"]), rb["warnings"])
                coll = tools.collect()
                self.assertEqual([c["status"] for c in coll], ["proposed", "invalid"])

    def test_fast_screen_cache_and_check_order_for_same_family_orthogonal_and_unused_import_spoof(self) -> None:
        base_t = synthetic_task()
        benches = [
            synthetic_bench(task=replace(base_t, id=tid, dataset=ds), frame=synthetic_frame(days=30, seed=i + 1))
            for i, (tid, ds) in enumerate([("t1", "d1"), ("t2", "d1"), ("t3", "d2"), ("t4", "d2")])
        ]
        rng = np.random.default_rng(23)
        noises = {
            b.task.id: tuple(rng.normal(0.0, 1.0, size=b.stage("calibration_uq").observed.shape) for _ in range(3))
            for b in benches
        }
        shared_tpl = (
            "\n".join(f"X_{i} = {i}" for i in range(40))
            + "\nfrom sklearn.linear_model import Ridge\n_M = Ridge()\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            inc = seed()
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            (ws / "work" / "variants").mkdir(parents=True)
            for nm in ("a", "b"):
                copy_tree(inc.root, ws / "work" / "candidates" / nm)
                (ws / "work" / "proposals" / f"{nm}.md").write_text("# cand\n" + "detail " * 40, encoding="utf-8")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                shared_tpl + "# mode A\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                shared_tpl + "# mode B\n", encoding="utf-8"
            )
            copy_tree(ws / "work" / "candidates" / "a" / "template", ws / "work" / "variants" / "va")
            copy_tree(ws / "work" / "candidates" / "b" / "template", ws / "work" / "variants" / "vb")

            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="fastorth", smoke=benches[0], others=benches[1:],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
            )

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
                obs = b.stage("calibration_uq").observed
                n0, n1, n2 = noises[b.task.id]
                if "# mode A" in src or "# spoof clone" in src:
                    return self._mock_judge_eval(b, obs + 0.5 * n1)
                if "# mode B" in src:
                    return self._mock_judge_eval(b, obs + 0.5 * n2)
                return self._mock_judge_eval(b, obs + 2.0 * n0)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                # 1) Fast-screen subset cache (2/4 tasks) lets check_candidate("a") verify err_corr immediately
                tools.screen_templates(["va", "vb"], scope="fast")
                ra = tools.check_candidate("a")
                self.assertTrue(ra["ok"], ra)
                self.assertTrue(any("功能正交模型，已放行" in w for w in ra["warnings"]), ra["warnings"])

                # 2) Unused-import spoofing: add unused ExtraTreesRegressor import on clonal b -> MUST reject!
                (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                    "from sklearn.ensemble import ExtraTreesRegressor\n" + shared_tpl + "# spoof clone\n",
                    encoding="utf-8",
                )
                self.assertEqual(
                    extract_model_families(ws / "work" / "candidates" / "b" / "template", require_used=True),
                    frozenset({"linear_ridge"}),
                )
                rb_spoof = tools.check_candidate("b")
                self.assertFalse(rb_spoof["ok"], rb_spoof)
                coll = tools.collect()
                self.assertEqual([c["status"] for c in coll], ["proposed", "duplicate"])

            # 3) Unscreened same-family draft pair: checking "a" BEFORE "b" does not deadlock;
            #    "b" (or collect()) enforces exact err_corr!
            ws2 = Path(tmp) / "unscreened"
            (ws2 / "work" / "candidates").mkdir(parents=True)
            (ws2 / "work" / "proposals").mkdir(parents=True)
            for nm in ("a", "b"):
                copy_tree(inc.root, ws2 / "work" / "candidates" / nm)
                (ws2 / "work" / "proposals" / f"{nm}.md").write_text("# cand\n" + "detail " * 40, encoding="utf-8")
            (ws2 / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                shared_tpl + "# mode A\n", encoding="utf-8"
            )
            (ws2 / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                shared_tpl + "# spoof clone\n", encoding="utf-8"
            )
            tools2 = EvolverTools(
                root=ws2, incumbent=inc, names=("a", "b"), tag="unscr", smoke=benches[0], others=benches[1:],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
            )
            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                ra2 = tools2.check_candidate("a")
                self.assertTrue(ra2["ok"], ra2)
                self.assertTrue(any("尚未检查评估，暂放行" in w for w in ra2["warnings"]), ra2["warnings"])
                # Even without checking "b" interactively, collect() strictly rejects clonal "b"!
                coll2 = tools2.collect()
                self.assertEqual([c["status"] for c in coll2], ["proposed", "duplicate"])

    def test_mid_generation_relay_resume_preserves_signed_rank_finalist_cap(self) -> None:
        tasks = [
            _fake_task(f"c{i}", "cucumber") for i in range(4)
        ] + [
            _fake_task(f"t{i}", "tomato") for i in range(4)
        ]
        suite = SimpleNamespace(
            id="synthetic.wide.sr8.resume",
            title="Synthetic N=8 Signed-Rank Resume",
            train=[t.id for t in tasks],
            holdout=[],
            digest="suite-sr8-resume",
            gates=SimpleNamespace(
                test="signed_rank", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()
            ),
            tasks=lambda _: list(tasks),
        )
        harnesses = {
            "seed": _fake_harness("seed", "seed"),
            **{f"h_r1{c}": _fake_harness(f"r1{c}", f"h_r1{c}") for c in "abcd"},
            **{f"h_r2{c}": _fake_harness(f"r2{c}", f"h_r2{c}") for c in "abcd"},
        }
        scores = {
            "seed": 0.10, "h_r1a": 0.14, "h_r1b": 0.15, "h_r1c": 0.12, "h_r1d": 0.11,
            "h_r2a": 0.18, "h_r2b": 0.17, "h_r2c": 0.16, "h_r2d": 0.19,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            config = EvolveConfig(
                suite=suite.id, generations=1, candidates=4, repeats=1,
                concurrency=2, relay_stages=2, relay_candidates=0, relay_batch=4, evolver_minutes=70,
            )
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:sr8res", "evolve_started", {
                    "config": config.to_dict(),
                    "suite": {"id": suite.id, "train": list(suite.train), "digest": suite.digest},
                    "seed": {"digest": "seed", "behavior": "beh:seed", "name": "seed"},
                })
                ledger.append("evo:sr8res", "round_started", {
                    "generation": 0, "incumbent": "seed", "guidance": {t.id: None for t in tasks},
                })
                ledger.append("evo:sr8res", "episodes_finished", {
                    "generation": 0,
                    "episodes": [
                        {"episode": f"ep:g0-{t.id}", "task": t.id, "harness": "seed", "role": "incumbent",
                         "candidate": None, "replicate": 0, "guidance": None, "status": "finished",
                         "score": 0.10, "predictions": str(root / f"g0-{t.id}.npz")}
                        for t in tasks
                    ],
                })
                ledger.append("evo:sr8res", "round_finished", {
                    "generation": 0, "incumbent": "seed", "outcome": "baseline",
                })

            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(config, ledger_path)

            evolver_tags: list[str] = []
            compare_confs: list[float] = []

            def fake_run_evolver(**kwargs):
                tag = str(kwargs.get("stage_tag") or "")
                evolver_tags.append(tag)
                if tag == "-r2" and len(evolver_tags) == 2:
                    raise Cancelled("paused between stage 1 and stage 2")
                prefix = "h_r1" if tag == "-r1" else "h_r2"
                cands = [
                    {"name": c, "status": "proposed", "ok": True, "digest": f"{prefix}{c}",
                     "harness": harnesses[f"{prefix}{c}"], "summary": f"{prefix}{c}", "proposal": "p" * 100,
                     "agent": asdict(harnesses[f"{prefix}{c}"].agent), "changes": [], "problems": [], "warnings": []}
                    for c in "abcd"
                ]
                return {
                    "session": {"status": "finished", "seconds": 5.0, "tokens": 500, "metered_tokens": 250,
                                "llm_calls": 1, "answered_calls": 1, "failed_calls": 0, "final_text": "ok"},
                    "candidates": cands,
                }

            def fake_episode(run_id, generation, harness, role, name, task, replicate, snapshot, plan_id,
                             first_attempt, *, relay_stage=None):
                return {
                    "episode": f"ep:{role}-{name}-{task.id}-{relay_stage}", "task": task.id,
                    "harness": harness.digest, "role": role, "candidate": name, "replicate": replicate,
                    "guidance": snapshot.guidance[task.id], "status": "finished", "score": scores[harness.digest],
                    "predictions": str(root / "p.npz"), "predictions_digest": "sha",
                    "tokens": 100, "metered_tokens": 50, "seconds": 1.0,
                }

            def fake_compare(pairs, gates, meta, confidence=0.95, **_kw):
                compare_confs.append(confidence)
                return SuiteDecision(
                    adopted=True, reason="improved", delta=0.09, interval=(0.05, 0.12),
                    confidence=confidence, task_confidence=0.95, basis="tasks_signed_rank",
                    tasks=tuple({"task": p.task, "delta": 0.09, "candidate": 0.19, "incumbent": 0.10,
                                 "interval": [0.05, 0.12], "replicates": [1, 1], "reason": "better"} for p in pairs),
                    cells={},
                )

            with patch("ecogym.evolution.loop.resolve", side_effect=harnesses.get), \
                    patch("ecogym.evolution.loop.behavior_digest", side_effect=lambda h: f"beh:{h.digest}"), \
                    patch("ecogym.evolution.loop.run_evolver", side_effect=fake_run_evolver), \
                    patch("ecogym.evolution.loop.compare_suite", side_effect=fake_compare), \
                    patch.object(evo, "_measurement", return_value="m1"), \
                    patch.object(evo, "_episode", side_effect=fake_episode), \
                    patch.object(evo, "_evaluation", return_value=object()), \
                    patch.object(evo, "_record_template_attribution"):
                view = evo.view("evo:sr8res")
                with self.assertRaises(Cancelled):
                    evo._round("evo:sr8res", view, evo.state(view))
                resumed_view = evo.view("evo:sr8res")
                evo._round("evo:sr8res", resumed_view, evo.state(resumed_view))

            # Stage 1 ran once and was reused on resume; Stage 2 resumed cleanly and promoted 1 finalist (N<=8, c=5)!
            self.assertEqual(evolver_tags, ["-r1", "-r2", "-r2"])
            final_round = evo.view("evo:sr8res")["rounds"][-1]
            self.assertEqual(len(final_round["candidates"]), 1)
            self.assertEqual(compare_confs, [adjusted_confidence(0.95, 1)])

    def test_dead_end_escape_emits_warning_handles_pure_numpy_and_blocks_non_template_or_unused_import(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            inc = seed()
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            copy_tree(inc.root, ws / "work" / "candidates" / "a")
            shared = {f"template/predictor.py:line_{i}" for i in range(40)}
            mine = set(list(shared)[:35]) | {"template/predictor.py:extra"}

            dead_ridge = [{
                "label": "g1d", "same_run": True, "delta": -0.015, "reason": "below_practical_delta",
                "lines": shared, "summary": "ridge", "mechanisms": [], "families": ["linear_ridge"],
            }]
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a",), tag="dew", smoke=bench,
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2, stagnant_rounds=1, dead_ends=dead_ridge,
            )
            # V31 Pillar 2: raw line-overlap dead_end_problems is demoted to dead_end_warnings across all scopes
            self.assertEqual(tools.dead_end_problems("a", mine=mine, cand_families={"linear_ridge", "gbdt"}), [])
            warns = tools.dead_end_warnings(
                "a", mine=mine, is_scalar_only=False, cand_families={"linear_ridge", "gbdt"}, template_changed=True,
            )
            self.assertTrue(any("g1d" in w for w in warns), warns)
            self.assertEqual(
                tools.dead_end_problems("a", mine=mine, cand_families={"gbdt"}, template_changed=False), []
            )
            warns_nt = tools.dead_end_warnings(
                "a", mine=mine, is_scalar_only=False, cand_families={"gbdt"}, template_changed=False,
            )
            self.assertTrue(any("g1d" in w for w in warns_nt), warns_nt)
            # Pure-numpy dead end ("families": []) allows genuinely new ML family ("gbdt")
            dead_pure = [{**dead_ridge[0], "families": []}]
            tools_pure = EvolverTools(
                root=ws, incumbent=inc, names=("a",), tag="dep", smoke=bench,
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2, stagnant_rounds=1, dead_ends=dead_pure,
            )
            self.assertEqual(
                tools_pure.dead_end_problems("a", mine=mine, cand_families={"gbdt"}, template_changed=True),
                [],
            )

    def test_helper_module_runtime_guard_and_secondary_task_timeout_hard_reject(self) -> None:
        base_t = synthetic_task()
        b1 = synthetic_bench(task=replace(base_t, id="t1", dataset="d1"), frame=synthetic_frame(days=30, seed=1))
        b2 = synthetic_bench(task=replace(base_t, id="t2", dataset="d2"), frame=synthetic_frame(days=30, seed=2))
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            inc = seed()
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            for nm in ("a", "b"):
                copy_tree(inc.root, ws / "work" / "candidates" / nm)
                (ws / "work" / "proposals" / f"{nm}.md").write_text("# cand\n" + "detail " * 40, encoding="utf-8")
            # a edits ONLY helper module template/features.py (not predictor.py) -> 400s MUST still be rejected!
            (ws / "work" / "candidates" / "a" / "template" / "features.py").write_text("SLOW = True\n", "utf-8")
            # b triggers local timeout (65s) on secondary task b2 -> MUST be hard-rejected!
            p_b = ws / "work" / "candidates" / "b" / "template" / "predictor.py"
            p_b.write_text(p_b.read_text(encoding="utf-8") + "\n# sec timeout\n", encoding="utf-8")

            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b"), tag="rt", smoke=b1, others=[b2],
                runtime=SimpleNamespace(), limits=Limits(total_seconds=1800.0), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
            )

            def fake_judge(b, tpl_dir, stg, runtime, limits=None, cancel=None):
                obs = b.stage("calibration_uq").observed
                if (tpl_dir / "features.py").is_file():
                    return self._mock_judge_eval(b, obs + 0.1, seconds=400.0)
                if "# sec timeout" in (tpl_dir / "predictor.py").read_text(encoding="utf-8"):
                    if b.task.id == b2.task.id:
                        return self._mock_judge_eval(b, obs + 0.1, seconds=65.0, status="timeout")
                    return self._mock_judge_eval(b, obs + 0.1, seconds=5.0, status="ok")
                return self._mock_judge_eval(b, obs + 1.0, seconds=1.0)

            with patch("ecogym.evolution.evolver.judge_program", side_effect=fake_judge):
                ra = tools.check_candidate("a")
                rb = tools.check_candidate("b")
                self.assertFalse(ra["ok"], ra)
                self.assertTrue(any("耗时严重超限" in p for p in ra["problems"]), ra["problems"])
                self.assertFalse(rb["ok"], rb)
                self.assertTrue(any("触发裁判超时" in p for p in rb["problems"]), rb["problems"])

    def test_search_auth_flag_propagation_and_gateway_in_session_short_circuit(self) -> None:
        # 1) prior_search_broken honors discovery.search_auth_failed even with 0 counters
        broken, reason = prior_search_broken({
            "rounds": [{"evolver": {"method_research": {"discovery": {"search_auth_failed": True}}}}],
        })
        self.assertTrue(broken)
        self.assertIn("鉴权失败", reason)

        # 2) Same-session discover_methods auth failure updates search_available=False and METHOD_RESEARCH.md
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        inc = seed()
        captured: dict[str, object] = {}

        class FakeGateway:
            has_deepseek = True
            token_budget = 100_000
            tool_call_timeout_ms = 0
            grace_seconds = 60.0
            stall_compensation_cap = 60.0
            on_call = None

            def __init__(self, *_a, deadline=0.0, **_k):
                self.deadline = deadline

            def usage(self):
                return {}

            def effective_deadline(self):
                return self.deadline

        def fake_discover(*, observe_search, **_kwargs):
            observe_search({"path": "/anthropic/v1/messages", "status": 401})
            observe_search({"path": "/anthropic/v1/messages", "status": 401})
            sess = Session(
                status="stopped", seconds=4.0, tokens=10, metered_tokens=5,
                llm_calls=2, answered_calls=0, failed_calls=2, refused_calls=0, unsettled=0,
                exit_code=0, killed=True, final_text="", trajectory={}, activity={},
            )
            return {"status": "no_matched_sources", "records": [], "search_auth_failed": True}, sess

        def fake_run_agent(*, root, agent, **_kwargs):
            captured["web_search"] = agent.web_search
            captured["mr_md"] = (root / "work" / "METHOD_RESEARCH.md").read_text(encoding="utf-8")
            return Session(
                status="finished", seconds=5.0, tokens=100, metered_tokens=50,
                llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0, unsettled=0,
                exit_code=0, killed=False, final_text="ok", trajectory={}, activity={},
            )

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path):
                pass
            suite = SimpleNamespace(
                id="s", title="S", train=[bench.task.id], holdout=[],
                gates=SimpleNamespace(
                    test="signed_rank", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()
                ),
            )
            clean_view = {
                "run_id": "evo:samesess", "seed": {"digest": inc.digest, "name": inc.name},
                "incumbent": inc.digest, "config": {"generations": 3, "use_prior_runs": False}, "rounds": [],
            }
            with patch("ecogym.evolution.evolver.make_gateway", FakeGateway), \
                    patch("ecogym.evolution.evolver.discover_runtime", return_value=SimpleNamespace()), \
                    patch("ecogym.evolution.evolver._discover_methods", side_effect=fake_discover), \
                    patch("ecogym.evolution.evolver.run_agent", side_effect=fake_run_agent), \
                    patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)), \
                    patch("ecogym.evolution.evolver.version_diversity", return_value={"err_corr_vs_incumbent": {}}), \
                    patch("ecogym.evolution.evolver.write_evidence", return_value={"widest": None}):
                outcome = run_evolver(
                    run_id="evo:samesess", generation=1, incumbent=inc, suite=suite,
                    tasks=[bench.task], benches={bench.task.id: bench}, view=clean_view,
                    ledger_path=ledger_path,
                    settings=EvolverSettings(minutes=15.0, tokens=100_000, model="deepseek-chat"),
                    repeats=1, episode_minutes=10.0, episode_tokens=100_000, model="deepseek-chat",
                    limits=Limits(), method_research="autonomous",
                )
        self.assertFalse(captured["web_search"])
        self.assertFalse(outcome["method_research"]["search_available"])
        self.assertIn("鉴权失败", str(captured["mr_md"]))

        # 3) Gateway short-circuits 3rd+ /anthropic/v1/ search call locally after 2 upstream 401s,
        #    while leaving /chat/completions completely unaffected!
        upstream_hits = {"search": 0, "chat": 0}

        class FakeUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                return None

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if "/anthropic/v1/" in self.path:
                    upstream_hits["search"] += 1
                    body = b'{"error":{"type":"authentication_error","message":"Invalid key"}}'
                    self.send_response(401)
                else:
                    upstream_hits["chat"] += 1
                    body = (
                        b'{"choices":[{"message":{"content":"ok"}}],'
                        b'"usage":{"prompt_tokens":1,"completion_tokens":1}}'
                    )
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "calls.jsonl",
                    upstream=base,
                    chat="/deepseek",
                    token_budget=100_000,
                    deadline=clock.now() + 300.0,
                ).start()
                try:
                    def _post(path: str) -> int:
                        conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                        conn.request(
                            "POST", path, body=b"{}",
                            headers={"Authorization": f"Bearer {gw.token}", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        resp.read()
                        conn.close()
                        return resp.status

                    # First 2 search calls reach upstream (401); 3rd & 4th are short-circuited locally (403)!
                    self.assertEqual(_post("/deepseek/anthropic/v1/messages"), 401)
                    self.assertEqual(_post("/deepseek/anthropic/v1/messages"), 401)
                    self.assertTrue(gw.search_auth_broken())
                    self.assertEqual(_post("/deepseek/anthropic/v1/messages"), 403)
                    self.assertEqual(_post("/deepseek/anthropic/v1/messages"), 403)
                    self.assertEqual(upstream_hits["search"], 2)
                    # Main chat completions endpoint MUST remain open!
                    self.assertEqual(_post("/deepseek/chat/completions"), 200)
                    self.assertEqual(upstream_hits["chat"], 1)
                finally:
                    gw.close()
        finally:
            srv.shutdown()
            srv.server_close()


class ColabLiveDataAuditFixesTests(unittest.TestCase):
    """Regression tests for the 3 additional issues uncovered in live evo:49ad7dfb2550 & evo:bf0c6c988b25 data."""

    def test_verified_speedup_refactor_exempt_from_func_duplicate_while_fast_or_noop_blocked(self) -> None:
        b1 = synthetic_bench()
        b2 = synthetic_bench(task=replace(_BASE_TASK, id="syn.task2"))
        benches = [b1, b2]
        inc = seed()

        def _make_fake_judge(secs_by_marker: dict[str, float]):
            def fake_judge(bench, program, stage_name, runtime, limits, *, work=None, cancel=None):
                pred_text = (Path(program) / "predictor.py").read_text(encoding="utf-8")
                sec = secs_by_marker["inc"]
                for marker, val in secs_by_marker.items():
                    if marker != "inc" and marker in pred_text:
                        sec = val
                        break
                stg = bench.stage(stage_name)
                arr = stg.baseline.copy() + 0.15  # bit-identical predictions across all versions!
                ev = Evaluation(
                    genome=SimpleNamespace(name="g", params={}),
                    stage=stg,
                    predicted=arr,
                    clipped=np.zeros(len(stg.cells), dtype=int),
                )
                rep = {
                    "status": "ok",
                    "score": 0.184,
                    "coverage": 1.0,
                    "fit_seconds": sec * 0.1,
                    "seconds": sec,
                    "errors": [],
                    "stderr": "",
                    "cells": [{"cell": c.key, "skill": 0.184} for c in stg.cells],
                    "forecast_digest": f"identical-{bench.task.id}",
                }
                return rep, ev

            return fake_judge

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case 1: Slow incumbent (40s/task) -> 50x bit-identical speedup (0.8s/task) is EXEMPT,
            # while a second identical twin 'b' is still rejected as duplicate, and a non-speedup (35s) is blocked!
            ws = root / "ws_slow_inc"
            (ws / "work" / "proposals").mkdir(parents=True)
            for nm in ("a", "b", "c"):
                copy_tree(inc.root, ws / "work" / "candidates" / nm)
                (ws / "work" / "proposals" / f"{nm}.md").write_text("# speed\n" + "detail " * 40, encoding="utf-8")
            base_src = (inc.root / "template" / "predictor.py").read_text(encoding="utf-8")
            (ws / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                base_src + "\n# FAST_OPT_A\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "b" / "template" / "predictor.py").write_text(
                base_src + "\n# FAST_OPT_B\n", encoding="utf-8"
            )
            (ws / "work" / "candidates" / "c" / "template" / "predictor.py").write_text(
                base_src + "\n# SLOW_NOOP\n", encoding="utf-8"
            )
            tools = EvolverTools(
                root=ws, incumbent=inc, names=("a", "b", "c"), tag="spd", smoke=benches[0], others=benches[1:],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
            )
            judge_slow = _make_fake_judge({"inc": 40.0, "FAST_OPT_A": 0.8, "FAST_OPT_B": 0.8, "SLOW_NOOP": 35.0})
            with patch("ecogym.evolution.evolver.judge_program", side_effect=judge_slow):
                ra = tools.check_candidate("a")
                self.assertTrue(ra["ok"], ra)
                self.assertEqual(ra["status"], "proposed")
                self.assertTrue(any("性能加速重构" in w for w in ra["warnings"]), ra["warnings"])
                rb = tools.check_candidate("b")
                self.assertFalse(rb["ok"], rb)
                self.assertEqual(rb["status"], "duplicate")
                rc = tools.check_candidate("c")
                self.assertFalse(rc["ok"], rc)
                self.assertEqual(rc["status"], "duplicate")
                collected = tools.collect()
                self.assertEqual([item["status"] for item in collected], ["proposed", "duplicate", "duplicate"])

            # Case 2: Already-fast incumbent (0.5s/task) -> 0.2s bit-identical edit is NOT exempted (still duplicate!)
            ws2 = root / "ws_fast_inc"
            (ws2 / "work" / "proposals").mkdir(parents=True)
            copy_tree(inc.root, ws2 / "work" / "candidates" / "a")
            (ws2 / "work" / "proposals" / "a.md").write_text("# fast\n" + "detail " * 40, encoding="utf-8")
            (ws2 / "work" / "candidates" / "a" / "template" / "predictor.py").write_text(
                base_src + "\n# FAST_OPT_A\n", encoding="utf-8"
            )
            tools2 = EvolverTools(
                root=ws2, incumbent=inc, names=("a",), tag="fast", smoke=benches[0], others=benches[1:],
                runtime=SimpleNamespace(), limits=Limits(), forbidden=(),
                deadline=clock.now() + 3600.0, usage=lambda: {}, event=lambda *_: None,
                generation=2,
            )
            judge_fast = _make_fake_judge({"inc": 0.5, "FAST_OPT_A": 0.2})
            with patch("ecogym.evolution.evolver.judge_program", side_effect=judge_fast):
                ra2 = tools2.check_candidate("a")
                self.assertFalse(ra2["ok"], ra2)
                self.assertEqual(ra2["status"], "duplicate")

    def test_deliberate_strong_template_keep_skips_forced_continuation_but_weak_and_lazy_continue(self) -> None:
        now = clock.now()
        long_keep_reply = (
            "# 最终报告\n\n## 最终方法\n\n"
            "**保留起始模板**（`scored_now = \"start\"`，本地总分 +0.1681）。"
            "本轮在拟合期 3×5 日内部滚动窗上系统检验了 4 组候选特征与模型改动，全部弱于起始模板，"
            "因此按防过拟合纪律主动回退并保留起始模板，不浪费 evaluate_local 名额。"
        )

        def _fake_tools(
            *,
            start_score: float,
            healthy: bool = True,
            evaluations: int = 0,
            notes: int = 0,
            kept_start: dict[str, str] | None = None,
        ):
            return SimpleNamespace(
                start={"healthy": healthy, "local": {"score": start_score}},
                evaluations=evaluations,
                fresh_evaluations=evaluations,
                submissions=[],
                notes=[{"kind": "finding", "text": "tested"}] * notes,
                kept_start=kept_start,
                selection_policy="walk_forward/1",
                best_local=lambda: None,
                final=lambda: None,
                scored_text=lambda: "起始模板",
            )

        # 1. Strong template (0.1681) + structured keep_start + recorded notes -> NO forced continuation!
        t_strong = _fake_tools(start_score=0.1681, notes=2, kept_start={"reason": "4 candidates trailed start"})
        ask_strong = _follow_up(t_strong, deadline=now + 1500.0, minutes=45.0)
        self.assertIsNone(ask_strong(1, long_keep_reply))

        # 1b. Prose mention alone without calling structured keep_start tool does NOT skip continuation
        t_prose_only = _fake_tools(start_score=0.1681, notes=2, kept_start=None)
        ask_prose_only = _follow_up(t_prose_only, deadline=now + 1500.0, minutes=45.0)
        self.assertIsNotNone(ask_prose_only(1, long_keep_reply))

        # 2. Strong template + structured keep_start + meaningful elapsed time (>= 45% of 45m) -> NO follow-up!
        t_elapsed = _fake_tools(
            start_score=0.1681, notes=0, evaluations=0, kept_start={"reason": "verified via rolling backtests"}
        )
        ask_elapsed = _follow_up(t_elapsed, deadline=now + 1200.0, minutes=45.0)  # 25m elapsed (> 20.25m)
        self.assertIsNone(ask_elapsed(1, long_keep_reply))

        # 3. Strong template + lazy early stop (0 notes, 0 evals, < 10% elapsed) -> MUST continue even with keep_start!
        t_lazy = _fake_tools(start_score=0.1681, notes=0, evaluations=0, kept_start={"reason": "early exit"})
        ask_lazy_short = _follow_up(t_lazy, deadline=now + 2500.0, minutes=45.0)  # only 3.3m elapsed
        self.assertIsNotNone(ask_lazy_short(1, "我决定保留起始模板。"))
        # Even with a long reply, zero notes/evals after only 3.3m still gets nudged to actually investigate!
        ask_lazy_long = _follow_up(t_lazy, deadline=now + 2500.0, minutes=45.0)
        self.assertIsNotNone(ask_lazy_long(1, long_keep_reply))

        # 4. Naive/weak starting template (0.000) -> NEVER stops early with 0 evals even with keep_start + notes!
        t_weak = _fake_tools(start_score=0.0, notes=2, kept_start={"reason": "want to stop"})
        ask_weak = _follow_up(t_weak, deadline=now + 1200.0, minutes=45.0)
        self.assertIsNotNone(ask_weak(1, long_keep_reply))

    def test_auto_fast_track_threshold_activates_at_14_of_16_and_negative_local_warning(self) -> None:
        self.assertAlmostEqual(AUTO_FAST_TRACK_KEEP, 0.85, places=6)
        tasks = [_fake_task(f"t{i}", "cucumber") for i in range(8)]
        suite = SimpleNamespace(
            id="synthetic.aft8",
            title="Synthetic AFT 8",
            train=[t.id for t in tasks],
            holdout=[],
            digest="suite-aft8",
            gates=SimpleNamespace(
                test="signed_rank", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()
            ),
            tasks=lambda _: list(tasks),
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EvolveConfig(suite=suite.id, generations=4, candidates=2, auto_fast_track=True)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, Path(tmp) / "ledger.sqlite3")

            def _view_with_keep(kept: int, total: int = 16) -> dict[str, object]:
                return {
                    "incumbent": "inc_strong",
                    "rounds": [{
                        "generation": 1,
                        "finished": True,
                        "episodes": [
                            {
                                "harness": "inc_strong", "status": "finished", "predictions": "p.npz",
                                "score": 0.184, "score_status": "ok", "scored_start": idx < kept,
                                "fast_track": False,
                            }
                            for idx in range(total)
                        ],
                    }],
                }

            # 14/16 = 87.5% (exact g1a keep-rate in evo:49ad7dfb2550) activates auto fast-track;
            # 10/16 = 62.5% (g1b) stays in normal agent mode.
            self.assertTrue(evo._fast_track_regime(2, _view_with_keep(14)))
            self.assertTrue(evo._fast_track(2, [{"template_only": True}], _view_with_keep(14)))
            self.assertFalse(evo._fast_track_regime(2, _view_with_keep(10)))
            self.assertFalse(evo._fast_track(2, [{"template_only": True}], _view_with_keep(10)))

        # template_warnings flags modest across-the-board local regression (e.g. g2r1b -0.002 on all tasks)
        ref = {
            "t1": {"status": "ok", "score": 0.180},
            "t2": {"status": "ok", "score": 0.160},
        }
        rep_worse = {
            "t1": {"status": "ok", "score": 0.178, "coverage": 1.0, "seconds": 3.0, "cells": [{"skill": 0.178}]},
            "t2": {"status": "ok", "score": 0.157, "coverage": 1.0, "seconds": 3.0, "cells": [{"skill": 0.157}]},
        }
        rep_same = {
            "t1": {"status": "ok", "score": 0.180, "coverage": 1.0, "seconds": 1.0, "cells": [{"skill": 0.180}]},
            "t2": {"status": "ok", "score": 0.160, "coverage": 1.0, "seconds": 1.0, "cells": [{"skill": 0.160}]},
        }
        rep_better = {
            "t1": {"status": "ok", "score": 0.184, "coverage": 1.0, "seconds": 3.0, "cells": [{"skill": 0.184}]},
            "t2": {"status": "ok", "score": 0.163, "coverage": 1.0, "seconds": 3.0, "cells": [{"skill": 0.163}]},
        }
        w_worse = template_warnings(rep_worse, ref, main="t1", predictor_changed=True)
        w_same = template_warnings(rep_same, ref, main="t1", predictor_changed=True)
        w_better = template_warnings(rep_better, ref, main="t1", predictor_changed=True)
        self.assertTrue(any("本地整体退化提醒" in w for w in w_worse), w_worse)
        self.assertFalse(any("本地整体退化提醒" in w for w in w_same), w_same)
        self.assertFalse(any("本地整体退化提醒" in w for w in w_better), w_better)


if __name__ == "__main__":
    unittest.main()
