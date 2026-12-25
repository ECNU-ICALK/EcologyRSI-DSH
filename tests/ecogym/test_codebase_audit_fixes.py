"""Regression tests for the full-codebase audit fixes (P0–P2 across Steps 1–7)."""

from __future__ import annotations

import gzip
import http.client
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.agents.tools import ResearchTools
from ecogym.arena.loop import RunConfig
from ecogym.arena.proposers import RandomProposer
from ecogym.domains.greenhouse.expert import validate_mechanisms
from ecogym.episodes import expert
from ecogym.episodes.agent import install_shims
from ecogym.episodes.export import export as export_training
from ecogym.episodes.gateway import Gateway, _read_request_body
from ecogym.episodes.mcp import McpServer, Tool
from ecogym.episodes.sandbox import runtime_python
from ecogym.episodes.workspace import data_profile, export_visible
from ecogym.evaluation.gates import compare
from ecogym.evaluation.harness import Evaluation
from ecogym.evaluation.scoring import MISSING_PENALTY, BlockSums, cell_objectives, skill
from ecogym.evaluation.suite import TaskPair, compare_suite
from ecogym.evolution.ancestry import ancestry
from ecogym.evolution.evidence import _attribution_rows, archive, overview
from ecogym.evolution.fold import fold
from ecogym.evolution.fold import summary as evo_summary
from ecogym.evolution.lifecycle import result_of
from ecogym.evolution.loop import EvolveConfig, _recent_template_keep_rate, latest_version, usable
from ecogym.evolution.pareto import crossover_pairs, extract_points, render_pareto_section
from ecogym.evolution.verify import unchecked
from ecogym.harness import seed
from ecogym.kernel.canonical import canonical_json
from ecogym.kernel.fs import CopyError, copy_regular_tree
from ecogym.kernel.ledger import Ledger, LedgerError
from ecogym.protocol.partitions import four_stage
from ecogym.report import render_run
from ecogym.service import ApiError, Service, make_server
from ecogym.solvers.base import SolverError
from ecogym.solvers.features import ExogenousReads
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "harness" / "seed" / "template"


def _load_module_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GatewayAndSandboxAuditTests(unittest.TestCase):
    def test_gateway_permits_blocks_traversal_and_keeps_web_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="t", log_path=Path(tmp) / "c.jsonl", chat="/deepseek")
            self.assertTrue(gw.permits("POST", "/deepseek", "/chat/completions"))
            self.assertTrue(gw.permits("POST", "/deepseek", "/anthropic/v1/messages"))
            self.assertFalse(gw.permits("POST", "/deepseek", "/anthropic/v1/../../admin"))
            self.assertFalse(gw.permits("POST", "/deepseek", "/anthropic/v1/%2e%2e/secret"))
            self.assertFalse(gw.permits("POST", "/deepseek", "/chat/completions\\..\\x"))
            self.assertFalse(gw.permits("POST", "/deepseek", "/chat/completions\x00"))
            self.assertFalse(gw.permits("GET", "/deepseek", "/chat/completions"))

    def test_gateway_read_body_rejects_truncated_content_length(self):
        with self.assertRaises(ValueError):
            _read_request_body(io.BytesIO(b"abc"), {"Content-Length": "10"}, limit=1024)
        self.assertEqual(_read_request_body(io.BytesIO(b"abc"), {"Content-Length": "3"}, limit=1024), b"abc")

    def test_install_shims_handles_spaces_in_root_path(self):
        with tempfile.TemporaryDirectory(prefix="ecogym space ") as tmp:
            root = Path(tmp) / "dir with spaces"
            root.mkdir()
            runtime = SimpleNamespace(python=Path(sys.executable))
            shim_dir = install_shims(root, runtime, system_path="")
            self.assertIsNotNone(shim_dir)
            done = subprocess.run(
                [str(shim_dir / "timeout"), "5", sys.executable, "-c", "print('ok-space')"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout.strip(), "ok-space")


class ScoringAndLoopAuditTests(unittest.TestCase):
    def test_scoring_overflow_nan_and_gates_never_adopt_nonfinite(self):
        bs = BlockSums(
            blocks=np.array([0, 1]),
            eligible=np.array([[1.0, 1.0]]),
            n=np.array([[1.0, 1.0]]),
            sse_method=np.array([[1e308, 0.0]]),
            sse_base=np.array([[1.0, 1.0]]),
        )
        # Weight 0 on an infinite block must not yield NaN via inf * 0.0.
        bs_inf = BlockSums(
            blocks=np.array([0, 1]),
            eligible=np.array([[1.0, 1.0]]),
            n=np.array([[1.0, 1.0]]),
            sse_method=np.array([[math.inf, 1.0]]),
            sse_base=np.array([[1.0, 1.0]]),
        )
        collapsed = bs_inf.total(np.array([[0.0, 1.0]]))
        self.assertTrue(np.isfinite(collapsed.sse_method).all())
        self.assertEqual(float(collapsed.sse_method[0, 0]), 1.0)
        self.assertIsNotNone(bs.total(np.array([[1.0, 1.0]])))

        sk = skill(np.array([math.inf, 0.5]), np.array([1.0, 1.0]))
        self.assertEqual(float(sk[0]), -1.0)
        self.assertTrue(np.isfinite(sk).all())

        nan_sums = BlockSums(
            blocks=np.zeros(0),
            eligible=np.array([[1.0], [1.0], [1.0]]),
            n=np.array([[1.0], [1.0], [1.0]]),
            sse_method=np.array([[0.64], [math.nan], [math.inf]]),
            sse_base=np.array([[1.0], [1.0], [math.inf]]),
        )
        objs = cell_objectives(nan_sums)
        self.assertTrue(np.isfinite(objs).all())
        self.assertEqual(float(objs[1, 0]), MISSING_PENALTY)
        self.assertEqual(float(objs[2, 0]), MISSING_PENALTY)

        bench = synthetic_bench()
        stage = bench.stage("model_selection")
        zeros_clipped = np.zeros(len(stage.cells), dtype=int)
        good = Evaluation(bench, stage, stage.observed.copy(), zeros_clipped)
        corrupt = Evaluation(
            bench, stage, np.full_like(stage.observed, math.inf), zeros_clipped,
        )
        verdict = compare(corrupt, good, np.arange(stage.size), bench.task.gates, {"test": "nan"})
        self.assertFalse(verdict.promoted)
        self.assertTrue(math.isfinite(verdict.delta))
        self.assertLess(verdict.delta, 0.0)
        with patch(
            "ecogym.evaluation.gates.objective",
            side_effect=lambda sums, weights: np.full(sums.sse_method.shape[1], math.nan),
        ):
            verdict_nan = compare(corrupt, good, np.arange(stage.size), bench.task.gates, {"test": "nan2"})
        self.assertFalse(verdict_nan.promoted)
        self.assertEqual(verdict_nan.reason, "nonfinite_score")

        suite_verdict = compare_suite(
            [TaskPair(bench.task.id, (corrupt,), (good,), group=bench.task.dataset)],
            SuiteGates(min_delta=0.0, confidence=0.95),
            {"suite": "nan"},
            deterministic=True,
        )
        self.assertFalse(suite_verdict.adopted)

    def test_usable_rejects_nonfinite_and_keep_rate_filters_incumbent(self):
        base = {"status": "finished", "predictions": "/tmp/x.npz", "score_status": "ok", "score_rejudged": False}
        self.assertTrue(usable({**base, "score": 0.15}))
        self.assertFalse(usable({**base, "score": float("nan")}))
        self.assertFalse(usable({**base, "score": float("inf")}))
        view = {
            "incumbent": "inc_b",
            "rounds": [{
                "finished": True,
                "episodes": [
                    {**base, "harness": "inc_a", "score": 0.1, "scored_start": False},
                    {**base, "harness": "inc_b", "score": 0.2, "scored_start": True},
                ],
            }],
        }
        self.assertEqual(_recent_template_keep_rate(view, min_episodes=1), 1.0)


class ExportAuditTests(unittest.TestCase):
    def test_export_rejects_unconfirmed_timeout_and_credits_auto_ratchet_and_longest_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite3"
            out_dir = root / "export"

            def write_calls(tdir: Path, calls: list[dict]) -> None:
                tdir.mkdir(parents=True, exist_ok=True)
                with gzip.open(tdir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as stream:
                    for idx, row in enumerate(calls, start=1):
                        stream.write(json.dumps({"seq": idx, "path": "/v1/chat/completions", **row}) + "\n")

            # Episode 1: unconfirmed timeout judge -> must NOT pass SFT and notes must clear score
            t1 = root / "traj1"
            write_calls(t1, [{
                "request": {"messages": [{"role": "user", "content": "solve"}]},
                "reply": {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"},
                "status": 200,
            }])
            # Episode 2: auto_ratchet + subagent fork -> must pass SFT, attribute eval tool, and credit longest chain
            t2 = root / "traj2"
            eval_call = {
                "id": "c1",
                "function": {"name": "mcp__ecogym__evaluate_local", "arguments": "{}"},
            }
            write_calls(t2, [
                {
                    "request": {"messages": [{"role": "user", "content": "subagent"}]},
                    "reply": {"message": {"role": "assistant", "content": "sub"}, "finish_reason": "stop"},
                    "status": 200,
                },
                {
                    "request": {"messages": [{"role": "user", "content": "solve main"}]},
                    "reply": {
                        "message": {"role": "assistant", "content": "", "tool_calls": [eval_call]},
                        "finish_reason": "tool_calls",
                    },
                    "status": 200,
                },
                {
                    "request": {"messages": [
                        {"role": "user", "content": "solve main"},
                        {"role": "assistant", "content": "", "tool_calls": [eval_call]},
                        {"role": "tool", "tool_call_id": "c1",
                         "content": json.dumps({"status": "ok", "digest": "d2", "local_selection": {"passed": True}})},
                    ]},
                    "reply": {"message": {"role": "assistant", "content": "finished"}, "finish_reason": "stop"},
                    "status": 200,
                },
            ])
            with Ledger(ledger_path) as ledger:
                ledger.append("ep:1", "episode_started", {
                    "task_id": "t0", "harness": {"digest": "h1"}, "model": "m", "minutes": 5, "tokens": 1000,
                })
                ledger.append("ep:1", "episode_note", {"kind": "finding", "text": "note from timed-out judge"})
                ledger.append("ep:1", "episode_scored", {
                    "stage": "model_selection", "status": "timeout", "score": -0.68, "digest": "d1",
                    "start": False, "auto": False, "n": 1, "rejudged": False,
                })
                ledger.append("ep:1", "episode_finished", {"status": "finished", "trajectory": {"dir": str(t1)}})

                ledger.append("ep:2", "episode_started", {
                    "task_id": "t0", "harness": {"digest": "h1"}, "model": "m", "minutes": 5, "tokens": 1000,
                })
                ledger.append("ep:2", "episode_evaluated", {
                    "n": 1, "digest": "d2", "local": {"status": "ok", "score": 0.35},
                })
                ledger.append("ep:2", "episode_scored", {
                    "stage": "model_selection", "status": "ok", "score": 0.30, "digest": "d2",
                    "start": False, "auto": False, "auto_ratchet": True, "n": 1,
                })
                ledger.append("ep:2", "episode_finished", {"status": "finished", "trajectory": {"dir": str(t2)}})

            manifest = export_training(ledger_path, out_dir, min_score=0.0, include_failed=False)
            self.assertEqual(manifest["counts"]["sft"], 1)
            sft_text = (out_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines()
            sft_rows = [json.loads(line) for line in sft_text]
            self.assertEqual(sft_rows[0]["meta"]["session"], "ep:2")
            self.assertTrue(sft_rows[0]["meta"]["auto_ratchet"])
            self.assertEqual(sft_rows[0]["meta"]["scored_evaluation"], 1)
            self.assertEqual(sft_rows[0]["messages"][0]["content"], "solve main")

            notes_text = (out_dir / "notes.jsonl").read_text(encoding="utf-8").splitlines()
            notes_rows = [json.loads(line) for line in notes_text]
            self.assertEqual(len(notes_rows), 1)
            self.assertIsNone(notes_rows[0]["score"])


class RuntimeDomainAndEcotkAuditTests(unittest.TestCase):
    def test_ecotk_models_features_and_backtest_fixes(self):
        # Load models.py directly by file path (never import ecogym.harness.seed.* which shadows harness.seed())
        models = _load_module_file("_ecotk_models_test", TEMPLATE_DIR / "ecotk" / "models.py")
        Ridge = models.Ridge

        ridge = Ridge(alpha=1.0).fit(np.array([1.0, 2.0, np.nan, 4.0]), np.array([2.0, 4.0, 6.0, 8.0]))
        pred = ridge.predict(np.array([3.0, np.nan]))
        self.assertTrue(np.isfinite(pred).all())
        ridge2 = Ridge(alpha=1.0).fit(np.array([[1.0, 1.0], [2.0, 1.0 + 1e-16]]), np.array([1.0, 2.0]))
        self.assertTrue(np.isfinite(ridge2.predict(np.array([[3.0, 1.0]]))).all())
        self.assertEqual(float(ridge2.coef[1]), 0.0)

        # Verify pandas-backed features.py and backtest.py inside the agent runtime Python when available
        py = runtime_python()
        if not py.is_file():
            return
        script = f"""
import sys
sys.path.insert(0, {str(TEMPLATE_DIR)!r})
import numpy as np
import pandas as pd
from ecotk.features import time_of_day
from ecotk.backtest import rolling

idx = pd.date_range("2026-01-01", periods=168, freq="1h")
tod = time_of_day(idx, period_hours=168.0)
s = tod["tod_sin"].to_numpy()
assert float(np.std(s)) > 0.5, float(np.std(s))
assert abs(float(s[0]) - float(s[24])) > 0.1

df = pd.DataFrame({{"y": np.sin(np.arange(360) / 6.0)}}, index=pd.date_range("2026-01-01", periods=360, freq="1h"))
spec = {{
    "targets": ["y"], "horizons": [1], "season_steps": 24, "step": "1h",
    "local_fit_end": df.index[220].isoformat(),
    "baselines": {{"y@1": "persistence"}},
    "valid_ranges": {{"y": [-10.0, 10.0]}},
    "target_weights": {{"y": 1.0}},
}}
class EchoPred:
    seen_max = -1
    def __init__(self, s): self.s = s
    def fit(self, history): EchoPred.seen_max = max(EchoPred.seen_max, len(history))
    def forecast(self, history): return {{"y@1": float(history["y"].iloc[-1])}}

res = rolling(EchoPred, spec, df, count=3, days=2.0, fit_only=True)
assert res["windows"], res
assert EchoPred.seen_max <= 220, EchoPred.seen_max
print("ecotk-ok")
"""
        done = subprocess.run([str(py), "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "ecotk-ok")

    def test_partitions_embargo_zero_has_no_overlap(self):
        bench = synthetic_bench()
        task0 = replace(bench.task, protocol=replace(bench.task.protocol, embargo=0))
        parts = four_stage(bench.frame, task0, bench.task.episodes)
        ep = bench.task.episodes[0]
        fit_end = parts.intervals["calibration_fit"][ep][1]
        uq_start, uq_end = parts.intervals["calibration_uq"][ep]
        sel_start = parts.intervals["model_selection"][ep][0]
        self.assertGreaterEqual(uq_start, fit_end)
        self.assertGreaterEqual(sel_start, uq_end)

    def test_arena_random_proposer_empty_and_chunk_blocks_guard(self):
        ctx = SimpleNamespace(
            seed=0, generation=0, max_step=0.15, max_changes=2,
            incumbent=SimpleNamespace(digest="inc0"),
        )
        with patch("ecogym.arena.proposers.axes", return_value=[]):
            self.assertEqual(RandomProposer().propose(ctx, 2), [])
        with self.assertRaises(ValueError):
            RunConfig(chunk_blocks=0)

    def test_workspace_sanitizes_nonfinite_and_warns_cumulative_columns(self):
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            bad_report = {
                "status": "ok",
                "score": float("nan"),
                "interval": [float("-inf"), 0.2],
                "coverage": float("nan"),
                "fit_seconds": float("inf"),
                "seconds": 1.2,
                "cells": [{"cell": "y@1", "skill": 0.1, "rmse": float("inf"), "baseline_rmse": 1.0, "n": 10}],
            }
            export_visible(bench, data_dir, start_report=bad_report)
            parsed = json.loads((data_dir / "start_eval.json").read_text(encoding="utf-8"))
            self.assertIsNone(parsed["score"])
            self.assertEqual(parsed["interval"], [])
            self.assertIsNone(parsed["cells"]["y@1"]["rmse"])

            cols = list(bench.frame.columns)
            vals = [bench.frame.columns[c][:10] for c in cols]
            cum_spec = SimpleNamespace(role="weather", label="cum", unit="J")
            fake_bench = SimpleNamespace(
                task=bench.task,
                frame=SimpleNamespace(step=bench.frame.step, specs={**bench.frame.specs, "cumulative_par": cum_spec}),
            )
            text = data_profile(
                fake_bench, {"local_check": ["a", "b"]}, [*cols, "cumulative_par"],
                [*vals, np.arange(10, dtype=float)],
            )
            self.assertIn("累计量漂移警示", text)
            self.assertIn("`cumulative_par`", text)

    def test_greenhouse_expert_and_exogenous_and_tools_guards(self):
        bench = synthetic_bench()
        with self.assertRaises(SolverError):
            validate_mechanisms({"y": [{"op": "exchange", "col": "x", "reference": float("nan")}]}, bench.task)
        with self.assertRaises(SolverError):
            validate_mechanisms({"y": [{"op": "trend"}, {"op": "trend"}]}, bench.task)

        origins = bench.stage("calibration_fit").origins
        fake_ctx = SimpleNamespace(
            task=SimpleNamespace(min_coverage=0.0),
            exogenous=lambda o, col, k: np.full(o.size, np.nan),
        )
        with self.assertRaises(SolverError):
            ExogenousReads.fit(origins, np.arange(origins.size), fake_ctx, ["x"])

        tools = ResearchTools(
            bench, bench.genome({"solver": "recipe_ridge@1", "params": {}}),
            np.array([0, 1]), max_step=0.15, max_changes=2,
        )
        bench.frame.columns["secret_outcome"] = np.zeros(len(bench.frame.time))
        bench.frame.specs["secret_outcome"] = SimpleNamespace(role="outcome", label="yield", unit="kg")
        try:
            err = tools.call("column_profile", {"column": "secret_outcome", "stage": "calibration_fit"})
            self.assertIn("error", err)
        finally:
            bench.frame.columns.pop("secret_outcome", None)
            bench.frame.specs.pop("secret_outcome", None)

    def test_mcp_rejects_non_dict_and_expert_hides_holdout_on_none_tasks(self):
        server = McpServer([Tool("ping_t", "p", {}, lambda: "ok")], token="tok")
        res = server.dispatch(123)
        self.assertEqual(res["error"]["code"], -32600)
        res2 = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": [1, 2]})
        self.assertEqual(res2["error"]["code"], -32602)

        with tempfile.TemporaryDirectory() as tmp, Ledger(Path(tmp) / "l.sqlite3") as ledger:
            ledger.append("ep:h", "episode_started", {
                "task_id": "t_holdout", "context": {"role": "holdout"},
            })
            q = ledger.append("ep:h", "expert_question", {"question": "holdout q?"})
            expert.answer(ledger, f"ep:h#{q.seq}", "holdout secret answer")
            self.assertEqual(expert.guidance(ledger, None), [])


class EvolutionCoreAuditTests(unittest.TestCase):
    def test_pareto_scopes_to_parent_and_blocks_cross_parent_crossover(self):
        by_label = {
            "g1a": {"status": "not_adopted", "parent": "seed_v0", "decision": {
                "delta": 0.12, "tasks": [{"delta": 0.12}], "horizons": {"1": 0.15, "24": 0.09},
            }},
            "g2a": {"status": "not_adopted", "parent": "strong_v1", "decision": {
                "delta": 0.01, "tasks": [{"delta": 0.01}], "horizons": {"1": 0.02, "24": 0.00},
            }},
            "g2b": {"status": "not_adopted", "parent": "strong_v1", "decision": {
                "delta": 0.01, "tasks": [{"delta": 0.01}], "horizons": {"1": 0.00, "24": 0.02},
            }},
        }
        digests = {"g1a": "d1", "g2a": "d2", "g2b": "d3"}
        scoped = extract_points(by_label, digests, parent="strong_v1")
        self.assertEqual({pt.label for pt in scoped}, {"g2a", "g2b"})
        all_pts = extract_points(by_label, digests)
        for pair in crossover_pairs(all_pts):
            self.assertNotIn("g1a", (pair["a"], pair["b"]))
        rendered = render_pareto_section(by_label, digests, parent="strong_v1")
        self.assertNotIn("g1a", rendered)
        self.assertIn("g2a", rendered)

    def test_latest_version_handles_ancestry_depth_above_five(self):
        with tempfile.TemporaryDirectory() as tmp, Ledger(Path(tmp) / "l.sqlite3") as ledger:
            prev = "seed"
            for idx in range(1, 8):
                nxt = f"d{idx}"
                run = f"evo:r{idx}"
                ledger.append(run, "evolve_started", {
                    "seed": {"digest": prev, "name": "seed"},
                    "config": {"method_research": "autonomous", "generations": 1},
                    "suite": {"id": "s", "train": ["t0"], "digest": "sd"},
                })
                ledger.append(run, "round_started", {"generation": 1, "incumbent": prev})
                ledger.append(run, "candidate_proposed", {"generation": 1, "name": "a", "digest": nxt})
                ledger.append(run, "harness_adopted", {"generation": 1, "name": "a", "digest": nxt})
                ledger.append(run, "round_finished", {"generation": 1, "incumbent": nxt, "adopted": "a"})
                prev = nxt
            full = ancestry(ledger, "d7", limit=None)
            self.assertEqual(len(full), 7)
            with patch("ecogym.evolution.loop.resolve", side_effect=lambda ref: SimpleNamespace(digest=ref)):
                found = latest_version(ledger, ["t0"], method_research="autonomous")
            self.assertIsNotNone(found)
            self.assertEqual(found[0].digest, "d7")
            self.assertEqual(found[1], "evo:r7")

    def test_fold_preserves_complete_verification_resets_relay_and_counts_relay_episodes(self):
        with tempfile.TemporaryDirectory() as tmp, Ledger(Path(tmp) / "l.sqlite3") as ledger:
            ledger.append("evo:1", "evolve_started", {
                "seed": {"digest": "s0", "name": "seed"},
                "config": {"generations": 1},
                "suite": {"id": "s", "train": ["t0"], "digest": "sd"},
            })
            ledger.append("evo:1", "round_started", {"generation": 1, "incumbent": "s0"})
            ledger.append("evo:1", "relay_stage_planned", {
                "generation": 1, "stage": 1, "total_stages": 2, "plan_id": "p1", "measurement": "m1",
                "tasks": ["t0"], "candidates": [{"name": "r1a"}],
            })
            ledger.append("evo:1", "relay_stage_finished", {
                "generation": 1, "stage": 1, "total_stages": 2, "plan_id": "p1",
                "episodes": [{"episode": "ep:r1", "tokens": 100}], "ranking": [{"name": "r1a"}],
                "leader": {"name": "r1a", "advanced": True},
            })
            ledger.append("evo:1", "relay_stage_planned", {
                "generation": 1, "stage": 1, "total_stages": 2, "plan_id": "p2", "measurement": "m2",
                "tasks": ["t0"], "candidates": [{"name": "r1b"}],
            })
            view_mid = fold(ledger.events("evo:1"))
            self.assertEqual(view_mid["rounds"][0]["relay_stages"][0]["episodes"], [])
            self.assertEqual(view_mid["rounds"][0]["relay_stages"][0]["ranking"], [])
            self.assertIsNone(view_mid["rounds"][0]["relay_stages"][0]["leader"])

            ledger.append("evo:1", "relay_stage_finished", {
                "generation": 1, "stage": 1, "total_stages": 2, "plan_id": "p2",
                "episodes": [{"episode": "ep:r2", "tokens": 250}], "ranking": [], "leader": None,
            })
            ledger.append("evo:1", "round_finished", {
                "generation": 1, "incumbent": "s0", "adopted": None, "outcome": "relay_no_viable_candidate",
            })
            ledger.append("evo:1", "evolve_finished", {"seed": "s0", "final": "s0", "adoptions": 0})
            ledger.append("evo:1", "sealed_verified", {
                "stage": "validation", "complete": True, "means": {"seed": 0.2},
            })
            ledger.append("evo:1", "sealed_verified", {"stage": "validation", "complete": False, "means": {}})
            view = fold(ledger.events("evo:1"))
            self.assertTrue(view["verification"]["sealed"]["validation"]["complete"])
            self.assertEqual(evo_summary(view)["episodes"], 1)
            self.assertEqual(result_of(view)["episodes"], 1)

    def test_verify_unchecked_settles_permanent_no_program_and_evolve_config_guards(self):
        view = {
            "adoptions": [{"generation": 1}],
            "adoption_checks": [{"generation": 1, "complete": False, "missing": [{"reason": "no_program"}]}],
        }
        self.assertEqual(unchecked(view), [])
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s", minutes=float("nan"))
        with self.assertRaises(ValueError):
            EvolveConfig(suite="s", generations=True)  # type: ignore[arg-type]

    def test_evidence_handles_auto_ratchet_and_relay_candidates(self):
        round_ = {
            "generation": 1,
            "incumbent": "inc000000000",
            "finished": True,
            "candidates": [],
            "notes": [],
            "episodes": [{
                "episode": "ep:1", "role": "incumbent", "task": "t0", "replicate": 0,
                "status": "finished", "score": 0.30, "score_status": "ok",
            }],
            "relay_stages": [{
                "stage": 1,
                "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "abcdef123456", "summary": "try lstm"}],
                "ranking": [{"name": "r1a", "delta": -0.02, "mean": 0.18}],
            }],
        }
        attribution = {
            "expected_episodes": 1,
            "arms": {"incumbent": {"harness": "inc000000000", "tasks": {
                "t0": {"template": {"status": "ok", "score": 0.20}, "episode_over_template": 0.10,
                       "episode_count": 1, "scored_start_count": 0},
            }}},
        }
        records = {
            "ep:1": {
                "start": {"local": {"score": 0.20}},
                "submissions": [],
                "evaluations": [{"n": 2, "local": {"score": 0.28}, "local_selection": {"delta": 0.08}}],
                "scored": {"score": 0.30, "status": "ok", "start": False, "auto": False, "auto_ratchet": True, "n": 2},
            },
        }
        rows = _attribution_rows(attribution, round_, records, {})
        self.assertTrue(any("自动保底" in line and "+0.0800" in line for line in rows))

        arch_md = archive({"rounds": [round_]})
        self.assertIn("接力初筛未晋级候选", arch_md)
        self.assertIn("g1r1a", arch_md)

        ov = overview(
            {
                "incumbent": "inc000000000",
                "rounds": [
                    {"generation": 0, "finished": True, "episodes": [], "candidates": [],
                     "template_attribution": {"status": "complete", "matched_arm_tasks": 1, "expected_arm_tasks": 1,
                                              "arms": {}, "comparisons": {}}},
                    {"generation": 1, "finished": True, "episodes": [], "candidates": [],
                     "template_attribution": {"status": "unavailable", "matched_arm_tasks": 0, "expected_arm_tasks": 1,
                                              "arms": {}, "comparisons": {}}},
                ],
            },
            {}, ["t0"], {},
        )
        self.assertIn("第 0 代的起始模板与提交表现", ov)


class KernelAndHarnessAuditTests(unittest.TestCase):
    def test_canonical_handles_0d_ndarray_and_negative_zero(self):
        self.assertEqual(canonical_json(np.array(3.5)), "3.5")
        self.assertEqual(canonical_json(-0.0), "0.0")

    def test_copy_regular_tree_skips_hidden_dirs_and_enforces_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            src.mkdir()
            outside = Path(tmp) / "outside"
            outside.mkdir()
            (src / "ok.py").write_bytes(b"print(1)\n")
            os.symlink(outside, src / ".hidden_dir")
            digest = copy_regular_tree(src, dst, max_files=5, max_bytes=100, hash_header=b"h\n")
            self.assertTrue(digest)
            self.assertTrue((dst / "ok.py").is_file())
            with self.assertRaises(CopyError):
                copy_regular_tree(src, Path(tmp) / "dst2", max_files=5, max_bytes=3)

    def test_ledger_verify_detects_corrupt_json_body(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "l.sqlite3"
            with Ledger(path) as ledger:
                ledger.append("r1", "ev", {"a": 1})
                self.assertEqual(ledger.verify(), 1)
                ledger._db.execute("UPDATE events SET body = '{broken' WHERE seq = 1")
                with self.assertRaises(LedgerError):
                    ledger.verify()

    def test_harness_install_creates_work_dir_and_pyproject_includes_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep_root = Path(tmp) / "ep"
            h = seed()
            h.install(ep_root)
            self.assertTrue((ep_root / "work" / "AGENTS.md").is_file())
            self.assertTrue((ep_root / "work" / "submission" / "predictor.py").is_file())
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        pkg_data = data["tool"]["setuptools"]["package-data"]["ecogym.harness"]
        self.assertIn("seed/hooks/*", pkg_data)


class ServiceAndReportAuditTests(unittest.TestCase):
    def test_service_security_validation_and_report_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = Service(Path(tmp) / "l.sqlite3")
            with self.assertRaises(ApiError) as ctx:
                service.harness("/etc")
            self.assertEqual(ctx.exception.status, 400)
            with self.assertRaises(ApiError) as ctx2:
                service.harness_diff("seed", "../secret")
            self.assertEqual(ctx2.exception.status, 400)
            with self.assertRaises(ApiError) as ctx3:
                service.start_export({"min_score": float("nan")})
            self.assertEqual(ctx3.exception.status, 400)

            calls = [0]

            def flaky_check(ref):
                from ecogym.episodes.providers import ModelError

                calls[0] += 1
                if calls[0] == 1:
                    raise ModelError("temporary failure")
                return ref

            with (
                patch("ecogym.episodes.providers.check", side_effect=flaky_check),
                patch("ecogym.episodes.providers.probe", side_effect=["test request failed: URLError", "ok"]),
            ):
                first = service.model_check({"model": "deepseek-v4-pro"})
                second = service.model_check({"model": "deepseek-v4-pro"})
                third = service.model_check({"model": "deepseek-v4-pro"})
                fourth = service.model_check({"model": "deepseek-v4-pro"})
            self.assertFalse(first["ok"])
            self.assertTrue(second["ok"])
            self.assertIn("failed", second["note"])
            self.assertTrue(third["ok"])
            self.assertEqual(third["note"], "ok")
            self.assertEqual(fourth["note"], "ok")
            self.assertEqual(calls[0], 3)

            server = make_server(service, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/routes", headers={"Host": "evil.example.com"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 401)
                conn.close()

                conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn2.putrequest("POST", "/api/exports")
                conn2.putheader("Host", f"127.0.0.1:{port}")
                conn2.putheader("X-Ecogym", "1")
                conn2.putheader("Content-Length", "-5")
                conn2.endheaders()
                resp2 = conn2.getresponse()
                resp2.read()
                self.assertEqual(resp2.status, 400)
                conn2.close()
            finally:
                server.shutdown()
                server.server_close()
                service.close()

            html_out = render_run({"run_id": "run:fail1", "status": "failed", "error": "boom <err>", "generations": []})
            self.assertIn("boom &lt;err&gt;", html_out)


class DeliverableAuditPassTests(unittest.TestCase):
    def test_select_local_finalists_prefer_template_only_overrides_beam_branch_diversity(self):
        from ecogym.evolution.relay import _local_smoke_stats, select_local_finalists

        def _cand(name: str, *, branch: int, tpl_only: bool, deltas: list[float]) -> dict:
            smoke = {
                "tasks": {
                    f"t{i}": {"status": "ok", "score": 0.5 + d, "incumbent_score": 0.5}
                    for i, d in enumerate(deltas)
                }
            }
            stats = _local_smoke_stats(smoke)
            self.assertIsNotNone(stats)
            return {
                "name": name,
                "beam_branch": branch,
                "template_only": tpl_only,
                "smoke": smoke,
            }

        # Branch 1 has two non-degraded template_only candidates; Branch 2 has a slightly stronger non-template_only
        # candidate within MATERIAL_FULL_HARNESS_OVERRIDE_MARGIN (0.015). With prefer_template_only=True, fast-track
        # preference keeps [b1_weak, b1_strong] and prunes b2a.
        cands = [
            _cand("b1_weak", branch=1, tpl_only=True, deltas=[0.01, 0.01, 0.01, 0.01]),
            _cand("b1_strong", branch=1, tpl_only=True, deltas=[0.02, 0.02, 0.02, 0.02]),
            _cand("b2a", branch=2, tpl_only=False, deltas=[0.03, 0.03, 0.03, 0.03]),
        ]
        kept, pruned = select_local_finalists(cands, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept], ["b1_weak", "b1_strong"])
        self.assertEqual([c["name"] for c, _ in pruned], ["b2a"])

        # V31 Pillar 2: when full-harness b2a is MATERIALLY stronger (> best_ft + 0.015), it MUST NOT be evicted
        # by a weaker fast-track candidate!
        cands_material = [
            _cand("b1_weak", branch=1, tpl_only=True, deltas=[0.01, 0.01, 0.01, 0.01]),
            _cand("b1_strong", branch=1, tpl_only=True, deltas=[0.02, 0.02, 0.02, 0.02]),
            _cand("b2a", branch=2, tpl_only=False, deltas=[0.05, 0.05, 0.05, 0.05]),
        ]
        kept_mat, pruned_mat = select_local_finalists(cands_material, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept_mat], ["b1_strong", "b2a"])
        self.assertEqual([c["name"] for c, _ in pruned_mat], ["b1_weak"])

        # When BOTH branches have non-degraded template_only candidates (and b2_nontpl is within <= 0.015 of b1_high),
        # 1-per-branch beam diversity picks the highest-ranked template_only candidate in each branch (NOT index 0).
        cands_both = [
            _cand("b1_low", branch=1, tpl_only=True, deltas=[0.01, 0.01, 0.01, 0.01]),
            _cand("b1_high", branch=1, tpl_only=True, deltas=[0.03, 0.03, 0.03, 0.03]),
            _cand("b2_nontpl", branch=2, tpl_only=False, deltas=[0.04, 0.04, 0.04, 0.04]),
            _cand("b2_tpl", branch=2, tpl_only=True, deltas=[0.005, 0.005, 0.005, 0.005]),
        ]
        kept_both, _ = select_local_finalists(cands_both, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept_both], ["b1_high", "b2_tpl"])

        # A locally degraded template_only candidate is pruned rather than prioritized for fast-track.
        cands_deg = [
            _cand("b1_deg", branch=1, tpl_only=True, deltas=[-0.02, -0.02, -0.02, -0.02]),
            _cand("b1_ok", branch=1, tpl_only=False, deltas=[0.01, 0.01, 0.01, 0.01]),
            _cand("b2_ok", branch=2, tpl_only=False, deltas=[0.02, 0.02, 0.02, 0.02]),
        ]
        kept_deg, pruned_deg = select_local_finalists(cands_deg, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept_deg], ["b1_ok", "b2_ok"])
        self.assertEqual([c["name"] for c, _ in pruned_deg], ["b1_deg"])

        # When NO candidate is template_only non-degraded, branch diversity falls back across all survivors.
        cands_none = [
            _cand("b1_low", branch=1, tpl_only=False, deltas=[0.02, 0.02, 0.02, 0.02]),
            _cand("b1_high", branch=1, tpl_only=False, deltas=[0.03, 0.03, 0.03, 0.03]),
            _cand("b2a", branch=2, tpl_only=False, deltas=[0.01, 0.01, 0.01, 0.01]),
        ]
        kept_none, _ = select_local_finalists(cands_none, limit=2, total_tasks=4, prefer_template_only=True)
        self.assertEqual([c["name"] for c in kept_none], ["b1_high", "b2a"])

    def test_children_counts_excludes_local_pruned_and_budget_capped(self):
        from ecogym.evolution.evolver import _children_counts

        view = {
            "rounds": [{
                "generation": 1,
                "finished": True,
                "candidates": [
                    {"name": "a", "parent": "inc", "digest": "d1", "status": "adopted", "decision": {"adopted": True}},
                    {"name": "b", "parent": "inc", "digest": "d2", "status": "local_pruned", "decision": None},
                    {"name": "c", "parent": "inc", "digest": "d3", "status": "budget_capped", "decision": None},
                    {"name": "d", "parent": "inc", "digest": "d4", "status": "invalid", "decision": None},
                    {"name": "e", "parent": "inc", "digest": "d5", "status": "duplicate", "decision": None},
                    {"name": "f", "parent": "inc", "digest": "d6", "status": "rejected", "decision": None},
                    {"name": "g", "parent": "inc", "digest": "d7", "status": "unchanged", "decision": None},
                ],
            }],
        }
        self.assertEqual(_children_counts(view), {"inc": 1})

    def test_client_js_round_actual_k_excludes_local_pruned_and_budget_capped(self):
        from .test_evolution_visualization import _run_client_vm

        # Under one-sided signed_rank at 95%: N=7 has k=2 -> c=2 (no cliff) and k=4 -> c=0 (bonferroni_cliff);
        # also verify N=8 k=2 -> c=3 (no cliff).
        tasks = [f"t{i}" for i in range(7)]
        near_miss_tasks = [{"task": tid, "delta": -0.002 if i == 0 else 0.015} for i, tid in enumerate(tasks)]
        view_pruned = {
            "run_id": "evo:pruned",
            "status": "finished",
            "config": {"candidates": 4, "relay_stages": 1},
            "gates": {"test": "signed_rank", "confidence": 0.95, "min_delta": 0.005},
            "suite": {"id": "s1", "train": tasks},
            "seed": {"digest": "seed"},
            "incumbent": "seed",
            "rounds": [{
                "generation": 1,
                "finished": True,
                "incumbent": "seed",
                "plan": {"candidates": ["a", "b"]},
                "episodes": [],
                "candidates": [
                    {"name": "a", "digest": "da", "status": "not_adopted",
                     "decision": {
                         "delta": 0.012, "before": 0.2, "after": 0.212, "adopted": False,
                         "reason": "interval_crosses_zero",
                         "interval": [-0.002, 0.025], "basis": "tasks_signed_rank",
                         "tasks": near_miss_tasks,
                     }},
                    {"name": "b", "digest": "db", "status": "not_adopted",
                     "decision": {"delta": -0.01, "before": 0.2, "after": 0.19, "adopted": False, "tasks": []}},
                    {"name": "c", "digest": "dc", "status": "local_pruned", "decision": None},
                    {"name": "d", "digest": "dd", "status": "budget_capped", "decision": None},
                    {"name": "e", "digest": "de", "status": "invalid", "decision": None},
                ],
            }],
        }
        view_failed = {
            **view_pruned,
            "rounds": [{
                **view_pruned["rounds"][0],
                "candidates": [
                    *view_pruned["rounds"][0]["candidates"][:2],
                    {"name": "c", "digest": "dc", "status": "failed", "decision": None},
                    {"name": "d", "digest": "dd", "status": "failed", "decision": None},
                ],
            }],
        }
        view_n8 = {**view_pruned, "suite": {"id": "s8", "train": [f"t{i}" for i in range(8)]}}
        res = _run_client_vm(
            """
            const aPruned = exp.evolutionAnalytics(payload.viewPruned, null);
            const aFailed = exp.evolutionAnalytics(payload.viewFailed, null);
            const aN8 = exp.evolutionAnalytics(payload.viewN8, null);
            return {
              prunedK: aPruned.effectiveK,
              prunedCrit: aPruned.srCritical,
              prunedCliff: aPruned.diagnostics.some((d) => d.kind === "bonferroni_cliff"),
              failedK: aFailed.effectiveK,
              failedCliff: aFailed.diagnostics.some((d) => d.kind === "bonferroni_cliff"),
              n8Crit: aN8.srCritical,
            };
            """,
            {"viewPruned": view_pruned, "viewFailed": view_failed, "viewN8": view_n8},
        )
        self.assertEqual(res["prunedK"], 2)
        self.assertEqual(res["prunedCrit"], 2)
        self.assertFalse(res["prunedCliff"])
        self.assertEqual(res["failedK"], 4)
        self.assertTrue(res["failedCliff"])
        self.assertEqual(res["n8Crit"], 3)

    def test_reusable_incumbent_episodes_sorts_before_winners_curse_check(self):
        from ecogym.evolution.loop import Evolution

        evo = object.__new__(Evolution)
        evo.config = SimpleNamespace(repeats=1, reuse_incumbent=True)
        evo.tasks = [SimpleNamespace(id="t1")]
        evo._evaluation = lambda _entry: None
        snapshot = SimpleNamespace(guidance={"t1": None})
        incumbent = SimpleNamespace(digest="h-inc")

        # Out-of-order replicates: replicate=1 is deterministic incumbent, replicate=0 is stochastic adopting candidate.
        # Sorted [:repeats] selects replicate=0, which MUST trigger the Winner's Curse guard and refuse reuse.
        view_reject = {
            "rounds": [{
                "generation": 1,
                "finished": True,
                "plan": {"measurement": "m1"},
                "episodes": [
                    {"harness": "h-inc", "task": "t1", "episode": "ep1", "replicate": 1,
                     "status": "finished", "score_status": "ok", "score": 0.4, "predictions": "p1.npz",
                     "role": "incumbent", "scored_start": True, "guidance": None},
                    {"harness": "h-inc", "task": "t1", "episode": "ep0", "replicate": 0,
                     "status": "finished", "score_status": "ok", "score": 0.5, "predictions": "p0.npz",
                     "role": "candidate", "scored_start": False, "guidance": None},
                ],
            }],
        }
        self.assertIsNone(evo._reusable_incumbent_episodes(view_reject, incumbent, snapshot, "m1", 2))

        # Mirror order: replicate=0 is deterministic incumbent, replicate=1 is stochastic candidate.
        # Sorted [:repeats] selects replicate=0, so reuse succeeds and returns ep0.
        view_allow = {
            "rounds": [{
                "generation": 1,
                "finished": True,
                "plan": {"measurement": "m1"},
                "episodes": [
                    {"harness": "h-inc", "task": "t1", "episode": "ep1", "replicate": 1,
                     "status": "finished", "score_status": "ok", "score": 0.5, "predictions": "p1.npz",
                     "role": "candidate", "scored_start": False, "guidance": None},
                    {"harness": "h-inc", "task": "t1", "episode": "ep0", "replicate": 0,
                     "status": "finished", "score_status": "ok", "score": 0.4, "predictions": "p0.npz",
                     "role": "incumbent", "scored_start": True, "guidance": None},
                ],
            }],
        }
        reused = evo._reusable_incumbent_episodes(view_allow, incumbent, snapshot, "m1", 2)
        self.assertIsNotNone(reused)
        entries, src_gen = reused
        self.assertEqual(src_gen, 1)
        self.assertEqual([e["episode"] for e in entries], ["ep0"])

    def test_promote_relay_finalists_rebinds_pair_and_standalone_warnings(self):
        from ecogym.evolution.loop import Evolution

        evo = object.__new__(Evolution)
        evo._relay_finalist_limit = lambda: 2
        logged: list[tuple[str, dict]] = []
        evo._log = lambda _run_id, kind, body: logged.append((kind, body))

        finalist = {
            "digest": "dig-a",
            "behavior": "beh-a",
            "local_name": "a",
            "relay_origin": {"label": "r1a", "name": "r1a", "stage": 1},
            "proposal": "# 候选 a\n\n内容\n",
            "warnings": [
                "候选 a 和 b 重叠度高；另请复核 候选 a 的修改",
                "另请复核 候选 a 的修改以及 候选 a：稳定性",
                "候选 a的模板改动较小",
            ],
            "template_only": True,
        }
        fake_harness = SimpleNamespace(digest="dig-a")
        with (
            patch("ecogym.evolution.loop.select_finalists", return_value=[finalist]),
            patch("ecogym.evolution.loop.resolve", return_value=fake_harness),
            patch("ecogym.evolution.loop.behavior_digest", return_value="beh-a"),
        ):
            promoted = evo._promote_relay_finalists("run1", 1, SimpleNamespace(digest="inc"), [])
        self.assertEqual(len(promoted), 1)
        warnings = logged[0][1]["warnings"]
        # V27 P2-6b: stale relay-stage sibling-overlap warning is stripped on single-finalist promotion,
        # while genuine non-overlap warnings are still cleanly rebound to the promoted finalist label.
        self.assertEqual(len(warnings), 2)
        self.assertEqual(
            warnings[0],
            "另请复核 候选 a（r1a） 的修改以及 候选 a（r1a）：稳定性",
        )
        self.assertEqual(warnings[1], "候选 a（r1a）的模板改动较小")

    def test_ledger_evolution_episode_events_chunks_over_sqlite_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chunk.sqlite3"
            with Ledger(path) as ledger:
                self.assertEqual(ledger.evolution_episode_events([], kinds=["episode_started"]), [])
                self.assertEqual(ledger.evolution_episode_events(["evo:0"], kinds=[]), [])
                run_ids = []
                for idx in range(520):
                    evo_id = f"evo:{idx}"
                    run_ids.append(evo_id)
                    ep_id = f"ep:{idx}"
                    ledger.append(ep_id, "episode_started", {"context": {"evolution": evo_id}})
                    ledger.append(ep_id, "episode_finished", {"score": idx / 1000.0})
                events = ledger.evolution_episode_events(
                    [*run_ids, run_ids[0]], kinds=["episode_started", "episode_finished", "episode_started"]
                )
                self.assertEqual(len(events), 1040)
                seqs = [ev.seq for ev in events]
                self.assertEqual(seqs, sorted(seqs))

    def test_service_finish_evolution_forwards_force_and_sse_unsubscribes(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = Service(Path(tmp) / "s.sqlite3")
            calls: list[tuple[str, bool]] = []

            def fake_finish(_path, run_id, *, force=False):
                calls.append((run_id, force))
                return {"incumbent": "seed", "generations": 1}

            with patch("ecogym.evolution.loop.finish_run", side_effect=fake_finish):
                service.finish_evolution("evo:1", {"force": True})
                service.finish_evolution("evo:2", {})
            self.assertEqual(calls, [("evo:1", True), ("evo:2", False)])

            server = make_server(service, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/events", headers={"Host": f"127.0.0.1:{port}"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                # Read the initial sync frame, wait for subscription, then close BOTH resp and conn sockets.
                line = resp.readline()
                self.assertIn(b"event:", line)
                for _ in range(40):
                    with service._broadcaster._cond:
                        if service._broadcaster._subscribers == 1:
                            break
                    threading.Event().wait(0.02)
                resp.close()
                conn.close()
                # Append ledger events so the server writes to the closed socket, hits BrokenPipe/Reset,
                # and closes the generator immediately via _send_sse's finally block.
                for idx in range(3):
                    with Ledger(service.ledger_path) as ledger:
                        ledger.append("ping", "note", {"i": idx})
                    for _ in range(30):
                        with service._broadcaster._cond:
                            if service._broadcaster._subscribers == 0:
                                break
                        threading.Event().wait(0.05)
                    with service._broadcaster._cond:
                        if service._broadcaster._subscribers == 0:
                            break
                with service._broadcaster._cond:
                    self.assertEqual(service._broadcaster._subscribers, 0)
            finally:
                server.shutdown()
                server.server_close()
                service.close()

    def test_service_verify_and_export_cleanup_thread_maps_and_keep_failed_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "svc.sqlite3"
            with Ledger(ledger_path) as ledger:
                ledger.append("evo:done", "evolve_started", {"seed": {"digest": "seed"}, "config": {}, "tasks": []})
                ledger.append("evo:done", "evolve_finished", {"incumbent": "seed"})
            service = Service(ledger_path)
            done_verify = threading.Event()
            try:
                with patch(
                    "ecogym.evolution.verify_holdout",
                    side_effect=lambda *_a, **_kw: done_verify.set(),
                ):
                    service.verify_evolution("evo:done", {"kind": "holdout"})
                    self.assertTrue(done_verify.wait(timeout=5))
                for _ in range(40):
                    with service._jobs:
                        if "evo:done" not in service._verifying:
                            break
                    threading.Event().wait(0.02)
                with service._jobs:
                    self.assertNotIn("evo:done", service._verifying)
                    self.assertNotIn("evo:done", service._cancels)

                ok_done = threading.Event()
                with patch("ecogym.episodes.export.export", side_effect=lambda *_a, **_kw: ok_done.set()):
                    res_ok = service.start_export({})
                    self.assertTrue(ok_done.wait(timeout=5))
                for _ in range(40):
                    with service._jobs:
                        if res_ok["id"] not in service._exporting:
                            break
                    threading.Event().wait(0.02)
                with service._jobs:
                    self.assertNotIn(res_ok["id"], service._exporting)

                fail_done = threading.Event()

                def boom(*_a, **_kw):
                    fail_done.set()
                    raise RuntimeError("disk full")

                with patch("ecogym.episodes.export.export", side_effect=boom):
                    res_fail = service.start_export({})
                    self.assertTrue(fail_done.wait(timeout=5))
                for _ in range(40):
                    with service._state_lock:
                        if res_fail["id"] in service._errors:
                            break
                    threading.Event().wait(0.02)
                listed = {item["id"]: item for item in service.exports()}
                self.assertIn(res_fail["id"], listed)
                self.assertIn("disk full", listed[res_fail["id"]].get("error", ""))
            finally:
                service.close()

    def test_manifest_includes_csv_and_gateway_wait_seconds_helper(self):
        manifest = (Path(__file__).resolve().parents[2] / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("*.csv", manifest)
        self.assertFalse(hasattr(Gateway, "has_active_calls"))

        gw = object.__new__(Gateway)
        gw._lock = threading.Lock()
        gw._outcomes = [(10.0, False), (20.0, True), (30.0, False)]  # [10,20] recovered + [30,until] ongoing
        gw._stalled_spans = [(15.0, 25.0)]  # overlaps [10,20] -> merged [10,25] = 15.0s
        gw._queued_spans = [(1.0, 4.0)]  # 3.0s
        gw.answered = 1
        gw.stall_compensation_cap = 20.0
        self.assertAlmostEqual(gw.stalled_seconds(until=35.0), 20.0, places=6)  # 15 + 5 ongoing
        self.assertAlmostEqual(gw.queued_seconds(until=35.0), 3.0, places=6)
        self.assertAlmostEqual(gw.lost_seconds(until=35.0), 23.0, places=6)
        self.assertAlmostEqual(gw.compensated_seconds(until=35.0, include_ongoing=True), 20.0, places=6)  # capped at 20
        self.assertAlmostEqual(gw.compensated_seconds(until=35.0, include_ongoing=False), 18.0, places=6)  # 15 + 3
        gw.answered = 0
        self.assertAlmostEqual(gw.compensated_seconds(until=35.0, include_ongoing=True), 18.0, places=6)

    def test_atlas_cross_target_comprehension_and_pick_exog_exclusion(self):
        # Static template AST selector parsing was retired in favor of data-driven DataAtlas audits;
        # verify _extract_template_selectors is absent and template_structure_warnings is a no-op.
        from ecogym.episodes.tools import template_structure_warnings
        from ecogym.evolution import atlas as atlas_mod

        self.assertFalse(hasattr(atlas_mod, "_extract_template_selectors"))
        with tempfile.TemporaryDirectory() as tmp:
            tpl_comp = Path(tmp) / "comp"
            tpl_comp.mkdir()
            (tpl_comp / "predictor.py").write_text(
                "class M:\n"
                "    def feat(self, t):\n"
                "        return [c for c in self.targets if c != t]\n",
                encoding="utf-8",
            )
            self.assertEqual(template_structure_warnings(tpl_comp, target_count=3), [])

    def test_single_sourced_mechanisms_hook_guard_secrets_and_beam_score_usable(self):
        from ecogym.evolution.beam import _incumbent_score_from_episodes
        from ecogym.evolution.evolver import MECHANISM_CLUSTERS, hook_problems
        from ecogym.evolution.experience import MECHANISM_TAXONOMY
        from ecogym.kernel.secrets import SecretMissing, resolve_secret

        # Hardcoded keyword regex mechanism taxonomy/clusters were retired in favor of objective
        # AST model families + changed_files + explicit YAML frontmatter mechanism_tags.
        self.assertEqual(MECHANISM_CLUSTERS, ())
        self.assertEqual(MECHANISM_TAXONOMY, ())

        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp) / "staging"
            (staging / "hooks").mkdir(parents=True)
            (staging / "hooks" / "rescue.md").write_text("无有效起始时，未提交记为 0。\n", encoding="utf-8")
            self.assertEqual(hook_problems(staging, None), [])
            (staging / "hooks" / "rescue.md").write_text("未提交记为 0。\n", encoding="utf-8")
            self.assertEqual(len(hook_problems(staging, None)), 1)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch("ecogym.kernel.secrets._lookup", return_value=None),
            patch("ecogym.kernel.secrets.time.sleep") as mock_sleep,
        ):
            os.environ.pop("ECOGYM_NONEXISTENT_AUDIT_KEY", None)
            with self.assertRaises(SecretMissing):
                resolve_secret("ECOGYM_NONEXISTENT_AUDIT_KEY")
            self.assertEqual(mock_sleep.call_count, 2)

        episodes = [
            {"harness": "inc", "task": "t1", "status": "finished", "score": 0.9, "score_status": "timeout"},
            {"harness": "inc", "task": "t1", "status": "finished", "score": 0.4, "score_status": "ok"},
            {"harness": "inc", "task": "t2", "status": "finished", "score": 0.6,
             "score_status": "timeout", "score_rejudged": True},
        ]
        self.assertAlmostEqual(_incumbent_score_from_episodes(episodes, "inc"), 0.5, places=6)

    def test_remap_branch_warnings_chinese_boundaries_and_branch1_sibling_rename(self):
        from ecogym.evolution.loop import Evolution, EvolveConfig
        from ecogym.harness import resolve

        remapped = Evolution._remap_branch_warnings(
            ["候选 a的改动与候选 b重叠", "候选 a 和 b重叠度高达 70%"],
            raw_name="a",
            assigned="c",
            branch_num=2,
            slot_map={"a": "c", "b": "d"},
        )
        self.assertEqual(
            remapped,
            ["候选 c（分支 2）的改动与候选 d（分支 2）重叠", "候选 c（分支 2） 和 d（分支 2）重叠度高达 70%"],
        )

        # Branch 1 starting from incumbent where candidate `a` keeps slot `a` but sibling `b` is rejected -> b1b:
        # `a`'s warning must still remap `b` -> `b1b（分支 1）` so it doesn't collide with Branch 2's slot `b`.
        seed = resolve("seed")
        logged: list[tuple[str, dict]] = []
        with tempfile.TemporaryDirectory() as tmp:
            suite = SimpleNamespace(
                id="s", digest="d", title="s",
                tasks=lambda kind="train": [SimpleNamespace(id="t1", dataset="g")] if kind == "train" else [],
                gates=SimpleNamespace(min_delta=0.005, confidence=0.95, test="t"),
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(EvolveConfig(suite="s", candidates=4, beam_width=2), Path(tmp) / "ledger.sqlite3")
            evo._log = lambda _rid, kind, body: logged.append((kind, body))  # type: ignore[method-assign]
            h_a = SimpleNamespace(digest="da", name="a", agent=seed.agent)
            outcome_b1 = {
                "candidates": [
                    {
                        "name": "a", "status": "proposed", "ok": True, "digest": "da", "harness": h_a,
                        "agent": {"model": seed.agent.model, "reasoning_effort": seed.agent.reasoning_effort},
                        "changes": [{"path": "template/predictor.py", "patch": "+x"}],
                        "warnings": ["候选 a 和 b重叠度高达 60%"],
                        "problems": [], "proposal": "# 候选 a\nbody\n",
                    },
                    {
                        "name": "b", "status": "invalid", "ok": False, "digest": "db", "harness": None,
                        "changes": [], "warnings": [], "problems": ["broken"], "proposal": "",
                    },
                ],
                "session": {"status": "finished", "final_text": ""},
            }
            with patch("ecogym.evolution.loop.behavior_digest", return_value="beh_a"):
                evo._collect_beam_candidates(
                    "evo:1", 1, seed, [(0, {"label": "seed"}, seed, outcome_b1)], set(),
                    budget=4, chosen_model="m",
                )
            proposed = [body for kind, body in logged if kind == "candidate_proposed"]
            self.assertEqual(len(proposed), 1)
            self.assertEqual(proposed[0]["warnings"], ["候选 a 和 b1b（分支 1）重叠度高达 60%"])

    def test_relay_template_keep_rate_ignores_prose_only_stage(self):
        from ecogym.evolution.loop import _relay_template_keep_rate

        prose_only_stage = [{
            "stage": 1,
            "candidates": [{"name": "r1a", "template_only": False, "changes": [{"path": "instructions.md"}]}],
            "episodes": [
                {"role": "candidate", "candidate": "r1a", "task": f"t{i}", "status": "finished",
                 "predictions": f"/tmp/p{i}.npz", "score": 0.2, "score_status": "ok", "scored_start": True}
                for i in range(8)
            ],
        }]
        self.assertEqual(_relay_template_keep_rate(prose_only_stage), 0.0)

    def test_evolver_tools_clears_stale_checks_on_harness_error(self):
        from ecogym.episodes.judge import Limits
        from ecogym.evolution.evolver import EvolverTools
        from ecogym.harness import fork, resolve

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = resolve("seed")
            work = root / "workspace"
            (work / "candidates" / "a").mkdir(parents=True)
            fork(seed, work / "candidates" / "a")
            (work / "proposals").mkdir(parents=True)
            tools = EvolverTools(
                root=root, incumbent=seed, names=("a",), tag="g1", smoke=None, runtime=None,
                limits=Limits(), forbidden=(), deadline=1e18, usage=dict, event=lambda *a: None,
                generation=1,
            )
            tools.checks["a"] = {"name": "a", "ok": True, "status": "proposed"}
            (work / "candidates" / "a" / "harness.toml").write_text("not = [valid toml", encoding="utf-8")
            res = tools.check_candidate("a")
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "invalid")
            self.assertFalse(tools.checks["a"]["ok"])
            self.assertEqual(tools.checks["a"]["status"], "invalid")

    def test_gateway_on_call_error_and_negative_chunk_and_mcp_shared_reader(self):
        import io
        import urllib.request
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from ecogym.episodes import mcp
        from ecogym.episodes.gateway import _BodyTooLargeError, _read_request_body

        # Negative chunk size is a malformed body (ValueError -> 400), NOT _BodyTooLargeError (413).
        with self.assertRaises(ValueError) as ctx:
            _read_request_body(io.BytesIO(b"-1\r\n"), {"Transfer-Encoding": "chunked"}, 100)
        self.assertNotIsInstance(ctx.exception, _BodyTooLargeError)
        # mcp.py shares the single canonical _read_request_body & _BodyTooLargeError from gateway.py.
        self.assertIs(mcp._read_request_body, _read_request_body)
        self.assertIs(mcp._BodyTooLargeError, _BodyTooLargeError)

        class _Upstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                close_hdr = self.headers.get("X-Test-Close") == "1"
                payload = b'{"choices":[{"message":{"content":"ok"}}],"usage":{"total_tokens":3}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                if close_hdr:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(payload)

        srv = HTTPServer(("127.0.0.1", 0), _Upstream)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    upstream=f"http://127.0.0.1:{srv.server_port}",
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "calls.jsonl",
                ).start()
                try:
                    # 1) Single-packet Connection: close response must not EBADF on active_sock.settimeout().
                    req_close = urllib.request.Request(
                        f"{gw.base_url}/chat/completions",
                        data=b"{}",
                        headers={"Authorization": "Bearer tok", "Content-Type": "application/json",
                                 "X-Test-Close": "1"},
                    )
                    with urllib.request.urlopen(req_close, timeout=5) as resp:
                        self.assertIn(b'"content":"ok"', resp.read())
                    self.assertEqual(gw.answered, 1)
                    self.assertEqual(gw.failed, 0)

                    # 2) Observer exception in on_call must not abort before flushing terminating 0\r\n\r\n chunk.
                    gw.on_call = lambda _rec: (_ for _ in ()).throw(RuntimeError("observer boom"))
                    req_ka = urllib.request.Request(
                        f"{gw.base_url}/chat/completions",
                        data=b"{}",
                        headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req_ka, timeout=5) as resp:
                        self.assertIn(b'"content":"ok"', resp.read())
                    self.assertEqual(gw.answered, 2)
                    self.assertEqual(gw.failed, 0)
                finally:
                    gw.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_gateway_concurrent_midstream_disconnect_and_close_race(self):
        import http.client
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        first_chunk_sent = threading.Event()
        release_upstream = threading.Event()

        class _SlowStreamUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk = b'data: {"choices":[{"delta":{"content":"part1"}}]}\n\n'
                try:
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                    first_chunk_sent.set()
                    release_upstream.wait(timeout=3.0)
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowStreamUpstream)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "calls.jsonl"
                gw = Gateway(
                    upstream=f"http://127.0.0.1:{srv.server_port}",
                    key="k",
                    token="tok",
                    log_path=log_path,
                ).start()
                try:
                    host_port = gw.base_url.removeprefix("http://").split("/", 1)[0]
                    host, port_s = host_port.split(":")
                    conn = http.client.HTTPConnection(host, int(port_s), timeout=5)
                    conn.request(
                        "POST",
                        f"{gw.base_url.removeprefix('http://' + host_port)}/chat/completions",
                        body=b"{}",
                        headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(first_chunk_sent.wait(timeout=3.0))
                    # Drop client socket mid-stream while concurrently closing the gateway.
                    conn.close()
                    unsettled = gw.close(timeout=3.0)
                    release_upstream.set()
                    self.assertEqual(unsettled, 0)
                    self.assertEqual(gw.calls, 1)
                    self.assertEqual(gw.failed, 1)
                    self.assertFalse(gw.failing)  # aborted_by_close must not poison failing state
                    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
                    self.assertEqual(len(lines), 1)
                    self.assertTrue(lines[0].get("aborted_by_close"))
                finally:
                    release_upstream.set()
                    gw.close(timeout=1.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_service_events_stream_no_busy_spin_and_string_force_flag(self):
        from ecogym.kernel.ledger import Ledger
        from ecogym.service import Service

        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(Path(tmp) / "ledger.sqlite3")
            try:
                seen_force: list[bool] = []
                with patch(
                    "ecogym.evolution.loop.finish_run",
                    side_effect=lambda _lp, _rid, force=False: (seen_force.append(force), {"final": "x"})[1],
                ):
                    svc.finish_evolution("evo:1", {"force": "false"})
                    svc.finish_evolution("evo:2", {"force": "true"})
                self.assertEqual(seen_force, [False, True])

                # Broadcaster seq ahead of ledger with empty events_since must advance cursor once, not spin.
                svc._broadcaster._seq = 50
                gen = svc.events_stream()
                self.assertEqual(next(gen), ("sync", {"seq": 0}))
                orig_since = Ledger.events_since
                calls = 0

                def _counting_since(ledger_self, seq):
                    nonlocal calls
                    calls += 1
                    return orig_since(ledger_self, seq)

                with patch.object(Ledger, "events_since", _counting_since):
                    timer = threading.Timer(0.15, svc._closing.set)
                    timer.start()
                    try:
                        list(gen)
                    finally:
                        timer.cancel()
                self.assertEqual(calls, 1)
            finally:
                svc.close()

    def test_agents_client_closes_http_error_and_cross_target_ignores_literals(self):
        import ast
        import email.message
        import io
        import urllib.error

        from ecogym.agents.clients import AgentError, OpenAICompatibleClient
        from ecogym.episodes.tools import _tree_uses_cross_target

        fp = io.BytesIO(b"bad request")
        err = urllib.error.HTTPError("http://127.0.0.1/v1", 400, "Bad", email.message.Message(), fp)
        client = OpenAICompatibleClient(base_url="http://127.0.0.1/v1", model="m", retries=0)
        with (
            patch("ecogym.agents.clients.resolve_secret", return_value="k"),
            patch.object(client, "_opener") as mock_opener,
        ):
            mock_opener.return_value.open.side_effect = err
            with self.assertRaises(AgentError):
                client.complete([{"role": "user", "content": "hi"}])
        self.assertTrue(fp.closed)

        # Static cross-target AST heuristics were retired; _tree_uses_cross_target is a clean no-op.
        lit_loop = ast.parse(
            "class M:\n"
            "    def fit(self, df):\n"
            "        for t in self.targets:\n"
            "            if t == 'temp':\n"
            "                continue\n"
        )
        self.assertFalse(_tree_uses_cross_target(lit_loop))
        real_cross = ast.parse(
            "class M:\n"
            "    def feat(self, cur):\n"
            "        for u in self.targets:\n"
            "            if u != cur:\n"
            "                pass\n"
        )
        self.assertFalse(_tree_uses_cross_target(real_cross))

    def test_ledger_events_by_runs_chunks_with_duplicate_kinds(self):
        from ecogym.kernel import ledger as ledger_mod

        with tempfile.TemporaryDirectory() as tmp, ledger_mod.Ledger(Path(tmp) / "ledger.sqlite3") as led:
            for idx in range(5):
                led.append(f"run:{idx}", "k1", {"i": idx})
            with patch.object(ledger_mod, "_SQLITE_CHUNK", 3):
                grouped = led.events_by_runs([f"run:{i}" for i in range(5)], kinds=["k1", "k1", "k2"])
            self.assertEqual(len(grouped), 5)
            self.assertTrue(all(len(evs) == 1 for evs in grouped.values()))

    def test_service_start_export_parses_boolean_flags_with_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(Path(tmp) / "ledger.sqlite3")
            try:
                cases = [
                    ({}, {"include_failed": False, "evolver": True, "cross_prompt": False}),
                    (
                        {"include_failed": None, "evolver": None, "cross_prompt": None},
                        {"include_failed": False, "evolver": True, "cross_prompt": False},
                    ),
                    (
                        {"include_failed": "false", "evolver": "false", "cross_prompt": "false"},
                        {"include_failed": False, "evolver": False, "cross_prompt": False},
                    ),
                    (
                        {"include_failed": "true", "evolver": "0", "cross_prompt": "yes"},
                        {"include_failed": True, "evolver": False, "cross_prompt": True},
                    ),
                    (
                        {"include_failed": True, "evolver": False, "cross_prompt": True},
                        {"include_failed": True, "evolver": False, "cross_prompt": True},
                    ),
                ]
                for body, expected in cases:
                    seen: dict[str, object] = {}
                    done = threading.Event()

                    def _fake_export(_lp, _target, _seen=seen, _done=done, **kwargs):
                        _seen.update(kwargs)
                        _done.set()

                    with patch("ecogym.episodes.export.export", side_effect=_fake_export):
                        res = svc.start_export(body)
                        self.assertTrue(done.wait(timeout=5), f"export timed out for {body!r}")
                    for _ in range(50):
                        with svc._jobs:
                            if res["id"] not in svc._exporting:
                                break
                        threading.Event().wait(0.01)
                    for key, val in expected.items():
                        self.assertIs(seen[key], val, f"body={body!r} key={key}")
            finally:
                svc.close()

    def test_service_events_stream_recovers_from_ledger_truncation_and_replacement(self):
        from ecogym import service as service_mod

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            with Ledger(ledger_path) as led:
                for idx in range(5):
                    led.append(f"ep:{idx}", "note", {"i": idx})

            svc = Service(ledger_path)
            streams: list[object] = []
            try:
                with patch.object(service_mod, "SSE_POLL_SECONDS", 0.02):
                    s1 = svc.events_stream()
                    s2 = svc.events_stream()
                    streams.extend([s1, s2])
                    self.assertEqual(next(s1), ("sync", {"seq": 5}))
                    self.assertEqual(next(s2), ("sync", {"seq": 5}))

                    # Start background pulls so both streams subscribe and wait at cursor=5.
                    got: dict[str, list[tuple[str | None, object]]] = {"s1": [], "s2": []}

                    def _pull_one(name: str, gen) -> None:
                        got[name].append(next(gen))

                    t1 = threading.Thread(target=_pull_one, args=("s1", s1), daemon=True)
                    t2 = threading.Thread(target=_pull_one, args=("s2", s2), daemon=True)
                    t1.start()
                    t2.start()
                    for _ in range(50):
                        with svc._broadcaster._cond:
                            if svc._broadcaster._subscribers == 2 and svc._broadcaster._seq == 5:
                                break
                        threading.Event().wait(0.02)

                    # 1) Truncate ledger in-place so last_seq drops from 5 -> 0.
                    with Ledger(ledger_path) as led, led._transaction() as db:
                        db.execute("DELETE FROM events")
                        db.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
                    t1.join(timeout=3)
                    t2.join(timeout=3)
                    self.assertEqual(got["s1"], [("sync", {"seq": 0, "reset": True})])
                    self.assertEqual(got["s2"], [("sync", {"seq": 0, "reset": True})])

                    # 2) Subsequent write with seq=1 (< old cursor 5) must NOT wedge either stream,
                    # and idle waiting after reset must not busy-spin on events_since.
                    orig_since = Ledger.events_since
                    since_calls = 0

                    def _count_since(led_self, seq):
                        nonlocal since_calls
                        since_calls += 1
                        return orig_since(led_self, seq)

                    got["s1"].clear()
                    got["s2"].clear()
                    with patch.object(Ledger, "events_since", _count_since):
                        t1 = threading.Thread(target=_pull_one, args=("s1", s1), daemon=True)
                        t2 = threading.Thread(target=_pull_one, args=("s2", s2), daemon=True)
                        t1.start()
                        t2.start()
                        threading.Event().wait(0.1)
                        self.assertEqual(since_calls, 0, "idle post-reset stream must not spin on events_since")
                        with Ledger(ledger_path) as led:
                            led.append("ep:after-truncate", "note", {"fresh": True})
                        t1.join(timeout=3)
                        t2.join(timeout=3)
                    self.assertEqual(len(got["s1"]), 1)
                    self.assertEqual(len(got["s2"]), 1)
                    for name in ("s1", "s2"):
                        ev_name, payload = got[name][0]
                        self.assertEqual(ev_name, "update")
                        assert isinstance(payload, dict)
                        self.assertEqual(payload["seq"], 1)
                        self.assertIn("ep:after-truncate", payload["runs"])

                    # 3) File replacement on disk (new inode) also resets connected streams cleanly.
                    got["s1"].clear()
                    t1 = threading.Thread(target=_pull_one, args=("s1", s1), daemon=True)
                    t1.start()
                    threading.Event().wait(0.05)
                    replacement = Path(tmp) / "replacement.sqlite3"
                    Ledger(replacement).close()
                    for suffix in ("-wal", "-shm"):
                        side = Path(f"{ledger_path}{suffix}")
                        if side.exists():
                            side.unlink()
                    os.replace(replacement, ledger_path)
                    t1.join(timeout=3)
                    self.assertEqual(got["s1"], [("sync", {"seq": 0, "reset": True})])

                    got["s1"].clear()
                    t1 = threading.Thread(target=_pull_one, args=("s1", s1), daemon=True)
                    t1.start()
                    threading.Event().wait(0.05)
                    with Ledger(ledger_path) as led:
                        led.append("ep:after-replace", "note", {"v": 2})
                    t1.join(timeout=3)
                    self.assertEqual(len(got["s1"]), 1)
                    ev_name, payload = got["s1"][0]
                    self.assertEqual(ev_name, "update")
                    assert isinstance(payload, dict)
                    self.assertEqual(payload["seq"], 1)
                    self.assertIn("ep:after-replace", payload["runs"])

                    # 4) Reconnecting with ?since > latest clamps cursor and emits reset sync instead of wedging.
                    s3 = svc.events_stream(since="50")
                    streams.append(s3)
                    self.assertEqual(next(s3), ("sync", {"seq": 1, "reset": True}))
                    got["s3"] = []
                    t3 = threading.Thread(target=_pull_one, args=("s3", s3), daemon=True)
                    t3.start()
                    threading.Event().wait(0.05)
                    with Ledger(ledger_path) as led:
                        led.append("ep:after-since-clamp", "note", {"v": 3})
                    t3.join(timeout=3)
                    self.assertEqual(len(got["s3"]), 1)
                    ev_name, payload = got["s3"][0]
                    self.assertEqual(ev_name, "update")
                    assert isinstance(payload, dict)
                    self.assertEqual(payload["seq"], 2)
                    self.assertIn("ep:after-since-clamp", payload["runs"])
            finally:
                for stream in streams:
                    stream.close()
                svc.close()

    def test_service_read_model_invalidates_on_replace_same_or_higher_seq_and_rewrite(self):
        body = {
            "suite": {"id": "s", "title": "s"},
            "seed": {"digest": "seed"},
            "config": {"generations": 1},
            "tasks": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ledger.sqlite3"
            with Ledger(p) as led:
                led.append("evo:old", "evolve_started", body)
            svc = Service(p)
            try:
                self.assertEqual([r["run_id"] for r in svc.evolutions()], ["evo:old"])
                self.assertEqual(svc.evolution("evo:old")["run_id"], "evo:old")

                # 1) Replace file on disk with a new ledger having the EXACT SAME last_seq (1).
                same = Path(tmp) / "same.sqlite3"
                with Ledger(same) as led:
                    led.append("evo:new_same", "evolve_started", body)
                for sfx in ("-wal", "-shm"):
                    Path(f"{p}{sfx}").unlink(missing_ok=True)
                os.replace(same, p)
                self.assertEqual([r["run_id"] for r in svc.evolutions()], ["evo:new_same"])

                # 2) Replace file on disk with a new ledger having HIGHER last_seq (2).
                higher = Path(tmp) / "higher.sqlite3"
                with Ledger(higher) as led:
                    led.append("evo:new1", "evolve_started", body)
                    led.append("evo:new2", "evolve_started", body)
                for sfx in ("-wal", "-shm"):
                    Path(f"{p}{sfx}").unlink(missing_ok=True)
                os.replace(higher, p)
                self.assertEqual([r["run_id"] for r in svc.evolutions()], ["evo:new2", "evo:new1"])

                # 3) In-place truncate + rewrite overtaking previous last_seq (2 -> 3).
                with Ledger(p) as led, led._transaction() as db:
                    db.execute("DELETE FROM events")
                    db.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
                with Ledger(p) as led:
                    led.append("evo:tr1", "evolve_started", body)
                    led.append("evo:tr2", "evolve_started", body)
                    led.append("evo:tr3", "evolve_started", body)
                self.assertEqual([r["run_id"] for r in svc.evolutions()], ["evo:tr3", "evo:tr2", "evo:tr1"])

                # 4) In-place DELETE FROM events WITHOUT clearing sqlite_sequence + append (seq jumps 3 -> 4).
                with Ledger(p) as led, led._transaction() as db:
                    db.execute("DELETE FROM events")
                with Ledger(p) as led:
                    led.append("evo:keepseq1", "evolve_started", body)
                self.assertEqual([r["run_id"] for r in svc.evolutions()], ["evo:keepseq1"])
            finally:
                svc.close()

    def test_service_events_stream_handles_startup_truncation_race_and_in_place_rewrite(self):
        from ecogym import service as service_mod

        # 1) Startup race: truncation occurs after initial sync/post-subscribe check and before _watch reads tip().
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "race.sqlite3"
            with Ledger(p) as led:
                for idx in range(5):
                    led.append(f"ep:{idx}", "note", {"i": idx})
            svc = Service(p)
            watch_opened = threading.Event()
            allow_watch = threading.Event()
            in_wait = threading.Event()
            orig_tip = Ledger.tip
            orig_wait_after = svc._broadcaster.wait_after

            def _delayed_watch_tip(led_self):
                if (
                    led_self.path == p
                    and threading.current_thread().name == "ledger-sse-watch"
                    and not watch_opened.is_set()
                ):
                    watch_opened.set()
                    allow_watch.wait(timeout=3)
                return orig_tip(led_self)

            def _track_wait_after_startup(cursor, epoch, timeout):
                in_wait.set()
                return orig_wait_after(cursor, epoch, timeout)

            stream = None
            watch_thread = None
            try:
                with (
                    patch.object(service_mod, "SSE_POLL_SECONDS", 0.02),
                    patch.object(Ledger, "tip", _delayed_watch_tip),
                    patch.object(svc._broadcaster, "wait_after", _track_wait_after_startup),
                ):
                    stream = svc.events_stream()
                    self.assertEqual(next(stream), ("sync", {"seq": 5}))
                    got: list[tuple[str | None, object]] = []
                    t = threading.Thread(target=lambda: got.append(next(stream)), daemon=True)
                    t.start()
                    self.assertTrue(watch_opened.wait(timeout=2))
                    self.assertTrue(in_wait.wait(timeout=2))
                    watch_thread = svc._broadcaster._thread
                    with Ledger(p) as led, led._transaction() as db:
                        db.execute("DELETE FROM events")
                        db.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
                    allow_watch.set()
                    t.join(timeout=3)
                    self.assertFalse(t.is_alive(), "SSE stream wedged on startup truncation race")
                    self.assertEqual(got, [("sync", {"seq": 0, "reset": True})])

                    got.clear()
                    t2 = threading.Thread(target=lambda: got.append(next(stream)), daemon=True)
                    t2.start()
                    threading.Event().wait(0.05)
                    with Ledger(p) as led:
                        led.append("ep:after-race", "note", {"ok": True})
                    t2.join(timeout=3)
                    self.assertEqual(len(got), 1)
                    self.assertEqual(got[0][0], "update")
                    assert isinstance(got[0][1], dict)
                    self.assertEqual(got[0][1]["seq"], 1)
                    self.assertIn("ep:after-race", got[0][1]["runs"])
            finally:
                allow_watch.set()
                if stream is not None:
                    stream.close()
                watch_thread = watch_thread or svc._broadcaster._thread
                svc.close()
                if watch_thread is not None:
                    watch_thread.join(timeout=2)

        # 2) In-place truncate + rewrite overtaking current within one poll window must emit reset sync.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rewrite.sqlite3"
            with Ledger(p) as led:
                led.append("ep:1", "note", {"v": 1})
                led.append("ep:2", "note", {"v": 2})
            svc = Service(p)
            watch_ready = threading.Event()
            allow_rewrite_poll = threading.Event()
            in_wait = threading.Event()
            tip_lock = threading.Lock()
            watch_tip_calls = 0
            orig_tip = Ledger.tip
            orig_wait_after = svc._broadcaster.wait_after

            def _gated_watch_tip(led_self):
                nonlocal watch_tip_calls
                if led_self.path == p and threading.current_thread().name == "ledger-sse-watch":
                    with tip_lock:
                        watch_tip_calls += 1
                        call_num = watch_tip_calls
                    if call_num == 2:
                        watch_ready.set()
                        allow_rewrite_poll.wait(timeout=3)
                return orig_tip(led_self)

            def _track_wait_after(cursor, epoch, timeout):
                in_wait.set()
                return orig_wait_after(cursor, epoch, timeout)

            stream = None
            watch_thread = None
            try:
                with (
                    patch.object(service_mod, "SSE_POLL_SECONDS", 0.02),
                    patch.object(Ledger, "tip", _gated_watch_tip),
                    patch.object(svc._broadcaster, "wait_after", _track_wait_after),
                ):
                    stream = svc.events_stream()
                    self.assertEqual(next(stream), ("sync", {"seq": 2}))
                    got = []
                    t = threading.Thread(target=lambda: got.append(next(stream)), daemon=True)
                    t.start()
                    self.assertTrue(watch_ready.wait(timeout=3))
                    self.assertTrue(in_wait.wait(timeout=3))
                    watch_thread = svc._broadcaster._thread
                    with Ledger(p) as led, led._transaction() as db:
                        db.execute("DELETE FROM events")
                        db.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
                    with Ledger(p) as led:
                        led.append("ep:new1", "note", {"v": 10})
                        led.append("ep:new2", "note", {"v": 20})
                        led.append("ep:new3", "note", {"v": 30})
                    allow_rewrite_poll.set()
                    t.join(timeout=3)
                    self.assertFalse(t.is_alive(), "SSE stream wedged on in-place rewrite overtaking current")
                    self.assertEqual(got, [("sync", {"seq": 3, "reset": True})])
            finally:
                allow_rewrite_poll.set()
                if stream is not None:
                    stream.close()
                watch_thread = watch_thread or svc._broadcaster._thread
                svc.close()
                if watch_thread is not None:
                    watch_thread.join(timeout=2)

        # 3) events_stream(since="0") truncated between tip() and events_since(0) still emits reset sync.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "since0.sqlite3"
            with Ledger(p) as led:
                led.append("ep:1", "note", {"v": 1})
            svc = Service(p)
            orig_since = Ledger.events_since
            truncated_once = False

            def _truncate_before_since(led_self, seq):
                nonlocal truncated_once
                if led_self.path == p and not truncated_once:
                    truncated_once = True
                    with Ledger(p) as wled, wled._transaction() as db:
                        db.execute("DELETE FROM events")
                        db.execute("DELETE FROM sqlite_sequence WHERE name = 'events'")
                return orig_since(led_self, seq)

            stream = None
            try:
                with patch.object(Ledger, "events_since", _truncate_before_since):
                    stream = svc.events_stream(since="0")
                    self.assertEqual(next(stream), ("sync", {"seq": 1}))
                    self.assertEqual(next(stream), ("sync", {"seq": 0, "reset": True}))
            finally:
                if stream is not None:
                    stream.close()
                watch_thread = svc._broadcaster._thread
                svc.close()
                if watch_thread is not None:
                    watch_thread.join(timeout=2)

    def test_client_js_sse_sync_reset_triggers_reload_without_initial_double_fire(self):
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        client_js = Path(__file__).resolve().parents[2] / "src" / "ecogym" / "web" / "plugin" / "lib" / "client.js"
        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");

const created = [];
let scheduled = [];
class MockEventSource {
  constructor(url) {
    this.url = url;
    this.listeners = new Map();
    this.closed = false;
    this.onerror = null;
    created.push(this);
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  emit(type, data) {
    for (const fn of this.listeners.get(type) || []) fn({ data });
  }
  close() {
    this.closed = true;
  }
}

const React = {
  Fragment: Symbol("Fragment"),
  Component: class {},
  createElement: () => ({}),
  useState: (v) => [v, () => {}],
  useEffect: () => {},
  useMemo: (fn) => fn(),
  useRef: (v) => ({ current: v }),
  useCallback: (fn) => fn,
};
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { search: "", pathname: "/", origin: "http://127.0.0.1:8765" },
    history: { pushState: () => {}, replaceState: () => {} },
    addEventListener: () => {}, removeEventListener: () => {},
  },
  document: {
    hidden: false,
    createElement: () => ({ style: {}, dataset: {}, setAttribute: () => {}, appendChild: () => {}, textContent: "" }),
    head: { appendChild: () => {}, append: () => {} },
    getElementById: () => null, querySelector: () => null, title: "",
    addEventListener: () => {}, removeEventListener: () => {},
  },
  EventSource: MockEventSource,
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  URL, URLSearchParams,
  fetch: async () => ({
    ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}),
  }),
  console,
  setTimeout: (fn) => { scheduled.push(fn); return scheduled.length; },
  clearTimeout: () => {},
  setInterval: () => 0, clearInterval: () => {},
  Date, Math, Number, String, Boolean, Object, Array, Set, Map, JSON, RegExp, Promise, Error, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__sseTest = { subscribeLedger }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const { subscribeLedger } = loadedDef.factory((id) => (id === "react" ? React : {})).__sseTest;

let fires = 0;
const unsub = subscribeLedger(() => { fires += 1; });
assert.strictEqual(created.length, 1);
const es1 = created[0];
assert.ok(es1.url.endsWith("/events"), es1.url);

// 1) Initial sync without reset must NOT double-fire listeners.
es1.emit("sync", JSON.stringify({ seq: 5 }));
assert.strictEqual(fires, 0);

// 2) Malformed sync JSON must not throw or spuriously fire.
es1.emit("sync", "not-json{");
assert.strictEqual(fires, 0);

// 3) Reset sync MUST trigger listener refresh.
es1.emit("sync", JSON.stringify({ seq: 0, reset: true }));
assert.strictEqual(fires, 1);

// 4) Subsequent non-reset sync must NOT fire again.
es1.emit("sync", JSON.stringify({ seq: 0 }));
assert.strictEqual(fires, 1);

// 5) Update event fires listeners.
es1.emit("update", JSON.stringify({ seq: 1, count: 1 }));
assert.strictEqual(fires, 2);

// 6) Disconnect -> reconnect -> sync fires once to catch up, then resets disconnected flag.
es1.onerror();
assert.strictEqual(es1.closed, true);
assert.strictEqual(scheduled.length, 1);
scheduled.shift()();
assert.strictEqual(created.length, 2);
const es2 = created[1];
es2.emit("sync", JSON.stringify({ seq: 2 }));
assert.strictEqual(fires, 3);
es2.emit("sync", JSON.stringify({ seq: 2 }));
assert.strictEqual(fires, 3);

unsub();
assert.strictEqual(es2.closed, true);
console.log("CLIENT_JS_SSE_SYNC_RESET_OK");
"""
        done = subprocess.run([node, "-e", script, str(client_js)], capture_output=True, text=True, check=True)
        self.assertIn("CLIENT_JS_SSE_SYNC_RESET_OK", done.stdout)


if __name__ == "__main__":
    unittest.main()
