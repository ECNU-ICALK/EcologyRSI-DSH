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


if __name__ == "__main__":
    unittest.main()
