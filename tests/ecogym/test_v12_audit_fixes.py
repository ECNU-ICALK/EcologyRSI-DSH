"""Regression tests for P0/P1 evolution & model_tools audit fixes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes.gateway import Gateway, _ToolLoopBreaker
from ecogym.episodes.judge import Limits, calibration_fit_prefix_data, calibration_pre_stage, episode_of
from ecogym.episodes.models.broker import _fit_tsfm_stats
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.worker_main import (
    _clean_exog_window_col,
    _per_window_causal_fallback,
)
from ecogym.episodes.runner import _episode_prompt
from ecogym.episodes.workspace import task_brief
from ecogym.evolution.evolver import EvolverTools
from ecogym.evolution.loop import Evolution, EvolveConfig, Snapshot
from ecogym.kernel import clock

from .helpers import synthetic_bench, synthetic_frame


class ToolLoopBreakerTests(unittest.TestCase):
    @staticmethod
    def _bash_reply(cmd: str) -> dict:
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

    @staticmethod
    def _tool_reply(name: str, args: dict) -> dict:
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                ],
            },
            "finish_reason": "tool_calls",
        }

    def test_catches_echo_counter_loop_in_six_turns(self) -> None:
        breaker = _ToolLoopBreaker(repeat_threshold=10, noop_threshold=6)
        for i in range(1, 6):
            self.assertIsNone(breaker.observe(self._bash_reply(f"echo m{i}")))
        hit = breaker.observe(self._bash_reply("echo m6"))
        self.assertIsNotNone(hit)
        self.assertIn("no-op", str(hit))

    def test_progress_tool_resets_streak(self) -> None:
        breaker = _ToolLoopBreaker(repeat_threshold=10, noop_threshold=6)
        for i in range(5):
            self.assertIsNone(breaker.observe(self._bash_reply(f"echo m{i}")))
        self.assertIsNone(breaker.observe(self._tool_reply("edit", {"path": "submission/predictor.py"})))
        for i in range(5):
            self.assertIsNone(breaker.observe(self._bash_reply(f"echo n{i}")))

    def test_gateway_refuses_once_tool_loop_trips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "llm.jsonl", noop_loop_threshold=4)
            for i in range(4):
                gw.record({
                    "path": "/deepseek/chat/completions",
                    "status": 200,
                    "reply": self._bash_reply(f"echo m{i}"),
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                })
            self.assertTrue(gw.tool_loop_aborted)
            self.assertEqual(gw.degenerate_aborts, 1)
            reason = gw.refusal()
            self.assertIsNotNone(reason)
            self.assertIn("degenerate", str(reason))
            gw.close()


class DegenerateLoopRetryTests(unittest.TestCase):
    def test_loop_retries_once_on_degenerate_zero_submission_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench = synthetic_bench()
            suite = SimpleNamespace(
                id="synthetic", train=[bench.task.id], digest="suite",
                gates=SimpleNamespace(test="t", confidence=0.95), tasks=lambda _: [bench.task],
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(
                    EvolveConfig(suite="synthetic", repeats=1, retries=2, concurrency=1),
                    Path(tmp) / "l.sqlite3",
                )
            evo.benches[bench.task.id] = bench
            harness = SimpleNamespace(digest="seed", agent=SimpleNamespace(model=None))
            calls = []

            def fake_run(config, *args, **kwargs):
                calls.append(config.context["attempt"])
                if len(calls) == 1:
                    return {
                        "episode": "ep:1", "status": "timeout", "score": 0.0, "predictions": None,
                        "scored": {"auto_workspace_ratchet": False, "auto_ratchet": False},
                        "submissions": 0, "tool_loop_aborted": True, "token_budget_refused": False,
                        "tokens": 1000, "metered_tokens": 200, "seconds": 30.0,
                    }
                return {
                    "episode": "ep:2", "status": "finished", "score": 0.25, "predictions": None,
                    "scored": {}, "submissions": 1, "tool_loop_aborted": False, "token_budget_refused": False,
                    "tokens": 2000, "metered_tokens": 400, "seconds": 60.0,
                }

            with patch("ecogym.evolution.loop.run_episode", side_effect=fake_run), \
                 patch.object(evo, "_gate", return_value=None):
                entry = evo._episode("evo:t", 0, harness, "incumbent", None, bench.task, 0,
                                     Snapshot(0, {bench.task.id: None}), "plan", 0)
            self.assertEqual(calls, [0, 1])
            self.assertEqual(entry["status"], "finished")
            self.assertEqual(entry["score"], 0.25)
            self.assertEqual(entry["degenerate_reruns"], 1)


class ModeBActivationAndProbeTests(unittest.TestCase):
    def test_episode_prompt_announces_mode_b_hardware_and_skips_gated(self) -> None:
        fake_caps = {
            "model_runtime_ready": True,
            "hardware": {"label": "NVIDIA L4 (22.0 GB VRAM)", "effective_device": "cuda", "cuda_available": True},
            "models": {
                "chronos3_univar": {"status": "ready"},
                "tabicl_v2": {"status": "ready"},
                "tabpfn_25": {"status": "gated"},
            },
        }
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_univar", "tabicl_v2", "tabpfn_25"),
            ),
            allowed_models=("chronos3_univar", "tabicl_v2", "tabpfn_25"),
        )
        with patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
            prompt_b = _episode_prompt(None, model_context=ctx)
            bench = synthetic_bench(frame=synthetic_frame(days=30))
            brief_b = task_brief(bench, {"scored_days": 10}, minutes=10, tokens=10000,
                                 deadline=clock.now() + 600, limits=Limits(), model_context=ctx)
        self.assertIn("NVIDIA L4 (22.0 GB VRAM)", prompt_b)
        self.assertIn("chronos3_univar", prompt_b)
        self.assertNotIn("tabpfn_25", prompt_b)
        self.assertIn("NVIDIA L4 (22.0 GB VRAM)", brief_b)
        self.assertIn("当前不可用（请跳过，切勿调用）", brief_b)
        self.assertIn("`tabpfn_25`（需 HF 权限）", brief_b)

    def test_tabicl_probe_template_pools_handles_batches_predict_and_keeps_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl_dir = Path(tmp) / "tpl"
            EvolverTools._render_pretrained_probe_template(tpl_dir, "tabicl_v2", {})
            src = (tpl_dir / "predictor.py").read_text(encoding="utf-8")
            self.assertNotIn("nan_to_num", src)

            class _FakeFrame:
                def __init__(self, cols: list[str], data: np.ndarray) -> None:
                    self.columns = cols
                    self._data = np.asarray(data, dtype=np.float64)

                def to_numpy(self, dtype=np.float64, copy: bool = False) -> np.ndarray:
                    return np.array(self._data, dtype=dtype, copy=copy)

            fit_calls: list[tuple[np.ndarray, np.ndarray]] = []
            pred_calls: list[np.ndarray] = []

            class FakeModels:
                @staticmethod
                def fit_tabular(model_id, X, y, config=None, seed=0):
                    fit_calls.append((np.asarray(X).copy(), np.asarray(y).copy()))
                    return "h1"

                @staticmethod
                def predict_tabular(handle, X_test):
                    arr = np.asarray(X_test)
                    pred_calls.append(arr.copy())
                    return np.zeros(arr.shape[0], dtype=np.float64)

            ns: dict = {}
            with patch.dict("sys.modules", {"ecogym_models": FakeModels}):
                exec(compile(src, str(tpl_dir / "predictor.py"), "exec"), ns)
                spec = {
                    "targets": ["s1", "s2"],
                    "horizons": [1, 2, 3],
                    "bounds": {"s1": [0.0, 100.0], "s2": [0.0, 100.0]},
                }
                pred = ns["Predictor"](spec)
                # Build episodic microcosm-like data with NaN dilution gaps and extinct s2=0
                cols = ["s1", "s2", "exog"]
                rows = []
                for _w in range(3):
                    for d in range(12):
                        rows.append([10.0 + d, 0.0, float(d) if d % 3 else np.nan])
                    for _ in range(3):
                        rows.append([np.nan, np.nan, np.nan])
                mat = np.asarray(rows, dtype=np.float64)
                pred.fit(_FakeFrame(cols, mat))
                self.assertEqual(len(fit_calls), 1)
                self.assertTrue(np.isnan(fit_calls[0][0]).any(), "native NaN must be preserved for TabICL")

                # 1) Active origin -> single batched predict_tabular call covering all 2 targets x 3 horizons = 6
                #    (zero-clamping extinct-species hack removed so zero-start dynamics are queried normally)
                mat_active = np.vstack([mat, np.array([[15.0, 0.0, np.nan]])])
                out_active = pred.forecast(_FakeFrame(cols, mat_active))
                self.assertEqual(len(pred_calls), 1)
                self.assertEqual(pred_calls[0].shape[0], 6)
                self.assertEqual(len(out_active["s2"]), 3)

                # 2) NaN gap row -> ZERO predict_tabular calls!
                mat_gap = np.vstack([mat_active, np.array([[np.nan, np.nan, np.nan]])])
                out_gap = pred.forecast(_FakeFrame(cols, mat_gap))
                self.assertEqual(len(pred_calls), 1)
                self.assertEqual(len(out_gap["s1"]), 3)


class WorkerCausalityAndJudgeBoundaryTests(unittest.TestCase):
    def test_tsfm_per_window_fallback_and_fit_stats_zero_cross_batch_coupling(self) -> None:
        # Fit data: col 0 target, col 1 live exog with spike, col 2 dead constant exog, col 3 all-NaN exog
        rng = np.random.default_rng(7)
        fit = np.column_stack([
            10.0 + rng.normal(0.0, 1.0, size=100),
            5.0 + rng.normal(0.0, 1.0, size=100),
            np.full(100, 3.0),
            np.full(100, np.nan),
        ])
        stats = _fit_tsfm_stats(fit, n_targets=1)
        self.assertEqual(list(stats["live_exog_mask"]), [1, 1, 0, 0])
        clipped = _clean_exog_window_col(
            np.array([5.0, 1e6, -1e6, np.nan]),
            lo=float(stats["fit_lo"][1]),
            hi=float(stats["fit_hi"][1]),
        )
        self.assertLess(float(clipped[1]), 20.0)
        self.assertGreater(float(clipped[2]), -10.0)
        self.assertTrue(np.isnan(clipped[3]))

        # Per-window fallback depends ONLY on row i and fit_med, never on row j
        row0 = np.array([np.nan, 2.0, 4.0, np.nan])
        m0_a = _per_window_causal_fallback(row0, fit_med=float(stats["fit_medians"][0]))
        m0_b = _per_window_causal_fallback(row0, fit_med=None)
        self.assertAlmostEqual(m0_a, float(stats["fit_medians"][0]))
        self.assertAlmostEqual(m0_b, 3.0)

    def test_microcosm_calibration_pre_snaps_to_whole_well_boundary(self) -> None:
        from ecogym.evaluation.harness import Bench
        from ecogym.task.spec import task_spec

        try:
            bench = Bench.open(task_spec("microcosm.b1.community@1"))
        except Exception as exc:
            self.skipTest(f"microcosm dataset not available locally: {exc}")

        built = calibration_pre_stage(bench)
        self.assertIsNotNone(built)
        (pre_start, _pre_end), stage_data = built
        prefix = calibration_fit_prefix_data(bench)
        # V35 grouped stratified panel-CV partitions whole wells strictly disjointly across fit_prefix and pre
        fit_segs = {int(s) for s in prefix["segment_id"] if int(s) >= 0}
        pre_segs = {int(s) for s in bench.frame.segment_id[stage_data.origins._rows] if int(s) >= 0}
        self.assertEqual(len(fit_segs), 6)
        self.assertEqual(len(pre_segs), 4)
        self.assertEqual(fit_segs & pre_segs, set())
        # First row of calibration_pre must start cleanly on a finite well start (not trailing NaN or half-well)
        ep = episode_of(bench)
        rows = bench.frame.episode_rows(ep)
        times = bench.frame.time[rows]
        t0_name = bench.task.target_names[0]
        vals = bench.frame.columns[t0_name][rows]
        pre_first_idx = int(np.flatnonzero(times == pre_start)[0])
        self.assertTrue(np.isfinite(vals[pre_first_idx]), "calibration_pre must start at a finite well day")
        self.assertFalse(
            np.isfinite(vals[pre_first_idx - 1]),
            "row immediately before calibration_pre must be an inter-well NaN gap",
        )
        # All 4 pre wells should yield healthy origins (4 wells * 8 origins = 32)
        self.assertEqual(stage_data.origins.size, 32)


if __name__ == "__main__":
    unittest.main()
