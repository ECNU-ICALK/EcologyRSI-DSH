"""V36 cross-workstream integration tests verifying live merged seams across WS-1..WS-4.

Covers:
1. WS-4 `episodes/tools.py` (`EpisodeTools._wall_deadline`) & WS-3 `evolution/evolver.py`
   (`EvolverTools._monotonic_wall_deadline`) -> WS-1 `episodes/judge.py` hard `wall_deadline` cutoff.
2. WS-3 `evolution/evolver.py` (`EvolverTools.train_standalone_model`) -> live WS-2
   `episodes/models/sequence_features.check_sequence_panel_feasibility` short-panel pre-flight guard
   (both upfront infeasible rejection with 0 GPU/budget spend and `lookback` auto-clamping through
   immutable `TRAINER_CATALOG[...].default_params` tuples).
3. WS-4 `episodes/runner.py` (`run_episode` `model_tool_seconds` / `local_model_tool_seconds` /
   `scored_model_tool_seconds` on top-level, `stats`, and ledger `episode_finished`) -> WS-3
   `evolution/loop.py` (`_extract_episode_model_tool_seconds`, `_aggregate_entries_model_tool_seconds`,
   round + relay aggregation excluding `reused` and `zvp_compute_skip`).
4. WS-1 `forecast_tsfm` auto-masked dense warmup + `_ResidentWorkerPool` + `adapt_artifact_on_history`
   / `apply_artifact_calibration` end-to-end with a live WS-2 pooled multi-target `universal_sign`
   asymmetric-union artifact (`CompiledPolicyProof.enforced=True`, 5-target union including `y4`,
   concurrent pool serving, OOD recalibration with `a >= 0` preserving counterfactual action sign).
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import governor as gov_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.judge import Limits, judge_program, predictor_spec
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import ModelBroker
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.client_shim import generate_client_shim_source
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.models.tabular_features import build_tabular_train_dataset
from ecogym.episodes.runner import EpisodeConfig, run_episode
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import EpisodeTools
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution.evolver import EvolverTools
from ecogym.evolution.loop import (
    _aggregate_entries_model_tool_seconds,
    _extract_episode_model_tool_seconds,
)
from ecogym.evolution.records import EpisodeKind
from ecogym.harness import Harness
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, GateSpec, ProtocolSpec, Target, TaskSpec
from tests.ecogym.helpers import synthetic_bench, synthetic_frame

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None


class _FakeDataFrame:
    """Minimal pandas-compatible duck type for client_shim integration calls."""

    def __init__(self, data: dict[str, np.ndarray | list[float]]) -> None:
        self._data = {str(k): np.asarray(v, dtype=np.float64) for k, v in data.items()}
        self.columns = list(self._data.keys())

    def __len__(self) -> int:
        if not self._data:
            return 0
        return int(next(iter(self._data.values())).shape[0])

    def __getitem__(self, key: str | list[str]) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame({str(c): self._data[str(c)] for c in key})
        return self._data[key]

    def to_numpy(self, dtype=None, na_value=None, copy: bool = False) -> np.ndarray:
        cols = [self._data[c].astype(np.float64) for c in self.columns]
        mat = np.column_stack(cols) if cols else np.zeros((0, 0), dtype=np.float64)
        out = mat.astype(dtype) if dtype is not None else mat
        return out.copy() if copy else out


def _load_shim_module() -> types.ModuleType:
    mod = types.ModuleType("ecogym_models_v36_integration")
    exec(compile(generate_client_shim_source(), "ecogym_models.py", "exec"), mod.__dict__)
    return mod


def _make_control_bench(days: int = 15, seed: int = 3601) -> Bench:
    n = days * 24
    rng = np.random.default_rng(seed)
    t = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    env_forcing = 10.0 + 4.0 * np.sin(2.0 * np.pi * (t % 24) / 24.0) + rng.normal(0.0, 0.2, n)
    ctrl_input = (rng.random(n) > 0.7).astype(np.float64)
    y_target = 20.0 + 0.5 * env_forcing - 1.5 * ctrl_input + rng.normal(0.0, 0.15, n)

    specs = {
        "y_target": ColumnSpec("y_target", "target", "unit", "Primary target"),
        "env_forcing": ColumnSpec("env_forcing", "environment", "unit", "Known ambient forcing"),
        "ctrl_input": ColumnSpec("ctrl_input", "action", "unit", "Controllable actuator"),
    }
    frame = Frame.build(
        "v36-int-ctrl",
        "1h",
        [("A", t, {"y_target": y_target, "env_forcing": env_forcing, "ctrl_input": ctrl_input})],
        specs,
    )
    task = TaskSpec(
        id="v36-int-ctrl-task@1",
        title="V36 integration synthetic control benchmark",
        dataset="v36-int-ctrl",
        episodes=("A",),
        targets=(Target("y_target", 1.0),),
        horizons=(1, 6),
        history_steps=24,
        history_scope="partition",
        exogenous_roles=("environment", "action"),
        fill_age={"environment": 6, "action": 6},
        min_coverage=0.2,
        block_steps=24,
        season_steps=24,
        periods=(24,),
        baselines=("persistence", "seasonal"),
        tie_tolerance=1e-12,
        protocol=ProtocolSpec(min_fit_origins=10, min_fit_blocks=3, min_uq_rows=10, min_uq_blocks=2),
        gates=GateSpec(resamples=100),
        known_future_roles=("environment", "action"),
    )
    return Bench(task, frame, optimization=["A"])


def _make_harness(root: Path, *, name: str = "inc", code: str | None = None) -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    tpl_code = code or (
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        pass\n"
        "    def forecast(self, history, future=None):\n"
        "        return {t: [float(history[t].iloc[-1])] * len(self.spec['horizons']) for t in self.spec['targets']}\n"
    )
    (root / "template" / "predictor.py").write_text(tpl_code, encoding="utf-8")
    (root / "instructions.md").write_text("Follow protocol cleanly.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Lessons\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name} summary"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(root)


def _make_segmented_panel_item(
    task_id: str,
    *,
    n_segments: int,
    segment_len: int,
    barrier_len: int = 3,
    horizons: tuple[int, ...] = (1, 2, 3),
    seed: int = 41,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    slot = segment_len + barrier_len
    total = n_segments * slot
    vals = np.full((total, 3), np.nan, dtype=np.float64)
    seg_id = np.full(total, -1, dtype=np.int64)
    for w in range(n_segments):
        r0 = w * slot
        r1 = r0 + segment_len
        seg_id[r0:r1] = w
        vals[r0:r1, 0] = 2.0 + 0.1 * np.arange(segment_len) + rng.normal(0.0, 0.05, segment_len)
        vals[r0:r1, 1] = 4.0 - 0.05 * np.arange(segment_len) + rng.normal(0.0, 0.05, segment_len)
        vals[r0:r1, 2] = rng.normal(0.0, 1.0, segment_len)
    return {
        "task_id": task_id,
        "stage": "calibration_fit_prefix",
        "values": vals,
        "columns": ["y0", "y1", "env0"],
        "segment_id": seg_id,
        "spec": {
            "task": task_id,
            "step": "1d",
            "targets": ["y0", "y1"],
            "horizons": list(horizons),
            "season_steps": 1,
        },
        "step": "1d",
    }


def _make_asymmetric_pair_prefix_items(
    *,
    n_rows: int = 120,
    horizons: tuple[int, ...] = (1, 2),
    seed: int = 3617,
    level_shift: float = 0.0,
) -> list[dict[str, Any]]:
    """Build synthetic asymmetric 5-target + 4-target control prefix items (domain-agnostic)."""

    max_h = max(horizons)
    t = np.arange(n_rows, dtype=np.float64)

    def _build_one(task_id: str, targets: list[str], t_seed: int) -> dict[str, Any]:
        r = np.random.default_rng(t_seed)
        env0 = 10.0 + 3.0 * np.sin(2.0 * np.pi * t / 16.0) + r.normal(0.0, 0.15, n_rows)
        act = (r.random(n_rows) < 0.35).astype(np.float64)
        y_cols: list[np.ndarray] = []
        for ti, _tn in enumerate(targets):
            y = np.zeros(n_rows, dtype=np.float64)
            base_lvl = 3.0 + 0.5 * ti + level_shift
            y[0] = base_lvl
            for i in range(1, n_rows):
                y[i] = float(
                    0.65 * y[i - 1]
                    + 0.35 * base_lvl
                    + 0.12 * (env0[i] - 10.0)
                    - (0.85 + 0.08 * ti) * act[i]
                    + r.normal(0.0, 0.05)
                )
            y_cols.append(y)

        cols = [*targets, "env0", "act"]
        fcols = ["env0", "act"]
        vals = np.column_stack([*y_cols, env0, act])
        fut_raw = np.column_stack([env0, act])
        fit_fut = np.zeros((n_rows, max_h, len(fcols)), dtype=np.float64)
        for i in range(n_rows):
            for k in range(max_h):
                fit_fut[i, k, :] = fut_raw[min(n_rows - 1, i + 1 + k), :]
        col_specs = [
            {"name": tn, "role": "target"} for tn in targets
        ] + [
            {"name": "env0", "role": "environment"},
            {"name": "act", "role": "action"},
        ]
        fut_specs = [
            {"name": "env0", "role": "environment"},
            {"name": "act", "role": "action"},
        ]
        spec = {
            "task": task_id,
            "step": "1d",
            "targets": list(targets),
            "horizons": list(horizons),
            "season_steps": 1,
            "bounds": {tn: [-10.0, 30.0] for tn in targets},
            "columns": col_specs,
            "known_future_columns": list(fcols),
            "known_future_specs": fut_specs,
        }
        return {
            "task_id": task_id,
            "values": vals,
            "columns": cols,
            "fit_future": fit_fut,
            "future_columns": fcols,
            "spec": spec,
            "step": "1d",
        }

    return [
        _build_one("task_five", ["y0", "y1", "y2", "y3", "y4"], seed + 1),
        _build_one("task_four", ["y0", "y1", "y2", "y3"], seed + 2),
    ]


class TestV36CrossWorkstreamIntegration(unittest.TestCase):
    def test_seam1_tools_and_evolver_monotonic_wall_deadline_cuts_judge_program_hard(self) -> None:
        """WS-4 EpisodeTools._wall_deadline + WS-3 EvolverTools._monotonic_wall_deadline -> WS-1 judge_program."""

        if not HAVE_SANDBOX:
            self.skipTest("no sandbox backend available")
        assert RUNTIME is not None

        bench = _make_control_bench(days=15, seed=3621)
        seen_timeouts: list[float] = []

        class _Slow5sBroker:
            def handle_judge_call(self, method, payload, *, timeout, cancel=None, **kwargs):
                del method, payload
                seen_timeouts.append(float(timeout))
                end = time.monotonic() + 5.0
                while time.monotonic() < end:
                    if cancel is not None and cancel.is_set():
                        break
                    time.sleep(0.05)
                spec = kwargs["spec"]
                fc = {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}
                return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": False}

            def close_session(self, session_id: str) -> int:
                del session_id
                return 0

        mctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=_Slow5sBroker(),
            tool_call_seconds=300.0,
        )
        slow_code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec):\n"
            "        self.spec = spec\n"
            "    def fit(self, history, future=None):\n"
            "        pass\n"
            "    def forecast(self, history, future=None):\n"
            "        return ecogym_models.forecast_tsfm(\n"
            "            'chronos3_cov', history, self.spec, use_raw_history=True\n"
            "        )\n"
        )

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            # Part A: WS-4 EpisodeTools._wall_deadline -> live WS-1 judge_program
            work = root / "ep_work"
            work.mkdir()
            (work / "predictor.py").write_text(slow_code, encoding="utf-8")
            ep_tools = EpisodeTools(
                bench=bench,
                root=work,
                runtime=RUNTIME,
                limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=900.0),
                deadline=clock.now() + 1.8,
                usage=lambda: {},
                event=lambda _k, _b: None,
                model_context=mctx,
            )
            wall_dl_ep = ep_tools._wall_deadline()
            self.assertIsNotNone(wall_dl_ep)
            assert wall_dl_ep is not None
            self.assertLessEqual(wall_dl_ep - time.monotonic(), 2.0)

            t0 = time.monotonic()
            rep_ep, _ = judge_program(
                bench,
                work,
                LOCAL_STAGE,
                RUNTIME,
                limits=ep_tools.limits,
                model_context=mctx,
                wall_deadline=wall_dl_ep,
            )
            elapsed_ep = time.monotonic() - t0
            self.assertLessEqual(elapsed_ep, 2.8, f"EpisodeTools wall_deadline took {elapsed_ep:.2f}s")
            self.assertIn(rep_ep["status"], ("timeout", "fit_timeout"))
            self.assertTrue(rep_ep.get("wall_deadline_exceeded"))
            self.assertTrue(seen_timeouts)
            self.assertLessEqual(seen_timeouts[0], 2.05)

            # Part B: WS-3 EvolverTools._monotonic_wall_deadline -> _judge_template -> live WS-1 judge_program
            seen_timeouts.clear()
            inc = _make_harness(root / "inc", code=slow_code)
            ev_root = root / "ev"
            (ev_root / "work" / "candidates" / "a").mkdir(parents=True, exist_ok=True)
            shutil.copytree(inc.root, ev_root / "work" / "candidates" / "a", dirs_exist_ok=True)
            (ev_root / "work" / "variants").mkdir(parents=True, exist_ok=True)
            ev_tools = EvolverTools(
                root=ev_root,
                incumbent=inc,
                names=("a",),
                tag="v36int",
                smoke=bench,
                others=(),
                runtime=RUNTIME,
                limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=900.0),
                forbidden=(),
                deadline=clock.now() + 16.5,  # 15s reserve -> ~1.5s monotonic wall_deadline
                usage=lambda: {},
                event=lambda _k, _b: None,
                generation=1,
                model_context=mctx,
            )
            wall_dl_ev = ev_tools._monotonic_wall_deadline(reserve_seconds=15.0)
            self.assertIsNotNone(wall_dl_ev)
            t1 = time.monotonic()
            reps_ev = ev_tools._judge_template(
                inc.root / "template",
                ev_root / "checks" / "wall",
                wall_deadline=wall_dl_ev,
            )
            elapsed_ev = time.monotonic() - t1
            self.assertLessEqual(elapsed_ev, 2.8, f"EvolverTools wall_deadline took {elapsed_ev:.2f}s")
            rep_task = reps_ev[bench.task.id]
            self.assertIn(rep_task["status"], ("timeout", "fit_timeout"))
            self.assertTrue(rep_task.get("wall_deadline_exceeded"))

    def test_seam2_evolver_train_standalone_model_invokes_live_ws2_sequence_feasibility_guard(self) -> None:
        """WS-3 EvolverTools.train_standalone_model -> live WS-2 check_sequence_panel_feasibility."""

        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=3622))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = _make_harness(root / "inc")
            art_store = ArtifactStore(root / "arts")

            broker_calls: list[dict[str, Any]] = []

            class _RecordingBroker:
                def train_standalone(self, **kwargs: Any) -> dict[str, Any]:
                    broker_calls.append(dict(kwargs))
                    saved = art_store.save(
                        name=kwargs["name"],
                        kind=kwargs["kind"],
                        trainer=kwargs["trainer"],
                        weights={"w": np.zeros((2,), dtype=np.float32)},
                        train_tasks=tuple(kwargs.get("train_tasks") or ()),
                        feature_schema=dict(kwargs.get("feature_schema") or {}),
                        config=dict(kwargs.get("config") or {}),
                        metrics={"train_loss": 0.1, "val_loss": 0.12},
                        device_used="cpu",
                    )
                    return {
                        "digest": saved["digest"],
                        "name": saved["name"],
                        "kind": saved["kind"],
                        "trainer": saved["trainer"],
                        "primary_weight": saved.get("weights_filename") or "weights.npz",
                        "metrics": {"train_loss": 0.1, "val_loss": 0.12},
                        "action_policy_enforced": True,
                        "device_used": "cpu",
                    }

            mctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_device="cpu",
                    model_max_trains_per_gen=4,
                ),
                broker=_RecordingBroker(),
                artifacts=art_store,
                train_budget_remaining=4,
            )
            ev_root = root / "ev"
            (ev_root / "work" / "candidates" / "a").mkdir(parents=True, exist_ok=True)
            shutil.copytree(inc.root, ev_root / "work" / "candidates" / "a", dirs_exist_ok=True)
            (ev_root / "work" / "variants").mkdir(parents=True, exist_ok=True)
            tools = EvolverTools(
                root=ev_root,
                incumbent=inc,
                names=("a",),
                tag="v36s2",
                smoke=bench,
                others=(),
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 1800.0,
                usage=lambda: {},
                event=lambda _k, _b: None,
                generation=1,
                model_context=mctx,
            )

            # Part A: Infeasible short segmented panel (10x12d -> usable_windows=30 < 64) rejected upfront
            infeasible_item = _make_segmented_panel_item("short_rej", n_segments=10, segment_len=12)
            with (
                mock.patch.object(evolver_mod, "calibration_fit_prefix_data", return_value=infeasible_item),
                self.assertRaises(ToolError) as err_ctx,
            ):
                tools.train_standalone_model(
                    "seq_infeasible",
                    "sequence_forecaster",
                    "dlinear_revin",
                    control_blind=True,
                )
            self.assertIn("short_segmented_panel", str(err_ctx.exception))
            self.assertEqual(len(broker_calls), 0)
            self.assertEqual(mctx.train_budget_remaining, 4)

            # Part B: Clampable short panel (30x12d, default catalog lookback=24 from tuple -> clamped to 7)
            clamp_item = _make_segmented_panel_item("short_clamp", n_segments=30, segment_len=12)
            with (
                mock.patch.object(evolver_mod, "calibration_fit_prefix_data", return_value=clamp_item),
                mock.patch.object(
                    tools,
                    "_evaluate_probe_template",
                    return_value={
                        "status": "ok",
                        "pre_mean": 0.15,
                        "mean": 0.14,
                        "blend_uq_gain": 0.02,
                        "probes": {"pass_rate": 1.0, "passed": True, "all_probes_passed": True},
                        "blend_probe_safe": True,
                    },
                ),
            ):
                res = tools.train_standalone_model(
                    "seq_clamped",
                    "sequence_forecaster",
                    "dlinear_revin",
                    control_blind=True,
                )
            self.assertEqual(len(broker_calls), 1)
            self.assertEqual(broker_calls[0]["config"]["lookback"], 7)
            self.assertEqual(broker_calls[0]["feature_schema"]["lookback"], 7)
            self.assertIn("lookback_clamped_warning", res)
            self.assertIn("24->7", res["lookback_clamped_warning"])
            self.assertEqual(res["sequence_panel_feasibility"]["effective_lookback"], 7)
            self.assertTrue(res["sequence_panel_feasibility"]["feasible"])

    def test_seam3_runner_model_tool_seconds_aggregates_cleanly_through_loop_round_and_relay(self) -> None:
        """WS-4 runner.run_episode model_tool_seconds -> WS-3 loop extraction & round/relay aggregation."""

        bench = synthetic_bench(frame=synthetic_frame(days=20, seed=3623))

        def _make_eval() -> Evaluation:
            n_orig = 8
            origins_stub = SimpleNamespace(
                size=n_orig,
                time=np.arange(n_orig, dtype=np.int64),
                _frame=SimpleNamespace(step="1h"),
            )
            stage = StageData(
                name="model_selection",
                origins=origins_stub,  # type: ignore[arg-type]
                cells=(Cell("signal_a", 1),),
                observed=np.ones((1, n_orig), dtype=np.float64),
                baseline=np.zeros((1, n_orig), dtype=np.float64),
                blocks=np.repeat(np.arange(2, dtype=np.int64), 4),
                scales=np.ones(1, dtype=np.float64),
                weights=np.ones(1, dtype=np.float64),
            )
            return Evaluation(Genome("v36-s3"), stage, np.full((1, n_orig), 0.75), np.zeros(1, dtype=np.int64))

        def _run_one(local_mt: float, scored_mt: float, ledger_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
            scored_ev = _make_eval()
            scored_rep = {
                "stage": "model_selection",
                "judge_protocol": "causal_stream/3",
                "status": "ok",
                "origins": 8,
                "score": 0.25,
                "interval": [0.20, 0.30],
                "coverage": 1.0,
                "cells": [{"cell": "signal_a@1", "skill": 0.25}],
                "fit_seconds": 0.5,
                "seconds": 2.0 + scored_mt,
                "errors": [],
                "stderr": "",
                "forecast_digest": "fd-s3",
                "model_tool_seconds": scored_mt,
                "model_cache_hits": 4,
                "model_cache_misses": 1,
            }
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=ledger_path.parent / "node",
                dsh=ledger_path.parent / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_gw = Gateway(key="k", token="tok", log_path=ledger_path.parent / f"gw_{ledger_path.stem}.jsonl")
            fake_gw.answered = 5

            def _fake_start(
                _b: Any, root_dir: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any
            ) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root_dir / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.1, "status": "ok"},
                    "report": {"stage": LOCAL_STAGE, "score": 0.1, "status": "ok"},
                    "start": True,
                }

            def _fake_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                return Session(
                    status="finished",
                    exit_code=0,
                    killed=False,
                    seconds=60.0,
                    tokens=1000,
                    metered_tokens=400,
                    llm_calls=3,
                    answered_calls=3,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={"dir": str(ledger_path.parent / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    termination_reason="finished",
                )

            orig_init = tools_mod.EpisodeTools.__init__

            def _patched_init(self_t: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self_t, *args, **kwargs)
                self_t.model_tool_seconds = local_mt

            with (
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(runner_mod, "export_visible", return_value={"rows": 50, "boundaries": {}}),
                mock.patch.object(runner_mod, "task_brief", return_value="brief"),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                mock.patch.object(runner_mod, "judge_steady", return_value=(scored_rep, scored_ev)),
                mock.patch.object(runner_mod, "reference_scores", return_value={}),
                mock.patch.object(runner_mod, "save_predictions", return_value=ledger_path.parent / "pred.npz"),
                mock.patch.object(runner_mod, "file_digest", return_value="pred-dig"),
                mock.patch.object(tools_mod.EpisodeTools, "__init__", _patched_init),
            ):
                ret = run_episode(EpisodeConfig(task=bench.task.id, minutes=30.0), ledger_path, bench=bench)
            with Ledger(ledger_path) as ledger:
                fin_events = [e for e in ledger.events() if e.kind == "episode_finished"]
            return ret, dict(fin_events[-1].body)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ret1, ev1 = _run_one(12.4, 5.6, root / "l1.sqlite3")
            ret2, ev2 = _run_one(8.1, 3.9, root / "l2.sqlite3")

            # WS-4 contract verified on both runner return dict and persisted ledger event
            self.assertAlmostEqual(ev1["local_model_tool_seconds"], 12.4, places=3)
            self.assertAlmostEqual(ev1["scored_model_tool_seconds"], 5.6, places=3)
            self.assertAlmostEqual(ev1["model_tool_seconds"], 18.0, places=3)
            self.assertAlmostEqual(ev1["stats"]["model_tool_seconds"], 18.0, places=3)

            # WS-3 loop extraction reads WS-4 runner output & ledger events identically
            ext1 = _extract_episode_model_tool_seconds(ret1, ret1.get("scored"))
            ext2 = _extract_episode_model_tool_seconds(ev2, None)
            self.assertEqual(
                ext1,
                {
                    "model_tool_seconds": 18.0,
                    "local_model_tool_seconds": 12.4,
                    "scored_model_tool_seconds": 5.6,
                },
            )
            self.assertEqual(
                ext2,
                {
                    "model_tool_seconds": 12.0,
                    "local_model_tool_seconds": 8.1,
                    "scored_model_tool_seconds": 3.9,
                },
            )

            # Relay + round aggregation sums fresh entries and strictly excludes reused & ZVP skips
            relay_entries = [
                {"episode": ret1["episode"], "status": "finished", **ext1},
                {
                    "episode": "reused_ep",
                    "status": "finished",
                    "reused": True,
                    "model_tool_seconds": 99.0,
                    "local_model_tool_seconds": 50.0,
                    "scored_model_tool_seconds": 49.0,
                },
            ]
            outer_entries = [
                {"episode": ret2["episode"], "status": "finished", **ext2},
                {
                    "episode": "zvp_ep",
                    "status": "finished",
                    "episode_kind": EpisodeKind.ZVP_COMPUTE_SKIP.value,
                    "model_tool_seconds": 88.0,
                    "local_model_tool_seconds": 40.0,
                    "scored_model_tool_seconds": 48.0,
                },
            ]
            relay_agg = _aggregate_entries_model_tool_seconds(relay_entries)
            round_agg = _aggregate_entries_model_tool_seconds([*relay_entries, *outer_entries])
            self.assertEqual(
                relay_agg,
                {
                    "model_tool_seconds": 18.0,
                    "local_model_tool_seconds": 12.4,
                    "scored_model_tool_seconds": 5.6,
                },
            )
            self.assertEqual(
                round_agg,
                {
                    "model_tool_seconds": 30.0,
                    "local_model_tool_seconds": 20.5,
                    "scored_model_tool_seconds": 9.5,
                },
            )

    def test_seam4_tsfm_auto_masked_warmup_worker_pool_and_online_calibration_with_ws2_universal_sign_artifact(
        self,
    ) -> None:
        """End-to-end WS-1 + WS-2 seam: pooled universal_sign union artifact + _ResidentWorkerPool +
        adapt_artifact_on_history OOD calibration preserving action sign + auto-masked TSFM warmup."""

        shim = _load_shim_module()
        src_items = _make_asymmetric_pair_prefix_items(n_rows=120, horizons=(1, 2), seed=3641, level_shift=0.0)
        tgt_shifted_items = _make_asymmetric_pair_prefix_items(n_rows=140, horizons=(1, 2), seed=3642, level_shift=5.0)

        # Build WS-2 asymmetric union tabular dataset with wildcard universal_sign action_policy
        action_policy = {"*": {"act": "negative"}}
        x_tr, y_tr, schema = build_tabular_train_dataset(
            src_items,
            feature_schema={"action_policy": action_policy},
        )
        self.assertEqual(schema["shared_targets"], ["y0", "y1", "y2", "y3"])
        self.assertEqual(schema["target_onehot_names"], ["y0", "y1", "y2", "y3", "y4"])
        payload = {"X_train": x_tr, "y_train": y_tr}

        orig_cpu_cap = gov_mod.cpu_model_governor().capacity
        gov_mod.cpu_model_governor().configure(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=arts,
                python_executable=sys.executable,
            )
            try:
                self.assertEqual(broker._cpu_pool.max_workers, 2)

                # 1) Train WS-2 pooled universal_sign artifact live through WS-1 ModelBroker
                trained = broker.train_standalone(
                    name="v36-ws2-univ-sign",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data=payload,
                    feature_schema=schema,
                    config={"action_policy": action_policy, "ridge_alpha": 4.0},
                    train_tasks=("task_five", "task_four"),
                    artifacts=arts,
                    timeout=60.0,
                )
                digest = str(trained["digest"])
                self.assertIs(trained["action_policy_enforced"], True, trained)
                self.assertTrue(trained["compiled_policy_proof"]["enforced"])
                self.assertIn("monotone", trained["compiled_policy_proof"]["mechanism"])

                ctx = ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_training_enabled=True,
                        model_pretrained_enabled=True,
                        enabled_models=("builtin_ridge_mlp", "chronos3_cov"),
                    ),
                    allowed_models=("builtin_ridge_mlp", "chronos3_cov"),
                    broker=broker,
                    artifacts=arts,
                )

                # 2) Concurrent stateless serving across WS-1 _ResidentWorkerPool (max_workers=2)
                tgt_item = tgt_shifted_items[0]  # 5-target task including asymmetric y4
                tgt_spec = tgt_item["spec"]
                tgt_vals = tgt_item["values"]
                tgt_cols = tgt_item["columns"]
                tgt_fut = tgt_item["fit_future"]
                tgt_fcols = tgt_item["future_columns"]

                sess_info = broker.register_http_session(context=ctx)
                try:
                    env_patch = {
                        "ECOGYM_JUDGE_MODEL_RPC": "0",
                        "ECOGYM_MODEL_BROKER_URL": sess_info["url"],
                        "ECOGYM_MODEL_BROKER_API_TOKEN": sess_info["token"],
                    }
                    with mock.patch.dict(os.environ, env_patch):
                        def _call_pred(origin: int) -> dict[str, list[float]]:
                            df_h = _FakeDataFrame({c: tgt_vals[: origin + 1, i] for i, c in enumerate(tgt_cols)})
                            df_f = _FakeDataFrame({c: tgt_fut[origin, :, i] for i, c in enumerate(tgt_fcols)})
                            return shim.predict_artifact(digest, df_h, spec=tgt_spec, future=df_f)

                        with ThreadPoolExecutor(max_workers=2) as pool:
                            p_a, p_b = list(pool.map(_call_pred, [40, 41]))
                        for pred_map in (p_a, p_b):
                            self.assertEqual(sorted(pred_map.keys()), ["y0", "y1", "y2", "y3", "y4"])
                            self.assertTrue(all(math.isfinite(v) for vs in pred_map.values() for v in vs))

                        # 3) WS-1 adapt_artifact_on_history + apply_artifact_calibration over live HTTP
                        #    on the +5.0 OOD-shifted 5-target regime (including asymmetric y4)
                        fit_len = 96
                        fit_df = _FakeDataFrame({c: tgt_vals[:fit_len, i] for i, c in enumerate(tgt_cols)})
                        cal = shim.adapt_artifact_on_history(
                            digest,
                            fit_df,
                            tgt_spec,
                            ridge_alpha=8.0,
                            max_origins=48,
                            min_origins=12,
                        )
                        self.assertTrue(cal["calibrated"], cal)
                        for tn in ("y0", "y1", "y2", "y3", "y4"):
                            self.assertIn(tn, cal["params"])
                            for h_params in cal["params"][tn]:
                                self.assertGreaterEqual(h_params["a"], 0.0)

                        # Counterfactual negative action sign preserved on ALL 5 targets (including y4)
                        # AFTER online recalibration!
                        o_chk = 105
                        hist_chk = _FakeDataFrame({c: tgt_vals[: o_chk + 1, i] for i, c in enumerate(tgt_cols)})
                        fut_act0 = _FakeDataFrame({"env0": tgt_fut[o_chk, :, 0], "act": np.zeros(2)})
                        fut_act1 = _FakeDataFrame({"env0": tgt_fut[o_chk, :, 0], "act": np.ones(2)})
                        cal_p0 = shim.apply_artifact_calibration(
                            shim.predict_artifact(digest, hist_chk, spec=tgt_spec, future=fut_act0),
                            cal,
                        )
                        cal_p1 = shim.apply_artifact_calibration(
                            shim.predict_artifact(digest, hist_chk, spec=tgt_spec, future=fut_act1),
                            cal,
                        )
                        for tn in ("y0", "y1", "y2", "y3", "y4"):
                            for hi in range(2):
                                self.assertLessEqual(
                                    cal_p1[tn][hi],
                                    cal_p0[tn][hi] + 1e-6,
                                    f"calibrated universal_sign violated on {tn} h={hi}: {cal_p1[tn]} vs {cal_p0[tn]}",
                                )
                finally:
                    broker.unregister_http_session(sess_info["token"])

                # 4) WS-1 auto-masked TSFM dense warmup + 0-RPC action probe cache reuse on the same broker
                ipc_dir = root / "ipc"
                ipc_dir.mkdir()
                n_fit, n_stage = 32, 30
                f_cols = ["env_forcing", "ctrl_input"]
                cols = ["y_target", "env_forcing", "ctrl_input"]
                tsfm_spec = predictor_spec(_make_control_bench(days=15, seed=3643))
                rng = np.random.default_rng(3644)
                fit_time = np.arange(n_fit, dtype=np.int64)
                fit_vals = np.column_stack([
                    20.0 + rng.normal(0.0, 0.3, n_fit),
                    10.0 + rng.normal(0.0, 0.5, n_fit),
                    (rng.random(n_fit) > 0.6).astype(np.float64),
                ])
                stage_time = np.arange(n_fit, n_fit + n_stage, dtype=np.int64)
                stage_vals = np.column_stack([
                    20.0 + rng.normal(0.0, 0.3, n_stage),
                    10.0 + rng.normal(0.0, 0.5, n_stage),
                    (rng.random(n_stage) > 0.6).astype(np.float64),
                ])
                stage_future = np.zeros((n_stage, 6, 2), dtype=np.float64)
                stage_future[:, :, 0] = 10.0 + rng.normal(0.0, 0.4, (n_stage, 6))
                stage_future[:, :, 1] = (rng.random((n_stage, 6)) > 0.5).astype(np.float64)

                gpu_rpcs: list[dict[str, Any]] = []

                def _fake_worker_call(
                    op: str, meta: dict[str, Any], in_arrays: Any = None, **_kw: Any
                ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
                    params = dict(meta.get("params") or {})
                    gpu_rpcs.append({
                        "op": op,
                        "future_columns": list(params.get("future_columns") or ()),
                        "batch_n": (
                            int(in_arrays["batch_windows"].shape[0])
                            if (in_arrays and "batch_windows" in in_arrays)
                            else 1
                        ),
                    })
                    if in_arrays and "batch_windows" in in_arrays:
                        n_b = int(in_arrays["batch_windows"].shape[0])
                        fc = np.full((n_b, 1, 2), 20.5, dtype=np.float64)
                        return {"device_used": "cpu"}, {"forecasts": np.ascontiguousarray(fc)}
                    return {"device_used": "cpu"}, {"forecasts": np.full((1, 2), 99.0, dtype=np.float64)}

                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call),
                    mock.patch.object(
                        broker,
                        "forecast_tsfm",
                        side_effect=AssertionError("auto-masked future MUST NOT fall back to batch-1 forecast_tsfm"),
                    ),
                ):
                    base_hits = 0
                    base_misses = 0
                    for pos in range(n_stage):
                        masked_fut = stage_future[pos].copy()
                        masked_fut[:, 1] = np.nan  # user masks action column with NaN
                        req_name = f"base_{pos}.npz"
                        np.savez(ipc_dir / req_name, future_covariates=masked_fut)
                        out = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 24,
                                "spec": tsfm_spec,
                                "params": {"future_columns": list(f_cols)},
                                "ipc_file": req_name,
                            },
                            session_id="v36-int-base",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=cols,
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stage_time,
                            stage_values=stage_vals,
                            step="1h",
                            spec=tsfm_spec,
                            position=pos,
                            stage_future=stage_future,
                            future_columns=f_cols,
                        )
                        self.assertTrue(out["ok"], out.get("error"))
                        if out["cache_hit"]:
                            base_hits += 1
                        else:
                            base_misses += 1
                    self.assertEqual(base_misses, 1)
                    self.assertEqual(base_hits, n_stage - 1)

                    # Action-perturbed probe: ctrl_input flipped, still masked -> 0 extra GPU RPCs!
                    probe_future = stage_future.copy()
                    probe_future[:, :, 1] = 1.0 - probe_future[:, :, 1]
                    for pos in range(5):
                        masked_pfut = probe_future[pos].copy()
                        masked_pfut[:, 1] = np.nan
                        req_pname = f"probe_{pos}.npz"
                        np.savez(ipc_dir / req_pname, future_covariates=masked_pfut)
                        out_p = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 24,
                                "spec": tsfm_spec,
                                "params": {"future_columns": list(f_cols)},
                                "ipc_file": req_pname,
                            },
                            session_id="v36-int-probe",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=cols,
                            fit_time=fit_time,
                            fit_values=fit_vals,
                            stage_time=stage_time,
                            stage_values=stage_vals,
                            step="1h",
                            spec=tsfm_spec,
                            position=pos,
                            stage_future=probe_future,
                            future_columns=f_cols,
                        )
                        self.assertTrue(out_p["ok"], out_p.get("error"))
                        self.assertTrue(out_p["cache_hit"])

                self.assertEqual(len(gpu_rpcs), 1, f"expected 1 batched warmup RPC, got {gpu_rpcs}")
                self.assertEqual(gpu_rpcs[0]["batch_n"], n_stage)
                self.assertEqual(gpu_rpcs[0]["future_columns"], ["env_forcing"])
            finally:
                broker.close()
                gov_mod.cpu_model_governor().configure(orig_cpu_cap)


if __name__ == "__main__":
    unittest.main()
