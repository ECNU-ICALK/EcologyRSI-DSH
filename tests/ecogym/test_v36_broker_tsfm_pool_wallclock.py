"""V36 WS-1 regression & reproduction tests:
- Repro-1: Action-masked dense TSFM warmup (auto-detected & explicit mask_future_columns /
  mask_future_roles), action-probe O(1) cache hits, non-action probe exactness, per-session
  tsfm_batch1_storm guard, and bounded multi-worker _ResidentWorkerPool with true parallel
  stateless execution and strict stateful handle affinity.
- Repro-2: Hard wall_deadline ceiling across _JudgeSession / judge_program / judge_steady /
  run_predictor / run_predictor_scenarios and default max_tool_extension cap.
- Repro-4: Causal online target-task artifact recalibration (adapt_artifact_on_history +
  apply_artifact_calibration) via predict_artifact_prefix_oof with provable a >= 0 action
  sign monotonicity and automatic zeroing of negative-skill artifacts.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import governor as gov_mod
from ecogym.episodes import judge as judge_mod
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import Cancelled
from ecogym.episodes.governor import ComputeGovernor
from ecogym.episodes.judge import (
    Limits,
    ProbeScenario,
    _await_predictor_reply,
    _JudgeSession,
    judge_program,
    judge_steady,
    predictor_spec,
    run_predictor_scenarios,
    stage_stream,
)
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import (
    ModelBroker,
    _ResidentWorker,
    _ResidentWorkerPool,
)
from ecogym.episodes.models.cache import ModelCache
from ecogym.episodes.models.client_shim import generate_client_shim_source
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.evaluation.harness import Bench
from ecogym.task.spec import GateSpec, ProtocolSpec, Target, TaskSpec

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None


class _FakeDataFrame:
    """Lightweight numpy-only DataFrame duck-type matching pandas .columns/.to_numpy/__getitem__."""

    def __init__(self, data: dict[str, np.ndarray | list[float]]) -> None:
        self._data = {str(k): np.asarray(v) for k, v in data.items()}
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
    mod = types.ModuleType("ecogym_models_test_v36")
    exec(compile(generate_client_shim_source(), "ecogym_models.py", "exec"), mod.__dict__)
    return mod


def _build_control_bench(days: int = 30) -> Bench:
    n = days * 24
    rng = np.random.default_rng(3601)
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
        "v36-ctrl-bench",
        "1h",
        [("A", t, {"y_target": y_target, "env_forcing": env_forcing, "ctrl_input": ctrl_input})],
        specs,
    )
    task = TaskSpec(
        id="v36-ctrl-task@1",
        title="V36 synthetic control benchmark",
        dataset="v36-ctrl-bench",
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


class V36ActionMaskedTsfmWarmupTests(unittest.TestCase):
    """Repro-1A / 1B / 1C: Auto-detected & explicit action-masked dense TSFM warmup + storm guard."""

    def _make_stage_fixtures(self, n_fit: int = 40, n_stage: int = 100):
        rng = np.random.default_rng(42)
        columns = ["y_target", "env_forcing", "ctrl_input"]
        future_columns = ["env_forcing", "ctrl_input"]
        spec = {
            "targets": ["y_target"],
            "horizons": [1, 6],
            "columns": [
                {"name": "y_target", "role": "target", "unit": "u", "target": True},
                {"name": "env_forcing", "role": "environment", "unit": "u", "target": False},
                {"name": "ctrl_input", "role": "action", "unit": "u", "target": False},
            ],
            "known_future_columns": list(future_columns),
            "known_future_specs": [
                {"name": "env_forcing", "role": "environment", "unit": "u"},
                {"name": "ctrl_input", "role": "action", "unit": "u"},
            ],
        }
        fit_time = np.arange(n_fit, dtype=np.int64)
        stage_time = np.arange(n_fit, n_fit + n_stage, dtype=np.int64)
        fit_values = rng.normal(10.0, 1.0, size=(n_fit, 3))
        stage_values = rng.normal(10.0, 1.0, size=(n_stage, 3))
        stage_future = np.zeros((n_stage, 2, 2), dtype=np.float64)
        stage_future[:, :, 0] = 5.0 + np.arange(n_stage)[:, None] * 0.1
        stage_future[:, :, 1] = 1.0 + (np.arange(n_stage)[:, None] % 3) * 0.5
        # Make one origin naturally NaN in ctrl_input to verify per-session auto-mask stabilization.
        if n_stage > 50:
            stage_future[50, :, 1] = np.nan
        return columns, future_columns, spec, fit_time, fit_values, stage_time, stage_values, stage_future

    def test_auto_detected_nan_action_mask_100_origins_single_warmup_and_probe_cache_reuse(self) -> None:
        columns, future_columns, spec, fit_time, fit_values, stage_time, stage_values, stage_future = (
            self._make_stage_fixtures(n_fit=40, n_stage=100)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            worker_calls: list[dict] = []

            def _fake_worker_call(op, meta, in_arrays=None, **kwargs):
                worker_calls.append({
                    "op": op,
                    "params": dict(meta.get("params") or {}),
                    "has_future": "future_covariates" in (in_arrays or {}),
                    "future_shape": (
                        tuple(in_arrays["future_covariates"].shape)
                        if (in_arrays and "future_covariates" in in_arrays)
                        else None
                    ),
                    "batch_n": (
                        int(in_arrays["batch_windows"].shape[0])
                        if (in_arrays and "batch_windows" in in_arrays)
                        else 1
                    ),
                })
                if in_arrays and "batch_windows" in in_arrays:
                    n_b = int(in_arrays["batch_windows"].shape[0])
                    if "future_covariates" in in_arrays:
                        fc = in_arrays["future_covariates"][:, :, 0:1].transpose(0, 2, 1) * 0.25
                    else:
                        fc = np.full((n_b, 1, 2), 7.0, dtype=np.float64)
                    return {"device_used": "cpu"}, {"forecasts": np.ascontiguousarray(fc, dtype=np.float64)}
                return {"device_used": "cpu"}, {"forecasts": np.full((1, 2), 99.0, dtype=np.float64)}

            try:
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call),
                    mock.patch.object(
                        broker,
                        "forecast_tsfm",
                        side_effect=AssertionError("auto-masked future MUST NOT fall back to batch-1 forecast_tsfm"),
                    ),
                ):
                    hits = 0
                    misses = 0
                    main_outputs: dict[int, list[float]] = {}
                    for pos in range(100):
                        masked_fut = stage_future[pos].copy()
                        masked_fut[:, 1] = np.nan  # Predictor masks ctrl_input = NaN!
                        req_name = f"req_{pos}.npz"
                        np.savez(ipc_dir / req_name, future_covariates=masked_fut)
                        resp = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 32,
                                "spec": spec,
                                "params": {"future_columns": list(future_columns)},
                                "ipc_file": req_name,
                            },
                            session_id="sess-repro1",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=columns,
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            step="1h",
                            spec=spec,
                            position=pos,
                            stage_future=stage_future,
                            future_columns=future_columns,
                        )
                        self.assertTrue(resp["ok"], resp.get("error"))
                        if resp["cache_hit"]:
                            hits += 1
                        else:
                            misses += 1
                        main_outputs[pos] = list(resp["result"]["forecasts"]["y_target"])

                    # 100 origins -> 1 batched dense warmup + 99 O(1) RAM hits (including pos=50!)
                    self.assertEqual(misses, 1)
                    self.assertEqual(hits, 99)
                    self.assertEqual(len(worker_calls), 1)
                    self.assertEqual(worker_calls[0]["batch_n"], 100)
                    self.assertEqual(worker_calls[0]["future_shape"], (100, 2, 1))
                    self.assertEqual(worker_calls[0]["params"].get("future_columns"), ["env_forcing"])

                    # Action-perturbation probe: ctrl_input changed massively -> 0 extra GPU calls!
                    act_probe_fut = stage_future.copy()
                    act_probe_fut[:, :, 1] += 50.0
                    probe_pos = np.array([10, 30, 50, 70], dtype=np.int64)
                    for pos in probe_pos.tolist():
                        masked_fut = act_probe_fut[pos].copy()
                        masked_fut[:, 1] = np.nan
                        req_name = f"act_probe_{pos}.npz"
                        np.savez(ipc_dir / req_name, future_covariates=masked_fut)
                        resp = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 32,
                                "spec": spec,
                                "params": {"future_columns": list(future_columns)},
                                "ipc_file": req_name,
                            },
                            session_id="sess-repro1",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=columns,
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            step="1h",
                            spec=spec,
                            position=pos,
                            stage_future=act_probe_fut,
                            future_columns=future_columns,
                            probe_positions=probe_pos,
                        )
                        self.assertTrue(resp["ok"], resp.get("error"))
                        self.assertTrue(resp["cache_hit"], "action probe MUST hit dense cache with 0 GPU calls")
                        self.assertEqual(resp["result"]["forecasts"]["y_target"], main_outputs[pos])
                    self.assertEqual(len(worker_calls), 1, "action perturbation must trigger 0 extra GPU calls")

                    # Explicit mask_future_columns & mask_future_roles (NO future array!) hit the EXACT SAME cache!
                    for explicit_params in (
                        {"masked_future_columns": ["ctrl_input"]},
                        {"mask_future_roles": ["action"]},
                    ):
                        resp_exp = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 32,
                                "spec": spec,
                                "params": explicit_params,
                            },
                            session_id="sess-repro1-exp",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=columns,
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            step="1h",
                            spec=spec,
                            position=25,
                            stage_future=stage_future,
                            future_columns=future_columns,
                        )
                        self.assertTrue(resp_exp["ok"], resp_exp.get("error"))
                        self.assertTrue(resp_exp["cache_hit"], f"explicit {explicit_params} must share dense cache")
                        self.assertEqual(resp_exp["result"]["forecasts"]["y_target"], main_outputs[25])
                    self.assertEqual(len(worker_calls), 1)

                    # Dropped-column subset (fut_df.drop(columns=["ctrl_input"])) ALSO shares the exact same cache!
                    sub_env = stage_future[25][:, :1].copy()
                    np.savez(ipc_dir / "drop_25.npz", future_covariates=sub_env)
                    resp_drop = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 32,
                            "spec": spec,
                            "params": {"future_columns": ["env_forcing"]},
                            "ipc_file": "drop_25.npz",
                        },
                        session_id="sess-repro1-drop",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=columns,
                        fit_time=fit_time,
                        fit_values=fit_values,
                        stage_time=stage_time,
                        stage_values=stage_values,
                        step="1h",
                        spec=spec,
                        position=25,
                        stage_future=stage_future,
                        future_columns=future_columns,
                    )
                    self.assertTrue(resp_drop["ok"], resp_drop.get("error"))
                    self.assertTrue(resp_drop["cache_hit"])
                    self.assertEqual(len(worker_calls), 1)

                    # Non-action environment probe: env_forcing perturbed -> exact sparse probe inference!
                    env_probe_fut = stage_future.copy()
                    env_probe_fut[:, :, 0] += 100.0
                    masked_env_p = env_probe_fut[10].copy()
                    masked_env_p[:, 1] = np.nan
                    np.savez(ipc_dir / "env_probe_10.npz", future_covariates=masked_env_p)
                    resp_env = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 32,
                            "spec": spec,
                            "params": {"future_columns": list(future_columns)},
                            "ipc_file": "env_probe_10.npz",
                        },
                        session_id="sess-repro1",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=columns,
                        fit_time=fit_time,
                        fit_values=fit_values,
                        stage_time=stage_time,
                        stage_values=stage_values,
                        step="1h",
                        spec=spec,
                        position=10,
                        stage_future=env_probe_fut,
                        future_columns=future_columns,
                        probe_positions=probe_pos,
                    )
                    self.assertTrue(resp_env["ok"], resp_env.get("error"))
                    self.assertFalse(resp_env["cache_hit"])
                    self.assertEqual(len(worker_calls), 2)
                    self.assertEqual(worker_calls[1]["batch_n"], len(probe_pos))
                    self.assertEqual(worker_calls[1]["future_shape"], (len(probe_pos), 2, 1))
                    self.assertGreater(
                        resp_env["result"]["forecasts"]["y_target"][0],
                        main_outputs[10][0] + 20.0,
                    )

                    # Masking ALL future columns drops stage_future cleanly and runs past-only dense warmup!
                    resp_all = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 32,
                            "spec": spec,
                            "params": {"masked_future_columns": ["ctrl_input", "env_forcing"]},
                        },
                        session_id="sess-repro1-all",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=columns,
                        fit_time=fit_time,
                        fit_values=fit_values,
                        stage_time=stage_time,
                        stage_values=stage_values,
                        step="1h",
                        spec=spec,
                        position=5,
                        stage_future=stage_future,
                        future_columns=future_columns,
                    )
                    self.assertTrue(resp_all["ok"], resp_all.get("error"))
                    self.assertFalse(resp_all["cache_hit"])
                    self.assertEqual(len(worker_calls), 3)
                    self.assertFalse(worker_calls[2]["has_future"])
            finally:
                broker.close()

    def test_end_to_end_sandboxed_judge_program_action_masked_tsfm_single_warmup(self) -> None:
        if not HAVE_SANDBOX:
            self.skipTest("sandbox/runtime unavailable")
        assert RUNTIME is not None
        bench = _build_control_bench(days=15)
        stream, _ = stage_stream(bench, "calibration_uq")
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            warmup_calls: list[dict] = []

            def _fake_worker_call(op, meta, in_arrays=None, **kwargs):
                batch_n = (
                    int(in_arrays["batch_windows"].shape[0])
                    if (in_arrays and "batch_windows" in in_arrays)
                    else 1
                )
                warmup_calls.append({
                    "op": op,
                    "batch_n": batch_n,
                    "future_cols": list((meta.get("params") or {}).get("future_columns") or ()),
                })
                n_b = int(in_arrays["batch_windows"].shape[0])
                fc = np.full((n_b, 1, 2), 20.0, dtype=np.float64)
                if "future_covariates" in in_arrays:
                    fc = fc + 0.5 * in_arrays["future_covariates"][:, :2, 0:1].transpose(0, 2, 1)
                return {"device_used": "cpu"}, {"forecasts": np.ascontiguousarray(fc, dtype=np.float64)}

            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                allowed_models=("chronos3_cov",),
                broker=broker,
            )
            prog = root / "prog_nan_mask"
            prog.mkdir()
            (prog / "predictor.py").write_text(
                "import numpy as np\n"
                "import ecogym_models\n"
                "class Predictor:\n"
                "    def __init__(self, spec):\n"
                "        self.spec = spec\n"
                "    def fit(self, history, future=None):\n"
                "        pass\n"
                "    def forecast(self, history, future=None):\n"
                "        fut_m = future.copy()\n"
                "        fut_m['ctrl_input'] = np.nan\n"
                "        return ecogym_models.forecast_tsfm(\n"
                "            'chronos3_cov', history, self.spec, use_raw_history=True, future=fut_m\n"
                "        )\n",
                encoding="utf-8",
            )
            act_pert = stream.stage_future.copy()
            assert act_pert is not None
            act_pert[:, :, 1] += 10.0
            scen = ProbeScenario(ask=stream.ask[:3], stage_future=act_pert)
            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker_call):
                    rep, _, probe_runs = judge_program(
                        bench,
                        prog,
                        "calibration_uq",
                        RUNTIME,
                        limits=Limits(fit_seconds=30.0, forecast_seconds=15.0, total_seconds=120.0),
                        model_context=ctx,
                        probe_scenarios=[scen],
                        check_runtime_diagnostics=False,
                    )
                self.assertEqual(rep["status"], "ok", rep.get("stderr") or rep.get("errors"))
                self.assertEqual(rep["model_cache_misses"], 1)
                self.assertEqual(rep["model_cache_hits"], int(stream.time.size) - 1)
                self.assertGreaterEqual(rep["model_cache_hits"], 8)
                self.assertEqual(len(warmup_calls), 1, f"expected 1 total GPU warmup incl action probe: {warmup_calls}")
                self.assertEqual(warmup_calls[0]["future_cols"], ["env_forcing"])
                self.assertEqual(len(probe_runs), 1)
                self.assertEqual(probe_runs[0].model_cache_misses, 0)
            finally:
                broker.close()

    def test_client_shim_mask_future_roles_and_columns_judge_and_array_modes(self) -> None:
        shim = _load_shim_module()
        spec = {
            "targets": ["y_target"],
            "horizons": [1, 6],
            "columns": [
                {"name": "y_target", "role": "target"},
                {"name": "env_forcing", "role": "weather_forcing"},
                {"name": "ctrl_a", "role": "control_setpoint"},
                {"name": "ctrl_b", "role": "action"},
            ],
            "known_future_columns": ["env_forcing", "ctrl_a", "ctrl_b"],
        }
        hist_df = _FakeDataFrame({
            "y_target": np.linspace(1.0, 10.0, 20),
            "env_forcing": np.linspace(5.0, 15.0, 20),
            "ctrl_a": np.zeros(20),
            "ctrl_b": np.ones(20),
        })
        fut_df = _FakeDataFrame({
            "env_forcing": [16.0, 17.0],
            "ctrl_a": [1.0, 2.0],
            "ctrl_b": [3.0, 4.0],
        })

        seen_calls: list[tuple[str, dict, dict | None]] = []

        def _fake_dispatch(method, payload, arrays=None):
            seen_calls.append((method, dict(payload), dict(arrays) if arrays is not None else None))
            return {"forecasts": {"y_target": [1.5, 2.5]}}, {}

        # 1) Judge mode with mask_future_roles=["action"] and NO future -> raw_history, zero array payload!
        with (
            mock.patch.dict(os.environ, {"ECOGYM_JUDGE_MODEL_RPC": "1"}),
            mock.patch.object(shim, "_dispatch", side_effect=_fake_dispatch),
        ):
            out = shim.forecast_tsfm(
                "chronos3_cov",
                hist_df,
                spec,
                mask_future_roles=["action"],
            )
            self.assertEqual(out, {"y_target": [1.5, 2.5]})
            self.assertEqual(len(seen_calls), 1)
            method, payload, arrays = seen_calls[0]
            self.assertEqual(method, "forecast_tsfm")
            self.assertEqual(payload["source"], "raw_history")
            self.assertEqual(payload["params"]["masked_future_columns"], ["ctrl_a", "ctrl_b"])
            self.assertIsNone(arrays)

            # 2) Explicit mask_future_columns + mask_future_roles unioned & sorted
            seen_calls.clear()
            shim.forecast_tsfm(
                "chronos3_cov",
                hist_df,
                spec,
                mask_future_columns=["env_forcing"],
                mask_future_roles=["action"],
            )
            self.assertEqual(
                seen_calls[0][1]["params"]["masked_future_columns"],
                ["ctrl_a", "ctrl_b", "env_forcing"],
            )

        # 3) HTTP / array mode drops masked columns cleanly from future_covariates and future_columns!
        seen_calls.clear()
        with (
            mock.patch.dict(os.environ, {"ECOGYM_JUDGE_MODEL_RPC": "0"}),
            mock.patch.object(shim, "_dispatch", side_effect=_fake_dispatch),
        ):
            shim.forecast_tsfm(
                "chronos3_cov",
                hist_df,
                spec,
                future=fut_df,
                mask_future_roles=["action"],
            )
            self.assertEqual(len(seen_calls), 1)
            _, payload_arr, arrays_arr = seen_calls[0]
            self.assertEqual(payload_arr["source"], "array")
            self.assertEqual(payload_arr["params"]["masked_future_columns"], ["ctrl_a", "ctrl_b"])
            self.assertEqual(payload_arr["params"]["future_columns"], ["env_forcing"])
            assert arrays_arr is not None
            self.assertEqual(arrays_arr["future_covariates"].shape, (2, 1))
            np.testing.assert_allclose(arrays_arr["future_covariates"][:, 0], [16.0, 17.0])

    def test_batch1_storm_diagnostic_guard_emits_after_16_uncached_dynamic_future_misses(self) -> None:
        columns, future_columns, spec, fit_time, fit_values, stage_time, stage_values, stage_future = (
            self._make_stage_fixtures(n_fit=30, n_stage=25)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                def _fake_single(model_id, hist, sp, **kwargs):
                    return {"y_target": [1.0, 2.0]}, False

                with mock.patch.object(broker, "forecast_tsfm", side_effect=_fake_single):
                    warnings_seen: list[tuple[int, str]] = []
                    for pos in range(20):
                        # Arbitrary dynamic non-NaN mutation at every origin -> genuine batch-1 fallback!
                        dyn_fut = stage_future[pos].copy()
                        dyn_fut[:, 0] = 500.0 + float(pos)
                        req_name = f"dyn_{pos}.npz"
                        np.savez(ipc_dir / req_name, future_covariates=dyn_fut)
                        resp = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 24,
                                "spec": spec,
                                "params": {"future_columns": list(future_columns)},
                                "ipc_file": req_name,
                            },
                            session_id="sess-storm",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=columns,
                            fit_time=fit_time,
                            fit_values=fit_values,
                            stage_time=stage_time,
                            stage_values=stage_values,
                            step="1h",
                            spec=spec,
                            position=pos,
                            stage_future=stage_future,
                            future_columns=future_columns,
                        )
                        self.assertTrue(resp["ok"])
                        if resp.get("warning"):
                            warnings_seen.append((pos, str(resp["warning"])))
                            self.assertIn("tsfm_batch1_storm", resp["warning"])
                            self.assertGreater(resp["tsfm_batch1_storm"]["misses"], 16)
                    # Origins 0..15 (misses 1..16) -> no warning; origins 16..19 (misses 17..20) -> warning!
                    self.assertEqual([p for p, _ in warnings_seen], [16, 17, 18, 19])
            finally:
                broker.close()

        # Verify _await_predictor_reply surfaces broker "warning" into session.model_tool_errors cleanly!
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            stream = SimpleNamespace(
                stage="calibration_uq",
                columns=["y_target"],
                fit_time=np.arange(4, dtype=np.int64),
                fit_values=np.zeros((4, 1)),
                time=np.arange(4, 8, dtype=np.int64),
                values=np.zeros((4, 1)),
                ask=np.arange(4, dtype=np.int64),
                future_columns=(),
                fit_future=None,
                stage_future=None,
                fit_segment_id=None,
                stage_segment_id=None,
            )
            replies = iter([
                {"op": "tool_call", "call_id": "c1", "method": "forecast_tsfm", "payload": {}},
                {"op": "tool_call", "call_id": "c2", "method": "forecast_tsfm", "payload": {}},
                {"op": "forecast", "values": {"y_target": [1.0]}},
            ])
            fake_prog = SimpleNamespace(
                reply=lambda _t, _c: next(replies),
                send=lambda _msg: True,
            )
            warn_msg = "tsfm_batch1_storm: >16 uncached raw_history batch-1 TSFM fallbacks"
            fake_broker = SimpleNamespace(
                handle_judge_call=lambda *a, **k: {
                    "ok": True,
                    "result": {"forecasts": {"y_target": [1.0]}},
                    "cache_hit": False,
                    "warning": warn_msg,
                }
            )
            now0 = time.monotonic()
            fake_session = SimpleNamespace(
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir.resolve(),
                session_id="s-warn",
                broker=fake_broker,
                model_context=None,
                stream=stream,
                step="1h",
                spec={"targets": ["y_target"], "horizons": [1]},
                cancel=None,
                program=fake_prog,
                deadline=now0 + 10.0,
                limit=[now0 + 15.0],
                warmup_call_limit=5.0,
                tool_call_limit=5.0,
                max_tool_extension=5.0,
                tool_extension_used=0.0,
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                collect_stage_telemetry=False,
                stop_if_cancelled=lambda: None,
            )
            out_msg = _await_predictor_reply(fake_session, 5.0, 0)
            self.assertEqual(out_msg, {"op": "forecast", "values": {"y_target": [1.0]}})
            self.assertEqual(fake_session.model_tool_error_count, 0)
            self.assertEqual(fake_session.model_tool_errors, [warn_msg])


class V36MultiWorkerPoolAndAffinityTests(unittest.TestCase):
    """Repro-1D: Bounded multi-worker GPU/CPU pool, true parallel execution, lazy spin-up & handle affinity."""

    @staticmethod
    def _write_sleep_stateful_worker(path: Path) -> Path:
        path.write_text(
            "import json, os, sys, time\n"
            "import numpy as np\n"
            "PID = os.getpid()\n"
            "SESS = {}\n"
            "SEQ = 0\n"
            "sys.stdout.write(json.dumps({'op': 'ready', 'device': 'cuda', 'pid': PID}) + '\\n')\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    msg = json.loads(line)\n"
            "    op = msg.get('op')\n"
            "    if op == 'sleep_stateless':\n"
            "        t0 = time.monotonic()\n"
            "        time.sleep(float(msg.get('sleep', 0.45)))\n"
            "        t1 = time.monotonic()\n"
            "        res = {'pid': PID, 't0': t0, 't1': t1, 'device_used': 'cuda'}\n"
            "    elif op == 'fit_tabular':\n"
            "        SEQ += 1\n"
            "        sid = str(msg.get('session_id') or 'default')\n"
            "        hid = f'h_{PID}_{SEQ}'\n"
            "        time.sleep(float((msg.get('config') or {}).get('sleep', 0.0)))\n"
            "        SESS.setdefault(sid, {})[hid] = float((msg.get('config') or {}).get('bias', PID % 1000))\n"
            "        res = {'handle': hid, 'pid': PID, 'device_used': 'cpu'}\n"
            "    elif op == 'predict_tabular':\n"
            "        sid = str(msg.get('session_id') or 'default')\n"
            "        hid = str(msg.get('handle'))\n"
            "        if hid not in SESS.get(sid, {}):\n"
            "            err_obj = {'id': msg['id'], 'ok': False, 'error': f'missing {hid} on {PID}'}\n"
            "            sys.stdout.write(json.dumps(err_obj) + '\\n')\n"
            "            sys.stdout.flush()\n"
            "            continue\n"
            "        val = SESS[sid][hid]\n"
            "        np.savez(msg['resp_ipc'], predictions=np.array([val], dtype=np.float64))\n"
            "        res = {'pid': PID, 'device_used': 'cpu'}\n"
            "    elif op == 'predict_tabular_batch':\n"
            "        sid = str(msg.get('session_id') or 'default')\n"
            "        handles = msg.get('handles') or []\n"
            "        out_arrs = {}\n"
            "        err = None\n"
            "        for i, hid in enumerate(handles):\n"
            "            if hid not in SESS.get(sid, {}):\n"
            "                err = f'missing {hid} on {PID}'\n"
            "                break\n"
            "            out_arrs[f'pred_{i}'] = np.array([SESS[sid][hid]], dtype=np.float64)\n"
            "        if err is not None:\n"
            "            sys.stdout.write(json.dumps({'id': msg['id'], 'ok': False, 'error': err}) + '\\n')\n"
            "            sys.stdout.flush()\n"
            "            continue\n"
            "        np.savez(msg['resp_ipc'], **out_arrs)\n"
            "        res = {'pid': PID, 'device_used': 'cpu'}\n"
            "    elif op == 'close_session':\n"
            "        sids = msg.get('session_ids') or []\n"
            "        closed = sum(len(SESS.pop(s, {})) for s in sids)\n"
            "        res = {'closed': closed, 'pid': PID}\n"
            "    else:\n"
            "        res = {'pid': PID}\n"
            "    sys.stdout.write(json.dumps({'id': msg['id'], 'ok': True, 'result': res}) + '\\n')\n"
            "    sys.stdout.flush()\n",
            encoding="utf-8",
        )
        return path

    def test_gpu_pool_lazy_spinup_true_2worker_parallelism_and_bounded_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker_script = self._write_sleep_stateful_worker(root / "fake_worker.py")
            orig_gpu_cap = gov_mod.gpu_governor().capacity
            gov_mod.gpu_governor().configure(2)
            broker = ModelBroker(
                device="cuda",
                cache=ModelCache(root / "c"),
                artifacts=ArtifactStore(root / "a"),
                python_executable=sys.executable,
            )
            orig_make = broker._make_resident_worker

            def _make_fake(lane: str, idx: int) -> _ResidentWorker:
                w = orig_make(lane, idx)
                w._worker_script = worker_script
                return w

            broker._make_resident_worker = _make_fake  # type: ignore[method-assign]
            try:
                # 1) Sequential single-job calls lazily spin up ONLY 1 worker!
                r1, _ = broker._worker_call_with_arrays(
                    "sleep_stateless", {"sleep": 0.05}, None, expect_out_arrays=False, lane="gpu"
                )
                r2, _ = broker._worker_call_with_arrays(
                    "sleep_stateless", {"sleep": 0.05}, None, expect_out_arrays=False, lane="gpu"
                )
                self.assertEqual(len(broker._gpu_pool.workers), 1)
                self.assertEqual(r1["pid"], r2["pid"])

                # 2) Two concurrent GPU calls spin up worker 1 and execute genuinely in parallel!
                results: list[dict] = []
                errors: list[BaseException] = []
                barrier = threading.Barrier(2)

                def _run_parallel() -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        res, _ = broker._worker_call_with_arrays(
                            "sleep_stateless",
                            {"sleep": 0.45},
                            None,
                            expect_out_arrays=False,
                            lane="gpu",
                        )
                        results.append(res)
                    except BaseException as exc:
                        errors.append(exc)

                t_start = time.monotonic()
                threads = [threading.Thread(target=_run_parallel) for _ in range(2)]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=10.0)
                wall = time.monotonic() - t_start

                self.assertEqual(errors, [])
                self.assertEqual(len(results), 2)
                self.assertEqual(len(broker._gpu_pool.workers), 2)
                self.assertEqual(len({r["pid"] for r in results}), 2, "must execute on 2 distinct GPU worker PIDs")
                # True overlap: intervals [t0, t1] intersect and total wall < 2 * 0.45s!
                overlap = min(results[0]["t1"], results[1]["t1"]) - max(results[0]["t0"], results[1]["t0"])
                self.assertGreater(overlap, 0.15, f"workers did not overlap in parallel: {results}")
                self.assertLess(wall, 0.85, f"2x0.45s parallel GPU calls took {wall:.2f}s (serialized!)")

                # 3) Bounded pool checkout respects timeout & cancel cleanly when all 2 workers are busy
                pool = _ResidentWorkerPool(
                    "gpu",
                    2,
                    lambda idx: _make_fake("gpu", idx),
                )
                try:
                    idx0, _ = pool.checkout(timeout=2.0)
                    idx1, _ = pool.checkout(timeout=2.0)
                    self.assertEqual({idx0, idx1}, {0, 1})
                    with self.assertRaises(TimeoutError):
                        pool.checkout(timeout=0.15)
                    cancel_ev = threading.Event()
                    cancel_ev.set()
                    with self.assertRaises(RuntimeError):
                        pool.checkout(timeout=2.0, cancel=cancel_ev)
                    pool.release(idx0)
                    pool.release(idx1)
                finally:
                    pool.stop(mark_closed=True)
            finally:
                broker.close()
                gov_mod.gpu_governor().configure(orig_gpu_cap)

    def test_stateful_handle_worker_affinity_across_multi_worker_pool_and_clean_teardown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            worker_script = self._write_sleep_stateful_worker(root / "fake_worker.py")
            orig_cpu_cap = gov_mod.cpu_model_governor().capacity
            gov_mod.cpu_model_governor().configure(2)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "c"),
                artifacts=ArtifactStore(root / "a"),
                python_executable=sys.executable,
            )
            orig_make = broker._make_resident_worker

            def _make_fake(lane: str, idx: int) -> _ResidentWorker:
                w = orig_make(lane, idx)
                w._worker_script = worker_script
                return w

            broker._make_resident_worker = _make_fake  # type: ignore[method-assign]
            try:
                # Fit two handles concurrently so handle_a lands on worker 0 and handle_b lands on worker 1!
                handles_out: dict[str, str] = {}
                errs: list[BaseException] = []
                barrier = threading.Barrier(2)

                def _fit_one(tag: str, bias: float) -> None:
                    try:
                        barrier.wait(timeout=5.0)
                        h, _ = broker.fit_tabular(
                            "builtin_ridge_mlp",
                            np.ones((6, 2)),
                            np.ones((6, 1)),
                            session_id="sess-aff",
                            config={"sleep": 0.25, "bias": bias},
                        )
                        handles_out[tag] = h
                    except BaseException as exc:
                        errs.append(exc)

                t1 = threading.Thread(target=_fit_one, args=("a", 111.0))
                t2 = threading.Thread(target=_fit_one, args=("b", 222.0))
                t1.start()
                t2.start()
                t1.join(timeout=10.0)
                t2.join(timeout=10.0)
                self.assertEqual(errs, [])
                self.assertEqual(len(broker._cpu_pool.workers), 2)
                ha, hb = handles_out["a"], handles_out["b"]

                rec_a = broker._get_handle_record("sess-aff", ha, kind="tabular")
                rec_b = broker._get_handle_record("sess-aff", hb, kind="tabular")
                assert rec_a is not None and rec_b is not None
                self.assertEqual({rec_a["worker_idx"], rec_b["worker_idx"]}, {0, 1})

                # Repeated predict_tabular & mixed-worker predict_tabular_batch route strictly to owning workers!
                pa, _ = broker.predict_tabular(ha, np.zeros((1, 2)), session_id="sess-aff")
                pb, _ = broker.predict_tabular(hb, np.zeros((1, 2)), session_id="sess-aff")
                self.assertAlmostEqual(float(pa[0]), 111.0)
                self.assertAlmostEqual(float(pb[0]), 222.0)

                batch_preds, _ = broker.predict_tabular_batch(
                    [(ha, np.ones((1, 2))), (hb, np.ones((1, 2)))],
                    session_id="sess-aff",
                )
                self.assertAlmostEqual(float(batch_preds[0][0]), 111.0)
                self.assertAlmostEqual(float(batch_preds[1][0]), 222.0)

                # Deferred recycle across BOTH workers: defers while handles live, recycles on close_session!
                stats = broker.recycle_workers_after_package_install()
                self.assertEqual(stats["resident_recycled"], 0)
                self.assertEqual(stats["resident_deferred"], 2)
                workers_before = list(broker._cpu_pool.workers)
                self.assertTrue(all(w.is_alive() for w in workers_before))

                broker.close_session("sess-aff")
                self.assertTrue(all(not w.is_alive() for w in workers_before))
            finally:
                broker.close()
                gov_mod.cpu_model_governor().configure(orig_cpu_cap)


class V36WallDeadlineCeilingTests(unittest.TestCase):
    """Repro-2: Hard wall_deadline ceiling + default max_tool_extension cap."""

    def test_judge_session_max_tool_extension_capped_at_min_total_1200(self) -> None:
        if not HAVE_SANDBOX:
            self.skipTest("no sandbox backend available")
        assert RUNTIME is not None
        bench = _build_control_bench(days=15)
        stream, _ = stage_stream(bench, "calibration_uq")
        spec = predictor_spec(bench)
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            run_dir = Path(tmp) / "p1"
            run_dir.mkdir()
            (run_dir / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, spec): pass\n    def fit(self, h): pass\n",
                encoding="utf-8",
            )
            sess_3600 = _JudgeSession(
                run_dir,
                Path(tmp) / "p1.sb",
                stream,
                spec,
                RUNTIME,
                limits=Limits(total_seconds=3600.0),
                step="1h",
                cancel=None,
            )
            try:
                self.assertEqual(sess_3600.max_tool_extension, 1200.0)
            finally:
                sess_3600.close()

            run_dir2 = Path(tmp) / "p2"
            run_dir2.mkdir()
            (run_dir2 / "predictor.py").write_text(
                "class Predictor:\n    def __init__(self, spec): pass\n    def fit(self, h): pass\n",
                encoding="utf-8",
            )
            sess_300 = _JudgeSession(
                run_dir2,
                Path(tmp) / "p2.sb",
                stream,
                spec,
                RUNTIME,
                limits=Limits(total_seconds=300.0),
                step="1h",
                cancel=None,
            )
            try:
                self.assertEqual(sess_300.max_tool_extension, 300.0)
            finally:
                sess_300.close()

    def test_repro2_judge_program_wall_deadline_cuts_5s_broker_call_under_2_5s(self) -> None:
        if not HAVE_SANDBOX:
            self.skipTest("no sandbox backend available")
        assert RUNTIME is not None
        bench = _build_control_bench(days=15)
        seen_timeouts: list[float] = []

        class _Slow5sBroker:
            def handle_judge_call(self, method, payload, *, timeout, cancel=None, **kwargs):
                seen_timeouts.append(float(timeout))
                # Deliberately sleep up to 5.0s (even if ignoring timeout!) to verify hard wall cutoff.
                end = time.monotonic() + 5.0
                while time.monotonic() < end:
                    if cancel is not None and cancel.is_set():
                        break
                    time.sleep(0.05)
                spec = kwargs["spec"]
                fc = {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}
                return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": False}

            def close_session(self, session_id: str) -> int:
                return 0

        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=_Slow5sBroker(),
            tool_call_seconds=300.0,
        )
        predictor_code = (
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
            program = Path(tmp) / "prog_slow_broker"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")

            t0 = time.monotonic()
            report, _ = judge_program(
                bench,
                program,
                "calibration_uq",
                RUNTIME,
                limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=900.0),
                model_context=ctx,
                wall_deadline=t0 + 2.0,
            )
            elapsed = time.monotonic() - t0
            self.assertLessEqual(elapsed, 2.5, f"wall_deadline=now+2.0 took {elapsed:.2f}s (>2.5s)")
            self.assertIn(report["status"], ("timeout", "fit_timeout"))
            self.assertTrue(report.get("wall_deadline_exceeded"))
            self.assertTrue(seen_timeouts)
            self.assertLessEqual(seen_timeouts[0], 2.05)

            # Expired wall_deadline returns immediately across judge_program, judge_steady, run_predictor_scenarios!
            t_exp = time.monotonic()
            rep_exp, _ = judge_program(
                bench,
                program,
                "calibration_uq",
                RUNTIME,
                limits=Limits(total_seconds=900.0),
                model_context=ctx,
                wall_deadline=t_exp - 1.0,
            )
            self.assertLess(time.monotonic() - t_exp, 0.3)
            self.assertEqual(rep_exp["status"], "timeout")
            self.assertTrue(rep_exp.get("wall_deadline_exceeded"))

            # judge_steady must NOT trigger a second rejudge when wall_deadline_exceeded is True!
            calls = [0]

            def _counting_judge(*a, **k):
                calls[0] += 1
                return judge_program(*a, **k)

            rep_steady, _ = judge_steady(
                bench,
                program,
                "calibration_uq",
                RUNTIME,
                limits=Limits(total_seconds=900.0),
                judge=_counting_judge,
                model_context=ctx,
                wall_deadline=time.monotonic() - 1.0,
            )
            self.assertEqual(calls[0], 1)
            self.assertTrue(rep_steady.get("wall_deadline_exceeded"))

            stream, _ = stage_stream(bench, "calibration_uq")
            scen = ProbeScenario(ask=stream.ask[:2], stage_future=stream.stage_future)
            scen_runs = run_predictor_scenarios(
                program,
                stream,
                [scen],
                predictor_spec(bench),
                RUNTIME,
                limits=Limits(total_seconds=900.0),
                model_context=ctx,
                wall_deadline=time.monotonic() - 1.0,
            )
            self.assertEqual(len(scen_runs), 1)
            self.assertEqual(scen_runs[0].status, "timeout")
            self.assertTrue(scen_runs[0].wall_deadline_exceeded)

    def test_await_predictor_reply_immediate_wall_deadline_and_strict_post_call_clamp(self) -> None:
        stream = SimpleNamespace(
            stage="calibration_uq",
            columns=["y_target"],
            fit_time=np.arange(4, dtype=np.int64),
            fit_values=np.zeros((4, 1)),
            time=np.arange(4, 8, dtype=np.int64),
            values=np.zeros((4, 1)),
            ask=np.arange(4, dtype=np.int64),
            future_columns=(),
            fit_future=None,
            stage_future=None,
            fit_segment_id=None,
            stage_segment_id=None,
        )
        now0 = time.monotonic()
        fake_session = SimpleNamespace(
            models_active=True,
            ipc_dir=None,
            expected_ipc_dir=None,
            session_id="s-exp",
            broker=None,
            model_context=None,
            stream=stream,
            step="1h",
            spec={"targets": ["y_target"], "horizons": [1]},
            cancel=None,
            program=SimpleNamespace(reply=lambda *a: None, send=lambda *a: True),
            deadline=now0 + 100.0,
            wall_deadline=now0 - 0.1,
            wall_deadline_exceeded=False,
            limit=[now0 + 105.0],
            warmup_call_limit=600.0,
            tool_call_limit=300.0,
            max_tool_extension=600.0,
            tool_extension_used=0.0,
            model_tool_seconds=0.0,
            slot_wait_seconds=0.0,
            model_cache_hits=0,
            model_cache_misses=0,
            model_tool_error_count=0,
            model_tool_errors=[],
            last_model_tool_error=None,
            collect_stage_telemetry=False,
            stop_if_cancelled=lambda: None,
        )
        res = _await_predictor_reply(fake_session, 10.0, 0)
        self.assertEqual(res, {"op": "timeout", "wall_deadline_exceeded": True})
        self.assertTrue(fake_session.wall_deadline_exceeded)

        # Also verify call_timeout, session.deadline, and session.limit[0] stay strictly <= wall_deadline
        # BOTH before and after a fast broker tool call!
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            observed: dict[str, float] = {}
            replies = iter([
                {"op": "tool_call", "call_id": "c1", "method": "forecast_tsfm", "payload": {}},
                {"op": "forecast", "values": {"y_target": [1.0]}},
            ])
            now1 = time.monotonic()
            wall_dl = now1 + 3.0

            def _fake_handle(method, payload, *, timeout, **kwargs):
                observed["call_timeout"] = float(timeout)
                observed["limit_during"] = float(live_session.limit[0])
                time.sleep(0.1)
                return {"ok": True, "result": {"forecasts": {"y_target": [1.0]}}, "cache_hit": True}

            live_session = SimpleNamespace(
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir.resolve(),
                session_id="s-clamp",
                broker=SimpleNamespace(handle_judge_call=_fake_handle),
                model_context=None,
                stream=stream,
                step="1h",
                spec={"targets": ["y_target"], "horizons": [1]},
                cancel=None,
                program=SimpleNamespace(reply=lambda _t, _c: next(replies), send=lambda _m: True),
                deadline=wall_dl,
                wall_deadline=wall_dl,
                wall_deadline_exceeded=False,
                limit=[wall_dl],
                warmup_call_limit=600.0,
                tool_call_limit=300.0,
                max_tool_extension=600.0,
                tool_extension_used=0.0,
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                collect_stage_telemetry=False,
                stop_if_cancelled=lambda: None,
            )
            out_ok = _await_predictor_reply(live_session, 10.0, 0)
            self.assertEqual(out_ok, {"op": "forecast", "values": {"y_target": [1.0]}})
            self.assertLessEqual(observed["call_timeout"], 3.05)
            self.assertLessEqual(observed["limit_during"], wall_dl)
            self.assertLessEqual(live_session.deadline, wall_dl)
            self.assertLessEqual(live_session.limit[0], wall_dl)

    def test_external_cancel_aborts_blocked_yield_slot_reacquire_with_distant_wall_deadline(self) -> None:
        """External session.cancel MUST abort blocked yield_slot.__exit__ promptly even with distant wall_deadline."""

        gov = ComputeGovernor(limit=1)
        slot_stolen = threading.Event()
        release_thief = threading.Event()
        thief_done = threading.Event()

        def _steal_slot() -> None:
            with gov.slot():
                slot_stolen.set()
                release_thief.wait(timeout=10.0)
            thief_done.set()

        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            stream = SimpleNamespace(
                stage="calibration_uq",
                columns=["y_target"],
                fit_time=np.arange(4, dtype=np.int64),
                fit_values=np.zeros((4, 1)),
                time=np.arange(4, 8, dtype=np.int64),
                values=np.zeros((4, 1)),
                ask=np.arange(4, dtype=np.int64),
                future_columns=(),
                fit_future=None,
                stage_future=None,
                fit_segment_id=None,
                stage_segment_id=None,
            )
            ext_cancel = threading.Event()
            replies = iter([
                {"op": "tool_call", "call_id": "c1", "method": "forecast_tsfm", "payload": {}},
                {"op": "forecast", "values": {"y_target": [1.0]}},
            ])
            thief = threading.Thread(target=_steal_slot, daemon=True)

            def _broker_steals_slot(*a, **k):
                # While judge has yielded its slot, a sibling thread acquires the only slot so
                # yield_slot.__exit__() blocks waiting to reacquire it!
                thief.start()
                self.assertTrue(slot_stolen.wait(timeout=5.0))
                # Trigger external cancel 0.15s later while yield_slot.__exit__() is blocked.
                threading.Timer(0.15, ext_cancel.set).start()
                return {"ok": True, "result": {"forecasts": {"y_target": [1.0]}}, "cache_hit": True}

            now0 = time.monotonic()
            far_wall_dl = now0 + 60.0
            sess = SimpleNamespace(
                models_active=True,
                ipc_dir=ipc_dir,
                expected_ipc_dir=ipc_dir.resolve(),
                session_id="s-cancel-yield",
                broker=SimpleNamespace(handle_judge_call=_broker_steals_slot),
                model_context=None,
                stream=stream,
                step="1h",
                spec={"targets": ["y_target"], "horizons": [1]},
                cancel=ext_cancel,
                status="ok",
                program=SimpleNamespace(reply=lambda _t, _c: next(replies), send=lambda _m: True),
                deadline=far_wall_dl,
                wall_deadline=far_wall_dl,
                wall_deadline_exceeded=False,
                limit=[far_wall_dl],
                warmup_call_limit=600.0,
                tool_call_limit=300.0,
                max_tool_extension=600.0,
                tool_extension_used=0.0,
                model_tool_seconds=0.0,
                slot_wait_seconds=0.0,
                model_cache_hits=0,
                model_cache_misses=0,
                model_tool_error_count=0,
                model_tool_errors=[],
                last_model_tool_error=None,
                collect_stage_telemetry=False,
                stop_if_cancelled=lambda: None,
            )
            t0 = time.monotonic()
            try:
                with (
                    mock.patch.object(judge_mod, "judge_governor", return_value=gov),
                    gov.slot(),
                    self.assertRaises(Cancelled),
                ):
                    _await_predictor_reply(sess, 10.0, 0)
            finally:
                release_thief.set()
                thief_done.wait(timeout=5.0)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.5, f"external cancel ignored during yield_slot reacquire ({elapsed:.2f}s)")
            self.assertEqual(sess.status, "cancelled")
            self.assertFalse(sess.wall_deadline_exceeded)
            self.assertEqual(gov.in_use, 0)


class V36OnlineArtifactRecalibrationTests(unittest.TestCase):
    """Repro-4: Causal online target-task artifact recalibration via predict_artifact_prefix_oof."""

    def test_adapt_artifact_on_history_reduces_ood_shift_preserves_monotonicity_and_gates_negative_skill(self) -> None:
        shim = _load_shim_module()
        rng = np.random.default_rng(3604)
        n_fit = 160
        n_test = 60
        n_total = n_fit + n_test
        t = np.arange(n_total, dtype=np.float64)
        ctrl = (rng.random(n_total) > 0.5).astype(np.float64)
        signal = 12.0 + 3.0 * np.sin(2.0 * np.pi * t / 24.0) - 1.2 * ctrl + rng.normal(0.0, 0.15, n_total)
        df_fit = _FakeDataFrame({
            "y_target": signal[:n_fit],
            "ctrl_input": ctrl[:n_fit],
        })
        spec = {
            "targets": ["y_target"],
            "horizons": [1, 3],
            "columns": [
                {"name": "y_target", "role": "target"},
                {"name": "ctrl_input", "role": "action"},
            ],
        }

        # Case 1: Shifted & scaled frozen OOD artifact (raw pred has huge +4.0 bias & 1.5x scale error
        # yet preserves true underlying temporal + action dynamics -> calibration fixes OOD collapse!)
        seen_prefix_modes: list[dict] = []

        def _fake_dispatch_shifted(method, payload, arrays=None):
            self.assertEqual(method, "predict_artifact_batch")
            self.assertEqual(payload.get("mode"), "prefix_oof")
            seen_prefix_modes.append(dict(payload))
            assert arrays is not None
            hist = arrays["history"]
            origins = arrays["origin_indices"]
            # Strictly causal check: history sent to broker must NEVER include rows > max(origins)!
            self.assertEqual(hist.shape[0], int(np.max(origins)) + 1)
            outs = []
            for o in origins.tolist():
                p_h1 = (12.0 + 3.0 * math.sin(2.0 * math.pi * (o + 1) / 24.0) - 0.6) * 1.5 + 4.0
                p_h3 = (12.0 + 3.0 * math.sin(2.0 * math.pi * (o + 3) / 24.0) - 0.6) * 1.5 + 4.0
                outs.append({"y_target": [p_h1, p_h3]})
            return {"output_kind": "forecasts", "forecasts_batch": outs}, {}

        with mock.patch.object(shim, "_dispatch", side_effect=_fake_dispatch_shifted):
            cal = shim.adapt_artifact_on_history(
                "art-ood-shifted",
                df_fit,
                spec,
                ridge_alpha=16.0,
                max_origins=96,
                min_origins=12,
            )

        self.assertTrue(cal["calibrated"])
        self.assertEqual(len(seen_prefix_modes), 1, "must invoke prefix_oof in ONE batched RPC")
        self.assertLess(cal["oof_skill_raw"], 0.0, "raw OOD shifted artifact should have negative OOF skill")
        self.assertGreater(cal["oof_skill_calibrated"], 0.25, "calibrated OOF skill should be strongly positive")
        self.assertGreater(cal["recommended_weight"], 0.0)
        for cell_p in cal["params"]["y_target"]:
            self.assertGreaterEqual(cell_p["a"], 0.0)

        # Verify holdout OOD error drops dramatically after apply_artifact_calibration!
        raw_errs = []
        cal_errs = []
        for o in range(n_fit, n_total - 3):
            raw_fc = {
                "y_target": [
                    (12.0 + 3.0 * math.sin(2.0 * math.pi * (o + 1) / 24.0) - 0.6) * 1.5 + 4.0,
                    (12.0 + 3.0 * math.sin(2.0 * math.pi * (o + 3) / 24.0) - 0.6) * 1.5 + 4.0,
                ]
            }
            cal_fc = shim.apply_artifact_calibration(raw_fc, cal)
            y_true = [float(signal[o + 1]), float(signal[o + 3])]
            for hi in range(2):
                raw_errs.append((raw_fc["y_target"][hi] - y_true[hi]) ** 2)
                cal_errs.append((cal_fc["y_target"][hi] - y_true[hi]) ** 2)
        raw_rmse = math.sqrt(float(np.mean(raw_errs)))
        cal_rmse = math.sqrt(float(np.mean(cal_errs)))
        self.assertLess(cal_rmse, 0.25 * raw_rmse, f"expected >=75% OOD RMSE drop: {raw_rmse:.3f} -> {cal_rmse:.3f}")

        # Verify exact counterfactual action sign monotonicity (a >= 0)!
        fc_act_lo = {"y_target": [18.0, 17.5]}
        fc_act_hi = {"y_target": [16.5, 16.0]}  # negative action effect: hi < lo
        cal_lo = shim.apply_artifact_calibration(fc_act_lo, cal)
        cal_hi = shim.apply_artifact_calibration(fc_act_hi, cal)
        for hi in range(2):
            raw_delta = fc_act_hi["y_target"][hi] - fc_act_lo["y_target"][hi]
            cal_delta = cal_hi["y_target"][hi] - cal_lo["y_target"][hi]
            self.assertLess(raw_delta, 0.0)
            self.assertLessEqual(cal_delta, 0.0, "calibration MUST preserve negative action monotonicity")
            self.assertGreaterEqual(raw_delta * cal_delta, 0.0)

        # Case 2: Anti-correlated / negative-skill OOD artifact -> a >= 0 (specifically 0.0) & weight == 0.0!
        def _fake_dispatch_bad(method, payload, arrays=None):
            origins = arrays["origin_indices"]
            outs = []
            for o in origins.tolist():
                bad_p = -3.0 * math.sin(2.0 * math.pi * (o + 1) / 24.0)
                outs.append({"y_target": [bad_p, bad_p]})
            return {"output_kind": "forecasts", "forecasts_batch": outs}, {}

        with mock.patch.object(shim, "_dispatch", side_effect=_fake_dispatch_bad):
            cal_bad = shim.adapt_artifact_on_history(
                "art-ood-inverted",
                df_fit,
                spec,
                ridge_alpha=16.0,
                max_origins=96,
                min_origins=12,
            )

        self.assertTrue(cal_bad["calibrated"])
        for cell_p in cal_bad["params"]["y_target"]:
            self.assertGreaterEqual(cell_p["a"], 0.0, "slope must NEVER go negative even on anti-correlated artifact")
        self.assertEqual(
            cal_bad["recommended_weight"],
            0.0,
            f"negative-skill artifact must auto-gate to recommended_weight=0.0, got {cal_bad}",
        )
        # Even on anti-correlated artifact, apply_artifact_calibration preserves sign monotonicity (delta == 0)!
        bad_lo = shim.apply_artifact_calibration({"y_target": [5.0, 5.0]}, cal_bad)
        bad_hi = shim.apply_artifact_calibration({"y_target": [3.0, 3.0]}, cal_bad)
        for hi in range(2):
            self.assertLessEqual(bad_hi["y_target"][hi] - bad_lo["y_target"][hi], 1e-12)

        # Case 3: Segmented panel strictly respects segment_id (zero cross-segment target pairing)
        seg_df = _FakeDataFrame({
            "y_target": np.concatenate([np.ones(6), np.ones(6) * 100.0]),
            "segment_id": np.concatenate([np.zeros(6, dtype=np.int64), np.ones(6, dtype=np.int64)]),
        })
        seg_spec = {"targets": ["y_target"], "horizons": [5]}
        with mock.patch.object(shim, "_dispatch") as mock_disp:
            cal_seg = shim.adapt_artifact_on_history(
                "art-seg",
                seg_df,
                seg_spec,
                min_origins=2,
            )
            mock_disp.assert_not_called()
            self.assertFalse(cal_seg["calibrated"])
            self.assertEqual(cal_seg["recommended_weight"], 0.0)

    def test_mean_reverting_target_anti_correlated_and_noise_artifacts_gate_to_zero_weight(self) -> None:
        """On a mean-reverting target where constant mean beats persistence, zero/negative-signal artifacts
        must NEVER receive positive recommended_weight via constant-mean intercept calibration."""

        shim = _load_shim_module()
        rng = np.random.default_rng(3611)
        n_fit = 140
        # Mean-reverting i.i.d. target: constant mean RMSE ~ 1.5 strictly beats persistence RMSE ~ 2.12!
        y_mr = 10.0 + rng.normal(0.0, 1.5, n_fit)
        base_rmse = math.sqrt(float(np.mean((y_mr[:-1] - y_mr[1:]) ** 2)))
        mean_rmse = math.sqrt(float(np.mean((np.mean(y_mr) - y_mr[1:]) ** 2)))
        self.assertLess(mean_rmse, base_rmse * 0.85)

        df_mr = _FakeDataFrame({"y_target": y_mr})
        spec = {"targets": ["y_target"], "horizons": [1]}

        # 1) Anti-correlated artifact (a clamped to 0.0, b ~ y_mean) -> must gate to recommended_weight == 0.0!
        def _dispatch_anticorr(method, payload, arrays=None):
            origins = arrays["origin_indices"]
            outs = [{"y_target": [float(-y_mr[o + 1])]} for o in origins.tolist()]
            return {"output_kind": "forecasts", "forecasts_batch": outs}, {}

        with mock.patch.object(shim, "_dispatch", side_effect=_dispatch_anticorr):
            cal_anti = shim.adapt_artifact_on_history(
                "art-mr-anticorr", df_mr, spec, ridge_alpha=16.0, max_origins=96, min_origins=12
            )
        self.assertTrue(cal_anti["calibrated"])
        self.assertEqual(cal_anti["params"]["y_target"][0]["a"], 0.0)
        self.assertLessEqual(cal_anti["oof_skill_calibrated"], 0.0)
        self.assertEqual(cal_anti["recommended_weight"], 0.0)

        # 2) Pure uncorrelated noise artifact -> must gate to recommended_weight == 0.0!
        noise_preds = rng.normal(50.0, 5.0, n_fit)

        def _dispatch_noise(method, payload, arrays=None):
            origins = arrays["origin_indices"]
            outs = [{"y_target": [float(noise_preds[o])]} for o in origins.tolist()]
            return {"output_kind": "forecasts", "forecasts_batch": outs}, {}

        with mock.patch.object(shim, "_dispatch", side_effect=_dispatch_noise):
            cal_noise = shim.adapt_artifact_on_history(
                "art-mr-noise", df_mr, spec, ridge_alpha=16.0, max_origins=96, min_origins=12
            )
        self.assertTrue(cal_noise["calibrated"])
        self.assertGreaterEqual(cal_noise["params"]["y_target"][0]["a"], 0.0)
        self.assertLessEqual(cal_noise["oof_skill_calibrated"], 0.0)
        self.assertEqual(cal_noise["recommended_weight"], 0.0)

    def test_adapt_artifact_on_history_end_to_end_real_broker_prefix_oof(self) -> None:
        """End-to-end Repro-4 over real ModelBroker HTTP + predict_artifact_prefix_oof."""

        shim = _load_shim_module()
        rng = np.random.default_rng(3609)
        # Train a frozen artifact on a source regime (mean ~ 10.0) and adapt it to a shifted
        # target regime (mean ~ 16.0, +6.0 OOD offset!) via real broker predict_artifact_prefix_oof.
        n_src = 96
        t_src = np.arange(n_src, dtype=np.float64)
        x_src = np.sin(2.0 * np.pi * t_src / 12.0)
        y_src = 10.0 + 2.0 * x_src + rng.normal(0.0, 0.05, n_src)

        n_tgt = 140
        t_tgt = np.arange(n_tgt, dtype=np.float64)
        x_tgt = np.sin(2.0 * np.pi * t_tgt / 12.0)
        y_tgt = 16.0 + 2.0 * x_tgt + rng.normal(0.0, 0.05, n_tgt)

        spec = {
            "targets": ["y_target"],
            "horizons": [1],
            "step": "1h",
            "columns": [
                {"name": "y_target", "role": "target"},
                {"name": "env_forcing", "role": "environment"},
            ],
        }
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
                trained = broker.train_standalone(
                    name="v36-ood-shift-art",
                    kind="sequence",
                    trainer="builtin_ridge_mlp",
                    train_data={
                        "history": np.column_stack([y_src, x_src]),
                        "history_columns": ["y_target", "env_forcing"],
                        "spec": spec,
                    },
                    feature_schema={"columns": ["y_target", "env_forcing"]},
                    config={"lookback": 6, "ridge_alpha": 1.0},
                    train_tasks=("src_task",),
                    artifacts=arts,
                    timeout=60.0,
                )
                digest = str(trained["digest"])
                ctx = ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_training_enabled=True,
                        enabled_models=("builtin_ridge_mlp",),
                    ),
                    allowed_models=("builtin_ridge_mlp",),
                    broker=broker,
                    artifacts=arts,
                )
                sess_info = broker.register_http_session(context=ctx)
                try:
                    env_patch = {
                        "ECOGYM_JUDGE_MODEL_RPC": "0",
                        "ECOGYM_MODEL_BROKER_URL": sess_info["url"],
                        "ECOGYM_MODEL_BROKER_API_TOKEN": sess_info["token"],
                    }
                    fit_df = _FakeDataFrame({
                        "y_target": y_tgt[:96],
                        "env_forcing": x_tgt[:96],
                    })
                    with mock.patch.dict(os.environ, env_patch):
                        cal = shim.adapt_artifact_on_history(
                            digest,
                            fit_df,
                            spec,
                            ridge_alpha=8.0,
                            max_origins=48,
                            min_origins=12,
                        )
                        self.assertTrue(cal["calibrated"])
                        self.assertGreaterEqual(cal["params"]["y_target"][0]["a"], 0.0)
                        self.assertGreater(
                            cal["oof_skill_calibrated"],
                            cal["oof_skill_raw"],
                            f"calibration should improve OOF skill on +6.0 OOD shifted target: {cal}",
                        )
                        # Check holdout error reduction on rows 96..138
                        raw_sq = []
                        cal_sq = []
                        for o in range(96, n_tgt - 1):
                            sub_df = _FakeDataFrame({
                                "y_target": y_tgt[: o + 1],
                                "env_forcing": x_tgt[: o + 1],
                            })
                            raw_pred = shim.predict_artifact(digest, sub_df, spec=spec)
                            cal_pred = shim.apply_artifact_calibration(raw_pred, cal)
                            y_next = float(y_tgt[o + 1])
                            raw_sq.append((raw_pred["y_target"][0] - y_next) ** 2)
                            cal_sq.append((cal_pred["y_target"][0] - y_next) ** 2)
                        raw_rmse = math.sqrt(float(np.mean(raw_sq)))
                        cal_rmse = math.sqrt(float(np.mean(cal_sq)))
                        self.assertLess(cal_rmse, raw_rmse * 0.5)
                finally:
                    broker.unregister_http_session(sess_info["token"])
            finally:
                broker.close()


if __name__ == "__main__":
    unittest.main()
