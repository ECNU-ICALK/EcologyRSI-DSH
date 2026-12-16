"""Tests for dual-mode Model-as-Tool judge, governor, sandbox, agent, workspace, tools, runner, history & export."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import agent as agent_module
from ecogym.episodes import judge as judge_module
from ecogym.episodes import runner as runner_module
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import AgentSpec, Session, run_agent, session_env
from ecogym.episodes.export import _episode_meta, sanitize
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.governor import (
    ComputeGovernor,
    SlotCancelled,
    configure_gpu_limit,
    gpu_governor,
    judge_governor,
)
from ecogym.episodes.history import fold_episode
from ecogym.episodes.judge import (
    JUDGE_PROTOCOL,
    JUDGE_PROTOCOL_MODELS,
    REPLY_LIMIT,
    Limits,
    Run,
    calibration_fit_prefix_data,
    calibration_pre_stage,
    judge_program,
    judge_protocol_for,
    report_of,
    stage_stream,
    visible_columns,
)
from ecogym.episodes.models import (
    ModelToolsConfig,
    ModelToolsContext,
    canonical_model_tools_conditions,
    model_tools_digest,
)
from ecogym.episodes.tools import EpisodeTools, StartCache, starting_program
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE, task_brief
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger

from .helpers import synthetic_bench, synthetic_frame

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None
requires_sandbox = unittest.skipUnless(HAVE_SANDBOX, "agent runtime or sandbox-exec not available")


_STUB_JUDGE_SHIM = '''"""Minimal stub ecogym_models shim for causal_stream/3 protocol unit tests."""
import os
import uuid
import numpy as np
import _ecogym_judge_rpc as _rpc


def _ipc_dir():
    return _rpc.ipc_dir


def forecast_tsfm(model_id, history, spec, *, use_raw_history=True, **params):
    payload = {"model_id": model_id, "source": "raw_history" if use_raw_history else "custom", "params": params}
    resp = _rpc.call("forecast_tsfm", payload)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "forecast_tsfm failed")
    return resp["result"]


def fit_tabular(model_id, X_train, y_train, *, config=None, seed=0):
    fname = f"req_{uuid.uuid4().hex[:10]}.npz"
    np.savez(os.path.join(_ipc_dir(), fname), X_train=np.asarray(X_train, dtype=np.float64),
             y_train=np.asarray(y_train, dtype=np.float64))
    resp = _rpc.call("fit_tabular", {"model_id": model_id, "ipc_file": fname, "config": config or {}, "seed": seed})
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "fit_tabular failed")
    return resp["result"]["handle"]


def predict_tabular(handle, X_test):
    fname = f"req_{uuid.uuid4().hex[:10]}.npz"
    np.savez(os.path.join(_ipc_dir(), fname), X_test=np.asarray(X_test, dtype=np.float64))
    resp = _rpc.call("predict_tabular", {"handle": handle, "ipc_file": fname})
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "predict_tabular failed")
    res = resp["result"]
    if "ipc_file" in res:
        with np.load(os.path.join(_ipc_dir(), res["ipc_file"]), allow_pickle=False) as z:
            return z["predictions"].copy()
    if "result_ipc" in res:
        with np.load(os.path.join(_ipc_dir(), res["result_ipc"]), allow_pickle=False) as z:
            return z["predictions"].copy()
    if "predictions_inline" in res:
        raw = res["predictions_inline"]
        arr = np.asarray([np.nan if v is None else v for v in raw], dtype=np.float64)
        shape = res.get("shape")
        return arr.reshape(shape) if shape else arr
    return np.asarray(res["predictions"], dtype=np.float64)


def predict_tabular_batch(requests):
    if not requests:
        return []
    handles = []
    arrays = {}
    for idx, item in enumerate(requests):
        if isinstance(item, dict):
            h, x = item["handle"], item["X_test"]
        else:
            h, x = item
        handles.append(str(h))
        arrays[f"X_{idx}"] = np.asarray(x, dtype=np.float64)
    fname = f"req_{uuid.uuid4().hex[:10]}.npz"
    np.savez(os.path.join(_ipc_dir(), fname), **arrays)
    resp = _rpc.call("predict_tabular_batch", {"handles": handles, "ipc_file": fname})
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "predict_tabular_batch failed")
    res = resp["result"]
    if "predictions_inline_batch" in res:
        out = []
        for entry in res["predictions_inline_batch"]:
            arr = np.asarray([np.nan if v is None else v for v in entry["data"]], dtype=np.float64)
            shape = entry.get("shape")
            out.append(arr.reshape(shape) if shape else arr)
        return out
    with np.load(os.path.join(_ipc_dir(), res["result_ipc"]), allow_pickle=False) as z:
        return [z[f"pred_{idx}"].copy() for idx in range(int(res["count"]))]
'''


def _install_stub_judge_shim(run_dir: Path) -> Path:
    (run_dir / "_ecogym_ipc").mkdir(parents=True, exist_ok=True)
    path = run_dir / "_ecogym_models_shim.py"
    path.write_text(_STUB_JUDGE_SHIM, encoding="utf-8")
    return path


class _FakeJudgeBroker:
    """In-process fake ModelBroker implementing handle_judge_call + close_session."""

    def __init__(
        self,
        *,
        step_delay: float = 0.0,
        on_call=None,
        large_reply_size: int = 0,
        inline_small: bool = False,
    ) -> None:
        self.step_delay = step_delay
        self.on_call = on_call
        self.large_reply_size = large_reply_size
        self.inline_small = inline_small
        self.calls: list[dict] = []
        self.closed_sessions: list[str] = []
        self._warmed_stages: set[tuple[str, str]] = set()
        self._handles: dict[str, dict[str, float]] = {}

    def handle_judge_call(
        self,
        method: str,
        payload: dict,
        *,
        session_id: str,
        ipc_dir: Path,
        stage: str,
        columns: tuple[str, ...],
        fit_time: np.ndarray,
        fit_values: np.ndarray,
        stage_time: np.ndarray,
        stage_values: np.ndarray,
        step: str,
        spec: dict,
        position: int | None,
        context=None,
        timeout: float = 300.0,
        cancel=None,
    ) -> dict:
        self.calls.append({
            "method": method,
            "payload": payload,
            "session_id": session_id,
            "stage": stage,
            "position": position,
            "stage_len": int(stage_time.size),
            "fit_len": int(fit_time.size),
        })
        if callable(self.on_call):
            self.on_call(method, position)
        if self.step_delay > 0 and position == 0:
            time.sleep(self.step_delay)
        if method == "forecast_tsfm":
            key = (stage, str(payload.get("model_id")))
            hit = key in self._warmed_stages
            self._warmed_stages.add(key)
            if position is not None and position >= 0 and np.isfinite(stage_values[position, 0]):
                val = float(stage_values[position, 0])
            else:
                val = 0.0
            out = {t: [val] * len(spec["horizons"]) for t in spec["targets"]}
            return {"ok": True, "result": {"values": out, "warmed_rows": int(stage_time.size)}, "cache_hit": hit}
        if method == "fit_tabular":
            req_path = ipc_dir / str(payload["ipc_file"])
            with np.load(req_path, allow_pickle=False) as z:
                X = z["X_train"]
                y = z["y_train"]
            handle = f"{session_id}:h{len(self._handles)}"
            self._handles[handle] = {"mean": float(np.nanmean(y)), "n": int(X.shape[0])}
            return {"ok": True, "result": {"handle": handle, "rows": int(X.shape[0])}, "cache_hit": False}
        if method == "predict_tabular":
            handle = str(payload["handle"])
            info = self._handles[handle]
            req_path = ipc_dir / str(payload["ipc_file"])
            with np.load(req_path, allow_pickle=False) as z:
                X_test = z["X_test"]
            if self.large_reply_size > 0:
                preds = np.full(self.large_reply_size, info["mean"], dtype=np.float64)
            else:
                preds = np.full(X_test.shape[0], info["mean"], dtype=np.float64)
            if self.inline_small and preds.nbytes < 65536:
                return {
                    "ok": True,
                    "result": {
                        "predictions_inline": [None if not np.isfinite(v) else float(v) for v in preds.ravel()],
                        "shape": list(preds.shape),
                        "dtype": str(preds.dtype),
                    },
                    "cache_hit": True,
                }
            resp_name = f"resp_{len(self.calls)}.npz"
            np.savez(ipc_dir / resp_name, predictions=preds)
            return {"ok": True, "result": {"ipc_file": resp_name}, "cache_hit": True}
        if method == "predict_tabular_batch":
            handles = list(payload.get("handles") or [])
            req_path = ipc_dir / str(payload["ipc_file"])
            preds_list: list[np.ndarray] = []
            with np.load(req_path, allow_pickle=False) as z:
                for idx, handle in enumerate(handles):
                    info = self._handles[str(handle)]
                    X_test = z[f"X_{idx}"]
                    if self.large_reply_size > 0:
                        preds = np.full(self.large_reply_size, info["mean"], dtype=np.float64)
                    else:
                        preds = np.full(X_test.shape[0], info["mean"], dtype=np.float64)
                    preds_list.append(preds)
            total_bytes = sum(arr.nbytes for arr in preds_list)
            if self.inline_small and total_bytes < 65536:
                return {
                    "ok": True,
                    "result": {
                        "count": len(preds_list),
                        "predictions_inline_batch": [
                            {
                                "data": [None if not np.isfinite(v) else float(v) for v in arr.ravel()],
                                "shape": list(arr.shape),
                                "dtype": str(arr.dtype),
                            }
                            for arr in preds_list
                        ],
                    },
                    "cache_hit": True,
                }
            resp_name = f"resp_batch_{len(self.calls)}.npz"
            np.savez(ipc_dir / resp_name, **{f"pred_{i}": arr for i, arr in enumerate(preds_list)})
            return {"ok": True, "result": {"count": len(preds_list), "result_ipc": resp_name}, "cache_hit": True}
        return {"ok": False, "error": f"unknown method {method}"}

    def close_session(self, session_id: str) -> int:
        self.closed_sessions.append(session_id)
        removed = [h for h in list(self._handles) if h.startswith(f"{session_id}:")]
        for h in removed:
            self._handles.pop(h, None)
        return len(removed)


class GovernorModelTests(unittest.TestCase):
    def test_yield_slot_prevents_cpu_judge_starvation(self) -> None:
        gov = ComputeGovernor(limit=1)
        entered_yield = threading.Event()
        cpu_finished = threading.Event()
        gpu_done = threading.Event()
        order: list[str] = []

        def gpu_judge() -> None:
            with gov.slot():
                order.append("gpu_acquired")
                with gov.yield_slot():
                    self.assertEqual(gov.in_use, 0)
                    entered_yield.set()
                    self.assertTrue(cpu_finished.wait(timeout=3.0))
                    order.append("gpu_reacquiring")
                self.assertEqual(gov.in_use, 1)
                order.append("gpu_finished")
                gpu_done.set()

        def cpu_judge() -> None:
            self.assertTrue(entered_yield.wait(timeout=3.0))
            with gov.slot():
                order.append("cpu_ran")
                self.assertEqual(gov.in_use, 1)
            cpu_finished.set()

        t1 = threading.Thread(target=gpu_judge)
        t2 = threading.Thread(target=cpu_judge)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertTrue(gpu_done.is_set())
        self.assertEqual(gov.in_use, 0)
        self.assertEqual(order, ["gpu_acquired", "cpu_ran", "gpu_reacquiring", "gpu_finished"])

    def test_yield_slot_cancel_does_not_corrupt_in_use(self) -> None:
        gov = ComputeGovernor(limit=1)
        cancel = threading.Event()
        with self.assertRaises(SlotCancelled), gov.slot(cancel=cancel):
            self.assertEqual(gov.in_use, 1)
            with gov.yield_slot(cancel=cancel):
                self.assertEqual(gov.in_use, 0)
                cancel.set()
        self.assertEqual(gov.in_use, 0)
        with gov.slot():
            self.assertEqual(gov.in_use, 1)
        self.assertEqual(gov.in_use, 0)

    def test_yield_slot_without_held_slot_is_noop(self) -> None:
        gov = ComputeGovernor(limit=2)
        with gov.yield_slot():
            self.assertEqual(gov.in_use, 0)
        self.assertEqual(gov.in_use, 0)

    def test_gpu_governor_default_and_configure(self) -> None:
        original = gpu_governor().capacity
        try:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ECOGYM_MAX_GPU_JOBS", None)
                configure_gpu_limit(2)
                self.assertEqual(gpu_governor().capacity, 2)
                configure_gpu_limit(1)
                self.assertEqual(gpu_governor().capacity, 1)
            with patch.dict(os.environ, {"ECOGYM_MAX_GPU_JOBS": "3"}):
                configure_gpu_limit(1)
                self.assertEqual(gpu_governor().capacity, 3)
        finally:
            gpu_governor().configure(original)


class CalibrationFitPrefixTests(unittest.TestCase):
    def test_prefix_strictly_before_calibration_pre_and_embargo(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=120))
        pre_built = calibration_pre_stage(bench)
        self.assertIsNotNone(pre_built)
        (pre_start, _pre_end), _ = pre_built
        prefix = calibration_fit_prefix_data(bench)

        self.assertEqual(prefix["stage"], "calibration_fit_prefix")
        self.assertTrue(prefix["has_calibration_pre"])
        self.assertEqual(prefix["pre_start"], pre_start)
        self.assertEqual(prefix["columns"], visible_columns(bench))
        self.assertGreater(prefix["rows"], 0)
        self.assertEqual(prefix["values"].shape, (prefix["rows"], len(prefix["columns"])))
        self.assertEqual(len(prefix["iso_time"]), prefix["rows"])
        self.assertIsNotNone(prefix["fit_last"])
        self.assertLessEqual(int(prefix["time"].max()), int(prefix["fit_last"]))
        self.assertLessEqual(int(prefix["time"].max()) + bench.task.protocol.embargo, pre_start)
        episode = bench.task.episodes[0]
        for forbidden in ("calibration_uq", "model_selection", "validation", "final_test"):
            if forbidden in bench.partitions.intervals and episode in bench.partitions.intervals[forbidden]:
                stage_start = bench.partitions.intervals[forbidden][episode][0]
                self.assertTrue(bool(np.all(prefix["time"] < stage_start)), f"leaked into {forbidden}")

    def test_short_bench_falls_back_to_calibration_fit_without_leaking_later_stages(self) -> None:
        short_bench = synthetic_bench(frame=synthetic_frame(days=20))
        self.assertIsNone(calibration_pre_stage(short_bench))
        prefix = calibration_fit_prefix_data(short_bench)
        self.assertFalse(prefix["has_calibration_pre"])
        self.assertIsNone(prefix["pre_start"])
        self.assertGreater(prefix["rows"], 0)
        episode = short_bench.task.episodes[0]
        fit_start, fit_end = short_bench.partitions.intervals["calibration_fit"][episode]
        self.assertGreaterEqual(int(prefix["time"].min()), fit_start)
        self.assertLess(int(prefix["time"].max()), fit_end)
        uq_start = short_bench.partitions.intervals["calibration_uq"][episode][0]
        self.assertTrue(bool(np.all(prefix["time"] < uq_start)))


class JudgeProtocolAndRunTests(unittest.TestCase):
    def test_protocol_helper_and_run_defaults(self) -> None:
        self.assertEqual(judge_protocol_for(False), "causal_stream/2")
        self.assertEqual(judge_protocol_for(False), JUDGE_PROTOCOL)
        self.assertEqual(judge_protocol_for(True), "causal_stream/3")
        self.assertEqual(judge_protocol_for(True), JUDGE_PROTOCOL_MODELS)

        legacy = Run(np.empty(0), "ok", [], 0.1, 0.5, "")
        self.assertEqual(legacy.protocol, JUDGE_PROTOCOL)
        self.assertEqual(legacy.model_tool_seconds, 0.0)
        self.assertAlmostEqual(legacy.python_seconds, 0.5)
        self.assertEqual(legacy.model_cache_hits, 0)
        self.assertEqual(legacy.model_cache_misses, 0)

        bench = synthetic_bench(frame=synthetic_frame(days=60))
        stage = bench.stage(LOCAL_STAGE)
        ev = judge_module.missing(stage)
        run_b = Run(
            np.empty(0), "ok", [], 0.2, 1.0, "",
            protocol=JUDGE_PROTOCOL_MODELS,
            model_tool_seconds=0.75,
            model_cache_hits=10,
            model_cache_misses=1,
        )
        rep = report_of(bench, ev, run_b)
        self.assertEqual(rep["judge_protocol"], "causal_stream/3")
        self.assertAlmostEqual(rep["model_tool_seconds"], 0.75)
        self.assertAlmostEqual(rep["python_seconds"], 0.25)
        self.assertEqual(rep["model_cache_hits"], 10)
        self.assertEqual(rep["model_cache_misses"], 1)


@requires_sandbox
class JudgeCausalStream3Tests(unittest.TestCase):
    def _bench(self):
        return synthetic_bench(frame=synthetic_frame(days=20))

    def test_mode_b_rpc_in_fit_and_step_pauses_forecast_timer_and_exchanges_large_npz(self) -> None:
        bench = self._bench()
        stream, _ = stage_stream(bench, SCORED_STAGE)
        predictor_code = """
import numpy as np
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self.targets = spec["targets"]
        self.horizons = spec["horizons"]
        self.handle = None
        self.checked_large = False

    def fit(self, history):
        # 200_000 float64s = 1.6 MB (> REPLY_LIMIT = 1_000_000 bytes!)
        X = np.ones((20_000, 10), dtype=np.float64)
        y = np.full(20_000, 1.5, dtype=np.float64)
        self.handle = ecogym_models.fit_tabular("lightgbm", X, y, seed=0)

    def forecast(self, history):
        tsfm = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        if not self.checked_large:
            preds = ecogym_models.predict_tabular(self.handle, np.ones((2, 10), dtype=np.float64))
            assert preds.size == 200_000, f"expected 200000 got {preds.size}"
            self.checked_large = True
        return tsfm["values"]
"""
        broker = _FakeJudgeBroker(step_delay=0.55, large_reply_size=200_000)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov", "lightgbm"),
            ),
            allowed_models=("chronos3_cov", "lightgbm"),
            broker=broker,
            tool_call_seconds=30.0,
        )
        self.assertGreater(200_000 * 8, REPLY_LIMIT)
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "program"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")
            with patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim):
                report, _ = judge_program(
                    bench,
                    program,
                    SCORED_STAGE,
                    RUNTIME,
                    limits=Limits(fit_seconds=30.0, forecast_seconds=0.35, total_seconds=60.0),
                    model_context=ctx,
                )

        self.assertEqual(report["status"], "ok", report.get("stderr") or report.get("errors"))
        self.assertEqual(report["judge_protocol"], JUDGE_PROTOCOL_MODELS)
        self.assertAlmostEqual(report["coverage"], 1.0, places=6)
        self.assertGreaterEqual(report["model_tool_seconds"], 0.5)
        self.assertGreaterEqual(report["model_cache_misses"], 2)
        self.assertGreater(report["model_cache_hits"], 0)
        self.assertEqual(len(broker.closed_sessions), 1)
        self.assertEqual(broker.calls[0]["method"], "fit_tabular")
        self.assertEqual(broker.calls[0]["position"], -1)
        tsfm_positions = [c["position"] for c in broker.calls if c["method"] == "forecast_tsfm"]
        self.assertEqual(tsfm_positions, list(range(stream.time.size)))

    def test_mode_b_judge_yields_cpu_slot_during_broker_call(self) -> None:
        bench = self._bench()
        in_broker = threading.Event()
        cpu_acquired = threading.Event()

        def on_call(method: str, position: int | None) -> None:
            if method == "forecast_tsfm" and position == 0:
                in_broker.set()
                self.assertTrue(cpu_acquired.wait(timeout=5.0), "CPU judge was starved while GPU judge waited!")

        broker = _FakeJudgeBroker(on_call=on_call)
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=broker,
            tool_call_seconds=30.0,
        )
        predictor_code = """
import ecogym_models
class Predictor:
    def __init__(self, spec):
        self.spec = spec
    def fit(self, history):
        pass
    def forecast(self, history):
        return ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)["values"]
"""
        gov = judge_governor()
        original_cap = gov.capacity
        gov.configure(1)
        try:
            with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
                program = Path(tmp) / "program"
                program.mkdir()
                (program / "predictor.py").write_text(predictor_code, encoding="utf-8")

                def cpu_peer() -> None:
                    self.assertTrue(in_broker.wait(timeout=15.0))
                    with gov.slot():
                        cpu_acquired.set()

                peer = threading.Thread(target=cpu_peer)
                peer.start()
                try:
                    with patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim):
                        report, _ = judge_program(
                            bench, program, SCORED_STAGE, RUNTIME, limits=Limits(total_seconds=60.0),
                            model_context=ctx,
                        )
                finally:
                    peer.join(timeout=10.0)
            self.assertEqual(report["status"], "ok", report.get("stderr"))
            self.assertTrue(cpu_acquired.is_set())
            self.assertEqual(len(broker.closed_sessions), 1)
        finally:
            gov.configure(original_cap)

    def test_mode_b_closes_session_even_when_predictor_crashes(self) -> None:
        bench = self._bench()
        broker = _FakeJudgeBroker()
        ctx = ModelToolsContext(
            config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
            allowed_models=("lightgbm",),
            broker=broker,
        )
        predictor_code = """
import numpy as np
import ecogym_models
class Predictor:
    def __init__(self, spec):
        self.spec = spec
    def fit(self, history):
        ecogym_models.fit_tabular("lightgbm", np.ones((4, 2)), np.ones(4))
        raise RuntimeError("intentional fit crash")
    def forecast(self, history):
        return {}
"""
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "program"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")
            with patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim):
                report, _ = judge_program(bench, program, SCORED_STAGE, RUNTIME, model_context=ctx)
        self.assertEqual(report["status"], "fit_failed")
        self.assertEqual(len(broker.closed_sessions), 1)

    def test_real_broker_and_real_client_shim_end_to_end_under_sandbox(self) -> None:
        from ecogym.episodes.models import ArtifactStore, ModelBroker, ModelCache

        bench = self._bench()
        predictor_code = """
import numpy as np
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.targets = spec["targets"]
        self.horizons = spec["horizons"]
        self.handles = {}

    def fit(self, history):
        avail = ecogym_models.list_available()
        assert "builtin_ridge_mlp" in avail.get("allowed_models", []), avail
        for t in self.targets:
            vals = history[t].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            X = np.arange(len(finite) - 1, dtype=np.float64).reshape(-1, 1)
            y = finite[1:]
            if len(y) < 4:
                X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
                y = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
            self.handles[t] = ecogym_models.fit_tabular("builtin_ridge_mlp", X, y, seed=0)

    def forecast(self, history):
        n = float(len(history))
        out = {}
        for t in self.targets:
            X_test = np.array([[n + float(h)] for h in self.horizons], dtype=np.float64)
            preds = ecogym_models.predict_tabular(self.handles[t], X_test)
            out[t] = [float(v) for v in preds[: len(self.horizons)]]
        return out
"""
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp)
            program = base / "program"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(base / "cache"),
                artifacts=ArtifactStore(base / "artifacts"),
                python_executable=RUNTIME.python,
            )
            try:
                ctx = ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=False,
                        model_training_enabled=True,
                        enabled_models=("builtin_ridge_mlp",),
                        model_device="cpu",
                    ),
                    allowed_models=("builtin_ridge_mlp",),
                    broker=broker,
                    cache=broker.cache,
                    artifacts=broker.artifacts,
                    tool_call_seconds=60.0,
                )
                report, _ = judge_program(
                    bench, program, SCORED_STAGE, RUNTIME,
                    limits=Limits(fit_seconds=60.0, forecast_seconds=30.0, total_seconds=120.0),
                    model_context=ctx,
                )
            finally:
                broker.close()
        self.assertEqual(report["status"], "ok", report.get("stderr") or report.get("errors"))
        self.assertEqual(report["judge_protocol"], JUDGE_PROTOCOL_MODELS)
        self.assertAlmostEqual(report["coverage"], 1.0, places=6)
        self.assertGreater(report["model_tool_seconds"], 0.0)
        self.assertGreaterEqual(report["python_seconds"], 0.0)


class SandboxModelToolsTests(unittest.TestCase):
    def test_harden_protected_roots_keeps_model_python_roots_traversable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            os.chmod(base, 0o755)
            eco_home = base / "ecogym_home"
            eco_home.mkdir(mode=0o755)
            opt_py = base / "opt" / "python"
            (opt_py / "bin").mkdir(parents=True, mode=0o755)
            py_bin = opt_py / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(py_bin, 0o755)

            model_root = eco_home / "runtime" / "model-python"
            (model_root / "bin").mkdir(parents=True, mode=0o755)
            model_bin = model_root / "bin" / "python"
            model_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(model_bin, 0o755)

            ledger = eco_home / "ledger.sqlite3"
            ledger.write_text("db", encoding="utf-8")
            os.chmod(ledger, 0o644)
            artifacts_dir = eco_home / "model_artifacts"
            artifacts_dir.mkdir(mode=0o755)

            runtime = sbx.Runtime(
                python=py_bin,
                python_roots=(opt_py,),
                node_root=None,
                dsh=None,
                model_python=model_bin,
                model_python_roots=(model_root,),
            )
            self.assertEqual(runtime.read_roots, (opt_py,))
            with patch.dict(os.environ, {"ECOGYM_HOME": str(eco_home), "ECOGYM_DATA_ROOT": str(base / "missing")}):
                sbx._harden_protected_roots(runtime)
            self.assertEqual(stat.S_IMODE(eco_home.stat().st_mode), 0o711)
            self.assertEqual(stat.S_IMODE((eco_home / "runtime").stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(ledger.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(artifacts_dir.stat().st_mode), 0o700)

    def test_nvidia_devices_accessible_checks_rw_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp)
            self.assertFalse(sbx.nvidia_devices_accessible(uid=1001, gid=1001, dev_root=dev))
            gpu0 = dev / "nvidia0"
            ctl = dev / "nvidiactl"
            gpu0.write_text("", encoding="utf-8")
            ctl.write_text("", encoding="utf-8")
            os.chmod(gpu0, 0o660)
            os.chmod(ctl, 0o660)
            self.assertFalse(sbx.nvidia_devices_accessible(uid=65432, gid=65432, dev_root=dev))
            os.chmod(gpu0, 0o444)
            os.chmod(ctl, 0o444)
            self.assertFalse(sbx.nvidia_devices_accessible(uid=65432, gid=65432, dev_root=dev))
            os.chmod(gpu0, 0o666)
            os.chmod(ctl, 0o666)
            self.assertTrue(sbx.nvidia_devices_accessible(uid=65432, gid=65432, dev_root=dev))

    def test_confine_custom_trainer_seatbelt_sets_mtl_env_and_no_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            work = base / "train_work"
            work.mkdir()
            py_root = base / "py"
            model_root = base / "model_py"
            (py_root / "bin").mkdir(parents=True)
            (model_root / "bin").mkdir(parents=True)
            py_bin = py_root / "bin" / "python"
            model_bin = model_root / "bin" / "python"
            py_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            model_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            rt = sbx.Runtime(
                python=py_bin,
                python_roots=(py_root,),
                node_root=None,
                dsh=None,
                model_python=model_bin,
                model_python_roots=(model_root,),
            )
            profile_path = base / "trainer.sb"
            with (
                patch.object(sbx, "active_backend", return_value=sbx._SEATBELT),
                patch.object(sbx._SEATBELT, "available", return_value=True),
            ):
                cmd = sbx.confine_custom_trainer(work, rt, profile_path, [str(model_bin), "train.py"])
            self.assertEqual(cmd[:3], ["sandbox-exec", "-f", str(profile_path)])
            self.assertIn("MTL_SHADER_CACHE_DISABLE=1", cmd)
            profile_text = profile_path.read_text(encoding="utf-8")
            self.assertIn("(deny network*)", profile_text)
            self.assertIn(str(model_root), profile_text)

    def test_confine_custom_trainer_linux_hides_inaccessible_gpu(self) -> None:
        backend = sbx.UserIsolationBackend()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            work = base / "train_work"
            work.mkdir()
            model_root = base / "model_py"
            (model_root / "bin").mkdir(parents=True)
            model_bin = model_root / "bin" / "python"
            model_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            rt = sbx.Runtime(
                python=model_bin,
                python_roots=(model_root,),
                node_root=None,
                dsh=None,
                model_python=model_bin,
                model_python_roots=(model_root,),
            )
            profile = base / "trainer.sb"
            captured_argv: list[str] = []

            def fake_confine(wd, runtime, bins, pp, argv):
                captured_argv.extend(argv)
                return ["setpriv", "--", *argv]

            with (
                patch.object(sbx, "active_backend", return_value=backend),
                patch.object(sbx, "_sandbox_identity", return_value=("ecogym-agent", 1001, 1001)),
                patch.object(sbx, "nvidia_devices_accessible", return_value=False),
                patch.object(backend, "_confine", side_effect=fake_confine),
            ):
                cmd = sbx.confine_custom_trainer(work, rt, profile, [str(model_bin), "train.py"])
            self.assertIn("CUDA_VISIBLE_DEVICES=", cmd)
            self.assertIn("CUDA_VISIBLE_DEVICES=", captured_argv)


class AgentWorkspaceToolsRunnerTests(unittest.TestCase):
    def test_session_env_mode_a_vs_mode_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work" / "submission").mkdir(parents=True)
            rt = sbx.Runtime(
                python=Path("/opt/py/bin/python"),
                python_roots=(Path("/opt/py"),),
                node_root=Path("/opt/node"),
                dsh=Path("/opt/node/bin/dsh"),
            )
            gw = SimpleNamespace(token="gw-tok", base_url="http://127.0.0.1:9999")

            env_a = session_env(root, rt, gw)
            self.assertEqual(env_a["PYTHONPATH"], str(root / "work" / "submission"))
            self.assertNotIn("ECOGYM_MODEL_BROKER_URL", env_a)
            self.assertNotIn("ECOGYM_MODEL_BROKER_API_TOKEN", env_a)
            self.assertNotIn("ECOGYM_MODEL_BROKER_AUTH_FILE", env_a)

            (root / "pyshims").mkdir()
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True),
                http_url="http://127.0.0.1:45678",
                http_port=45678,
                http_token="broker-secret-token-123456",
            )
            env_b = session_env(root, rt, gw, model_context=ctx)
            self.assertEqual(
                env_b["PYTHONPATH"],
                os.pathsep.join([str(root / "pyshims"), str(root / "work" / "submission")]),
            )
            self.assertEqual(env_b["ECOGYM_MODEL_BROKER_URL"], "http://127.0.0.1:45678")
            self.assertNotIn("ECOGYM_MODEL_BROKER_API_TOKEN", env_b)
            auth_file = Path(env_b["ECOGYM_MODEL_BROKER_AUTH_FILE"])
            self.assertTrue(auth_file.is_file())
            self.assertEqual(auth_file.stat().st_mode & 0o777, 0o600)
            auth_text = auth_file.read_text(encoding="utf-8")
            self.assertEqual(json.loads(auth_text)["ECOGYM_MODEL_BROKER_API_TOKEN"], "broker-secret-token-123456")
            self.assertNotIn("broker-secret-token-123456", json.dumps(sanitize({"raw": auth_text})))

    def test_run_agent_allowlists_broker_port_in_mode_b_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "ep"
            traj = base / "traj"
            script = base / "fake_dsh.sh"
            script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            script.chmod(0o755)
            rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=base,
                dsh=script,
            )
            gw = Gateway(key=None, token="gw-tok", log_path=traj / "llm_calls.jsonl")
            seen_ports: list[list[int]] = []

            def fake_profile(ep_dir, ports, runtime, logs=()):
                seen_ports.append(list(ports))
                return ""

            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True),
                http_url="http://127.0.0.1:54321",
                http_port=54321,
                http_token="tok-123456789012",
            )
            with (
                patch.object(agent_module, "agent_profile", side_effect=fake_profile),
                patch.object(agent_module, "confine_agent", side_effect=lambda *args, **kwargs: args[4]),
                self.assertRaises(agent_module.AgentCrashed),
            ):
                run_agent(
                    root=root,
                    prompt="hi",
                    agent=AgentSpec(model="deepseek-v4-flash", web_search=False),
                    tools=[],
                    gateway=gw,
                    deadline=clock.now() + 30,
                    trajectory=traj,
                    runtime=rt,
                    model_context=ctx,
                )
            self.assertEqual(len(seen_ports), 1)
            self.assertIn(54321, seen_ports[0])

    def test_task_brief_identical_in_mode_a_and_appends_models_in_mode_b(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        dl = clock.now() + 600
        mode_a_none = task_brief(bench, {"scored_days": 10}, minutes=10, tokens=10000, deadline=dl, limits=Limits())
        disabled_ctx = ModelToolsContext(config=ModelToolsConfig(model_tools_enabled=False))
        mode_a_disabled = task_brief(
            bench, {"scored_days": 10}, minutes=10, tokens=10000, deadline=dl, limits=Limits(),
            model_context=disabled_ctx,
        )
        self.assertEqual(mode_a_none, mode_a_disabled)
        self.assertNotIn("ecogym_models", mode_a_none)

        mode_b_ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov", "lightgbm"),
            ),
            allowed_models=("chronos3_cov", "lightgbm"),
        )
        mode_b_text = task_brief(
            bench, {"scored_days": 10}, minutes=10, tokens=10000, deadline=dl, limits=Limits(),
            model_context=mode_b_ctx,
        )
        self.assertTrue(mode_b_text.startswith(mode_a_none))
        self.assertIn("ecogym_models", mode_b_text)
        self.assertIn("chronos3_cov", mode_b_text)
        self.assertIn("lightgbm", mode_b_text)
        self.assertIn("forecast_tsfm", mode_b_text)
        self.assertIn("fit_tabular", mode_b_text)
        self.assertIn("predict_artifact", mode_b_text)

    def test_start_cache_keys_mode_a_compatible_and_isolated_from_mode_b(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=60))
        limits = Limits()
        key_a = StartCache.key(bench, "prog1", limits)
        self.assertEqual(len(key_a), 4)
        self.assertEqual(key_a[3], JUDGE_PROTOCOL)

        cfg_b = ModelToolsConfig(
            model_tools_enabled=True,
            model_pretrained_enabled=True,
            enabled_models=("chronos3_cov",),
        )
        digest_b = model_tools_digest(cfg_b)
        key_b = StartCache.key(bench, "prog1", limits, protocol=JUDGE_PROTOCOL_MODELS, model_tools_digest=digest_b)
        self.assertEqual(len(key_b), 5)
        self.assertEqual(key_b[3], JUDGE_PROTOCOL_MODELS)
        self.assertEqual(key_b[4], digest_b)
        self.assertNotEqual(key_a, key_b)

        cache = StartCache()
        stage = bench.stage(LOCAL_STAGE)
        ev = judge_module.missing(stage)
        rep_a = report_of(bench, ev, Run(np.empty(0), "ok", [], 0.1, 0.2, ""))
        rep_a["coverage"] = 1.0
        rep_a["score"] = 0.1
        rep_b = report_of(bench, ev, Run(np.empty(0), "ok", [], 0.1, 0.2, "", protocol=JUDGE_PROTOCOL_MODELS))
        rep_b["coverage"] = 1.0
        rep_b["score"] = 0.25

        ctx_b = ModelToolsContext(config=cfg_b, allowed_models=("chronos3_cov",))
        cache.get_or_judge(bench, "prog1", limits, lambda: (rep_a, ev))
        self.assertIsNone(cache.peek_local(bench, "prog1", limits, model_context=ctx_b))
        cache.get_or_judge(bench, "prog1", limits, lambda: (rep_b, ev), model_context=ctx_b)
        self.assertAlmostEqual(cache.peek_local(bench, "prog1", limits)["report"]["score"], 0.1)
        self.assertAlmostEqual(cache.peek_local(bench, "prog1", limits, model_context=ctx_b)["report"]["score"], 0.25)

    def test_tools_and_starting_program_forward_model_context_in_mode_b(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=60))
        stage = bench.stage(LOCAL_STAGE)
        ev = judge_module.missing(stage)
        rep = report_of(bench, ev, Run(np.empty(0), "ok", [], 0.1, 0.2, "", protocol=JUDGE_PROTOCOL_MODELS))
        rep["coverage"] = 1.0
        rep["score"] = 0.2
        seen_contexts: list[object] = []

        def fake_judge_program(b, prog, stg, rt, *, limits=None, sealed=None, cancel=None, model_context=None):
            seen_contexts.append(model_context)
            return rep, ev

        cfg_b = ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",))
        ctx_b = ModelToolsContext(config=cfg_b, allowed_models=("builtin_ridge_mlp",))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep"
            programs = Path(tmp) / "programs"
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
            cache = StartCache()
            with patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge_program):
                start = starting_program(
                    bench, root, None, Limits(), programs=programs, cache=cache, model_context=ctx_b,
                )
                self.assertIsNotNone(start)
                tools = EpisodeTools(
                    bench=bench, root=root, runtime=None, limits=Limits(), deadline=clock.now() + 60,
                    usage=dict, event=lambda *_: None, start=start, programs=programs,
                    start_cache=cache, model_context=ctx_b, reuse_local=False,
                )
                tools.evaluate_local()
        self.assertEqual(len(seen_contexts), 2)
        self.assertIs(seen_contexts[0], ctx_b)
        self.assertIs(seen_contexts[1], ctx_b)

    def test_episode_config_and_runner_mode_a_vs_mode_b_events(self) -> None:
        cfg_a = runner_module.EpisodeConfig(task="demo")
        self.assertFalse(cfg_a.model_tools_enabled)
        self.assertEqual(cfg_a.enabled_models, ())
        self.assertEqual(cfg_a.model_device, "auto")
        with self.assertRaises(ValueError):
            runner_module.EpisodeConfig(
                task="demo",
                model_tools_enabled=True,
                model_pretrained_enabled=False,
                model_training_enabled=False,
            )

        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as home:
            runtime = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=Path(home),
                dsh=Path(home) / "dsh",
            )
            gateway = Gateway(key=None, token="t", log_path=Path(home) / "calls.jsonl")
            ledger_path = Path(home) / "ledger.sqlite3"

            def fake_run_agent(**kwargs):
                kwargs["on_start"]({"dsh": "test", "profile": ""})
                kwargs["on_close"]()
                return Session(
                    status="finished", exit_code=0, killed=False, seconds=1.0, tokens=10, metered_tokens=10,
                    llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0, final_text="done",
                    trajectory={"dir": str(kwargs["trajectory"]), "files": {"workspace.tar.gz": "abc"}},
                    activity={},
                )

            with (
                patch.dict(os.environ, {"ECOGYM_HOME": home, "ECOGYM_SCRATCH": str(Path(home) / "scratch")}),
                patch.object(runner_module, "discover_runtime", return_value=runtime),
                patch.object(runner_module, "make_gateway", return_value=gateway),
                patch.object(runner_module, "starting_program", return_value=None),
                patch.object(runner_module, "run_agent", side_effect=fake_run_agent),
            ):
                res_a = runner_module.run_episode(
                    runner_module.EpisodeConfig(task=bench.task.id, minutes=1, tokens=1000),
                    ledger_path,
                    bench=bench,
                )
            with Ledger(ledger_path) as db:
                ev_a = db.events(res_a["episode"])
            rec_a = fold_episode(ev_a)
            self.assertEqual(rec_a["judge_protocol"], JUDGE_PROTOCOL)
            self.assertNotIn("model_tools", ev_a[0].body)
            self.assertIsNone(rec_a["model_tools"])
            self.assertNotIn("model_tools_enabled", _episode_meta(rec_a))

            released = []
            pyshims_installed = []

            class _FakeHttpBroker:
                def register_http_session(self, *, context=None, cancel=None):
                    return {"url": "http://127.0.0.1:41234", "port": 41234, "token": "tok-abc123456789"}

                def unregister_http_session(self, token):
                    released.append(token)

            base_ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    enabled_models=("chronos3_cov",),
                ),
                allowed_models=("chronos3_cov",),
                broker=_FakeHttpBroker(),
            )
            cfg_b = runner_module.EpisodeConfig(
                task=bench.task.id,
                minutes=1,
                tokens=1000,
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            )
            with (
                patch.dict(os.environ, {"ECOGYM_HOME": home, "ECOGYM_SCRATCH": str(Path(home) / "scratch")}),
                patch.object(runner_module, "discover_runtime", return_value=runtime),
                patch.object(runner_module, "make_gateway", return_value=gateway),
                patch.object(runner_module, "starting_program", return_value=None),
                patch.object(runner_module, "run_agent", side_effect=fake_run_agent),
                patch("ecogym.episodes.models.install_pyshim",
                      side_effect=lambda r: pyshims_installed.append(r) or (r / "pyshims" / "ecogym_models.py")),
            ):
                res_b = runner_module.run_episode(cfg_b, ledger_path, bench=bench, model_context=base_ctx)
            with Ledger(ledger_path) as db:
                ev_b = db.events(res_b["episode"])
            rec_b = fold_episode(ev_b)
            self.assertEqual(rec_b["judge_protocol"], JUDGE_PROTOCOL_MODELS)
            self.assertEqual(rec_b["model_tools"], canonical_model_tools_conditions(cfg_b))
            self.assertEqual(rec_b["scored"]["judge_protocol"], JUDGE_PROTOCOL_MODELS)
            self.assertTrue(_episode_meta(rec_b)["model_tools_enabled"])
            self.assertEqual(len(pyshims_installed), 1)
            self.assertEqual(released, ["tok-abc123456789"])


class HistoryAndExportModelTests(unittest.TestCase):
    def test_redact_covers_model_broker_api_token(self) -> None:
        secret = "AbCdEfGhIjKlMnOpQrStUvWx_1234"
        sample = {
            "env": f"ECOGYM_MODEL_BROKER_API_TOKEN={secret}",
            "hdr": f"Authorization: Bearer {secret}",
            "json_line": f'"ECOGYM_MODEL_BROKER_API_TOKEN": "{secret}"',
        }
        cleaned = sanitize(sample)
        text = json.dumps(cleaned)
        self.assertNotIn(secret, text)
        self.assertIn("<redacted>", text)


    def test_is_scalar_only_template_diff_respects_model_tools_json(self) -> None:
        from ecogym.episodes.tools import is_scalar_only_template_diff

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            cand = Path(tmp) / "cand"
            base.mkdir()
            cand.mkdir()
            (base / "predictor.py").write_text("ALPHA = 0.2\n", encoding="utf-8")
            (cand / "predictor.py").write_text("ALPHA = 0.5\n", encoding="utf-8")
            self.assertTrue(is_scalar_only_template_diff(base, cand))

            (base / "model_tools.json").write_text('{"schema": "ecogym.model-tools/1", "pretrained": []}\n')
            (cand / "model_tools.json").write_text(
                '{"schema": "ecogym.model-tools/1", "pretrained": [{"alias": "ts1", "model_id": "chronos2_univar"}]}\n'
            )
            self.assertFalse(is_scalar_only_template_diff(base, cand))

    def test_custom_trainer_env_propagates_cuda_visible_devices_on_linux(self) -> None:
        from ecogym.episodes import sandbox as sb

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            with (
                patch.object(sb.sys, "platform", "linux"),
                patch.object(sb, "active_backend", return_value=None),
                patch.object(sb, "nvidia_devices_accessible", return_value=True),
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}, clear=False),
            ):
                env = sb.custom_trainer_env(work, allow_gpu=True)
            self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "1,2")

    def test_judge_raw_history_subset_spec_and_mode_a_run_episode_rejects_mode_b_harness(self) -> None:
        from ecogym.episodes.models import ModelBroker, ModelCache, ModelToolsConfig, ModelToolsContext
        from ecogym.harness import Harness, fork, resolve, store

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Judge raw_history with custom subset spec slices canonical warmup output cleanly
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                python_executable=sys.executable,
            )
            try:
                dense = np.arange(3 * 2 * 3, dtype=np.float64).reshape(3, 2, 3)
                with patch.object(
                    broker,
                    "warmup_stage_tsfm",
                    return_value={"forecasts": dense, "cache_hit": True, "stage_key": "k"},
                ):
                    ctx = ModelToolsContext.from_config(
                        ModelToolsConfig(
                            model_tools_enabled=True,
                            model_pretrained_enabled=True,
                            enabled_models=("chronos3_cov",),
                        ),
                        cache=broker.cache,
                    )
                    res = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "spec": {"targets": ["y1"], "horizons": [6]},
                        },
                        session_id="s_sub",
                        ipc_dir=root / "ipc",
                        stage="calibration_uq",
                        columns=["y0", "y1"],
                        fit_time=np.arange(5, dtype=np.int64),
                        fit_values=np.ones((5, 2)),
                        stage_time=np.arange(5, 8, dtype=np.int64),
                        stage_values=np.ones((3, 2)),
                        step="1h",
                        spec={"targets": ["y0", "y1"], "horizons": [1, 3, 6]},
                        position=1,
                        context=ctx,
                    )
                self.assertTrue(res["ok"])
                self.assertEqual(list(res["result"]["forecasts"].keys()), ["y1"])
                self.assertEqual(res["result"]["forecasts"]["y1"], [float(dense[1, 1, 2])])
            finally:
                broker.close()

            # 2. Mode A run_episode refuses a Mode B harness that depends on ecogym_models
            bench = synthetic_bench(frame=synthetic_frame(days=20))
            runtime = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=root,
                dsh=root / "dsh",
            )
            with patch.dict(os.environ, {"ECOGYM_HOME": str(root / "home"), "ECOGYM_SCRATCH": str(root / "scratch")}):
                seed = resolve("seed")
                mode_b_dir = root / "h_modeb"
                fork(seed, mode_b_dir)
                manifest_json = json.dumps({
                    "schema": "ecogym.model-tools/1",
                    "pretrained": [{"alias": "ts1", "model_id": "chronos3_cov"}],
                })
                (mode_b_dir / "template" / "model_tools.json").write_text(manifest_json + "\n", encoding="utf-8")
                h_modeb = store(Harness.load(mode_b_dir))
                with (
                    patch.object(runner_module, "discover_runtime", return_value=runtime),
                    self.assertRaisesRegex(ValueError, "Mode A .* cannot run harness"),
                ):
                    runner_module.run_episode(
                        runner_module.EpisodeConfig(
                            task=bench.task.id,
                            harness=h_modeb.digest,
                            model_tools_enabled=False,
                        ),
                        root / "ledger.sqlite3",
                        bench=bench,
                    )

            # 3. Standalone Mode B episode preflight rejects missing model-python unless builtin-only
            cancel_ev = threading.Event()
            with patch("ecogym.episodes.models.catalog.resolve_model_python", return_value=None):
                with self.assertRaisesRegex(ValueError, "ecogym setup --with-models"):
                    runner_module._prepare_episode_model_context(
                        runner_module.EpisodeConfig(task="demo", model_tools_enabled=True),
                        "ep:standalone_b",
                        None,
                        cancel_ev,
                    )
                with patch.object(ModelToolsContext, "from_config", return_value="ok_builtin") as mock_fc:
                    res_ctx = runner_module._prepare_episode_model_context(
                        runner_module.EpisodeConfig(
                            task="demo",
                            model_tools_enabled=True,
                            model_pretrained_enabled=False,
                            model_training_enabled=True,
                            enabled_models=("builtin_ridge_mlp",),
                        ),
                        "ep:standalone_builtin",
                        None,
                        cancel_ev,
                    )
                self.assertEqual(res_ctx, "ok_builtin")
                mock_fc.assert_called_once()


class V14EpisodesJudgeTests(unittest.TestCase):
    def test_builtin_submission_audit_flags_v13_tsfm_latency_kill_switch_and_allows_clean_code(self) -> None:
        from ecogym.episodes.tools import builtin_submission_audit, detect_tsfm_latency_kill_switch

        # 1. Exact V13 5d47f624 suicidal average-latency kill-switch pattern -> MUST flag
        v13_suicidal_src = """
import time
CONFIG = {"tsfm_model": "chronos3_cov", "tsfm_context": 512, "tsfm_max_avg_seconds": 2.5}

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._tsfm_state = {"ok": True, "total": 0.0, "calls": 0}

    def _tsfm(self, history):
        if not self._tsfm_state["ok"]:
            return None
        try:
            import ecogym_models as EM
        except Exception:
            self._tsfm_state["ok"] = False
            return None
        t0 = time.time()
        try:
            out = EM.forecast_tsfm(
                CONFIG["tsfm_model"], history, self.spec,
                use_raw_history=True, context_length=CONFIG["tsfm_context"],
            )
        except Exception:
            self._tsfm_state["ok"] = False
            return None
        dt = time.time() - t0
        st = self._tsfm_state
        st["total"] += dt
        st["calls"] += 1
        if st["calls"] >= 8 and st["total"] / st["calls"] > CONFIG["tsfm_max_avg_seconds"]:
            st["ok"] = False
        return out if isinstance(out, dict) else None
"""
        with tempfile.TemporaryDirectory() as tmp:
            prog = Path(tmp)
            (prog / "predictor.py").write_text(v13_suicidal_src, encoding="utf-8")
            warns = builtin_submission_audit(
                {"status": "ok", "cells": {"y@1": {"skill": 0.25}}},
                {"delta": 0.05},
                program=prog,
            )
        self.assertTrue(warns, "Expected high-priority TSFM latency kill-switch warning")
        self.assertIn("forecast_tsfm", warns[0])
        self.assertIn("model_selection", warns[0])
        self.assertIn("try/except Exception", warns[0])

        # 2. Direct single-call latency kill-switch via time.monotonic() / perf_counter() -> MUST flag
        direct_dt_src = """
from time import perf_counter
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self.use_tsfm = True

    def forecast(self, history):
        if self.use_tsfm:
            t0 = perf_counter()
            out = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
            if perf_counter() - t0 > 3.0:
                self.use_tsfm = False
            return out
        return {}
"""
        self.assertIsNotNone(detect_tsfm_latency_kill_switch(direct_dt_src))

        # 3. List + np.mean average latency including step 1 -> MUST flag
        list_mean_src = """
import time
import numpy as np
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._times = []
        self._tsfm_disabled = False

    def _run_tsfm(self, history):
        t0 = time.monotonic()
        out = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        self._times.append(time.monotonic() - t0)
        if len(self._times) >= 5 and np.mean(self._times) > 2.0:
            self._tsfm_disabled = True
        return out
"""
        self.assertIsNotNone(detect_tsfm_latency_kill_switch(list_mean_src))

        # 4. Clean try/except TSFM usage (even with time.monotonic() in fit()) -> NO false positive
        clean_try_except_src = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._tsfm_ok = True

    def fit(self, history):
        t0 = time.monotonic()
        for alpha in (1.0, 10.0, 100.0):
            if time.monotonic() - t0 > 15.0:
                break

    def _tsfm(self, history):
        if not self._tsfm_ok:
            return None
        try:
            return ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        except Exception:
            self._tsfm_ok = False
            return None
"""
        clean_warns = builtin_submission_audit(
            {"status": "ok", "cells": {"y@1": {"skill": 0.25}}},
            {"delta": 0.05},
            files={"predictor.py": clean_try_except_src},
        )
        self.assertEqual(clean_warns, [])

        # 5. Clean step >= 2 only latency check (strictly excludes step 1 warmup) -> NO false positive
        clean_step2_src = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._calls = 0
        self._warm_total = 0.0
        self._warm_calls = 0
        self._tsfm_ok = True

    def _tsfm(self, history):
        t0 = time.monotonic()
        out = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        dt = time.monotonic() - t0
        self._calls += 1
        if self._calls >= 2:
            self._warm_total += dt
            self._warm_calls += 1
            if self._warm_calls >= 8 and self._warm_total / self._warm_calls > 2.5:
                self._tsfm_ok = False
        return out
"""
        self.assertIsNone(detect_tsfm_latency_kill_switch(clean_step2_src))

        # 6. Clean early-return step 1 skip + telemetry-only logging -> NO false positive
        clean_early_return_src = """
import time
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.spec = spec
        self._calls = 0
        self._tsfm_ok = True
        self._last_dt = 0.0

    def _tsfm(self, history):
        t0 = time.monotonic()
        out = ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True)
        dt = time.monotonic() - t0
        self._last_dt = dt
        self._calls += 1
        if self._calls <= 1:
            return out
        if dt > 2.5:
            self._tsfm_ok = False
        return out
"""
        self.assertIsNone(detect_tsfm_latency_kill_switch(clean_early_return_src))

    def test_prepare_ipc_file_touches_single_file_only_and_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "_ecogym_ipc"
            ipc_dir.mkdir()
            target = ipc_dir / "resp_001.npz"
            sibling = ipc_dir / "other.npz"
            target.write_bytes(b"abc")
            sibling.write_bytes(b"def")
            os.chmod(target, 0o600)
            os.chmod(sibling, 0o600)

            seen_paths: list[Path] = []
            with patch.object(judge_module, "prepare_workspace_tree", side_effect=lambda p: seen_paths.append(Path(p))):
                prepared = judge_module._prepare_ipc_file(ipc_dir, "resp_001.npz")
                self.assertEqual(prepared, target.resolve())
                self.assertEqual(seen_paths, [target.resolve()])
                # Target became readable (0o644) while sibling was NOT touched or walked
                self.assertEqual(stat.S_IMODE(target.stat().st_mode) & 0o644, 0o644)
                self.assertEqual(stat.S_IMODE(sibling.stat().st_mode), 0o600)

                # Traversal and missing files are safely ignored
                self.assertIsNone(judge_module._prepare_ipc_file(ipc_dir, "../escape.npz"))
                self.assertIsNone(judge_module._prepare_ipc_file(ipc_dir, "missing.npz"))
                self.assertEqual(len(seen_paths), 1)

    @requires_sandbox
    def test_judge_inline_small_tensors_skip_prepare_and_predict_tabular_batch_dispatches(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        predictor_code = """
import numpy as np
import ecogym_models

class Predictor:
    def __init__(self, spec):
        self.targets = spec["targets"]
        self.horizons = spec["horizons"]
        self.handles = []

    def fit(self, history):
        X = np.ones((8, 3), dtype=np.float64)
        self.handles = [
            ecogym_models.fit_tabular("lightgbm", X, np.full(8, 1.5), seed=0),
            ecogym_models.fit_tabular("lightgbm", X, np.full(8, 2.5), seed=1),
        ]

    def forecast(self, history):
        x_row = np.ones((len(self.horizons), 3), dtype=np.float64)
        single = ecogym_models.predict_tabular(self.handles[0], x_row)
        batched = ecogym_models.predict_tabular_batch([
            (self.handles[0], x_row),
            (self.handles[1], x_row),
        ])
        assert len(batched) == 2
        assert np.allclose(batched[0], single)
        assert np.allclose(batched[1], 2.5)
        out = {}
        for idx, t in enumerate(self.targets):
            arr = batched[idx % len(batched)]
            out[t] = [float(v) for v in arr[: len(self.horizons)]]
        return out
"""
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "program"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")

            # A) Inline small tensors: ZERO prepare_workspace_tree calls!
            broker_inline = _FakeJudgeBroker(inline_small=True)
            ctx_inline = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
                allowed_models=("lightgbm",),
                broker=broker_inline,
                tool_call_seconds=30.0,
            )
            prep_calls_inline: list[Path] = []
            with (
                patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim),
                patch.object(
                    judge_module, "prepare_workspace_tree", side_effect=lambda p: prep_calls_inline.append(Path(p))
                ),
            ):
                rep_inline, _ = judge_program(
                    bench, program, SCORED_STAGE, RUNTIME,
                    limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=60.0),
                    model_context=ctx_inline,
                )
            self.assertEqual(rep_inline["status"], "ok", rep_inline.get("stderr") or rep_inline.get("errors"))
            self.assertAlmostEqual(rep_inline["coverage"], 1.0, places=6)
            self.assertEqual(prep_calls_inline, [])
            batch_calls = [c for c in broker_inline.calls if c["method"] == "predict_tabular_batch"]
            self.assertGreater(len(batch_calls), 0)
            self.assertGreater(rep_inline["model_cache_hits"], 0)

            # B) File-backed IPC responses: prepare_workspace_tree called ONLY on single files, NEVER on ipc_dir!
            broker_file = _FakeJudgeBroker(inline_small=False)
            ctx_file = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
                allowed_models=("lightgbm",),
                broker=broker_file,
                tool_call_seconds=30.0,
            )
            prep_calls_file: list[tuple[str, bool]] = []

            def _record_prep(p: Path) -> None:
                path = Path(p)
                prep_calls_file.append((path.name, path.is_file()))

            with (
                patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim),
                patch.object(judge_module, "prepare_workspace_tree", side_effect=_record_prep),
            ):
                rep_file, _ = judge_program(
                    bench, program, SCORED_STAGE, RUNTIME,
                    limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=60.0),
                    model_context=ctx_file,
                )
            self.assertEqual(rep_file["status"], "ok", rep_file.get("stderr") or rep_file.get("errors"))
            self.assertGreater(len(prep_calls_file), 0)
            self.assertTrue(all(name.endswith(".npz") and is_f for name, is_f in prep_calls_file), prep_calls_file)
            self.assertFalse(any(name == "_ecogym_ipc" for name, _ in prep_calls_file))

    def test_disable_web_search_env_overrides_deepseek_key_across_gateway_patch_and_env(self) -> None:
        from ecogym.episodes import providers
        from ecogym.episodes.agent import DISABLE_WEB_SEARCH_ENV, dsh_patch, make_gateway, web_search_disabled
        from ecogym.harness import AgentOptions

        for val in ("1", "true", "TRUE", "yes", "on", " Yes "):
            with patch.dict(os.environ, {DISABLE_WEB_SEARCH_ENV: val}, clear=False):
                self.assertTrue(web_search_disabled(), val)
        for val in ("", "0", "false", "no", "off"):
            with patch.dict(os.environ, {DISABLE_WEB_SEARCH_ENV: val}, clear=False):
                self.assertFalse(web_search_disabled(), val)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_route = SimpleNamespace(
                provider="custom",
                base_url="https://api.example.test/v1",
                key_env="CUSTOM_API_KEY",
                headers={},
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "DEEPSEEK_API_KEY": "sk-deepseek-plain-no-search",
                        "CUSTOM_API_KEY": "sk-custom-key",
                        DISABLE_WEB_SEARCH_ENV: "1",
                    },
                    clear=False,
                ),
                patch.object(providers, "resolve", return_value=(fake_route, "custom-model")),
            ):
                gw_non_ds = make_gateway(root / "traj1", tokens=1000, deadline=clock.now() + 60, model="custom/m")
                self.assertFalse(gw_non_ds.has_deepseek)
                self.assertFalse(gw_non_ds.search_enabled)

            ds_route = SimpleNamespace(
                provider=providers.DEEPSEEK,
                base_url="https://api.deepseek.com",
                key_env=providers.DEEPSEEK_KEY,
                headers={},
            )
            with (
                patch.dict(
                    os.environ,
                    {
                        "DEEPSEEK_API_KEY": "sk-deepseek-plain-no-search",
                        DISABLE_WEB_SEARCH_ENV: "true",
                    },
                    clear=False,
                ),
                patch.object(providers, "resolve", return_value=(ds_route, "deepseek-chat")),
            ):
                gw_ds = make_gateway(root / "traj2", tokens=1000, deadline=clock.now() + 60, model="deepseek-chat")
                self.assertTrue(gw_ds.has_deepseek)
                self.assertFalse(gw_ds.search_enabled)

                mcp = SimpleNamespace(port=19998, token="tok")
                gw_stub = SimpleNamespace(base_url="http://127.0.0.1:19999/deepseek", has_deepseek=True)
                patch_text = dsh_patch(
                    AgentSpec(model="deepseek-chat", web_search=True),
                    home=root / "home", skills=root / "skills", gateway=gw_stub, mcp=mcp,
                )
                self.assertIn("- id: tool-web\n  config:\n    search: false", patch_text)

                spec_from_opts = AgentSpec.of(AgentOptions(model="deepseek-chat", web_search=True))
                self.assertFalse(spec_from_opts.web_search)

                rt = sbx.Runtime(
                    python=Path("/opt/py/bin/python"),
                    python_roots=(Path("/opt/py"),),
                    node_root=Path("/opt/node"),
                    dsh=Path("/opt/node/bin/dsh"),
                )
                env = session_env(root, rt, SimpleNamespace(token="gw-tok", base_url="http://127.0.0.1:9999"))
                self.assertNotIn("DEEPSEEK_SEARCH_BASE_URL", env)

    def test_agent_spec_and_episode_config_reasoning_effort_override_and_validation(self) -> None:
        from ecogym.harness import AgentOptions

        opts = AgentOptions(model="deepseek-v4-flash", reasoning_effort="high")
        self.assertEqual(AgentSpec.of(opts).reasoning_effort, "high")
        self.assertEqual(AgentSpec.of(opts, reasoning_effort="low").reasoning_effort, "low")
        self.assertEqual(AgentSpec.of(opts, model="deepseek-v4-pro", reasoning_effort="off").reasoning_effort, "off")

        self.assertIsNone(runner_module.EpisodeConfig(task="demo").reasoning_effort)
        self.assertIsNone(runner_module.EpisodeConfig(task="demo", reasoning_effort="").reasoning_effort)
        self.assertEqual(runner_module.EpisodeConfig(task="demo", reasoning_effort=" LOW ").reasoning_effort, "low")
        for valid in ("off", "low", "high", "max"):
            self.assertEqual(runner_module.EpisodeConfig(task="demo", reasoning_effort=valid).reasoning_effort, valid)
        with self.assertRaises(ValueError):
            runner_module.EpisodeConfig(task="demo", reasoning_effort="medium")
        with self.assertRaises(ValueError):
            runner_module.EpisodeConfig(task="demo", reasoning_effort="turbo")

    def test_mode_b_prompts_include_tsfm_warmup_contract_and_sandbox_gbdt_guidance(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov", "tabpfn_v2", "lightgbm"),
            ),
            allowed_models=("chronos3_cov", "tabpfn_v2", "lightgbm"),
        )
        brief = task_brief(
            bench, {"scored_days": 10}, minutes=10, tokens=10000,
            deadline=clock.now() + 600, limits=Limits(), model_context=ctx,
        )
        prompt = runner_module._episode_prompt(None, model_context=ctx)

        # TSFM amortized batch-warmup contract in both TASK.md and initial episode prompt
        for text in (brief, prompt):
            self.assertIn("forecast_tsfm", text)
            self.assertIn("10–200", text)
            self.assertIn("forecast_seconds", text)
            self.assertIn("<1ms", text)
            self.assertIn("try/except Exception", text)
            self.assertIn("calls >= 2", text)

        # Sandbox direct CPU GBDT & predict_tabular_batch guidance in TASK.md
        self.assertIn("import lightgbm", brief)
        self.assertIn("xgboost", brief)
        self.assertIn("sklearn", brief)
        self.assertIn("tabpfn_v2", brief)
        self.assertIn("predict_tabular_batch", brief)

    def test_judge_run_in_inline_vs_file_ipc_and_batch_dispatch_without_sandbox(self) -> None:
        """Always-running end-to-end test of judge._run_in tool_call loop (no sandbox-exec required)."""
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        stream, _ = stage_stream(bench, SCORED_STAGE)
        spec = judge_module.predictor_spec(bench)
        targets = spec["targets"]
        horizons = spec["horizons"]
        runtime = sbx.Runtime(
            python=Path(sys.executable),
            python_roots=(Path(sys.prefix),),
            node_root=None,
            dsh=None,
        )

        class _FakeProgram:
            def __init__(self, argv, cwd, env, stderr) -> None:
                self.ipc_dir = Path(env["ECOGYM_JUDGE_IPC_DIR"])
                self.process = SimpleNamespace(poll=lambda: 0, pid=0)
                self.sent: list[dict] = []
                self._queue: list[dict] = []
                self._handles: list[str] = []
                self._step_seen = 0

            def send(self, message: dict) -> bool:
                self.sent.append(message)
                op = message.get("op")
                if op == "start":
                    req_path = self.ipc_dir / "req_fit.npz"
                    np.savez(req_path, X_train=np.ones((6, 2)), y_train=np.full(6, 1.25))
                    self._queue.append({
                        "op": "tool_call", "call_id": "c1", "method": "fit_tabular",
                        "payload": {"model_id": "lightgbm", "ipc_file": "req_fit.npz"},
                    })
                elif op == "tool_result":
                    cid = message.get("call_id")
                    if cid == "c1":
                        self._handles.append(message["result"]["handle"])
                        self._queue.append({"op": "ready", "seconds": 0.01})
                    elif cid == "c2":
                        req_batch = self.ipc_dir / "req_batch.npz"
                        np.savez(req_batch, X_0=np.ones((len(horizons), 2)), X_1=np.ones((len(horizons), 2)))
                        self._queue.append({
                            "op": "tool_call", "call_id": "c3", "method": "predict_tabular_batch",
                            "payload": {"handles": [self._handles[0], self._handles[0]], "ipc_file": "req_batch.npz"},
                        })
                    elif cid == "c3":
                        self._queue.append({
                            "op": "forecast",
                            "values": {t: [1.25] * len(horizons) for t in targets},
                            "seconds": 0.001,
                        })
                elif op == "step":
                    self._step_seen += 1
                    if self._step_seen == 1:
                        req_pred = self.ipc_dir / "req_pred.npz"
                        np.savez(req_pred, X_test=np.ones((len(horizons), 2)))
                        self._queue.append({
                            "op": "tool_call", "call_id": "c2", "method": "predict_tabular",
                            "payload": {"handle": self._handles[0], "ipc_file": "req_pred.npz"},
                        })
                    else:
                        self._queue.append({
                            "op": "forecast",
                            "values": {t: [1.25] * len(horizons) for t in targets},
                            "seconds": 0.001,
                        })
                return True

            def reply(self, timeout: float, cancel=None) -> dict:
                return self._queue.pop(0)

            def kill(self) -> None:
                pass

            def close(self) -> None:
                pass

        for inline_small in (True, False):
            broker = _FakeJudgeBroker(inline_small=inline_small)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("lightgbm",)),
                allowed_models=("lightgbm",),
                broker=broker,
                tool_call_seconds=30.0,
            )
            prep_calls: list[tuple[str, bool]] = []

            def _track_prep(p: Path, _out=prep_calls) -> None:
                path = Path(p)
                _out.append((path.name, path.is_file()))

            with tempfile.TemporaryDirectory() as tmp:
                run_dir = Path(tmp) / "program"
                run_dir.mkdir()
                (run_dir / "predictor.py").write_text("class Predictor: pass\n", encoding="utf-8")
                with (
                    patch("ecogym.episodes.models.install_judge_shim", side_effect=_install_stub_judge_shim),
                    patch.object(judge_module, "confine_program", side_effect=lambda *a, **kw: a[3]),
                    patch.object(judge_module, "_Program", _FakeProgram),
                    patch.object(judge_module, "prepare_workspace_tree", side_effect=_track_prep),
                ):
                    run = judge_module._run_in(
                        run_dir, Path(tmp) / "p.sb", stream, spec, runtime,
                        limits=Limits(fit_seconds=30.0, forecast_seconds=30.0, total_seconds=60.0),
                        step=bench.frame.step, cancel=None, model_context=ctx,
                    )
            self.assertEqual(run.status, "ok")
            self.assertEqual(
                [c["method"] for c in broker.calls],
                ["fit_tabular", "predict_tabular", "predict_tabular_batch"],
            )
            self.assertEqual(run.model_cache_misses, 1)
            self.assertEqual(run.model_cache_hits, 2)
            self.assertEqual(len(broker.closed_sessions), 1)
            if inline_small:
                self.assertEqual(prep_calls, [], "Inline small-tensor replies must NOT call prepare_workspace_tree")
            else:
                self.assertEqual(len(prep_calls), 2)
                self.assertTrue(all(name.endswith(".npz") and is_f for name, is_f in prep_calls), prep_calls)
                self.assertFalse(any(name == "_ecogym_ipc" for name, _ in prep_calls))

    def test_episode_tools_evaluate_local_surfaces_tsfm_kill_switch_warning_and_runner_passes_effort(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        stage = bench.stage(LOCAL_STAGE)
        ev = judge_module.missing(stage)
        rep = report_of(bench, ev, Run(np.empty(0), "ok", [], 0.1, 0.2, "", protocol=JUDGE_PROTOCOL_MODELS))
        rep["coverage"] = 1.0
        rep["score"] = 0.2

        suicidal = (
            "import time\nimport ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec; self.st = {'ok': True, 'total': 0.0, 'calls': 0}\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        t0 = time.monotonic()\n"
            "        out = ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec, use_raw_history=True)\n"
            "        dt = time.monotonic() - t0\n"
            "        self.st['total'] += dt; self.st['calls'] += 1\n"
            "        if self.st['calls'] >= 8 and self.st['total'] / self.st['calls'] > 2.5: self.st['ok'] = False\n"
            "        return out\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep"
            programs = Path(tmp) / "programs"
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text(suicidal, encoding="utf-8")
            with patch("ecogym.episodes.tools.judge_program", return_value=(rep, ev)):
                tools = EpisodeTools(
                    bench=bench, root=root, runtime=None, limits=Limits(), deadline=clock.now() + 60,
                    usage=dict, event=lambda *_: None, programs=programs, reuse_local=False,
                )
                out = tools.evaluate_local()
            self.assertIn("audit_warnings", out)
            self.assertTrue(any("forecast_tsfm" in w and "model_selection" in w for w in out["audit_warnings"]))

            # Also verify run_episode forwards EpisodeConfig.reasoning_effort into run_agent's AgentSpec
            seen_agents: list[AgentSpec] = []
            home = Path(tmp) / "home"
            runtime = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=home,
                dsh=home / "dsh",
            )
            gateway = Gateway(key=None, token="t", log_path=home / "calls.jsonl")

            def fake_run_agent(**kwargs):
                seen_agents.append(kwargs["agent"])
                kwargs["on_start"]({"dsh": "test", "profile": ""})
                kwargs["on_close"]()
                return Session(
                    status="finished", exit_code=0, killed=False, seconds=1.0, tokens=10, metered_tokens=10,
                    llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0, final_text="done",
                    trajectory={"dir": str(kwargs["trajectory"]), "files": {"workspace.tar.gz": "abc"}},
                    activity={},
                )

            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(home), "ECOGYM_SCRATCH": str(home / "scratch")}),
                patch.object(runner_module, "discover_runtime", return_value=runtime),
                patch.object(runner_module, "make_gateway", return_value=gateway),
                patch.object(runner_module, "starting_program", return_value=None),
                patch.object(runner_module, "run_agent", side_effect=fake_run_agent),
            ):
                runner_module.run_episode(
                    runner_module.EpisodeConfig(task=bench.task.id, minutes=1, tokens=1000, reasoning_effort="low"),
                    home / "ledger.sqlite3",
                    bench=bench,
                )
            self.assertEqual(len(seen_agents), 1)
            self.assertEqual(seen_agents[0].reasoning_effort, "low")


if __name__ == "__main__":
    unittest.main()
