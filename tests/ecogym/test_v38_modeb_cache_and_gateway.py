"""V38 WS-2 regression & architecture tests:
1. Subprocess-local TSFM stage-dense cache in ``client_shim.py`` (``_TSFM_STAGE_DENSE_CACHE``,
   ``_MAX_TSFM_LOCAL_CACHE_ENTRIES``, ``local_tsfm_cache_hits``, strict causal safety on
   counterfactual future/history/mask/option/segment mutations, and zero-dropoff sandbox E2E).
2. Broker zero-copy precomputed stage matrix descriptors, mutation-safe fingerprint caching,
   ``fit()`` lightweight smoke/empty-future probing, warmup mask coalescing, and bundle size cap
   in ``broker.py``.
3. Gateway hard synthetic tool-call error on consecutive no-op bash loops (``streak >= 2``)
   and thread-safe 429 sliding-window ``AimdConcurrencyController`` integrated into
   ``_UpstreamLimiter`` in ``gateway.py``.
"""

from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.frame import Frame
from ecogym.data.spec import ColumnSpec
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.gateway import (
    UPSTREAM_429_RATE_THRESHOLD,
    UPSTREAM_AIMD_DECREASE_FACTOR,
    AimdConcurrencyController,
    Gateway,
    _inject_hard_tool_error,
    _is_noop_bash,
    _ToolLoopBreaker,
    _UpstreamLimiter,
)
from ecogym.episodes.judge import Limits, ProbeScenario, judge_program, stage_stream
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import client_shim as shim_mod
from ecogym.episodes.models.artifacts import ArtifactStore
from ecogym.episodes.models.broker import ModelBroker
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

    def __init__(
        self,
        data: dict[str, np.ndarray | list[float]],
        *,
        segment_id: np.ndarray | None = None,
    ) -> None:
        self._data = {str(k): np.asarray(v) for k, v in data.items()}
        self.columns = list(self._data.keys())
        self.attrs: dict[str, Any] = {}
        if segment_id is not None:
            self.attrs["segment_id"] = np.asarray(segment_id, dtype=np.int64)

    def __len__(self) -> int:
        if not self._data:
            return 0
        return int(next(iter(self._data.values())).shape[0])

    def __getitem__(self, key: str | list[str]) -> Any:
        if isinstance(key, list):
            return _FakeDataFrame(
                {str(c): self._data[str(c)] for c in key},
                segment_id=self.attrs.get("segment_id"),
            )
        return self._data[key]

    def copy(self) -> _FakeDataFrame:
        return _FakeDataFrame(
            {k: v.copy() for k, v in self._data.items()},
            segment_id=(
                self.attrs["segment_id"].copy() if "segment_id" in self.attrs else None
            ),
        )

    def to_numpy(self, dtype: Any = None, na_value: Any = None, copy: bool = False) -> np.ndarray:
        cols = [self._data[c].astype(np.float64) for c in self.columns]
        mat = np.column_stack(cols) if cols else np.zeros((0, 0), dtype=np.float64)
        out = mat.astype(dtype) if dtype is not None else mat
        return out.copy() if copy else out


def _load_shim_module(name: str = "ecogym_models_test_v38") -> types.ModuleType:
    mod = types.ModuleType(name)
    exec(compile(generate_client_shim_source(), "ecogym_models.py", "exec"), mod.__dict__)
    return mod


def _make_stage_fixtures(n_fit: int = 40, n_stage: int = 80) -> tuple[Any, ...]:
    rng = np.random.default_rng(3801)
    columns = ["y_target", "env_forcing", "ctrl_input"]
    future_columns = ["env_forcing", "ctrl_input"]
    spec = {
        "targets": ["y_target"],
        "horizons": [1, 6],
        "step": "1h",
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
    stage_future[:, :, 1] = 1.0 + (np.arange(n_stage)[:, None] % 4) * 0.5
    fit_future = np.zeros((n_fit, 2, 2), dtype=np.float64)
    fit_future[:, :, 0] = 4.0 + np.arange(n_fit)[:, None] * 0.05
    fit_future[:, :, 1] = 0.5 + (np.arange(n_fit)[:, None] % 3) * 0.25
    return columns, future_columns, spec, fit_time, fit_values, stage_time, stage_values, fit_future, stage_future


def _build_synthetic_control_bench(days: int = 30) -> Bench:
    n = days * 24
    rng = np.random.default_rng(3802)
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
        "v38-ctrl-bench",
        "1h",
        [("A", t, {"y_target": y_target, "env_forcing": env_forcing, "ctrl_input": ctrl_input})],
        specs,
    )
    task = TaskSpec(
        id="v38-ctrl-task@1",
        title="V38 synthetic control benchmark",
        dataset="v38-ctrl-bench",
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


class _ScriptedChatUpstream:
    """Minimal loopback HTTP server returning scripted chat completion replies."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self._idx = 0
        self._lock = threading.Lock()
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                req_obj = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.requests.append(req_obj)
                    reply_obj = (
                        parent._replies[parent._idx]
                        if parent._idx < len(parent._replies)
                        else {
                            "choices": [
                                {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
                            ]
                        }
                    )
                    parent._idx += 1
                data = json.dumps(reply_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _chat_tool_reply(tool_name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{call_id}",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": json.dumps(args)},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


def _post_json(port: int, path: str, body: dict[str, Any], token: str) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Subprocess-Local TSFM Stage-Dense Cache (client_shim.py + broker.py)
# ---------------------------------------------------------------------------


class TestV38SubprocessLocalTsfmStageCache(unittest.TestCase):
    def test_800_origin_stage_hits_local_tsfm_cache_with_o1_rpcs_and_exact_parity(self) -> None:
        n_fit, n_stage = 50, 800
        cols, fcols, spec, fit_t, fit_v, stg_t, stg_v, fit_fut, stg_fut = _make_stage_fixtures(
            n_fit=n_fit, n_stage=n_stage
        )
        full_hist = np.vstack([fit_v, stg_v])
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
            worker_calls = 0
            chunk_sizes: list[int] = []

            def _fake_worker(op: str, meta: dict[str, Any], in_arrays: dict[str, np.ndarray] | None = None, **kw: Any):
                nonlocal worker_calls
                worker_calls += 1
                assert in_arrays is not None
                if "batch_windows" in in_arrays:
                    bw = in_arrays["batch_windows"]
                    chunk_sizes.append(int(bw.shape[0]))
                    last_y = bw[:, -1, 0:1]  # (N, 1)
                    if "future_covariates" in in_arrays:
                        fc_fut = in_arrays["future_covariates"][:, :, 0]  # (N, 2)
                    else:
                        fc_fut = np.zeros((bw.shape[0], 2), dtype=np.float64)
                    fc = (last_y + 0.5 * fc_fut)[:, None, :]  # (N, 1, 2)
                    return {"device_used": "cpu"}, {"forecasts": np.ascontiguousarray(fc, dtype=np.float64)}
                hist = in_arrays["history"]
                last_y_s = float(hist[-1, 0])
                fc_s = np.full((1, 2), last_y_s, dtype=np.float64)
                if "future_covariates" in in_arrays:
                    fc_s = fc_s + 0.5 * in_arrays["future_covariates"][:, 0][None, :]
                return {"device_used": "cpu"}, {"forecasts": fc_s}

            shim = _load_shim_module("_v38_shim_800")
            shim._clear_tsfm_stage_dense_cache()
            rpc_state: dict[str, Any] = {"pos": 0, "stage_future": stg_fut, "probe_positions": None, "rpc_calls": 0}

            class _Bridge:
                def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
                    rpc_state["rpc_calls"] += 1
                    return broker.handle_judge_call(
                        method,
                        payload,
                        session_id="sess-v38-800",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=rpc_state["pos"],
                        fit_future=fit_fut,
                        stage_future=rpc_state["stage_future"],
                        future_columns=fcols,
                        probe_positions=rpc_state["probe_positions"],
                    )

            env_judge = {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)}
            try:
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker),
                    mock.patch.dict(os.environ, env_judge, clear=False),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _Bridge()}),
                ):
                    # Cold 800-origin pass: origin 0 warms GPU (miss), origin 1 hits broker & loads
                    # local stage-dense table; origins 2..799 hit local memory with ZERO socket RPC!
                    cold_preds: list[dict[str, list[float]]] = []
                    for pos in range(n_stage):
                        rpc_state["pos"] = pos
                        h_df = _FakeDataFrame({
                            c: full_hist[: n_fit + pos + 1, ci] for ci, c in enumerate(cols)
                        })
                        fut_m = _FakeDataFrame({
                            "env_forcing": stg_fut[pos, :, 0],
                            "ctrl_input": np.full(2, np.nan, dtype=np.float64),
                        })
                        cold_preds.append(
                            shim.forecast_tsfm(
                                "chronos3_cov",
                                h_df,
                                spec,
                                future=fut_m,
                                context_length=32,
                            )
                        )
                    # V42 chunked warmup splits 800 stage origins into 160-origin chunks (800 / 160 = 5 worker calls)
                    chunk_sz = broker._stage_tsfm_chunk_origins
                    expected_chunks = (n_stage + chunk_sz - 1) // chunk_sz
                    self.assertEqual(expected_chunks, 5)
                    self.assertEqual(worker_calls, expected_chunks)
                    self.assertEqual(sum(chunk_sizes), n_stage)
                    self.assertTrue(all(1 <= sz <= chunk_sz for sz in chunk_sizes), chunk_sizes)
                    self.assertEqual(rpc_state["rpc_calls"], 2)
                    stats_cold = shim._tsfm_stage_dense_cache_stats()
                    self.assertEqual(stats_cold["local_tsfm_cache_hits"], n_stage - 2)
                    self.assertEqual(stats_cold["hits"], n_stage - 2)
                    self.assertEqual(stats_cold["tables_loaded"], 1)
                    # Clean IPC directory: all tscache_*.npz files unlinked after load
                    self.assertEqual(list(ipc_dir.glob("tscache_*.npz")), [])

                    # Exact numerical parity check across origins
                    for check_p in (0, 1, 2, 123, 456, 799):
                        expected = (
                            float(stg_v[check_p, 0]) + 0.5 * stg_fut[check_p, :, 0]
                        ).tolist()
                        np.testing.assert_allclose(cold_preds[check_p]["y_target"], expected, atol=1e-12)

                    # Warm broker pass (new subprocess -> cleared local cache): ONLY 1 RPC for all 800 origins!
                    shim._clear_tsfm_stage_dense_cache()
                    rpc_state["rpc_calls"] = 0
                    for pos in range(n_stage):
                        rpc_state["pos"] = pos
                        h_df = _FakeDataFrame({
                            c: full_hist[: n_fit + pos + 1, ci] for ci, c in enumerate(cols)
                        })
                        fut_m = _FakeDataFrame({
                            "env_forcing": stg_fut[pos, :, 0],
                            "ctrl_input": np.full(2, np.nan, dtype=np.float64),
                        })
                        pred_w = shim.forecast_tsfm(
                            "chronos3_cov",
                            h_df,
                            spec,
                            future=fut_m,
                            context_length=32,
                        )
                        np.testing.assert_allclose(
                            pred_w["y_target"], cold_preds[pos]["y_target"], atol=1e-12
                        )
                    self.assertEqual(worker_calls, expected_chunks)
                    self.assertEqual(rpc_state["rpc_calls"], 1)
                    stats_warm = shim._tsfm_stage_dense_cache_stats()
                    self.assertEqual(stats_warm["local_tsfm_cache_hits"], n_stage - 1)
                    self.assertEqual(stats_warm["tables_loaded"], 1)
            finally:
                broker.close()

    def test_strict_causal_safety_counterfactual_future_history_mask_and_segment_mutations(self) -> None:
        n_fit, n_stage = 24, 32
        cols, fcols, spec, fit_t, fit_v, stg_t, stg_v, fit_fut, stg_fut = _make_stage_fixtures(
            n_fit=n_fit, n_stage=n_stage
        )
        fit_seg = np.ones(n_fit, dtype=np.int64)
        stg_seg = np.where(np.arange(n_stage) < 16, 1, 2).astype(np.int64)
        full_hist = np.vstack([fit_v, stg_v])
        full_seg = np.concatenate([fit_seg, stg_seg])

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
            worker_calls: list[dict[str, Any]] = []

            def _fake_worker(op: str, meta: dict[str, Any], in_arrays: dict[str, np.ndarray] | None = None, **kw: Any):
                assert in_arrays is not None
                worker_calls.append({
                    "op": op,
                    "batch": "batch_windows" in in_arrays,
                    "params": dict(meta.get("params") or {}),
                })
                if "batch_windows" in in_arrays:
                    bw = in_arrays["batch_windows"]
                    base = np.nanmean(bw[:, :, 0], axis=1, keepdims=True)  # sensitive to segment masking & history!
                    if "future_covariates" in in_arrays:
                        f_sum = np.nansum(in_arrays["future_covariates"], axis=2)
                    else:
                        f_sum = np.zeros((bw.shape[0], 2), dtype=np.float64)
                    fc = (base + f_sum)[:, None, :]
                    return {"device_used": "cpu"}, {"forecasts": np.ascontiguousarray(fc, dtype=np.float64)}
                hist = in_arrays["history"]
                base_s = float(np.nanmean(hist[:, 0]))
                fc_s = np.full((1, 2), base_s, dtype=np.float64)
                if "future_covariates" in in_arrays:
                    fc_s = fc_s + np.nansum(in_arrays["future_covariates"], axis=1)[None, :]
                return {"device_used": "cpu"}, {"forecasts": fc_s}

            shim = _load_shim_module("_v38_shim_causal")
            shim._clear_tsfm_stage_dense_cache()
            rpc_state: dict[str, Any] = {"pos": 0, "stage_future": stg_fut, "probe_positions": None, "rpc_calls": 0}

            class _Bridge:
                def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
                    rpc_state["rpc_calls"] += 1
                    return broker.handle_judge_call(
                        method,
                        payload,
                        session_id="sess-v38-causal",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=rpc_state["pos"],
                        fit_future=fit_fut,
                        stage_future=rpc_state["stage_future"],
                        future_columns=fcols,
                        fit_segment_id=fit_seg,
                        stage_segment_id=stg_seg,
                        probe_positions=rpc_state["probe_positions"],
                    )

            env_judge = {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)}
            try:
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker),
                    mock.patch.dict(os.environ, env_judge, clear=False),
                    mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _Bridge()}),
                ):
                    # 1) Explicit mask_future_roles=["action"] loads local cache on origin 1 (2 RPCs for 32 origins)
                    base_out: dict[int, list[float]] = {}
                    for pos in range(n_stage):
                        rpc_state["pos"] = pos
                        h_df = _FakeDataFrame(
                            {c: full_hist[: n_fit + pos + 1, ci] for ci, c in enumerate(cols)},
                            segment_id=full_seg[: n_fit + pos + 1],
                        )
                        f_df = _FakeDataFrame({
                            "env_forcing": stg_fut[pos, :, 0],
                            "ctrl_input": stg_fut[pos, :, 1],
                        })
                        base_out[pos] = shim.forecast_tsfm(
                            "chronos3_cov",
                            h_df,
                            spec,
                            future=f_df,
                            mask_future_roles=["action"],
                            context_length=16,
                        )["y_target"]
                    self.assertEqual(rpc_state["rpc_calls"], 2)
                    self.assertEqual(len(worker_calls), 1)

                    # 2) Action perturbation with mask_future_roles=["action"]: 0 extra RPCs, 0 extra GPU!
                    rpc_state["pos"] = 10
                    h10 = _FakeDataFrame(
                        {c: full_hist[: n_fit + 11, ci] for ci, c in enumerate(cols)},
                        segment_id=full_seg[: n_fit + 11],
                    )
                    f10_act_pert = _FakeDataFrame({
                        "env_forcing": stg_fut[10, :, 0],
                        "ctrl_input": stg_fut[10, :, 1] + 500.0,
                    })
                    out_act = shim.forecast_tsfm(
                        "chronos3_cov",
                        h10,
                        spec,
                        future=f10_act_pert,
                        mask_future_roles=["action"],
                        context_length=16,
                    )["y_target"]
                    self.assertEqual(rpc_state["rpc_calls"], 2)
                    np.testing.assert_allclose(out_act, base_out[10], atol=1e-12)

                    # 3) Unmasked environment perturbation: MUST miss local cache and reflect +100.0 delta!
                    f10_env_pert = _FakeDataFrame({
                        "env_forcing": stg_fut[10, :, 0] + 100.0,
                        "ctrl_input": stg_fut[10, :, 1],
                    })
                    out_env = shim.forecast_tsfm(
                        "chronos3_cov",
                        h10,
                        spec,
                        future=f10_env_pert,
                        mask_future_roles=["action"],
                        context_length=16,
                    )["y_target"]
                    self.assertEqual(rpc_state["rpc_calls"], 3)
                    self.assertGreater(out_env[0], base_out[10][0] + 95.0)

                    # 4) Mutated history value: MUST miss local cache and reflect history perturbation!
                    h10_mut_arr = full_hist[: n_fit + 11].copy()
                    h10_mut_arr[-1, 0] += 800.0
                    h10_mut = _FakeDataFrame(
                        {c: h10_mut_arr[:, ci] for ci, c in enumerate(cols)},
                        segment_id=full_seg[: n_fit + 11],
                    )
                    f10_base = _FakeDataFrame({
                        "env_forcing": stg_fut[10, :, 0],
                        "ctrl_input": stg_fut[10, :, 1],
                    })
                    rpc_before_hmut = rpc_state["rpc_calls"]
                    out_hmut = shim.forecast_tsfm(
                        "chronos3_cov",
                        h10_mut,
                        spec,
                        future=f10_base,
                        mask_future_roles=["action"],
                        context_length=16,
                    )["y_target"]
                    self.assertGreater(rpc_state["rpc_calls"], rpc_before_hmut)
                    self.assertGreater(out_hmut[0], base_out[10][0] + 20.0)

                    # 5) Auto-NaN masked cache MUST miss if caller later passes finite ctrl_input without mask!
                    shim._clear_tsfm_stage_dense_cache()
                    rpc_state["rpc_calls"] = 0
                    for pos in (0, 1, 2):
                        rpc_state["pos"] = pos
                        h_p = _FakeDataFrame(
                            {c: full_hist[: n_fit + pos + 1, ci] for ci, c in enumerate(cols)},
                            segment_id=full_seg[: n_fit + pos + 1],
                        )
                        f_nan = _FakeDataFrame({
                            "env_forcing": stg_fut[pos, :, 0],
                            "ctrl_input": np.full(2, np.nan, dtype=np.float64),
                        })
                        shim.forecast_tsfm("chronos3_cov", h_p, spec, future=f_nan, context_length=16)
                    # Warm broker -> origin 0 loads local table, origins 1 & 2 hit local cache (1 RPC total)
                    self.assertEqual(rpc_state["rpc_calls"], 1)
                    # Now pass finite ctrl_input=+77.0 WITHOUT mask_future_roles -> MUST miss local cache!
                    rpc_state["pos"] = 2
                    h2 = _FakeDataFrame(
                        {c: full_hist[: n_fit + 3, ci] for ci, c in enumerate(cols)},
                        segment_id=full_seg[: n_fit + 3],
                    )
                    f2_unmasked = _FakeDataFrame({
                        "env_forcing": stg_fut[2, :, 0],
                        "ctrl_input": np.full(2, 77.0, dtype=np.float64),
                    })
                    out_unmasked = shim.forecast_tsfm(
                        "chronos3_cov", h2, spec, future=f2_unmasked, context_length=16
                    )["y_target"]
                    self.assertEqual(rpc_state["rpc_calls"], 2)
                    self.assertGreater(out_unmasked[0], base_out[2][0] + 70.0)

                    # 6) Invisible stage_future (future=None while broker uses stage_future):
                    #    MUST NOT cache locally so counterfactual stage_future_override stays 100% exact!
                    shim._clear_tsfm_stage_dense_cache()
                    rpc_state["rpc_calls"] = 0
                    rpc_state["stage_future"] = stg_fut
                    for pos in (0, 1, 2):
                        rpc_state["pos"] = pos
                        h_p = _FakeDataFrame(
                            {c: full_hist[: n_fit + pos + 1, ci] for ci, c in enumerate(cols)},
                            segment_id=full_seg[: n_fit + pos + 1],
                        )
                        shim.forecast_tsfm("chronos3_cov", h_p, spec, future=None, context_length=16)
                    self.assertEqual(rpc_state["rpc_calls"], 3)
                    self.assertEqual(len(shim._TSFM_STAGE_DENSE_CACHE), 0)

                    # 7) Past-only (use_known_future=False, future=None): broker has_future=False ->
                    #    SAFE to cache locally (1 RPC on warm, 2 on cold across 32 origins)!
                    shim._clear_tsfm_stage_dense_cache()
                    rpc_state["rpc_calls"] = 0
                    for pos in range(n_stage):
                        rpc_state["pos"] = pos
                        h_p = _FakeDataFrame(
                            {c: full_hist[: n_fit + pos + 1, ci] for ci, c in enumerate(cols)},
                            segment_id=full_seg[: n_fit + pos + 1],
                        )
                        shim.forecast_tsfm(
                            "chronos3_cov", h_p, spec, future=None, use_known_future=False, context_length=16
                        )
                    self.assertEqual(rpc_state["rpc_calls"], 2)
                    self.assertEqual(shim._tsfm_stage_dense_cache_stats()["local_tsfm_cache_hits"], n_stage - 2)
            finally:
                broker.close()

    def test_bounded_lru_eviction_respects_max_tsfm_local_cache_entries(self) -> None:
        shim = _load_shim_module("_v38_shim_lru")
        shim._clear_tsfm_stage_dense_cache()
        max_entries = int(shim._MAX_TSFM_LOCAL_CACHE_ENTRIES)
        self.assertGreaterEqual(max_entries, 4)

        spec = {"targets": ["y_target"], "horizons": [1]}
        hist = np.arange(10, dtype=np.float64)[:, None]
        fp = shim._tsfm_origin_fingerprint(hist, None, None)

        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()

            def _make_rpc(val: float, key: str):
                class _Rpc:
                    def call(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
                        fname = f"tscache_{key}.npz"
                        np.savez(
                            ipc_dir / fname,
                            tsfm_stage_fps=np.frombuffer(fp, dtype=np.uint8).reshape(1, 16),
                            tsfm_stage_forecasts=np.array([[[val]]], dtype=np.float64),
                        )
                        return {
                            "ok": True,
                            "result": {
                                "forecasts": {"y_target": [val]},
                                "ipc_file": fname,
                                "tsfm_stage_dense_cache": {
                                    "cache_key": key,
                                    "ipc_file": fname,
                                    "context_length": 16,
                                    "count": 1,
                                    "targets": ["y_target"],
                                    "horizons": [1],
                                    "has_future": False,
                                    "has_segment_id": False,
                                },
                            },
                        }

                return _Rpc()

            env_judge = {shim_mod.JUDGE_RPC_ENV: "1", shim_mod.JUDGE_IPC_DIR_ENV: str(ipc_dir)}
            with mock.patch.dict(os.environ, env_judge, clear=False):
                for idx in range(max_entries + 4):
                    with mock.patch.dict(sys.modules, {"_ecogym_judge_rpc": _make_rpc(float(idx), f"k_{idx}")}):
                        out = shim.forecast_tsfm(
                            f"model_{idx}",
                            hist,
                            spec,
                            use_known_future=False,
                            context_length=16,
                        )
                        self.assertEqual(out["y_target"], [float(idx)])
                self.assertEqual(len(shim._TSFM_STAGE_DENSE_CACHE), max_entries)
                retained_keys = [e["broker_cache_key"] for e in shim._TSFM_STAGE_DENSE_CACHE.values()]
                self.assertNotIn("k_0", retained_keys)
                self.assertIn(f"k_{max_entries + 3}", retained_keys)

    def test_end_to_end_sandboxed_judge_program_large_stage_zero_dropoff_and_local_cache(self) -> None:
        if not HAVE_SANDBOX:
            self.skipTest("sandbox/runtime unavailable")
        assert RUNTIME is not None
        bench = _build_synthetic_control_bench(days=30)
        stream, _ = stage_stream(bench, "calibration_uq")
        self.assertGreaterEqual(int(stream.time.size), broker_mod._TSFM_STAGE_CACHE_MIN_ORIGINS)

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            warmup_calls = 0

            def _fake_worker(op: str, meta: dict[str, Any], in_arrays: dict[str, np.ndarray] | None = None, **kw: Any):
                nonlocal warmup_calls
                warmup_calls += 1
                assert in_arrays is not None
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
            prog = root / "prog_local_tsfm"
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
            act_idx = list(stream.future_columns).index("ctrl_input")
            env_idx = list(stream.future_columns).index("env_forcing")
            act_pert = stream.stage_future.copy()
            assert act_pert is not None
            act_pert[:, :, act_idx] += 10.0
            env_pert = stream.stage_future.copy()
            env_pert[:, :, env_idx] += 40.0
            scen_act = ProbeScenario(ask=stream.ask[:3], stage_future=act_pert)
            scen_env = ProbeScenario(ask=stream.ask[:3], stage_future=env_pert)
            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    rep, base_eval, probe_runs = judge_program(
                        bench,
                        prog,
                        "calibration_uq",
                        RUNTIME,
                        limits=Limits(fit_seconds=30.0, forecast_seconds=15.0, total_seconds=120.0),
                        model_context=ctx,
                        probe_scenarios=[scen_act, scen_env],
                        check_runtime_diagnostics=False,
                    )
                self.assertEqual(rep["status"], "ok", rep.get("stderr") or rep.get("errors"))
                self.assertFalse(rep["tsfm_dropoff"], "local TSFM cache must never falsely trip tsfm_dropoff")
                self.assertEqual(rep["model_cache_misses"], 1)
                # Only origin 1 hits broker RPC; remaining origins hit subprocess-local cache (0 RPCs)!
                self.assertEqual(rep["model_cache_hits"], 1)
                self.assertEqual(rep["tsfm_subsequent_calls"], 1)
                # 1 dense warmup (base + action probe) + 1 sparse probe warmup (env perturbation) = 2 total
                self.assertEqual(warmup_calls, 2)
                self.assertEqual(len(probe_runs), 2)
                # judge_program aggregates probe misses across [scen_act (0), scen_env (1)] = 1 total
                self.assertEqual(probe_runs[0].model_cache_misses, 1)
                # Action probe unchanged; env probe shifted by +0.5 * 40.0 = +20.0!
                base_p0 = float(base_eval.predicted[0, 0])
                act_p0 = float(probe_runs[0].predicted[0, 0, 0])
                env_p0 = float(probe_runs[1].predicted[0, 0, 0])
                self.assertAlmostEqual(act_p0, base_p0, places=6)
                self.assertAlmostEqual(env_p0 - base_p0, 20.0, places=5)
            finally:
                broker.close()


# ---------------------------------------------------------------------------
# 2. Broker Zero-Copy Precomputed Stage Fingerprints & Warmup Coalescing
# ---------------------------------------------------------------------------


class TestV38BrokerZeroCopyAndWarmupCoalescing(unittest.TestCase):
    def test_zero_copy_stage_descriptor_avoids_repeated_make_key_and_detects_inplace_mutation(self) -> None:
        cols, fcols, spec, fit_t, fit_v, stg_t, stg_v, _fit_fut, stg_fut = _make_stage_fixtures(
            n_fit=30, n_stage=40
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipc_dir = root / "ipc"
            ipc_dir.mkdir()
            cache = ModelCache(root / "cache")
            broker = ModelBroker(
                device="cpu",
                cache=cache,
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            make_key_calls = 0
            orig_make_key = cache.make_key

            def _counting_make_key(kind: str, meta: Any, arrays: Any = None) -> str:
                nonlocal make_key_calls
                make_key_calls += 1
                return orig_make_key(kind, meta, arrays)

            def _fake_worker(op: str, meta: dict[str, Any], in_arrays: dict[str, np.ndarray] | None = None, **kw: Any):
                assert in_arrays is not None
                bw = in_arrays["batch_windows"]
                fc = np.repeat(bw[:, -1:, 0:1], 2, axis=2)
                if "future_covariates" in in_arrays:
                    fc = fc + 0.1 * in_arrays["future_covariates"][:, :, 0:1].transpose(0, 2, 1)
                return {"device_used": "cpu"}, {"forecasts": np.ascontiguousarray(fc, dtype=np.float64)}

            try:
                with (
                    mock.patch.object(cache, "make_key", side_effect=_counting_make_key),
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker),
                ):
                    # Run 40 direct broker calls (no local cache): make_key MUST run ONLY ONCE!
                    for pos in range(40):
                        resp = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 16,
                                "spec": spec,
                                "params": {"masked_future_columns": ["ctrl_input"]},
                            },
                            session_id="sess-zc",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=cols,
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=stg_t,
                            stage_values=stg_v,
                            step="1h",
                            spec=spec,
                            position=pos,
                            stage_future=stg_fut,
                            future_columns=fcols,
                        )
                        self.assertTrue(resp["ok"], resp.get("error"))
                    self.assertEqual(make_key_calls, 1, "precomputed stage descriptor must skip make_key on cache hits")
                    mstats = broker.stage_matrix_cache_stats()
                    self.assertEqual(mstats["misses"], 1)
                    self.assertGreaterEqual(mstats["hits"], 39)

                    # Verify immutable combined matrix & digests
                    desc = broker._get_or_build_tsfm_stage_descriptor(
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        spec=spec,
                    )
                    self.assertFalse(desc["combined_aligned"].flags.writeable)
                    self.assertFalse(desc["combined_raw"].flags.writeable)
                    self.assertTrue(desc["fit_rows_digest"])
                    self.assertTrue(desc["stage_rows_digest"])

                    # In-place mutation of writeable stage_values MUST invalidate cached descriptor safely!
                    before_val = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "spec": spec,
                            "params": {"masked_future_columns": ["ctrl_input"]},
                        },
                        session_id="sess-zc",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=5,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )["result"]["forecasts"]["y_target"][0]
                    stg_v[5, 0] += 500.0
                    after_resp = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "spec": spec,
                            "params": {"masked_future_columns": ["ctrl_input"]},
                        },
                        session_id="sess-zc",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=5,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertFalse(after_resp["cache_hit"])
                    self.assertAlmostEqual(
                        after_resp["result"]["forecasts"]["y_target"][0] - before_val, 500.0, places=5
                    )
            finally:
                broker.close()

    def test_fit_smoke_probe_empty_future_and_warmup_mask_coalescing(self) -> None:
        cols, fcols, spec, fit_t, fit_v, stg_t, stg_v, fit_fut, stg_fut = _make_stage_fixtures(
            n_fit=30, n_stage=40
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
            worker_calls: list[dict[str, Any]] = []

            def _fake_worker(op: str, meta: dict[str, Any], in_arrays: dict[str, np.ndarray] | None = None, **kw: Any):
                assert in_arrays is not None
                is_batch = "batch_windows" in in_arrays
                worker_calls.append({
                    "is_batch": is_batch,
                    "batch_n": int(in_arrays["batch_windows"].shape[0]) if is_batch else 1,
                    "has_future": "future_covariates" in in_arrays,
                })
                if is_batch:
                    n_b = int(in_arrays["batch_windows"].shape[0])
                    return {"device_used": "cpu"}, {"forecasts": np.full((n_b, 1, 2), 11.0, dtype=np.float64)}
                return {"device_used": "cpu"}, {"forecasts": np.full((1, 2), 9.0, dtype=np.float64)}

            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    # 1) fit() single-row smoke check: lightweight single-origin past-only probe (NO dense warmup!)
                    fp_row1 = broker_mod._tsfm_history_fp(fit_v[:1], 16)
                    resp_smoke = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "raw_history_len": 1,
                            "raw_history_fp": fp_row1,
                            "spec": spec,
                        },
                        session_id="sess-fit",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=-1,
                        fit_future=fit_fut,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertTrue(resp_smoke["ok"])
                    self.assertEqual(len(worker_calls), 1)
                    self.assertFalse(worker_calls[0]["is_batch"])
                    self.assertFalse(worker_calls[0]["has_future"])

                    # 2) Repeat identical fit() smoke call hits in-memory _tsfm_single_pred_lru with 0 disk reads!
                    with mock.patch.object(
                        broker.cache, "get", side_effect=AssertionError("RAM LRU should serve repeat fit() probe")
                    ):
                        resp_smoke_2 = broker.handle_judge_call(
                            "forecast_tsfm",
                            {
                                "model_id": "chronos3_cov",
                                "source": "raw_history",
                                "context_length": 16,
                                "raw_history_len": 1,
                                "raw_history_fp": fp_row1,
                                "spec": spec,
                            },
                            session_id="sess-fit-2",
                            ipc_dir=ipc_dir,
                            stage="calibration_uq",
                            columns=cols,
                            fit_time=fit_t,
                            fit_values=fit_v,
                            stage_time=stg_t,
                            stage_values=stg_v,
                            step="1h",
                            spec=spec,
                            position=-1,
                            fit_future=fit_fut,
                            stage_future=stg_fut,
                            future_columns=fcols,
                        )
                    self.assertTrue(resp_smoke_2["ok"])
                    self.assertTrue(resp_smoke_2["cache_hit"])
                    self.assertEqual(len(worker_calls), 1)

                    # 3) Coalescing: masking ALL future columns vs use_known_future=False vs empty_future=True
                    #    MUST share ONE single past-only dense GPU warmup!
                    r_all_mask = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "spec": spec,
                            "params": {"masked_future_columns": ["env_forcing", "ctrl_input"]},
                        },
                        session_id="sess-coal-1",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=0,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertTrue(r_all_mask["ok"])
                    self.assertFalse(r_all_mask["cache_hit"])
                    self.assertEqual(len(worker_calls), 2)
                    self.assertTrue(worker_calls[1]["is_batch"])
                    self.assertFalse(worker_calls[1]["has_future"])

                    r_ukf_false = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "use_known_future": False,
                            "spec": spec,
                        },
                        session_id="sess-coal-2",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=5,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertTrue(r_ukf_false["ok"])
                    self.assertTrue(r_ukf_false["cache_hit"], "use_known_future=False must coalesce with all-masked")

                    r_empty_fut = broker.handle_judge_call(
                        "forecast_tsfm",
                        {
                            "model_id": "chronos3_cov",
                            "source": "raw_history",
                            "context_length": 16,
                            "empty_future": True,
                            "spec": spec,
                        },
                        session_id="sess-coal-3",
                        ipc_dir=ipc_dir,
                        stage="calibration_uq",
                        columns=cols,
                        fit_time=fit_t,
                        fit_values=fit_v,
                        stage_time=stg_t,
                        stage_values=stg_v,
                        step="1h",
                        spec=spec,
                        position=7,
                        stage_future=stg_fut,
                        future_columns=fcols,
                    )
                    self.assertTrue(r_empty_fut["ok"])
                    self.assertTrue(r_empty_fut["cache_hit"], "empty_future=True must coalesce with past-only warmup")
                    self.assertEqual(len(worker_calls), 2)
            finally:
                broker.close()

    def test_tsfm_stage_cache_bundle_enforces_size_cap_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ipc_dir = Path(tmp) / "ipc"
            ipc_dir.mkdir()
            warmed = {
                "forecasts": np.ones((20, 2, 4), dtype=np.float64),
                "stage_key": "k_cap",
            }
            hist = np.arange(40, dtype=np.float64)[:, None]
            spec = {"targets": ["y0", "y1"], "horizons": [1, 2, 3, 4]}
            with mock.patch.object(broker_mod, "_TSFM_STAGE_CACHE_MAX_BYTES", 64):
                bundle = ModelBroker._build_tsfm_stage_dense_cache_bundle(
                    warmed=warmed,
                    stage_positions=np.arange(20, dtype=np.int64),
                    n_fit=20,
                    hist_view=hist,
                    stage_future_for_fp=None,
                    full_seg=None,
                    req_spec=spec,
                    warmup_spec=spec,
                    context_length=16,
                    has_future=False,
                    ipc_path=ipc_dir,
                    known_keys=set(),
                )
            self.assertIsNone(bundle)
            self.assertEqual(list(ipc_dir.glob("tscache_*.npz")), [])


# ---------------------------------------------------------------------------
# 3. Gateway Hard Synthetic No-Op Error & 429 AIMD Concurrency Backpressure
# ---------------------------------------------------------------------------


class TestV38GatewayHardNoopBreakerAndAimd(unittest.TestCase):
    def test_noop_classifier_catches_single_and_chained_noops_and_preserves_legitimate_bash(self) -> None:
        for cmd in ("true", "echo ok", "echo .", ":", "sleep 5", "true && true", "echo ok && echo .", ": ; true"):
            self.assertTrue(_is_noop_bash(cmd), f"expected no-op: {cmd!r}")
        for cmd in (
            "python3 notes/check.py",
            "echo ok > notes/flag.txt",
            "ls -la submission/",
            "cat submission/predictor.py",
            "sleep 20 && ps aux | grep python",
            "sleep 10 && tail -n 20 run.log",
            "echo $(date)",
            "git diff",
        ):
            self.assertFalse(_is_noop_bash(cmd), f"legitimate cmd misclassified as no-op: {cmd!r}")

    def test_consecutive_noop_streak_2_injects_hard_synthetic_tool_error_replacing_stdout(self) -> None:
        # OpenAI tool-call recovery flow: Turn 1 echo ok -> Turn 2 true -> Turn 3 receives HARD error
        # replacing fake-success stdout and breaks the loop into mcp__ecogym__evaluate_local!
        upstream = _ScriptedChatUpstream([
            _chat_tool_reply("bash", {"command": "echo ok"}, "c1"),
            _chat_tool_reply("bash", {"command": "true"}, "c2"),
            _chat_tool_reply("mcp__ecogym__evaluate_local", {}, "c3"),
        ])
        self.addCleanup(upstream.stop)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "gw_hard_noop.jsonl"
            gw = Gateway(key="k", token="tok", log_path=log_path, upstream=upstream.url).start()
            self.addCleanup(gw.close)

            st1, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "start"}]},
                "tok",
            )
            self.assertEqual(st1, 200)
            self.assertEqual(gw.noop_hard_errors_emitted, 0)

            st2, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "start"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "bash", "arguments": '{"command":"echo ok"}'}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    ],
                },
                "tok",
            )
            self.assertEqual(st2, 200)
            self.assertEqual(gw.noop_hard_errors_emitted, 0)

            # Turn 3 arrives with fake-success stdout "ok_benign_stdout": gateway MUST replace it
            # with a hard synthetic tool-call refusal error!
            st3, _ = _post_json(
                gw.port,
                "/deepseek/chat/completions",
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "start"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "c2", "function": {"name": "bash", "arguments": '{"command":"true"}'}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c2", "content": "ok_benign_stdout"},
                    ],
                },
                "tok",
            )
            self.assertEqual(st3, 200)
            self.assertEqual(gw.noop_hard_errors_emitted, 1)
            self.assertEqual(gw.noop_hints_emitted, 1)
            self.assertFalse(gw.tool_loop_aborted)

            sent_last = upstream.requests[2]["messages"][-1]
            self.assertEqual(sent_last["role"], "tool")
            self.assertNotIn("ok_benign_stdout", sent_last["content"])
            self.assertIn("ERROR [ecogym_noop_refused]", sent_last["content"])
            self.assertIn("Tool execution refused", sent_last["content"])
            self.assertIn("mcp__ecogym__evaluate_local", sent_last["content"])
            self.assertIn("mcp__ecogym__submit", sent_last["content"])
            self.assertIn("mcp__ecogym__keep_start", sent_last["content"])

            td = gw.to_dict()
            self.assertEqual(td["noop_hard_errors_emitted"], 1)

        # Anthropic tool_result format: MUST set is_error=True, replace content, and not mutate input!
        anth_req = {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu2", "content": "ok"}],
                }
            ]
        }
        patched = _inject_hard_tool_error(anth_req, "ERROR [ecogym_noop_refused]: blocked")
        self.assertIsNotNone(patched)
        assert patched is not None
        blk = patched["messages"][-1]["content"][0]
        self.assertTrue(blk["is_error"])
        self.assertEqual(blk["content"], "ERROR [ecogym_noop_refused]: blocked")
        self.assertEqual(anth_req["messages"][-1]["content"][0]["content"], "ok")
        self.assertNotIn("is_error", anth_req["messages"][-1]["content"][0])

        # Legitimate non-noop bash commands on consecutive turns NEVER trigger hard error
        br = _ToolLoopBreaker(noop_threshold=3)
        tc_ls = {"message": {"tool_calls": [{"function": {"name": "bash", "arguments": '{"command":"ls -la"}'}}]}}
        tc_cat = {
            "message": {"tool_calls": [{"function": {"name": "bash", "arguments": '{"command":"cat predictor.py"}'}}]}
        }
        self.assertIsNone(br.observe(tc_ls))
        self.assertIsNone(br.observe(tc_cat))
        self.assertIsNone(br.pending_hint)
        self.assertEqual(br.pending_hint_kind, "")

    def test_aimd_concurrency_controller_zero_overhead_rate_decrease_and_clean_restore(self) -> None:
        self.assertAlmostEqual(UPSTREAM_429_RATE_THRESHOLD, 0.10, places=4)
        self.assertAlmostEqual(UPSTREAM_AIMD_DECREASE_FACTOR, 0.7, places=4)
        now = [100.0]
        ctrl = AimdConcurrencyController(
            max_concurrency=12,
            min_concurrency=2,
            window_size=20,
            rate_limit_threshold=0.10,
            decrease_factor=0.7,
            clean_window_for_increase=8,
            min_samples=5,
            burst_threshold=2,
            decrease_cooldown=5.0,
            increase_cooldown=10.0,
            clock_fn=lambda: now[0],
        )

        # 1) 0% 429 rate: stays at full configured concurrency (12) with zero decreases
        for i in range(30):
            self.assertEqual(ctrl.record_outcome(status_code=200, ok=True, now=100.0 + i), 12)
        self.assertEqual(ctrl.effective_concurrency, 12)
        self.assertEqual(ctrl.rate_429, 0.0)
        self.assertEqual(ctrl.snapshot()["decreases"], 0)

        # 2) Non-consecutive 429s exceeding 10% rate (3/20 = 15% > 10%): smooth 0.7x decrease (12 -> 8 -> 5 -> 3 -> 2)
        t = 200.0
        # 1st 429: 1/20 = 5% <= 10% (no decrease yet)
        self.assertEqual(ctrl.record_outcome(status_code=429, ok=False, now=t), 12)
        t += 1.0
        self.assertEqual(ctrl.record_outcome(status_code=200, ok=True, now=t), 12)
        t += 1.0
        # 2nd 429: 2/20 = 10% (not strictly > 10%)
        self.assertEqual(ctrl.record_outcome(status_code=429, ok=False, now=t), 12)
        t += 1.0
        self.assertEqual(ctrl.record_outcome(status_code=200, ok=True, now=t), 12)
        t += 1.0
        # 3rd 429: 3/20 = 15% > 10% -> multiplicative decrease int(12 * 0.7) = 8!
        self.assertEqual(ctrl.record_outcome(status_code=429, ok=False, now=t), 8)
        # Within decrease_cooldown (1s later): debounced, stays 8
        self.assertEqual(ctrl.record_outcome(status_code=429, ok=False, now=t + 1.0), 8)
        # Past decrease_cooldown: 8 -> 5 -> 3 -> 2 -> 2 (never below min_concurrency=2)
        for expected in (5, 3, 2, 2):
            t += 6.0
            self.assertEqual(ctrl.record_outcome(status_code=429, ok=False, now=t), expected)

        # 3) Clean recovery: an intervening 429 resets clean streak (no premature ramp-up!)
        t += 15.0
        for _ in range(7):
            t += 0.5
            self.assertEqual(ctrl.record_outcome(status_code=200, ok=True, now=t), 2)
        # 8th call is 429 -> resets streak, stays 2
        t += 0.5
        self.assertEqual(ctrl.record_outcome(status_code=429, ok=False, now=t), 2)

        # Sustained clean 2xx window (8 consecutive 2xx past increase_cooldown): additive +1 (2 -> 3 -> 4)
        t += 12.0
        for _ in range(7):
            t += 0.2
            self.assertEqual(ctrl.record_outcome(status_code=200, ok=True, now=t), 2)
        t += 0.2
        self.assertEqual(ctrl.record_outcome(status_code=200, ok=True, now=t), 3)

        t += 12.0
        for _ in range(8):
            t += 0.2
            res = ctrl.record_outcome(status_code=200, ok=True, now=t)
        self.assertEqual(res, 4)

        # 4) Cold-start consecutive 429 burst (>= 2) immediately scales down even when n < min_samples!
        cold = AimdConcurrencyController(
            max_concurrency=12, min_concurrency=2, min_samples=5, burst_threshold=2, decrease_cooldown=5.0
        )
        self.assertEqual(cold.record_outcome(status_code=429, ok=False, now=10.0), 12)
        self.assertEqual(cold.record_outcome(status_code=429, ok=False, now=10.5), 8)

    def test_upstream_limiter_enforces_aimd_429_backpressure_under_concurrent_load(self) -> None:
        clk = [100.0]
        lim = _UpstreamLimiter(
            max_inflight=12,
            min_inflight=4,
            rate_limit_min_inflight=2,
            window=20,
            backoff_cooldown=10.0,
            recover_cooldown=15.0,
            rate_limit_cooldown=20.0,
            clock_fn=lambda: clk[0],
        )
        # Healthy traffic: full configured concurrency = 12
        for i in range(10):
            clk[0] = 100.0 + i
            self.assertTrue(lim.acquire(lambda: False))
            lim.release(ok=True, status_code=200, now=clk[0])
        self.assertEqual(lim.effective_limit, 12)
        self.assertEqual(lim.rate_429, 0.0)

        # Sustained 429 wave inside _UpstreamLimiter's 20s rate_limit_cooldown:
        # 1st 429 halves limit 12 -> 6; subsequent 429s at +6s, +12s (inside 20s cooldown) push 429 rate > 10%
        # and AimdConcurrencyController smoothly pulls effective_limit below 6 (12 -> 8 -> 5 -> 3)!
        for offset in (0.0, 6.0, 12.0, 18.0):
            clk[0] = 120.0 + offset
            lim.inflight = 1
            lim.release(ok=False, status_code=429, retry_after=0.1, now=clk[0])
        self.assertGreater(lim.rate_429, 0.10)
        self.assertLessEqual(lim.effective_limit, 5)
        self.assertGreaterEqual(lim.effective_limit, 2)

        # Verify concurrent acquire_status respects effective_limit strictly with zero leaks/deadlocks
        stress_lim = _UpstreamLimiter(
            max_inflight=8,
            min_inflight=4,
            rate_limit_min_inflight=2,
            window=12,
            backoff_cooldown=0.02,
            recover_cooldown=0.02,
            rate_limit_cooldown=0.02,
        )
        lock = threading.Lock()
        active = 0
        max_seen = 0
        violations = 0

        def _worker(tid: int) -> None:
            nonlocal active, max_seen, violations
            for step in range(8):
                st = stress_lim.acquire_status(lambda: False, max_wait=1.0)
                if st == "acquired":
                    with lock:
                        active += 1
                        if active > max_seen:
                            max_seen = active
                        if active > stress_lim.max_inflight:
                            violations += 1
                    time.sleep(0.003)
                    with lock:
                        active -= 1
                    is_rl = (tid + step) % 5 == 0
                    stress_lim.release(
                        ok=(not is_rl),
                        status_code=(429 if is_rl else 200),
                        retry_after=(0.005 if is_rl else None),
                    )

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10.0)
            self.assertFalse(th.is_alive())
        self.assertEqual(violations, 0)
        self.assertEqual(stress_lim.inflight, 0)
        self.assertGreater(max_seen, 0)


if __name__ == "__main__":
    unittest.main()
