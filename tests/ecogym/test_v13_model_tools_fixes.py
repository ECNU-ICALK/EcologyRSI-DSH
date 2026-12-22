"""Comprehensive regression and end-to-end tests for V13 P0/P1 Model-as-Tool fixes."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import AgentSpec, run_agent
from ecogym.episodes.export import sanitize
from ecogym.episodes.gateway import Gateway
from ecogym.episodes.governor import cpu_model_governor, gpu_governor
from ecogym.episodes.judge import DEFAULT_TSFM_WARMUP_SECONDS, Limits, judge_program
from ecogym.episodes.mcp import ToolError
from ecogym.episodes.models import (
    BROKER_AUTH_FILE_ENV,
    BROKER_TOKEN_ENV,
    BROKER_URL_ENV,
    ArtifactError,
    ArtifactStore,
    ModelBroker,
    ModelCache,
    ModelToolsConfig,
    ModelToolsContext,
    bundle_harness_with_artifacts,
    generate_client_shim_source,
    import_harness_bundle,
    install_pyshim,
    worker_main,
    write_broker_auth_file,
)
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.tools import EpisodeTools
from ecogym.evolution.evidence import model_artifacts_summary
from ecogym.evolution.evolver import EvolverTools, run_evolver
from ecogym.evolution.pareto import operator_schedule_section, unused_ml_families
from ecogym.harness import Harness
from ecogym.harness import store as store_harness
from ecogym.kernel import clock
from ecogym.task.suite import SuiteGates

from .helpers import synthetic_bench, synthetic_frame

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = sbx.Runtime(
        python=Path(sys.executable),
        python_roots=tuple(dict.fromkeys([Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()])),
        node_root=None,
        dsh=None,
        links=tuple(dict.fromkeys(sbx.symlinks(Path(sys.executable)))),
    )


def _load_shim_module(env_overrides: dict[str, str]):
    ns: dict[str, object] = {}
    src = generate_client_shim_source()
    with mock.patch.dict(os.environ, env_overrides, clear=False):
        exec(compile(src, "ecogym_models.py", "exec"), ns)
    return SimpleNamespace(**ns)


class P0BrokerAuthFileAndDshTests(unittest.TestCase):
    def test_broker_auth_file_permissions_redaction_and_client_shim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            try:
                ctx = ModelToolsContext(
                    config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                    allowed_models=("builtin_ridge_mlp",),
                    broker=broker,
                )
                sess = broker.register_http_session(context=ctx)
                auth_path = write_broker_auth_file(root, url=sess["url"], token=sess["token"])
                self.assertEqual(stat.S_IMODE(auth_path.stat().st_mode), 0o600)

                raw_text = auth_path.read_text(encoding="utf-8")
                redacted = json.dumps(sanitize({"stdout": raw_text}))
                self.assertNotIn(sess["token"], redacted)
                self.assertIn("<redacted>", redacted)

                # Client shim authenticates using ECOGYM_MODEL_BROKER_AUTH_FILE alone (no API_TOKEN env!)
                shim = _load_shim_module({})
                env_file_only = {
                    BROKER_URL_ENV: sess["url"],
                    BROKER_AUTH_FILE_ENV: str(auth_path),
                    BROKER_TOKEN_ENV: "",
                }
                with mock.patch.dict(os.environ, env_file_only, clear=False):
                    avail = shim.list_available()
                self.assertIn("builtin_ridge_mlp", avail["allowed_models"])

                # Backward-compatible fallback: ECOGYM_MODEL_BROKER_API_TOKEN still works when auth file is unset
                env_tok_only = {
                    BROKER_URL_ENV: sess["url"],
                    BROKER_AUTH_FILE_ENV: "",
                    BROKER_TOKEN_ENV: sess["token"],
                }
                with mock.patch.dict(os.environ, env_tok_only, clear=False):
                    avail2 = shim.list_available()
                self.assertIn("builtin_ridge_mlp", avail2["allowed_models"])
            finally:
                broker.close()

    def test_real_dsh_headless_survives_env_scrubbing_and_calls_broker(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        try:
            rt = sbx.discover_runtime()
        except sbx.SandboxUnavailable:
            # Fall back to discovering dsh + current python when agent venv isn't installed
            import shutil

            dsh_bin = os.environ.get("ECOGYM_DSH_BIN") or shutil.which("dsh")
            node_bin = shutil.which("node")
            if not dsh_bin or not node_bin:
                self.skipTest("dsh or node not installed")
            dsh_p = Path(dsh_bin).expanduser()
            dsh_root = next((p for p in dsh_p.resolve().parents if (p / "package.json").is_file()), None)
            rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=tuple(dict.fromkeys([Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()])),
                node_root=Path(node_bin).resolve().parent.parent,
                dsh=dsh_p,
                links=tuple(dict.fromkeys(
                    sbx.symlinks(Path(sys.executable)) + sbx.symlinks(Path(node_bin)) + sbx.symlinks(dsh_p)
                )),
                dsh_root=dsh_root,
            )
        if rt.dsh is None or rt.node_root is None:
            self.skipTest("dsh not installed")

        tool_outputs: list[str] = []
        turn_counter = [0]
        py_exe = str(rt.python)
        bash_cmd = (
            f'"{py_exe}" -c "'
            "import json, os, ecogym_models; "
            "assert 'ECOGYM_MODEL_BROKER_API_TOKEN' not in os.environ, 'token env leaked'; "
            "assert os.environ.get('ECOGYM_MODEL_BROKER_AUTH_FILE'), 'auth file env missing'; "
            "avail = ecogym_models.list_available(); "
            "print('DSH_BROKER_OK:' + json.dumps(avail))"
            '"'
        )

        class _MockLLMHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages") or []
                for m in msgs:
                    if not isinstance(m, dict):
                        continue
                    content = m.get("content")
                    if isinstance(content, list):
                        for blk in content:
                            if isinstance(blk, dict) and blk.get("type") == "tool_result":
                                tool_outputs.append(str(blk.get("content") or ""))
                    elif m.get("role") == "tool" and isinstance(content, str):
                        tool_outputs.append(content)
                turn_counter[0] += 1
                events: list[tuple[str, dict]] = []
                if turn_counter[0] == 1:
                    inp_json = json.dumps({"description": "Probe model broker via ecogym_models", "command": bash_cmd})
                    msg1 = {
                        "id": "msg_1", "type": "message", "role": "assistant", "model": "deepseek-chat",
                        "content": [], "stop_reason": None, "usage": {"input_tokens": 10, "output_tokens": 0},
                    }
                    blk1 = {"type": "tool_use", "id": "toolu_broker_1", "name": "bash", "input": {}}
                    events = [
                        ("message_start", {"type": "message_start", "message": msg1}),
                        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": blk1}),
                        (
                            "content_block_delta",
                            {
                                "type": "content_block_delta", "index": 0,
                                "delta": {"type": "input_json_delta", "partial_json": inp_json},
                            },
                        ),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        (
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                                "usage": {"output_tokens": 15},
                            },
                        ),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                else:
                    msg2 = {
                        "id": "msg_2", "type": "message", "role": "assistant", "model": "deepseek-chat",
                        "content": [], "stop_reason": None, "usage": {"input_tokens": 20, "output_tokens": 0},
                    }
                    events = [
                        ("message_start", {"type": "message_start", "message": msg2}),
                        (
                            "content_block_start",
                            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                        ),
                        (
                            "content_block_delta",
                            {
                                "type": "content_block_delta", "index": 0,
                                "delta": {"type": "text_delta", "text": "ALL_OK"},
                            },
                        ),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        (
                            "message_delta",
                            {
                                "type": "message_delta",
                                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                "usage": {"output_tokens": 5},
                            },
                        ),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                raw = "".join(f"event: {ev}\ndata: {json.dumps(data)}\n\n" for ev, data in events).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        up_url = f"http://127.0.0.1:{upstream.server_address[1]}"

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp)
            root = base / "ep-dsh-test"
            traj = base / "traj"
            (root / "work").mkdir(parents=True)
            install_pyshim(root)

            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(base / "cache"),
                artifacts=ArtifactStore(base / "arts"),
                python_executable=sys.executable,
            )
            try:
                ctx = ModelToolsContext(
                    config=ModelToolsConfig(model_tools_enabled=True, enabled_models=("builtin_ridge_mlp",)),
                    allowed_models=("builtin_ridge_mlp",),
                    broker=broker,
                )
                ctx.ensure_broker(start_http=True)
                gw = Gateway(
                    key="fake-key",
                    token="gw-sess-token-123456",
                    log_path=traj / "llm_calls.jsonl",
                    upstream=up_url,
                    deadline=clock.now() + 60.0,
                )
                agent = AgentSpec(model="deepseek-chat", reasoning_effort="off", web_search=False, subagent_depth=0)
                session = run_agent(
                    root=root,
                    prompt="Run the broker probe command.",
                    agent=agent,
                    tools=[],
                    gateway=gw,
                    deadline=clock.now() + 60.0,
                    trajectory=traj,
                    runtime=rt,
                    model_context=ctx,
                )
                err_tail = (traj / "agent_stderr.txt").read_text(errors="replace")[-500:]
                self.assertEqual(session.status, "finished", f"stderr={err_tail}")
                combined = "\n".join(tool_outputs)
                self.assertIn("DSH_BROKER_OK:", combined)
                self.assertIn("builtin_ridge_mlp", combined)
                # Auth file cleaned up on session teardown
                self.assertFalse((root / ".ecogym_broker_auth").exists())
            finally:
                ctx.release_http_session()
                broker.close()
                upstream.shutdown()
                upstream.server_close()


class P0JudgeWarmupCircuitBreakerAndCovSelectTests(unittest.TestCase):
    def test_judge_warmup_timeout_aligned_600s_and_watchdog_extends_during_tool_call(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        seen_timeouts: list[tuple[str, int | None, float]] = []

        class _SlowWarmupBroker:
            def handle_judge_call(self, method, payload, *, position, timeout, **kwargs):
                seen_timeouts.append((method, position, float(timeout)))
                if method == "forecast_tsfm" and position == 0:
                    # Sleep LONGER than limits.total_seconds (3.0s) to prove watchdog limit[0] & deadline extend!
                    time.sleep(3.5)
                spec = kwargs["spec"]
                fc = {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}
                return {"ok": True, "result": {"forecasts": fc}, "error": None, "cache_hit": position != 0}

            def close_session(self, session_id: str) -> int:
                return 0

        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=_SlowWarmupBroker(),
            tool_call_seconds=300.0,
        )
        predictor_code = """
import ecogym_models
class Predictor:
    def __init__(self, spec):
        self.spec = spec
    def fit(self, history):
        pass
    def forecast(self, history):
        return ecogym_models.forecast_tsfm("chronos3_cov", history, self.spec, use_raw_history=True, max_covariates=8)
"""
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "prog"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")
            report, _ = judge_program(
                bench,
                program,
                "calibration_uq",
                RUNTIME,
                limits=Limits(fit_seconds=10.0, forecast_seconds=2.0, total_seconds=3.0),
                model_context=ctx,
            )
        self.assertEqual(report["status"], "ok", report.get("stderr") or report.get("errors"))
        self.assertGreaterEqual(report["model_tool_seconds"], 3.4)
        self.assertTrue(seen_timeouts)
        # First warmup timeout uses aligned 600s cap (not 300s!) when limits.total_seconds >= 60s
        # Here limits.total_seconds=1.2s -> max_tool_extension=300s, so timeout is bounded by 301.2s (> 1.2s!)
        self.assertGreater(seen_timeouts[0][2], 100.0)
        self.assertEqual(DEFAULT_TSFM_WARMUP_SECONDS, 600.0)

        # Also verify with standard 900s limits: warmup_stage_tsfm receives full 600.0s!
        seen_timeouts.clear()
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "prog2"
            program.mkdir()
            (program / "predictor.py").write_text(predictor_code, encoding="utf-8")
            with mock.patch.object(_SlowWarmupBroker, "handle_judge_call", wraps=ctx.broker.handle_judge_call):
                # Shorten sleep via fresh fast broker for 900s check
                fast_seen: list[float] = []

                class _FastBroker:
                    def handle_judge_call(self, method, payload, *, position, timeout, **kwargs):
                        fast_seen.append(float(timeout))
                        spec = kwargs["spec"]
                        return {
                            "ok": True,
                            "result": {"forecasts": {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}},
                            "error": None,
                            "cache_hit": True,
                        }

                    def close_session(self, session_id: str) -> int:
                        return 0

                ctx2 = ModelToolsContext(
                    config=ModelToolsConfig(
                        model_tools_enabled=True,
                        model_pretrained_enabled=True,
                        enabled_models=("chronos3_cov",),
                    ),
                    allowed_models=("chronos3_cov",),
                    broker=_FastBroker(),
                    tool_call_seconds=300.0,
                )
                rep2, _ = judge_program(
                    bench, program, "calibration_uq", RUNTIME, limits=Limits(total_seconds=900.0), model_context=ctx2
                )
        self.assertEqual(rep2["status"], "ok")
        self.assertGreaterEqual(fast_seen[0], 600.0)

    def test_warmup_stage_tsfm_negative_cache_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            calls = [0]

            def _boom(*args, **kwargs):
                calls[0] += 1
                raise TimeoutError("simulated 600s chronos3_cov timeout")

            fit_t = np.arange(0, 20, dtype=np.int64)
            fit_v = np.arange(20, dtype=np.float64)[:, None]
            st_t = np.arange(20, 25, dtype=np.int64)
            st_v = np.arange(20, 25, dtype=np.float64)[:, None]
            spec = {"targets": ["y"], "horizons": [1, 2]}
            try:
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_boom):
                    with self.assertRaises(TimeoutError):
                        broker.warmup_stage_tsfm(
                            "chronos3_cov", stage="calibration_uq", columns=["y"],
                            fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                            step="1h", spec=spec, context_length=8,
                        )
                    self.assertEqual(calls[0], 1)

                    # Subsequent calls fail fast via negative-cache circuit breaker without calling worker
                    t0 = time.monotonic()
                    with self.assertRaisesRegex(RuntimeError, "circuit breaker open"):
                        broker.warmup_stage_tsfm(
                            "chronos3_cov", stage="calibration_uq", columns=["y"],
                            fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                            step="1h", spec=spec, context_length=8,
                        )
                    self.assertLess(time.monotonic() - t0, 0.2)
                    self.assertEqual(calls[0], 1)

                # Cancellation must NOT poison the circuit breaker
                broker._warmup_failures.clear()
                cancel_ev = threading.Event()
                cancel_ev.set()
                with (
                    mock.patch.object(broker, "_worker_call_with_arrays", side_effect=RuntimeError("cancelled")),
                    self.assertRaises(RuntimeError),
                ):
                    broker.warmup_stage_tsfm(
                        "chronos3_cov", stage="calibration_uq", columns=["y"],
                        fit_time=fit_t, fit_values=fit_v, stage_time=st_t, stage_values=st_v,
                        step="1h", spec=spec, context_length=8, cancel=cancel_ev,
                    )
                self.assertEqual(len(broker._warmup_failures), 0)
            finally:
                broker.close()

    def test_tsfm_top_k_physical_covariate_selection_fit_only_and_dedup(self) -> None:
        rng = np.random.default_rng(7)
        n = 120
        s1 = rng.normal(size=n)
        s2 = rng.normal(size=n)
        y = np.zeros(n, dtype=np.float64)
        y[0] = s1[0]
        y[1:] = 0.7 * s1[1:] + 0.7 * s2[:-1] + 0.05 * rng.normal(size=n - 1)
        # Col 1: contemporaneous driver s1; Col 2: exact collinear duplicate of col 1; Col 3: lag-1 causal driver s2
        c1 = s1 * 2.0 + 0.01 * rng.normal(size=n)
        c2 = c1 * 3.0 + 1.0  # collinear (> 0.999) with c1
        c3 = s2.copy()  # independent of s1, strongly predicts y_{t+1}
        noise = rng.normal(size=(n, 20))
        fit_vals = np.column_stack([y, c1, c2, c3, noise])
        stats = broker_mod._fit_tsfm_stats(fit_vals, n_targets=1)
        sel = broker_mod._select_tsfm_covariates(
            fit_vals, n_targets=1, live_mask=stats["live_exog_mask"], max_covariates=4
        )
        assert sel is not None
        self.assertEqual(sel.shape, (1, 4))
        chosen = sel[0].tolist()
        # Col 3 (lag-1 driver) and exactly ONE of collinear pair {Col 1, Col 2} must be selected
        self.assertIn(3, chosen)
        self.assertEqual(sum(c in chosen for c in (1, 2)), 1)
        self.assertNotIn(0, chosen)

        # max_covariates=0 disables capping
        self.assertIsNone(
            broker_mod._select_tsfm_covariates(
                fit_vals, n_targets=1, live_mask=stats["live_exog_mask"], max_covariates=0
            )
        )

        # Verify worker_main._resolve_target_cov_indices honors selected_cov_indices and single-window fallback
        wins = fit_vals[None, :, :]
        resolved = worker_main._resolve_target_cov_indices(
            0, fit_vals.shape[1], wins, live_exog_mask=stats["live_exog_mask"],
            selected_cov_indices=sel, max_covariates=4,
        )
        self.assertEqual(resolved, chosen)
        fallback_resolved = worker_main._resolve_target_cov_indices(
            0, fit_vals.shape[1], wins, live_exog_mask=stats["live_exog_mask"],
            selected_cov_indices=None, max_covariates=4,
        )
        self.assertEqual(len(fallback_resolved), 4)
        self.assertIn(3, fallback_resolved)
        self.assertEqual(sum(c in fallback_resolved for c in (1, 2)), 1)


class P0ParetoAndCustomContractTests(unittest.TestCase):
    def test_pareto_gen1_reserves_mode_b_slot_and_never_truncates_standalone_artifact(self) -> None:
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=True,
            ),
        )
        hints = unused_ml_families(used_families=(), model_context=ctx)
        self.assertTrue(any("train_standalone_model" in h for h in hints))

        # 3 slots in Gen-1 Mode B -> Slot c explicitly reserved for Mode B AND train_standalone_model NOT truncated
        sched3 = operator_schedule_section(
            ["a", "b", "c"], generation=1, is_seed_start=True, unused_ml_hints=hints, mode_b=True, mode_b_training=True
        )
        self.assertIn("候选 `c`（范式 C：Mode B", sched3)
        self.assertIn("train_standalone_model", sched3)
        self.assertIn("全量保留，不截断", sched3)

        # 2 slots in Gen-1 Mode B -> Slot b explicitly reserved for Mode B
        sched2 = operator_schedule_section(
            ["a", "b"], generation=1, is_seed_start=True, unused_ml_hints=hints, mode_b=True, mode_b_training=True
        )
        self.assertIn("候选 `b`（范式 B：Mode B", sched2)

        # Mode A unchanged (no Mode B slot injected)
        sched_a = operator_schedule_section(["a", "b", "c"], generation=1, is_seed_start=True, mode_b=False)
        self.assertNotIn("Mode B", sched_a)

    def test_custom_trainer_contract_in_mcp_schema_and_agents_md(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_training_enabled=True),
                artifacts=ArtifactStore(root / "arts"),
            )
            tools = EvolverTools(
                root=root,
                incumbent=Harness.load(Path("src/ecogym/harness/seed")),
                names=("a", "b"),
                tag="doc",
                smoke=bench,
                others=(),
                runtime=RUNTIME,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda *a: None,
                generation=1,
                model_context=ctx,
            )
            catalog = {t.name: t for t in tools.catalog()}
            desc = catalog["train_standalone_model"].description
            needles = (
                "--data-dir", "--output-dir", "--config", "manifest.json",
                "task_XXX.npz", "import ecogym", "model-python -I -B",
            )
            for needle in needles:
                self.assertIn(needle, desc)

            # Check AGENTS.md written by run_evolver contains complete custom trainer contract & minimal template
            captured_agents_md: list[str] = []

            def _capture_run_agent(*, root: Path, **kwargs):
                captured_agents_md.append((root / "work" / "AGENTS.md").read_text(encoding="utf-8"))
                return SimpleNamespace(
                    status="finished", activity={}, to_dict=lambda: {"status": "finished"},
                )

            with tempfile.TemporaryDirectory() as evo_tmp:
                ep = Path(evo_tmp)
                h_seed = store_harness(Harness.load(Path("src/ecogym/harness/seed")))
                suite = SimpleNamespace(
                    id="syn", train=[bench.task.id], digest="s",
                    gates=SuiteGates(), tasks=lambda _: [bench.task],
                )
                view = {
                    "run_id": "evo:doc",
                    "seed": {"digest": h_seed.digest, "name": "seed"},
                    "config": {"model_tools_enabled": True},
                    "suite": {"train": [bench.task.id]},
                    "rounds": [],
                    "notes": [],
                    "adoptions": [],
                }
                from ecogym.evolution.evolver import EvolverSettings

                with (
                    mock.patch("ecogym.evolution.evolver.run_agent", side_effect=_capture_run_agent),
                    mock.patch("ecogym.evolution.evolver.make_gateway", return_value=SimpleNamespace(
                        has_deepseek=False,
                        deadline=clock.now() + 600,
                        token_budget=10000,
                        on_call=None,
                        tool_call_timeout_ms=600000,
                        usage=lambda: {},
                    )),
                    mock.patch("ecogym.evolution.evolver.write_evidence", return_value={"model_artifacts": True}),
                    mock.patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)),
                    mock.patch("ecogym.evolution.evolver.discover_runtime", return_value=RUNTIME),
                ):
                    run_evolver(
                        run_id="evo:doc", generation=1, incumbent=h_seed, suite=suite,
                        tasks=[bench.task], benches={bench.task.id: bench}, view=view,
                        ledger_path=ep / "l.sqlite3",
                        settings=EvolverSettings(candidates=2, minutes=10, tokens=10000, model="deepseek-chat"),
                        repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                        limits=Limits(), model_context=ctx,
                    )
            self.assertEqual(len(captured_agents_md), 1)
            md = captured_agents_md[0]
            for needle in (
                "--data-dir", "--output-dir", "--config", "manifest.json",
                "task_XXX.npz", "import ecogym", "save_file",
            ):
                self.assertIn(needle, md)


class P1ArtifactCacheWorkerLruAndPipelineTests(unittest.TestCase):
    def test_artifact_verify_caches_integrity_and_invalidates_on_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactStore(Path(tmp) / "arts")
            m = store.save(
                name="cached_art",
                kind="tabular_regressor",
                trainer="builtin_ridge_mlp",
                weights={"w": np.arange(16, dtype=np.float64)},
                train_tasks=["t1", "t2"],
            )
            dig = m["digest"]
            self.assertIn("tensor_schema", m)
            self.assertEqual(m["tensor_schema"]["w"]["shape"], [16])

            with (
                mock.patch.object(
                    artifacts_mod, "load_weight_tensors", wraps=artifacts_mod.load_weight_tensors
                ) as m_load,
                mock.patch.object(artifacts_mod, "_sha256_file", wraps=artifacts_mod._sha256_file) as m_sha,
            ):
                store.verify(dig, allowed_tasks=["t1", "t2"], require_prefix_stage=True)
                self.assertEqual(m_load.call_count, 1)
                self.assertEqual(m_sha.call_count, 1)

                # 20 repeated verifies hit the stat-validated integrity cache (0 extra deserializations / hashes!)
                for _ in range(20):
                    info = store.verify(dig, allowed_tasks=["t1", "t2"], require_prefix_stage=True)
                    self.assertTrue(info["ok"])
                self.assertEqual(m_load.call_count, 1)
                self.assertEqual(m_sha.call_count, 1)

                # Policy checks are STILL enforced fresh even on cache hit
                with self.assertRaises(ArtifactError):
                    store.verify(dig, forbidden_tasks=["t2"], require_prefix_stage=True)
                with self.assertRaises(ArtifactError):
                    store.verify(dig, allowed_tasks=["t1"], require_prefix_stage=True)

                # Tampering on disk invalidates the cache immediately
                wpath = store.weights_path(dig)
                raw = wpath.read_bytes()
                wpath.write_bytes(raw + b"X")
                with self.assertRaises(ArtifactError):
                    store.verify(dig, require_prefix_stage=True)

    def test_worker_artifact_lru_and_no_disk_cache_file_storm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            try:
                rng = np.random.default_rng(1)
                x = rng.normal(size=(40, 4))
                y = x[:, 0] * 2.0 - x[:, 1]
                art = broker.train_standalone(
                    name="stream_test_art",
                    kind="tabular_regressor",
                    trainer="builtin_ridge_mlp",
                    train_data={"X_train": x, "y_train": y},
                    train_tasks=["t1"],
                )
                # Run 25 distinct streaming origins through predict_artifact
                for i in range(25):
                    pred, hit = broker.predict_artifact(art["digest"], x[i : i + 1])
                    self.assertFalse(hit)
                    self.assertEqual(pred.shape, (1,))
                # Repeat origin 0 -> in-memory LRU hit!
                pred_repeat, hit_repeat = broker.predict_artifact(art["digest"], x[0:1])
                self.assertTrue(hit_repeat)
                self.assertEqual(pred_repeat.shape, (1,))

                # ZERO per-origin disk cache files written under cache/infer/!
                infer_files = list((root / "cache" / "infer").rglob("*")) if (root / "cache" / "infer").exists() else []
                self.assertEqual([p for p in infer_files if p.is_file()], [])
            finally:
                broker.close()

    def test_shared_column_intersection_for_heterogeneous_suites(self) -> None:
        rng = np.random.default_rng(3)
        # Task A: 2 targets + 4 exog (e0, e1, e2, only_a)
        item_a = {
            "task_id": "task_a",
            "stage": "calibration_fit_prefix",
            "columns": ("t1", "t2", "e0", "e1", "e2", "only_a"),
            "values": rng.normal(size=(50, 6)),
            "spec": {"targets": ["t1", "t2"], "horizons": [1, 2]},
        }
        # Task B: 2 targets + 5 exog (e0, e1, e2, only_b1, only_b2) -> different column count!
        item_b = {
            "task_id": "task_b",
            "stage": "calibration_fit_prefix",
            "columns": ("t1", "t2", "e0", "e1", "e2", "only_b1", "only_b2"),
            "values": rng.normal(size=(60, 7)),
            "spec": {"targets": ["t1", "t2"], "horizons": [1, 2]},
        }
        # Multivariate sequence with channel_independent=False uses shared intersection (2 targets + 3 exog = 5)
        payload_seq, ci, schema = EvolverTools._prepare_standalone_train_data(
            [item_a, item_b], is_sequence=True, feature_schema={"channel_independent": False}
        )
        self.assertFalse(ci)
        self.assertEqual(schema["shared_targets"], ["t1", "t2"])
        self.assertEqual(schema["shared_exog"], ["e0", "e1", "e2"])
        self.assertEqual(payload_seq["tasks"]["task_a"]["values"].shape, (50, 5))
        self.assertEqual(payload_seq["tasks"]["task_b"]["values"].shape, (60, 5))

        # Disjoint targets (Microcosm B1 vs B2) with shared exog -> channel-independent + shared exog (4 cols)
        item_b_disjoint = {
            **item_b,
            "columns": ("s3", "s4", "e0", "e1", "e2", "only_b1", "only_b2"),
            "spec": {"targets": ["s3", "s4"], "horizons": [1, 2]},
        }
        payload_ci, ci2, schema2 = EvolverTools._prepare_standalone_train_data(
            [item_a, item_b_disjoint], is_sequence=True, feature_schema={"channel_independent": False}
        )
        self.assertTrue(ci2)
        self.assertEqual(schema2["shared_exog"], ["e0", "e1", "e2"])
        self.assertTrue(all(h.shape[1] == 4 for h in payload_ci["histories"]))

        # Tabular branch uses 9 lag+run features + 2 * 3 shared exog = 15 features
        payload_tab, _, schema_tab = EvolverTools._prepare_standalone_train_data(
            [item_a, item_b_disjoint], is_sequence=False, feature_schema={}
        )
        self.assertEqual(schema_tab["shared_exog"], ["e0", "e1", "e2"])
        self.assertEqual(payload_tab["X_train"].shape[1], 9 + 2 * 3)

    def test_custom_trainer_multifile_metrics_no_status_poison_and_quota_refund(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            arts = ArtifactStore(root / "arts")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True,
                    model_training_enabled=True,
                    model_max_trains_per_gen=2,
                ),
                artifacts=arts,
            )
            events_log: list[tuple[str, dict]] = []
            tools = EvolverTools(
                root=root,
                incumbent=Harness.load(Path("src/ecogym/harness/seed")),
                names=("a",),
                tag="custom",
                smoke=bench,
                others=(),
                runtime=RUNTIME,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda k, b: events_log.append((k, b)),
                generation=1,
                model_context=ctx,
            )

            # 1. Failing custom trainer refunds quota!
            (work / "bad_train.py").write_text("import sys; sys.exit(2)\n", encoding="utf-8")
            with self.assertRaises((ToolError, RuntimeError, ValueError, OSError)):
                tools.train_standalone_model("broken_v1", "custom_net", "bad_train.py")
            self.assertEqual(ctx.train_budget_remaining, 2)

            # 2. Valid multi-file custom trainer saves primary + extra_files + metrics.json + tensor_schema
            (work / "good_train.py").write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir', required=True)\n"
                "ap.add_argument('--output-dir', required=True)\n"
                "ap.add_argument('--config', required=True)\n"
                "args = ap.parse_args()\n"
                "m = json.loads((Path(args.data_dir) / 'manifest.json').read_text())\n"
                "np.savez(\n"
                "    Path(args.output_dir) / 'weights.npz',\n"
                "    layer1=np.ones((3, 2), dtype=np.float32),\n"
                "    bias=np.zeros((2,), dtype=np.float32),\n"
                ")\n"
                "np.savez(Path(args.output_dir) / 'aux_meta.npz', scale=np.array([1.5, 2.5], dtype=np.float64))\n"
                "meta = {'custom_loss': 0.123, 'n_tasks': len(m['tasks'])}\n"
                "(Path(args.output_dir) / 'metrics.json').write_text(json.dumps(meta))\n",
                encoding="utf-8",
            )
            res = tools.train_standalone_model("custom_multi_v1", "custom_prior", "good_train.py")
            self.assertTrue(res["ok"])
            self.assertEqual(ctx.train_budget_remaining, 1)
            manifest = res["manifest"]
            # Must NOT be poisoned with status="failed"!
            self.assertEqual(manifest["metrics"].get("status"), "ready")
            self.assertAlmostEqual(manifest["metrics"].get("custom_loss"), 0.123)
            self.assertIn("aux_meta.npz", manifest.get("extra_files") or {})
            self.assertEqual(manifest["tensor_schema"]["layer1"]["shape"], [3, 2])

            # Load primary & extra tensors cleanly
            prim = arts.load_tensors(manifest["digest"])
            self.assertEqual(prim["layer1"].shape, (3, 2))
            aux = arts.load_tensors(manifest["digest"], filename="aux_meta.npz")
            np.testing.assert_allclose(aux["scale"], [1.5, 2.5])

            # Bundle & import preserves extra_files
            h_dir = root / "h_test"
            h_dir.mkdir()
            (h_dir / "harness.toml").write_text(
                'name = "multi_art"\n[agent]\nmodel = "deepseek-chat"\n', encoding="utf-8"
            )
            (h_dir / "instructions.md").write_text("# test\n", encoding="utf-8")
            (h_dir / "template").mkdir()
            (h_dir / "template" / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, s): pass\n"
                "    def fit(self, h): pass\n"
                "    def forecast(self, h): return {}\n",
                encoding="utf-8",
            )
            mt_payload = {
                "schema": "ecogym.model-tools/1",
                "artifacts": [{"alias": "p1", "digest": manifest["digest"]}],
            }
            (h_dir / "template" / "model_tools.json").write_text(json.dumps(mt_payload), encoding="utf-8")
            stored_h = store_harness(Harness.load(h_dir))
            bundle_path = root / "bundle.tar.gz"
            bundle_harness_with_artifacts(stored_h.digest, bundle_path, store=arts)
            arts2 = ArtifactStore(root / "arts_imported")
            imp = import_harness_bundle(bundle_path, store=arts2)
            self.assertEqual(imp["artifacts_imported"], [manifest["digest"]])
            aux2 = arts2.load_tensors(manifest["digest"], filename="aux_meta.npz")
            np.testing.assert_allclose(aux2["scale"], [1.5, 2.5])

            # evidence/model_artifacts.md records tensor keys/shapes, weights_file, extra_files, and clean status!
            failed_events = [b for k, b in events_log if k == "evolver_model_train_failed"]
            trained_events = [b for k, b in events_log if k == "evolver_model_trained"]
            self.assertEqual(len(failed_events), 1)
            self.assertEqual(failed_events[0]["name"], "broken_v1")
            self.assertEqual(len(trained_events), 1)
            md = model_artifacts_summary({"model_artifacts": [trained_events[0]]})
            self.assertIn("weights.npz", md)
            self.assertIn("aux_meta.npz", md)
            self.assertIn("`layer1`[3, 2]:float32", md)
            self.assertIn("`ready`", md)
            self.assertNotIn("`failed`", md)

    def test_beam_branch_quota_partition_prevents_starvation(self) -> None:
        parent = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True, model_training_enabled=True, model_max_trains_per_gen=3
            ),
            generation=2,
        )
        parent.consume_train_budget(3)
        b0 = parent.fork_branch_context(2)
        b1 = parent.fork_branch_context(1)
        # Branch 0 exhausting its 2 trains cannot starve Branch 1's reserved 1 train
        self.assertEqual(b0.consume_train_budget(1), 1)
        self.assertEqual(b0.consume_train_budget(1), 0)
        with self.assertRaises(ValueError):
            b0.consume_train_budget(1)
        self.assertEqual(b1.consume_train_budget(1), 0)
        # Refund works up to cap
        self.assertEqual(b1.refund_train_budget(1), 1)

    def test_episode_evaluated_records_model_tool_observability(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    def __init__(self, s): pass\n", encoding="utf-8")
            events: list[tuple[str, dict]] = []
            tools = EpisodeTools(
                bench=bench, root=root, runtime=RUNTIME, limits=Limits(),
                deadline=clock.now() + 600.0, usage=lambda: {},
                event=lambda k, b: events.append((k, b)),
                reuse_local=False,
            )
            fake_report = {
                "status": "ok", "origins": 10, "score": 0.25, "interval": [0.2, 0.3],
                "coverage": 1.0, "cells": [], "fit_seconds": 0.5, "seconds": 12.5,
                "python_seconds": 2.5, "model_tool_seconds": 10.0,
                "model_cache_hits": 42, "model_cache_misses": 3,
                "errors": [], "stderr": "",
            }
            fake_eval = SimpleNamespace(
                score=lambda *a, **kw: 0.25,
                horizon_scores=lambda: {1: 0.25},
                stage=SimpleNamespace(name="calibration_uq"),
            )
            with mock.patch("ecogym.episodes.tools.judge_program", return_value=(fake_report, fake_eval)):
                out = tools.evaluate_local()
            self.assertAlmostEqual(out["model_tool_seconds"], 10.0)
            self.assertAlmostEqual(out["python_seconds"], 2.5)
            self.assertEqual(out["model_cache_hits"], 42)
            self.assertEqual(out["model_cache_misses"], 3)
            ev_evals = [b for k, b in events if k == "episode_evaluated"]
            self.assertEqual(len(ev_evals), 1)
            loc = ev_evals[0]["local"]
            self.assertAlmostEqual(loc["model_tool_seconds"], 10.0)
            self.assertAlmostEqual(loc["python_seconds"], 2.5)
            self.assertEqual(loc["model_cache_hits"], 42)
            self.assertEqual(loc["model_cache_misses"], 3)

    def test_cpu_vs_gpu_lane_isolation(self) -> None:
        self.assertEqual(broker_mod._classify_worker_lane("fit_tabular", {"model_id": "catboost"}), "cpu")
        self.assertEqual(broker_mod._classify_worker_lane("fit_tabular", {"model_id": "lightgbm"}), "cpu")
        self.assertEqual(broker_mod._classify_worker_lane("fit_tabular", {"model_id": "builtin_ridge_mlp"}), "cpu")
        self.assertEqual(broker_mod._classify_worker_lane("fit_tabular", {"model_id": "tabicl_v2"}), "gpu")
        self.assertEqual(broker_mod._classify_worker_lane("forecast_tsfm", {"model_id": "chronos3_cov"}), "gpu")
        self.assertEqual(
            broker_mod._classify_worker_lane("predict_artifact", {"weights_path": "/tmp/a.cbm", "manifest": {}}),
            "cpu",
        )
        self.assertEqual(
            broker_mod._classify_worker_lane(
                "predict_artifact", {"weights_path": "/tmp/w.safetensors", "manifest": {"trainer": "dlinear_revin"}}
            ),
            "gpu",
        )

        # Holding the GPU slot MUST NOT block lightweight CPU model calls!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            orig_gpu = gpu_governor().capacity
            orig_cpu = cpu_model_governor().capacity
            gpu_governor().configure(1)
            cpu_model_governor().configure(2)
            try:
                with gpu_governor().slot():
                    # GPU slot is completely occupied; CPU builtin_ridge_mlp must STILL succeed immediately!
                    x = np.arange(20, dtype=np.float64).reshape(10, 2)
                    y = x[:, 0] * 2.0
                    h, _ = broker.fit_tabular("builtin_ridge_mlp", x, y, session_id="s_iso")
                    pred, _ = broker.predict_tabular(h, x[:2], session_id="s_iso")
                    self.assertEqual(pred.shape, (2,))
            finally:
                broker.close()
                gpu_governor().configure(orig_gpu)
                cpu_model_governor().configure(orig_cpu)

    def test_tabicl_kv_cache_enabled_by_default_with_fallback(self) -> None:
        calls: list[dict] = []

        class _FakeTabICL:
            def __init__(self, device="cpu", random_state=0, verbose=False, kv_cache=False):
                calls.append({"device": device, "kv_cache": kv_cache})
                self.kv_cache = kv_cache

            def fit(self, X, y):
                if self.kv_cache:
                    raise RuntimeError("simulated kv_cache OOM")
                return self

            def predict(self, X):
                return np.zeros(X.shape[0], dtype=np.float32)

        fake_mod = SimpleNamespace(TabICLRegressor=_FakeTabICL)
        x = np.ones((12, 3), dtype=np.float64)
        y = np.ones((12,), dtype=np.float64)
        with mock.patch.dict(sys.modules, {"tabicl": fake_mod}):
            entry = worker_main._fit_tabular_estimator("tabicl_v2", x, y, device="cuda", config={}, seed=0)
        # First tried kv_cache=True on cuda, then cleanly fell back to kv_cache=False on cuda!
        self.assertEqual(calls[0], {"device": "cuda", "kv_cache": True})
        self.assertEqual(calls[1], {"device": "cuda", "kv_cache": False})
        self.assertEqual(entry["backend"], "tabicl:cuda")

        # When kv_cache=True succeeds, backend reports ':kv'
        calls.clear()

        class _GoodTabICL(_FakeTabICL):
            def fit(self, X, y):
                return self

        with mock.patch.dict(sys.modules, {"tabicl": SimpleNamespace(TabICLRegressor=_GoodTabICL)}):
            entry2 = worker_main._fit_tabular_estimator("tabicl_v2", x, y, device="cuda", config={}, seed=0)
        self.assertEqual(calls, [{"device": "cuda", "kv_cache": True}])
        self.assertEqual(entry2["backend"], "tabicl:cuda:kv")

    def test_sequence_estimator_episodic_wells_and_multiscale_norm(self) -> None:
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch not installed in local venv")

        # 1. Episodic 12-day wells separated by 4-step NaN gaps (Microcosm panel structure)
        rng = np.random.default_rng(7)
        segs = []
        for w in range(6):
            t = np.arange(12, dtype=np.float64)
            y = 1.0 + 0.2 * w + 0.15 * t + rng.normal(0.0, 0.01, size=12)
            ex = np.full(12, float(w), dtype=np.float64)
            segs.append(np.column_stack([y, ex]))
            if w < 5:
                segs.append(np.full((4, 2), np.nan, dtype=np.float64))
        panel = np.vstack(segs)
        entry = worker_main._fit_sequence_estimator(
            "dlinear_revin",
            panel,
            {"targets": ["y"], "horizons": [1, 2]},
            device="cpu",
            config={"epochs": 8},
            seed=0,
        )
        self.assertLessEqual(entry["lookback"], 10)
        self.assertGreaterEqual(int(entry["metrics"]["n_windows"]), 30)
        self.assertIn("val_norm_mse", entry["metrics"])
        # Inference right after a NaN well gap must not bleed the previous well
        tail_after_gap = np.vstack([
            np.full((4, 2), 999.0),
            np.full((4, 2), np.nan),
            np.array([[1.0, 0.0], [1.15, 0.0]]),
        ])
        pred = worker_main._predict_sequence_entry(entry, tail_after_gap)
        self.assertEqual(pred.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(pred)))
        self.assertLess(abs(float(pred[0, 0]) - 1.3), 10.0)

        # 2. Channel-independent multi-scale series (600-scale vs 20-scale) with per-task early stopping
        t_long = np.arange(80, dtype=np.float64)
        s_big = (600.0 + 30.0 * np.sin(t_long / 5.0))[:, None]
        s_small = (20.0 + 1.0 * np.sin(t_long / 5.0))[:, None]
        entry2 = worker_main._fit_sequence_estimator(
            "dlinear_revin",
            s_big,
            {"targets": ["y"], "horizons": [1, 2]},
            device="cpu",
            config={"epochs": 10, "lookback": 12},
            seed=0,
            extra_histories=[s_small],
        )
        self.assertIn("val_norm_mse", entry2["metrics"])
        self.assertEqual(entry2["lookback"], 12)
        p_small = worker_main._predict_sequence_entry(entry2, s_small[-12:])
        self.assertEqual(p_small.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(p_small)))

        # 3. Continuous segment (explicit segment_id) MUST keep full lookback across a 2-step sensor dropout
        tail_with_dropout = s_small[-12:].copy()
        tail_with_dropout[7:9, 0] = np.nan
        seen_inputs: list[np.ndarray] = []
        orig_net = entry2["net"]

        class _SpyNet:
            def eval(self):
                return orig_net.eval()

            def __call__(self, yw, ew):
                seen_inputs.append(yw.detach().cpu().numpy().copy())
                return orig_net(yw, ew)

        entry2_spy = {**entry2, "net": _SpyNet()}
        p_drop = worker_main._predict_sequence_entry(
            entry2_spy,
            tail_with_dropout,
            segment_id=np.zeros(12, dtype=np.int64),
        )
        self.assertEqual(p_drop.shape, (1, 2))
        self.assertTrue(np.all(np.isfinite(p_drop)))
        # Earlier valid steps before the 2-step dropout must be preserved (NOT flat-padded from row 9)
        self.assertAlmostEqual(float(seen_inputs[0][0, 0, 0]), float(tail_with_dropout[0, 0]), places=4)


class V13ReviewRegressionTests(unittest.TestCase):
    def test_non_warmup_forecast_tsfm_defaults_max_covariates_and_skips_dead_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            broker = ModelBroker(
                device="cpu",
                cache=ModelCache(root / "cache"),
                artifacts=ArtifactStore(root / "arts"),
                python_executable=sys.executable,
            )
            seen_meta: list[dict] = []

            def _fake_worker(op, meta, in_arrays=None, **kwargs):
                seen_meta.append(dict(meta))
                return {}, {"forecasts": np.ones((1, 2), dtype=np.float64)}

            try:
                hist = np.ones((40, 25), dtype=np.float64)
                spec = {"targets": ["y"], "horizons": [1, 2]}
                with mock.patch.object(broker, "_worker_call_with_arrays", side_effect=_fake_worker):
                    broker.forecast_tsfm("chronos3_cov", hist, spec)
                self.assertEqual(seen_meta[0]["params"]["max_covariates"], broker_mod.DEFAULT_MAX_TSFM_COVARIATES)

                with self.assertRaises(ValueError):
                    broker.forecast_tsfm("chronos3_cov", hist, spec, params={"max_covariates": -1})

                # Dead/constant second target column (ci < n_targets) must NOT crowd out live covariates
                rng = np.random.default_rng(11)
                n = 80
                x_good = rng.normal(size=n)
                y0 = 0.8 * x_good + 0.1 * rng.normal(size=n)
                y1_dead = np.full(n, np.nan)
                x_noise = rng.normal(size=n)
                fit_vals = np.column_stack([y0, y1_dead, x_good, x_noise])
                stats = broker_mod._fit_tsfm_stats(fit_vals, n_targets=2)
                sel = broker_mod._select_tsfm_covariates(
                    fit_vals, n_targets=2, live_mask=stats["live_exog_mask"], max_covariates=2
                )
                assert sel is not None
                self.assertNotIn(1, sel[0].tolist())
                self.assertIn(2, sel[0].tolist())
            finally:
                broker.close()

    def test_predict_tabular_and_sequence_use_in_memory_lru_zero_disk_storm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ModelCache(root / "cache")
            arts = ArtifactStore(root / "arts")
            broker = ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            try:
                rng = np.random.default_rng(5)
                x = rng.normal(size=(40, 3))
                y = x[:, 0] * 1.5 - x[:, 1]
                h, _ = broker.fit_tabular("builtin_ridge_mlp", x, y, session_id="s1")
                for i in range(15):
                    p, hit = broker.predict_tabular(h, x[i : i + 1], session_id="s1")
                    self.assertFalse(hit)
                    self.assertEqual(p.shape, (1,))
                p_hit, hit2 = broker.predict_tabular(h, x[0:1], session_id="s1")
                self.assertTrue(hit2)
                self.assertEqual(p_hit.shape, (1,))

                t = np.arange(50, dtype=np.float64)
                hist = np.column_stack([np.sin(t / 4.0), np.cos(t / 4.0)])
                spec = {"targets": ["a", "b"], "horizons": [1, 2]}
                sh, _ = broker.fit_sequence("builtin_ridge_mlp", hist, spec, session_id="s2", config={"lookback": 8})
                fc1, sh1 = broker.predict_sequence(sh, hist[-8:], spec=spec, session_id="s2")
                fc2, sh2 = broker.predict_sequence(sh, hist[-8:], spec=spec, session_id="s2")
                self.assertFalse(sh1)
                self.assertTrue(sh2)
                self.assertEqual(fc1, fc2)

                # ZERO per-origin disk cache files written under cache/infer/!
                infer_files = list((root / "cache" / "infer").rglob("*")) if (root / "cache" / "infer").exists() else []
                self.assertEqual([p for p in infer_files if p.is_file()], [])
            finally:
                broker.close()

    def test_refund_train_budget_zero_noop_and_branch_cap_enforced(self) -> None:
        parent = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True, model_training_enabled=True, model_max_trains_per_gen=3
            ),
            generation=1,
        )
        parent.consume_train_budget(3)
        self.assertEqual(parent.train_budget_remaining, 0)
        # Refunding 0 or negative must be a no-op (never inflate budget)
        self.assertEqual(parent.refund_train_budget(0), 0)
        self.assertEqual(parent.refund_train_budget(-2), 0)

        branch = parent.fork_branch_context(1)
        self.assertEqual(branch.consume_train_budget(1), 0)
        self.assertEqual(branch.refund_train_budget(5), 1)  # capped at branch_budget=1, NOT global 3!
        self.assertEqual(branch.train_budget_remaining, 1)

    def test_custom_trainer_primary_weight_rank_and_documented_template_runs_verbatim(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        bench = synthetic_bench(frame=synthetic_frame(days=20))
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            root = Path(tmp)
            work = root / "work"
            work.mkdir()
            arts = ArtifactStore(root / "arts")
            ctx = ModelToolsContext(
                config=ModelToolsConfig(
                    model_tools_enabled=True, model_training_enabled=True, model_max_trains_per_gen=3
                ),
                artifacts=arts,
            )
            tools = EvolverTools(
                root=root,
                incumbent=Harness.load(Path("src/ecogym/harness/seed")),
                names=("a",),
                tag="rank",
                smoke=bench,
                others=(),
                runtime=RUNTIME,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda *a: None,
                generation=1,
                model_context=ctx,
            )
            # 1. Primary stem 'model.npz' must beat auxiliary 'aux_scaler.safetensors'
            (work / "rank_train.py").write_text(
                "import argparse, json, struct\n"
                "from pathlib import Path\n"
                "import numpy as np\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--data-dir', required=True)\n"
                "ap.add_argument('--output-dir', required=True)\n"
                "ap.add_argument('--config', required=True)\n"
                "args = ap.parse_args()\n"
                "out = Path(args.output_dir)\n"
                "np.savez(out / 'model.npz', w=np.ones((2,), dtype=np.float32))\n"
                "hdr = json.dumps({'s': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()\n"
                "raw = np.array([1.0, 2.0], dtype='<f4').tobytes()\n"
                "(out / 'aux_scaler.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + raw)\n",
                encoding="utf-8",
            )
            res = tools.train_standalone_model("rank_test_v1", "custom_prior", "rank_train.py")
            self.assertEqual(res["manifest"]["weights_file"], "model.npz")
            self.assertIn("aux_scaler.safetensors", res["manifest"].get("extra_files") or {})

            # 2. Extract and run the EXACT minimal template documented in AGENTS.md verbatim!
            captured_md: list[str] = []

            def _cap(*, root: Path, **kwargs):
                captured_md.append((root / "work" / "AGENTS.md").read_text(encoding="utf-8"))
                return SimpleNamespace(status="finished", activity={}, to_dict=lambda: {"status": "finished"})

            from ecogym.evolution.evolver import EvolverSettings

            with tempfile.TemporaryDirectory() as evo_tmp:
                ep = Path(evo_tmp)
                h_seed = store_harness(Harness.load(Path("src/ecogym/harness/seed")))
                suite = SimpleNamespace(
                    id="syn", train=[bench.task.id], digest="s",
                    gates=SuiteGates(), tasks=lambda _: [bench.task],
                )
                view = {
                    "run_id": "evo:tpl", "seed": {"digest": h_seed.digest, "name": "seed"},
                    "config": {"model_tools_enabled": True}, "suite": {"train": [bench.task.id]},
                    "rounds": [], "notes": [], "adoptions": [],
                }
                with (
                    mock.patch("ecogym.evolution.evolver.run_agent", side_effect=_cap),
                    mock.patch("ecogym.evolution.evolver.make_gateway", return_value=SimpleNamespace(
                        has_deepseek=False, deadline=clock.now() + 600, token_budget=10000,
                        on_call=None, tool_call_timeout_ms=600000, usage=lambda: {},
                    )),
                    mock.patch("ecogym.evolution.evolver.write_evidence", return_value={"model_artifacts": True}),
                    mock.patch("ecogym.evolution.evolver._warm_incumbent_evals", return_value=({}, {}, False)),
                    mock.patch("ecogym.evolution.evolver.discover_runtime", return_value=RUNTIME),
                ):
                    run_evolver(
                        run_id="evo:tpl", generation=1, incumbent=h_seed, suite=suite,
                        tasks=[bench.task], benches={bench.task.id: bench}, view=view,
                        ledger_path=ep / "l.sqlite3",
                        settings=EvolverSettings(candidates=2, minutes=10, tokens=10000, model="deepseek-chat"),
                        repeats=1, episode_minutes=5, episode_tokens=5000, model="deepseek-chat",
                        limits=Limits(), model_context=ctx,
                    )
            import re

            m = re.search(r"```python\n(.*?)\n```", captured_md[0], re.DOTALL)
            assert m is not None, "minimal template code block not found in AGENTS.md"
            (work / "doc_template.py").write_text(m.group(1) + "\n", encoding="utf-8")
            res2 = tools.train_standalone_model("doc_tpl_v1", "custom_prior", "doc_template.py")
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["manifest"]["metrics"].get("status"), "ready")

    def test_channel_lag_no_cross_well_bleed_and_discovery_hints_and_evidence_schema(self) -> None:
        # 1. _channel_lag_features stops at >=2-step NaN well boundary (no bleed from prior well of 999.0)
        well1 = np.full(12, 999.0, dtype=np.float64)
        gap = np.full(4, np.nan, dtype=np.float64)
        well2 = np.array([1.0, 1.2, 1.4], dtype=np.float64)
        series = np.concatenate([well1, gap, well2])
        built = EvolverTools._channel_lag_features(series, len(series) - 1, horizon=1)
        assert built is not None
        feat, last, scale = built
        self.assertAlmostEqual(last, 1.4)
        self.assertLess(scale, 1.0)
        # p6 / p12 must NOT read 999.0 from well1 (last - p6 == 0, last - p12 == 0)
        self.assertAlmostEqual(float(feat[3]), 0.0, places=6)
        self.assertAlmostEqual(float(feat[4]), 0.0, places=6)

        # 2. _discovery_bottleneck_hint never truncates Mode B standalone_artifact
        from ecogym.evolution.evolver import _discovery_bottleneck_hint

        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True, model_pretrained_enabled=True, model_training_enabled=True
            )
        )
        hints = unused_ml_families(used_families=(), model_context=ctx)
        disc = _discovery_bottleneck_hint(
            generation=2, view={"rounds": []}, tasks=[], unused_ml_hints=hints
        )
        self.assertIn("train_standalone_model", disc)

        # 3. evidence/model_artifacts.md includes feature_schema details
        md = model_artifacts_summary({
            "model_artifacts": [{
                "generation": 1, "name": "ci_seq", "kind": "sequence_forecaster", "trainer": "dlinear_revin",
                "artifact_digest": "a" * 64, "weights_file": "weights.safetensors",
                "train_tasks": ["t1"], "metrics": {"status": "ok"},
                "feature_schema": {"channel_independent": True, "shared_exog": ["e1", "e2"]},
            }]
        })
        self.assertIn("channel_independent=True", md)
        self.assertIn("`e1`,`e2`", md)

    def test_judge_watchdog_survives_yield_slot_reacquire_queue(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        from ecogym.episodes.governor import judge_governor

        bench = synthetic_bench(frame=synthetic_frame(days=20))
        gov = judge_governor()
        orig_cap = gov.capacity
        gov.configure(1)
        blocker_acquired = threading.Event()
        release_blocker = threading.Event()

        def _hold_cpu_slot():
            with gov.slot():
                blocker_acquired.set()
                release_blocker.wait(timeout=5.0)

        class _TriggerBlockerBroker:
            def __init__(self) -> None:
                self.triggered = False

            def handle_judge_call(self, method, payload, *, position, timeout, **kwargs):
                if not self.triggered:
                    self.triggered = True
                    # While we yielded the single judge CPU slot, spawn a thread to hold it for 1.2s
                    t = threading.Thread(target=_hold_cpu_slot, daemon=True)
                    t.start()
                    blocker_acquired.wait(timeout=3.0)
                    # Release blocker shortly after handle_judge_call returns so yield_slot.__exit__ must wait
                    threading.Timer(0.8, release_blocker.set).start()
                spec = kwargs["spec"]
                return {
                    "ok": True,
                    "result": {"forecasts": {t: [1.0 for _ in spec["horizons"]] for t in spec["targets"]}},
                    "error": None,
                    "cache_hit": True,
                }

            def close_session(self, session_id: str) -> int:
                return 0

        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                enabled_models=("chronos3_cov",),
            ),
            allowed_models=("chronos3_cov",),
            broker=_TriggerBlockerBroker(),
            tool_call_seconds=0.3,
        )
        predictor_code = (
            "import ecogym_models\n"
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        return ecogym_models.forecast_tsfm('chronos3_cov', history, self.spec, use_raw_history=True)\n"
        )
        try:
            with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
                prog = Path(tmp) / "prog"
                prog.mkdir()
                (prog / "predictor.py").write_text(predictor_code, encoding="utf-8")
                with mock.patch("ecogym.episodes.judge.WRITE_GRACE", 0.2):
                    rep, _ = judge_program(
                        bench, prog, "calibration_uq", RUNTIME,
                        limits=Limits(fit_seconds=5.0, forecast_seconds=2.0, total_seconds=5.0),
                        model_context=ctx,
                    )
            self.assertEqual(rep["status"], "ok", rep.get("stderr") or rep.get("errors"))
        finally:
            release_blocker.set()
            gov.configure(orig_cap)

    def test_broker_auth_file_survives_multiturn_continuation_and_cleans_on_cancel(self) -> None:
        if not sbx.available():
            self.skipTest("no sandbox backend available")
        from ecogym.episodes.agent import Cancelled

        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp)
            root = base / "ep-cont"
            traj = base / "traj"
            (root / "work").mkdir(parents=True)
            rt = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=tuple(dict.fromkeys([Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()])),
                node_root=Path(sys.executable).resolve().parent.parent,
                dsh=Path(sys.executable),
                links=tuple(dict.fromkeys(sbx.symlinks(Path(sys.executable)))),
            )
            ctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True),
                http_url="http://127.0.0.1:45679",
                http_port=45679,
                http_token="continuation-secret-token-1234567890",
            )
            turns_seen: list[tuple[int, bool, int]] = []

            class _FakePopen:
                def __init__(self, argv, *, env, stdout, **kwargs):
                    self.pid = os.getpid()
                    self.returncode = 0
                    auth_p = Path(env[BROKER_AUTH_FILE_ENV])
                    exists = auth_p.is_file()
                    mode = stat.S_IMODE(auth_p.stat().st_mode) if exists else 0
                    turns_seen.append((len(turns_seen), exists, mode))
                    stdout.write(f"turn-{len(turns_seen)}\n".encode())
                    stdout.flush()

                def poll(self):
                    return 0

                def wait(self, timeout=None):
                    return 0

            gw = SimpleNamespace(
                port=12345, token="gw-tok", base_url="http://127.0.0.1:12345",
                has_deepseek=False, search_enabled=False, deadline=clock.now() + 60.0,
                grace_seconds=0.0, stream_call_timeout=60.0,
                answered=2, calls=2, calls_started=2, failed=0, refused=0,
                tokens=10, metered=10, last_failure="", degenerate_aborts=0, failing=False,
                start=lambda: None, close=lambda: 0, mark_stopping=lambda _: None,
                stalled_seconds=lambda _: 0.0,
            )
            fake_mcp = SimpleNamespace(port=12346, token="mcp-tok", stop=lambda: 0)
            fake_mcp.start = lambda: fake_mcp

            def _follow_up(n: int, _reply: str) -> str | None:
                return "continue turn 2" if n == 1 else None

            with (
                mock.patch("ecogym.episodes.agent.McpServer", return_value=fake_mcp),
                mock.patch("ecogym.episodes.agent.clock.awake", return_value=contextlib.nullcontext()),
                mock.patch("ecogym.episodes.agent.dsh_version", return_value="0.0.0-test"),
                mock.patch(
                    "ecogym.episodes.agent.confine_agent",
                    side_effect=lambda _r, _p, _rt, _sb, argv, **kw: argv,
                ),
                mock.patch("ecogym.episodes.agent.subprocess.Popen", side_effect=_FakePopen),
                mock.patch("ecogym.episodes.agent._stop"),
                mock.patch("ecogym.episodes.agent.store", return_value={"files": {}, "summary": {}}),
            ):
                sess = run_agent(
                    root=root, prompt="turn 1", agent=AgentSpec(model="deepseek-chat", web_search=False),
                    tools=[], gateway=gw, deadline=clock.now() + 60.0, trajectory=traj, runtime=rt,
                    follow_up=_follow_up, model_context=ctx,
                )
            self.assertEqual(sess.continuations, 1)
            self.assertEqual(len(turns_seen), 2)
            for _idx, exists, mode in turns_seen:
                self.assertTrue(exists)
                self.assertEqual(mode, 0o600)
            self.assertFalse((root / ".ecogym_broker_auth").exists())

            # Cancelled mid-session MUST also clean up .ecogym_broker_auth before trajectory store()
            cancel_ev = threading.Event()
            cancel_ev.set()
            root2 = base / "ep-cancel"
            (root2 / "work").mkdir(parents=True)
            auth_exists_at_store: list[bool] = []

            def _check_store(r: Path, *a, **kw):
                auth_exists_at_store.append((r / ".ecogym_broker_auth").exists())
                return {"files": {}, "summary": {}}

            class _SlowPopen(_FakePopen):
                def poll(self):
                    return None

                def wait(self, timeout=None):
                    raise RuntimeError("should be cancelled before wait")

            with (
                mock.patch("ecogym.episodes.agent.McpServer", return_value=fake_mcp),
                mock.patch("ecogym.episodes.agent.clock.awake", return_value=contextlib.nullcontext()),
                mock.patch("ecogym.episodes.agent.dsh_version", return_value="0.0.0-test"),
                mock.patch(
                    "ecogym.episodes.agent.confine_agent",
                    side_effect=lambda _r, _p, _rt, _sb, argv, **kw: argv,
                ),
                mock.patch("ecogym.episodes.agent.subprocess.Popen", side_effect=_SlowPopen),
                mock.patch("ecogym.episodes.agent._stop"),
                mock.patch("ecogym.episodes.agent.store", side_effect=_check_store),
                self.assertRaises(Cancelled),
            ):
                run_agent(
                    root=root2, prompt="turn 1", agent=AgentSpec(model="deepseek-chat", web_search=False),
                    tools=[], gateway=gw, deadline=clock.now() + 60.0, trajectory=base / "traj2", runtime=rt,
                    cancel=cancel_ev, model_context=ctx,
                )
            self.assertEqual(auth_exists_at_store, [False])
            self.assertFalse((root2 / ".ecogym_broker_auth").exists())


if __name__ == "__main__":
    unittest.main()
