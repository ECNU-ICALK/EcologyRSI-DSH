"""WS-C (V47-RC-5 & V47-RC-10) comprehensive unit and integration tests.

Covers:
1. V47-RC-5: Bounded, decoupled Mode B GPU / ``warmup_wait_seconds`` deadline extension for episodes
   (``episodes/tools.py`` + ``episodes/runner.py``), mirroring V46 ``RC-11b`` in ``evolver.py``.
   - Credits Mode B host ``warmup_wait_seconds`` (including error/timeout responses without device tags)
     and active GPU (CUDA/MPS) ``model_tool_seconds`` onto ``tools.deadline`` and ``gateway.deadline``.
   - Strictly bounded at ``min(0.40 * base_budget, 900.0)`` seconds and completely decoupled from LLM
     gateway stall/throttle compensation caps (never inflates ``compensated_seconds`` or ``provider_starved``).
   - Mode A (``model_context=None``), pure-CPU Mode B compute, and post-close ratchet evaluations
     never extend the episode deadline.
   - Surfaces ``gpu_tool_extended_seconds``, ``warmup_wait_extended_seconds``, ``gpu_tool_seconds``,
     and ``gpu_tool_extension_cap_seconds`` in ``episode_finished`` telemetry and ``stats``.
2. V47-RC-10: Transient ``dsh: MALFORMED_RESPONSE`` bounded recovery & skip hidden ``judge_steady``
   on all ``_INFRA_INVALID_STATUSES`` (``episodes/agent.py`` + ``episodes/runner.py``).
   - Recovers in-place up to ``MAX_MALFORMED_RESPONSE_RECOVERIES`` (2) times when ``dsh`` exits
     with ``0 < exit_code < 128`` after ``answered > 0`` and attempt stderr matches ``MALFORMED_RESPONSE``
     with ``>= 60s`` awake budget remaining (even below ``CONTINUE_SHARE = 35%``).
   - Per-attempt stderr offset guarantees stale ``MALFORMED_RESPONSE`` lines from an earlier attempt
     never mask a real crash on a later attempt; non-JSON crashes, OS signals (>= 128), low-budget exits,
     and 0-answered startup crashes never falsely recover.
   - ``runner.py`` skips hidden ``judge_steady`` and ``episode_scored`` on every status in
     ``_INFRA_INVALID_STATUSES`` (``crashed``, ``infra_failed``, ``error``, ``interrupted``), while
     preserving ``stderr_tail``, exact ``termination_reason``, and valid ``wall_timeout`` /
     ``auto_ratchet`` / ``auto_workspace_ratchet`` / ``finished`` rescue paths.
"""

from __future__ import annotations

import http.server
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ecogym.episodes import agent as agent_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sandbox_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import (
    MALFORMED_RESPONSE_MIN_SECONDS_LEFT,
    MAX_MALFORMED_RESPONSE_RECOVERIES,
    STDERR_TAIL_LIMIT,
    AgentCrashed,
    AgentSpec,
    Session,
    _is_malformed_response_stderr,
    run_agent,
)
from ecogym.episodes.gateway import Gateway, GatewayTimeouts
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import ArtifactStore, ModelToolsConfig, ModelToolsContext
from ecogym.episodes.outcome import _INFRA_INVALID_STATUSES, classify_episode_outcome
from ecogym.episodes.runner import (
    EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE,
    EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS,
    EpisodeConfig,
    _episode_model_tool_telemetry,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.tools import EpisodeTools
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

REPO_ROOT = Path(__file__).resolve().parents[1]


class _QuietHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        return


def _make_mode_b_ctx(root: Path, *, device: str = "cuda", broker_device: str | None = None) -> ModelToolsContext:
    broker = SimpleNamespace(effective_device=broker_device) if broker_device is not None else None
    return ModelToolsContext(
        config=ModelToolsConfig(
            model_tools_enabled=True,
            model_pretrained_enabled=True,
            model_training_enabled=True,
            model_device=device,
        ),
        broker=broker,
        artifacts=ArtifactStore(root / "arts"),
    )


def _write_minimal_submission(root: Path) -> Path:
    sub = root / "work" / "submission"
    sub.mkdir(parents=True, exist_ok=True)
    (sub / "predictor.py").write_text(
        "class Predictor:\n"
        "    def __init__(self, spec):\n"
        "        self.spec = spec\n"
        "    def fit(self, history, future=None):\n"
        "        return None\n"
        "    def forecast(self, history, future=None):\n"
        "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
        encoding="utf-8",
    )
    return sub


# ---------------------------------------------------------------------------
# 1. V47-RC-5: Episode GPU / warmup_wait_seconds Deadline Extension
# ---------------------------------------------------------------------------


class TestV47RC5EpisodeGpuToolDeadlineExtension(unittest.TestCase):
    """V47-RC-5: Bounded decoupled GPU tool & warmup-wait deadline allowance for episodes."""

    def test_mode_b_warmup_wait_and_gpu_compute_extend_deadline_bounded_and_decoupled_from_llm_caps(self) -> None:
        self.assertAlmostEqual(EPISODE_GPU_TOOL_EXTENSION_MAX_SECONDS, 900.0)
        self.assertAlmostEqual(EPISODE_GPU_TOOL_EXTENSION_BUDGET_SHARE, 0.40)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            t0 = clock.now()
            base_budget = 2100.0  # 35 min episode (gh1_mode_b Stage-2 scenario)
            expected_cap = min(0.40 * base_budget, 900.0)  # 840.0s
            gw = Gateway(key="k", token="t", log_path=root / "gw.jsonl", deadline=t0 + base_budget)
            try:
                GatewayTimeouts(stall_compensation_seconds=600.0).apply(gw, base_budget=base_budget)
                self.assertAlmostEqual(gw.hard_stall_compensation_cap, 600.0)
                mctx = _make_mode_b_ctx(root, device="cuda")
                tools = EpisodeTools(
                    bench=bench,
                    root=root / "ep",
                    runtime=None,  # type: ignore[arg-type]
                    limits=Limits(),
                    deadline=t0 + base_budget,
                    usage=dict,
                    event=lambda *_: None,
                    budget_minutes=35.0,
                    deadline_fn=gw.effective_deadline,
                    model_context=mctx,
                    gpu_tool_extension_cb=lambda d: setattr(gw, "deadline", float(gw.deadline) + d),
                )
                self.assertAlmostEqual(tools._gpu_tool_extension_cap, expected_cap, places=2)

                # Step 1: 200s warmup_wait_seconds (e.g., broker slot-wait timeout with no device tag - Seam 1)
                d1 = tools._record_warmup_wait_seconds(200.0)
                self.assertAlmostEqual(d1, 200.0, places=3)
                self.assertAlmostEqual(gw.deadline, t0 + base_budget + 200.0, places=2)
                self.assertAlmostEqual(tools.deadline, t0 + base_budget + 200.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 0.0, places=2)
                self.assertAlmostEqual(tools.gpu_tool_extended_seconds, 200.0, places=2)
                self.assertAlmostEqual(tools.warmup_wait_extended_seconds, 200.0, places=2)

                # Step 2: 400s active CUDA compute -> extends by +400s (total 600s)
                d2 = tools._record_model_tool_seconds(400.0, report={"model_tool_device_used": "cuda"})
                self.assertAlmostEqual(d2, 400.0, places=3)
                self.assertAlmostEqual(gw.deadline, t0 + base_budget + 600.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 0.0, places=2)

                # Step 3: 150s more warmup_wait + 400s more CUDA compute (total 1150s > 840s cap)
                d3 = tools._record_warmup_wait_seconds(150.0)
                self.assertAlmostEqual(d3, 150.0, places=3)  # 750s cumulative
                d4 = tools._record_model_tool_seconds(400.0, report={"model_tool_device_used": "cuda"})
                self.assertAlmostEqual(d4, 90.0, places=3)  # strictly capped at 840.0s!

                self.assertAlmostEqual(gw.deadline, t0 + base_budget + expected_cap, places=2)
                self.assertAlmostEqual(tools.deadline, t0 + base_budget + expected_cap, places=2)
                self.assertAlmostEqual(gw.effective_deadline(), t0 + base_budget + expected_cap, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 0.0, places=2)
                self.assertAlmostEqual(gw.hard_stall_compensation_cap, 600.0)

                tel = tools.gpu_tool_telemetry()
                self.assertAlmostEqual(tel["gpu_tool_seconds"], 800.0, places=2)
                self.assertAlmostEqual(tel["gpu_tool_extended_seconds"], expected_cap, places=2)
                self.assertAlmostEqual(tel["warmup_wait_extended_seconds"], 350.0, places=2)
                self.assertAlmostEqual(tel["gpu_tool_extension_cap_seconds"], expected_cap, places=2)

                ep_tel = _episode_model_tool_telemetry(tools=tools, report=None)
                self.assertAlmostEqual(ep_tel["local_model_tool_seconds"], 800.0, places=2)
                self.assertAlmostEqual(ep_tel["warmup_wait_seconds"], 350.0, places=2)
                self.assertAlmostEqual(ep_tel["gpu_tool_extended_seconds"], expected_cap, places=2)
                self.assertAlmostEqual(ep_tel["warmup_wait_extended_seconds"], 350.0, places=2)

                # Verify GPU deadline extension NEVER triggers provider_starved!
                sess_ok = Session(
                    status="finished",
                    exit_code=0,
                    killed=False,
                    seconds=2800.0,
                    tokens=120_000,
                    metered_tokens=40_000,
                    llm_calls=12,
                    answered_calls=12,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="done",
                    trajectory={},
                    activity={},
                    stalled_seconds=0.0,
                    lost_seconds=0.0,
                    extended_seconds=0.0,
                )
                self.assertIsNone(_provider_starved(sess_ok, tools, base_budget, gateway=gw))
                oc = classify_episode_outcome({**sess_ok.to_dict(), **ep_tel}, budget_seconds=base_budget)
                self.assertTrue(oc.infra_valid)
                self.assertFalse(oc.provider_starved)
            finally:
                gw.close()

    def test_large_budget_caps_at_900s_and_mode_a_cpu_and_post_close_never_extend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            t0 = clock.now()

            # (a) Large budget (45 min = 2700s -> 40% = 1080s) caps strictly at 900.0s; pure CPU never extends!
            mctx_gpu = _make_mode_b_ctx(root, device="cuda")
            ext_log: list[float] = []
            tools_big = EpisodeTools(
                bench=bench,
                root=root / "ep_big",
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=t0 + 2700.0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=45.0,
                model_context=mctx_gpu,
                gpu_tool_extension_cb=ext_log.append,
            )
            self.assertAlmostEqual(tools_big._gpu_tool_extension_cap, 900.0, places=2)
            # Explicit CPU report must NOT trigger GPU compute extension even on cuda-configured context
            tools_big._record_model_tool_seconds(300.0, report={"model_tool_device_used": "cpu"})
            self.assertEqual(ext_log, [])
            self.assertAlmostEqual(tools_big.deadline, t0 + 2700.0, places=2)
            self.assertAlmostEqual(tools_big.model_tool_seconds, 300.0, places=2)
            self.assertEqual(tools_big.gpu_tool_extended_seconds, 0.0)

            # CUDA compute extends up to 900.0s ceiling
            tools_big._record_model_tool_seconds(1400.0, report={"model_tool_device_used": "cuda"})
            self.assertAlmostEqual(sum(ext_log), 900.0, places=2)
            self.assertAlmostEqual(tools_big.deadline, t0 + 2700.0 + 900.0, places=2)
            self.assertAlmostEqual(tools_big.gpu_tool_extended_seconds, 900.0, places=2)

            # (b) Mode A (model_context=None) NEVER extends deadline for warmup_wait or model_tool_seconds
            ext_ma: list[float] = []
            tools_ma = EpisodeTools(
                bench=bench,
                root=root / "ep_ma",
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=t0 + 1800.0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=30.0,
                model_context=None,
                gpu_tool_extension_cb=ext_ma.append,
            )
            self.assertEqual(tools_ma._gpu_tool_extension_cap, 0.0)
            tools_ma._record_warmup_wait_seconds(200.0)
            tools_ma._record_model_tool_seconds(200.0, report={"model_tool_device_used": "cuda"})
            self.assertEqual(ext_ma, [])
            self.assertAlmostEqual(tools_ma.deadline, t0 + 1800.0, places=2)
            self.assertEqual(tools_ma.gpu_tool_telemetry(), {})

            # (c) Post-close (ratchet) recordings update telemetry totals without mutating deadline
            ext_closed: list[float] = []
            tools_cl = EpisodeTools(
                bench=bench,
                root=root / "ep_cl",
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=t0 + 1800.0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=30.0,
                model_context=mctx_gpu,
                gpu_tool_extension_cb=ext_closed.append,
            )
            tools_cl.close()
            tools_cl._record_warmup_wait_seconds(120.0)
            tools_cl._record_model_tool_seconds(80.0, report={"model_tool_device_used": "cuda"})
            self.assertEqual(ext_closed, [])
            self.assertAlmostEqual(tools_cl.warmup_wait_seconds, 120.0, places=2)
            self.assertAlmostEqual(tools_cl.model_tool_seconds, 80.0, places=2)
            self.assertEqual(tools_cl.gpu_tool_extended_seconds, 0.0)

    def test_object_new_stub_compatibility_and_judge_stage_triggers_extension(self) -> None:
        # 1) Legacy object.__new__(EpisodeTools) stub compatibility (V46 Seam B pattern)
        stub = object.__new__(EpisodeTools)
        stub._lock = threading.Lock()
        stub.model_tool_seconds = 0.0
        stub.warmup_wait_seconds = 0.0
        stub._record_model_tool_seconds(12.5)
        stub._record_warmup_wait_seconds(7.5)
        self.assertAlmostEqual(stub.model_tool_seconds, 12.5, places=3)
        self.assertAlmostEqual(stub.warmup_wait_seconds, 7.5, places=3)
        self.assertEqual(stub.gpu_tool_telemetry(), {})

        # 2) _judge_stage records warmup_wait_seconds first, then GPU model_tool_seconds, extending deadline
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = synthetic_bench()
            prog = _write_minimal_submission(root)
            t0 = clock.now()
            mctx = _make_mode_b_ctx(root, device="auto", broker_device="cuda")
            ext_deltas: list[float] = []
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=t0 + 600.0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=10.0,  # cap = 0.40 * 600 = 240.0s
                model_context=mctx,
                gpu_tool_extension_cb=ext_deltas.append,
            )
            fake_ev = MagicMock(spec=Evaluation)
            fake_rep = {
                "stage": LOCAL_STAGE,
                "status": "ok",
                "score": 0.25,
                "coverage": 1.0,
                "origins": 10,
                "seconds": 310.0,
                "fit_seconds": 1.0,
                "model_tool_seconds": 120.0,
                "warmup_wait_seconds": 180.0,
                "model_tool_device_used": "cuda",
                "errors": [],
            }
            with patch.object(tools_mod, "judge_program", return_value=(fake_rep, fake_ev)):
                rep, _ev, reused = tools._judge_stage(prog, "dig1", LOCAL_STAGE)
            self.assertFalse(reused)
            self.assertEqual(rep["status"], "ok")
            # Warmup wait (180s) credited first, then 60s of the 120s GPU compute -> exact 240s cap!
            self.assertAlmostEqual(sum(ext_deltas), 240.0, places=2)
            self.assertAlmostEqual(tools.warmup_wait_extended_seconds, 180.0, places=2)
            self.assertAlmostEqual(tools.gpu_tool_extended_seconds, 240.0, places=2)
            self.assertAlmostEqual(tools.deadline, t0 + 600.0 + 240.0, places=2)

    def test_run_episode_wires_gpu_extension_cb_and_records_telemetry_in_episode_finished(self) -> None:
        task = synthetic_task(id="syn.wsc_gpu@1", dataset="d_wsc_gpu")
        bench = synthetic_bench(task=task, frame=synthetic_frame(days=60, seed=11))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            runtime = sandbox_mod.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=Path(sys.prefix),
                dsh=Path(sys.executable),
                dsh_root=Path(sys.executable).parent,
            )
            gw = Gateway(key="k", token="tok-wsc-gpu", log_path=root / "gw_ep.jsonl", deadline=clock.now() + 1800.0)
            try:
                mctx = _make_mode_b_ctx(root, device="cuda", broker_device="cuda")
                observed: dict[str, float] = {}

                def _fake_run_agent(*_a, **kw):
                    on_start = kw["on_start"]
                    on_start({"dsh": "dsh-fake 0.1", "profile": "test"})
                    ep_tools = kw["tools"][0].handler.__self__
                    dl_before_gw = float(gw.deadline)
                    dl_before_tools = float(ep_tools.deadline)
                    ep_tools._record_warmup_wait_seconds(210.0)
                    ep_tools._record_model_tool_seconds(140.0, report={"model_tool_device_used": "cuda"})
                    observed["gw_delta"] = float(gw.deadline) - dl_before_gw
                    observed["tools_delta"] = float(ep_tools.deadline) - dl_before_tools
                    observed["gw_comp"] = float(gw.compensated_seconds(include_ongoing=False))
                    kw["on_close"]()
                    return Session(
                        status="finished",
                        exit_code=0,
                        killed=False,
                        seconds=420.0,
                        tokens=12_000,
                        metered_tokens=6_000,
                        llm_calls=4,
                        answered_calls=4,
                        failed_calls=0,
                        refused_calls=0,
                        final_text="completed",
                        trajectory={"dir": str(root / "traj"), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                        termination_reason="finished",
                    )

                ev0 = runner_mod.missing(bench.stage(SCORED_STAGE))
                rep0 = runner_mod.report_of(bench, ev0, None)
                with (
                    patch.dict(os.environ, {"ECOGYM_HOME": str(root), "ECOGYM_SCRATCH": str(root / "scratch")}),
                    patch.object(runner_mod, "discover_runtime", return_value=runtime),
                    patch.object(runner_mod, "starting_program", return_value=None),
                    patch.object(runner_mod, "make_gateway", return_value=gw),
                    patch.object(runner_mod, "_prepare_episode_model_context", return_value=mctx),
                    patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                    patch.object(runner_mod, "judge_steady", return_value=(rep0, ev0)),
                ):
                    res = run_episode(
                        EpisodeConfig(
                            task=task.id,
                            harness="seed",
                            minutes=30.0,
                            model="deepseek-v4-pro",
                            model_tools_enabled=True,
                            model_device="cuda",
                        ),
                        lp,
                        bench=bench,
                        model_context=mctx,
                    )
            finally:
                gw.close()

            self.assertAlmostEqual(observed["gw_delta"], 350.0, places=2)
            self.assertAlmostEqual(observed["tools_delta"], 350.0, places=2)
            self.assertAlmostEqual(observed["gw_comp"], 0.0, places=2)

            self.assertEqual(res["status"], "finished")
            self.assertAlmostEqual(res["gpu_tool_extended_seconds"], 350.0, places=2)
            self.assertAlmostEqual(res["warmup_wait_extended_seconds"], 210.0, places=2)
            self.assertAlmostEqual(res["gpu_tool_seconds"], 140.0, places=2)
            self.assertAlmostEqual(res["warmup_wait_seconds"], 210.0, places=2)
            self.assertAlmostEqual(res["local_model_tool_seconds"], 140.0, places=2)
            self.assertAlmostEqual(res["stats"]["gpu_tool_extended_seconds"], 350.0, places=2)
            self.assertAlmostEqual(res["stats"]["warmup_wait_extended_seconds"], 210.0, places=2)

            with Ledger(lp) as db:
                fins = db.events(res["episode"], "episode_finished")
            self.assertEqual(len(fins), 1)
            self.assertAlmostEqual(fins[0].body["gpu_tool_extended_seconds"], 350.0, places=2)
            self.assertAlmostEqual(fins[0].body["stats"]["gpu_tool_extended_seconds"], 350.0, places=2)


# ---------------------------------------------------------------------------
# 2. V47-RC-10: Transient dsh MALFORMED_RESPONSE Recovery & Skip judge_steady
# ---------------------------------------------------------------------------


class TestV47RC10MalformedResponseRecoveryAndSkipJudge(unittest.TestCase):
    """V47-RC-10: Bounded MALFORMED_RESPONSE continuations & skip hidden judge on _INFRA_INVALID_STATUSES."""

    def test_malformed_response_stderr_detector_precision(self) -> None:
        # Exact live mc2_mode_b EP #486 error string
        self.assertTrue(
            _is_malformed_response_stderr(
                'dsh: MALFORMED_RESPONSE: Tool call "mcp__ecogym__note": '
                "Unterminated string in JSON at position 421 (line 1 column 422)\n"
            )
        )
        self.assertTrue(_is_malformed_response_stderr("Error: MALFORMED_RESPONSE: invalid json\n"))
        self.assertTrue(_is_malformed_response_stderr('{"code":"MALFORMED_RESPONSE"}\n'))
        self.assertFalse(_is_malformed_response_stderr(""))
        self.assertFalse(_is_malformed_response_stderr("Segmentation fault (core dumped)\n"))
        self.assertFalse(_is_malformed_response_stderr("dsh: QUOTA: 429: session deadline has passed\n"))
        self.assertFalse(_is_malformed_response_stderr("FATAL: unhandled rejection in sandbox\n"))

    def _run_fake_dsh_scenario(
        self,
        *,
        script_modes: list[str],
        deadline_seconds: float = 300.0,
        follow_up=None,
    ) -> tuple[Session, list[str]]:
        """Launch real ``run_agent`` with loopback HTTP upstream and stateful fake ``dsh`` script."""

        class _OkChatHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                body = json.dumps({
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a) -> None:
                return

        upstream = _QuietHTTPServer(("127.0.0.1", 0), _OkChatHandler)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                fake_bin = base / "bin"
                fake_bin.mkdir(parents=True)
                node_root = base / "node_root"
                (node_root / "bin").mkdir(parents=True)
                (node_root / "bin" / "node").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                (node_root / "bin" / "node").chmod(0o755)
                state_file = base / "state.json"
                state_file.write_text(json.dumps({"idx": 0, "prompts": []}), encoding="utf-8")
                fake_dsh = fake_bin / "dsh"
                fake_dsh.write_text(
                    f"#!{sys.executable}\n"
                    "import json, os, sys, urllib.request\n"
                    "if '--version' in sys.argv:\n"
                    "    print('dsh-fake 0.1')\n"
                    "    sys.exit(0)\n"
                    "modes = json.loads(os.environ['TEST_DSH_MODES'])\n"
                    "state_p = os.environ['TEST_DSH_STATE']\n"
                    "st = json.loads(open(state_p, encoding='utf-8').read())\n"
                    "idx = int(st['idx'])\n"
                    "st['idx'] = idx + 1\n"
                    "st['prompts'].append(sys.argv[-1])\n"
                    "open(state_p, 'w', encoding='utf-8').write(json.dumps(st))\n"
                    "mode = modes[idx] if idx < len(modes) else 'ok'\n"
                    "if not mode.startswith('no_call_'):\n"
                    "    payload = json.dumps(\n"
                    "        {'model': 'deepseek-v4-pro', 'messages': [{'role': 'user', 'content': 'go'}]}\n"
                    "    ).encode()\n"
                    "    hdrs = {\n"
                    "        'Authorization': 'Bearer ' + os.environ['DEEPSEEK_API_KEY'],\n"
                    "        'Content-Type': 'application/json',\n"
                    "    }\n"
                    "    req = urllib.request.Request(\n"
                    "        os.environ['DEEPSEEK_BASE_URL'] + '/chat/completions',\n"
                    "        data=payload, headers=hdrs, method='POST',\n"
                    "    )\n"
                    "    with urllib.request.urlopen(req, timeout=5) as r:\n"
                    "        r.read()\n"
                    "if mode == 'ok':\n"
                    "    print('finished cleanly')\n"
                    "    sys.exit(0)\n"
                    "if mode == 'malformed':\n"
                    "    tok = os.environ.get('DEEPSEEK_API_KEY', '')\n"
                    "    sys.stderr.write(\n"
                    "        'dsh: MALFORMED_RESPONSE: Tool call \"mcp__ecogym__note\": '\n"
                    "        f'Unterminated string in JSON at position 421 token={tok}\\n'\n"
                    "    )\n"
                    "    sys.exit(1)\n"
                    "if mode == 'no_call_malformed':\n"
                    "    sys.stderr.write('dsh: MALFORMED_RESPONSE: startup error\\n')\n"
                    "    sys.exit(1)\n"
                    "if mode == 'malformed_oom_137':\n"
                    "    sys.stderr.write('dsh: MALFORMED_RESPONSE: OOM killed\\n')\n"
                    "    sys.exit(137)\n"
                    "if mode == 'segfault':\n"
                    "    sys.stderr.write('Segmentation fault (core dumped)\\n')\n"
                    "    sys.exit(1)\n"
                    "sys.stderr.write('FATAL: real crash\\n')\n"
                    "sys.exit(1)\n",
                    encoding="utf-8",
                )
                fake_dsh.chmod(fake_dsh.stat().st_mode | stat.S_IXUSR)

                runtime = sandbox_mod.Runtime(
                    python=Path(sys.executable),
                    python_roots=(Path(sys.prefix),),
                    node_root=node_root,
                    dsh=fake_dsh,
                    dsh_root=fake_bin,
                )
                root = base / "root"
                traj = base / "traj"
                gw_token = "gw-secret-wsc-token-99999"
                dl = clock.now() + deadline_seconds
                gw = Gateway(
                    key="real-upstream-key",
                    token=gw_token,
                    log_path=traj / "llm_calls.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                    chat="/deepseek",
                    deadline=dl,
                )
                orig_env = agent_mod.session_env

                def _env_with_modes(*args, **kwargs):
                    env = orig_env(*args, **kwargs)
                    env["TEST_DSH_MODES"] = json.dumps(script_modes)
                    env["TEST_DSH_STATE"] = str(state_file)
                    return env

                with (
                    patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, argv, logs=(): argv),
                    patch.object(agent_mod, "agent_profile", return_value="unsandboxed-test"),
                    patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
                    patch.object(agent_mod, "session_env", side_effect=_env_with_modes),
                ):
                    sess = run_agent(
                        root=root,
                        prompt="initial prompt",
                        agent=AgentSpec(model="deepseek-official/deepseek-v4-pro", web_search=False),
                        tools=[],
                        gateway=gw,
                        deadline=dl,
                        trajectory=traj,
                        runtime=runtime,
                        follow_up=follow_up,
                    )
                prompts = json.loads(state_file.read_text(encoding="utf-8"))["prompts"]
                # Verify secret token never leaked into any recovery prompt
                for p in prompts:
                    self.assertNotIn(gw_token, p)
                return sess, prompts
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_run_agent_recovers_single_and_double_malformed_response_even_below_continue_share(self) -> None:
        self.assertEqual(MAX_MALFORMED_RESPONSE_RECOVERIES, 2)
        self.assertAlmostEqual(MALFORMED_RESPONSE_MIN_SECONDS_LEFT, 60.0)

        # Case 1: Single MALFORMED_RESPONSE with 5.0 min left (reproducing mc2_mode_b #486 5.7 min left,
        # well below CONTINUE_SHARE=35%, and with follow_up=None) -> recovers to clean "finished"!
        sess1, prompts1 = self._run_fake_dsh_scenario(
            script_modes=["malformed", "ok"],
            deadline_seconds=300.0,
            follow_up=None,
        )
        self.assertEqual(sess1.status, "finished")
        self.assertEqual(sess1.exit_code, 0)
        self.assertEqual(sess1.continuations, 1)
        self.assertEqual(sess1.malformed_response_recoveries, 1)
        self.assertEqual(sess1.stderr_tail, "")
        self.assertEqual(len(prompts1), 2)
        self.assertIn("JSON", prompts1[1])
        self.assertIn("自动恢复 1/2", prompts1[1])

        # Case 2: Two consecutive MALFORMED_RESPONSE glitches, then clean finish on 3rd attempt
        sess2, prompts2 = self._run_fake_dsh_scenario(
            script_modes=["malformed", "malformed", "ok"],
            deadline_seconds=300.0,
        )
        self.assertEqual(sess2.status, "finished")
        self.assertEqual(sess2.exit_code, 0)
        self.assertEqual(sess2.continuations, 2)
        self.assertEqual(sess2.malformed_response_recoveries, 2)
        self.assertEqual(len(prompts2), 3)
        self.assertIn("自动恢复 2/2", prompts2[2])

    def test_run_agent_bounds_malformed_response_recoveries_at_max_two(self) -> None:
        # 3 consecutive MALFORMED_RESPONSE exits -> strictly bounded at 2 recoveries (3 total attempts), exits crashed
        sess, prompts = self._run_fake_dsh_scenario(
            script_modes=["malformed", "malformed", "malformed", "ok"],
            deadline_seconds=300.0,
        )
        self.assertEqual(len(prompts), 3)
        self.assertEqual(sess.status, "crashed")
        self.assertEqual(sess.exit_code, 1)
        self.assertEqual(sess.continuations, 2)
        self.assertEqual(sess.malformed_response_recoveries, 2)
        self.assertIn("MALFORMED_RESPONSE", sess.stderr_tail)
        self.assertLessEqual(len(sess.stderr_tail), STDERR_TAIL_LIMIT)

    def test_run_agent_never_recovers_real_crash_stale_stderr_signal_low_budget_or_zero_answered(self) -> None:
        # (a) Real Segmentation fault -> NO recovery, status="crashed", stderr_tail preserved
        sess_sf, prompts_sf = self._run_fake_dsh_scenario(script_modes=["segfault", "ok"], deadline_seconds=300.0)
        self.assertEqual(len(prompts_sf), 1)
        self.assertEqual(sess_sf.status, "crashed")
        self.assertEqual(sess_sf.continuations, 0)
        self.assertEqual(sess_sf.malformed_response_recoveries, 0)
        self.assertIn("Segmentation fault", sess_sf.stderr_tail)

        # (b) Per-attempt stderr_offset isolation: attempt 1 MALFORMED_RESPONSE recovers,
        #     attempt 2 crashes with Segmentation fault -> MUST NOT re-match attempt 1's MALFORMED_RESPONSE!
        sess_mix, prompts_mix = self._run_fake_dsh_scenario(
            script_modes=["malformed", "segfault", "ok"],
            deadline_seconds=300.0,
        )
        self.assertEqual(len(prompts_mix), 2)
        self.assertEqual(sess_mix.status, "crashed")
        self.assertEqual(sess_mix.continuations, 1)
        self.assertEqual(sess_mix.malformed_response_recoveries, 1)
        self.assertIn("Segmentation fault", sess_mix.stderr_tail)

        # (c) OS signal / OOM kill exit code (>= 128) -> NEVER recovers even if stderr mentions MALFORMED_RESPONSE
        sess_oom, prompts_oom = self._run_fake_dsh_scenario(
            script_modes=["malformed_oom_137", "ok"],
            deadline_seconds=300.0,
        )
        self.assertEqual(len(prompts_oom), 1)
        self.assertEqual(sess_oom.status, "crashed")
        self.assertEqual(sess_oom.exit_code, 137)
        self.assertEqual(sess_oom.continuations, 0)
        self.assertEqual(sess_oom.malformed_response_recoveries, 0)

        # (d) Remaining budget < MALFORMED_RESPONSE_MIN_SECONDS_LEFT (60s) -> NO recovery
        sess_low, prompts_low = self._run_fake_dsh_scenario(
            script_modes=["malformed", "ok"],
            deadline_seconds=25.0,
        )
        self.assertEqual(len(prompts_low), 1)
        self.assertEqual(sess_low.status, "crashed")
        self.assertEqual(sess_low.continuations, 0)
        self.assertEqual(sess_low.malformed_response_recoveries, 0)

        # (e) Startup MALFORMED_RESPONSE before any model call reached gateway -> raises AgentCrashed, 0 recoveries
        with self.assertRaises(AgentCrashed) as ctx:
            self._run_fake_dsh_scenario(script_modes=["no_call_malformed", "ok"], deadline_seconds=300.0)
        self.assertEqual(ctx.exception.session.status, "error")
        self.assertEqual(ctx.exception.session.malformed_response_recoveries, 0)

    def test_run_episode_skips_judge_steady_on_all_infra_invalid_statuses_and_preserves_ratchet(self) -> None:
        task = synthetic_task(id="syn.wsc_skip_judge@1", dataset="d_wsc_skip")
        bench = synthetic_bench(task=task, frame=synthetic_frame(days=60, seed=19))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            runtime = sandbox_mod.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=Path(sys.prefix),
                dsh=Path(sys.executable),
                dsh_root=Path(sys.executable).parent,
            )

            def _run_ep(
                *,
                status: str,
                term_reason: str,
                exit_code: int,
                stderr_tail: str = "",
                add_passing_eval: bool = False,
            ) -> tuple[dict, MagicMock]:
                gw = Gateway(key="k", token="tok-skip", log_path=root / f"gw_{status}_{exit_code}.jsonl")
                orig_cls = runner_mod.EpisodeTools
                captured: list[EpisodeTools] = []

                def _make_tools(*a, **kw):
                    t = orig_cls(*a, **kw)
                    captured.append(t)
                    return t

                def _fake_start(_b, r, _rt, _lim, *, programs: Path, **_kw):
                    sdir = programs / "start"
                    sdir.mkdir(parents=True, exist_ok=True)
                    dig = tools_mod.snapshot(r / "work" / "submission", sdir)
                    return {
                        "digest": dig,
                        "healthy": True,
                        "program": str(sdir),
                        "local": {"score": 0.20, "status": "ok"},
                        "report": {"stage": LOCAL_STAGE, "score": 0.20, "status": "ok"},
                        "start": True,
                    }

                def _fake_ra(*_a, **kw):
                    kw["on_start"]({"dsh": "dsh-fake 0.1", "profile": "test"})
                    if add_passing_eval:
                        t = captured[-1]
                        ev_dir = t.programs / "eval_pass"
                        ev_dir.mkdir(parents=True, exist_ok=True)
                        (ev_dir / "predictor.py").write_text("# passing\n", encoding="utf-8")
                        t._passing_evals.append({
                            "n": 1,
                            "digest": "ratchet_dig_1",
                            "program": str(ev_dir),
                            "auto_ratchet": True,
                            "local": {"score": 0.35, "status": "ok"},
                            "local_selection": {"policy": "walk_forward/1", "passed": True, "candidate_score": 0.35},
                        })
                    kw["on_close"]()
                    return Session(
                        status=status,
                        exit_code=exit_code,
                        killed=(status == "timeout"),
                        seconds=120.0,
                        tokens=10_000,
                        metered_tokens=4_000,
                        llm_calls=5,
                        answered_calls=5,
                        failed_calls=0,
                        refused_calls=0,
                        final_text="done",
                        trajectory={"dir": str(root / f"traj_{status}"), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                        termination_reason=term_reason,
                        stderr_tail=stderr_tail,
                    )

                ev0 = runner_mod.missing(bench.stage(SCORED_STAGE))
                rep0 = runner_mod.report_of(bench, ev0, None)
                judge_mock = MagicMock(return_value=(rep0, ev0))
                try:
                    with (
                        patch.dict(os.environ, {"ECOGYM_HOME": str(root), "ECOGYM_SCRATCH": str(root / "scratch")}),
                        patch.object(runner_mod, "discover_runtime", return_value=runtime),
                        patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                        patch.object(runner_mod, "make_gateway", return_value=gw),
                        patch.object(runner_mod, "EpisodeTools", side_effect=_make_tools),
                        patch.object(runner_mod, "run_agent", side_effect=_fake_ra),
                        patch.object(runner_mod, "judge_steady", judge_mock),
                    ):
                        res = run_episode(
                            EpisodeConfig(task=task.id, harness="seed", minutes=10.0, model="deepseek-v4-pro"),
                            lp,
                            bench=bench,
                        )
                finally:
                    gw.close()
                return res, judge_mock

            # 1) Every status in _INFRA_INVALID_STATUSES skips judge_steady and episode_scored!
            for bad_status in sorted(_INFRA_INVALID_STATUSES):
                res, jmock = _run_ep(
                    status=bad_status,
                    term_reason=bad_status,
                    exit_code=1,
                    stderr_tail=f"FATAL: simulated {bad_status}",
                    add_passing_eval=True,
                )
                jmock.assert_not_called()
                self.assertEqual(res["status"], bad_status)
                if bad_status != "infra_failed":
                    self.assertEqual(res["termination_reason"], bad_status)
                    self.assertFalse(res["provider_starved"])
                self.assertIsNone(res["score"])
                self.assertEqual(res["scored"], {})
                self.assertIsNone(res["predictions"])
                self.assertEqual(res["stderr_tail"], f"FATAL: simulated {bad_status}")
                self.assertEqual(res["stats"]["stderr_tail"], f"FATAL: simulated {bad_status}")
                oc = classify_episode_outcome(res, budget_seconds=600.0)
                self.assertFalse(oc.infra_valid)
                with Ledger(lp) as db:
                    self.assertEqual(db.events(res["episode"], "episode_scored"), [])
                    self.assertEqual(len(db.events(res["episode"], "episode_finished")), 1)

            # 2) Valid wall_timeout STILL preserves auto_ratchet & runs judge_steady!
            res_to, jmock_to = _run_ep(
                status="timeout",
                term_reason="wall_timeout",
                exit_code=-9,
                add_passing_eval=True,
            )
            jmock_to.assert_called_once()
            self.assertEqual(res_to["status"], "timeout")
            self.assertTrue(res_to["scored"]["auto_ratchet"])
            self.assertEqual(res_to["scored"]["digest"], "ratchet_dig_1")

            # 3) Clean finished episode STILL runs judge_steady normally!
            res_fin, jmock_fin = _run_ep(
                status="finished",
                term_reason="finished",
                exit_code=0,
                add_passing_eval=False,
            )
            jmock_fin.assert_called_once()
            self.assertEqual(res_fin["status"], "finished")
            self.assertTrue(res_fin["scored"]["start"])

    def test_follow_up_preserves_explicit_deadline_and_adds_gpu_extension_delta_only(self) -> None:
        """[V47-P1-1] When deadline_fn is None, _follow_up honors its explicit deadline arg
        (never clobbered by a shorter tools.deadline) while adding accrued GPU extension delta."""

        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work").mkdir(parents=True)
            mctx = ModelToolsContext(
                config=ModelToolsConfig(model_tools_enabled=True, model_device="cuda"),
                broker=SimpleNamespace(effective_device="cuda"),
            )
            now = clock.now()
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=now + 100.0,
                usage=dict,
                event=lambda *_: None,
                budget_minutes=10.0,
                model_context=mctx,
            )
            tools.fresh_evaluations = 0
            tools.evaluations = 2

            # 1) Explicit deadline=now+300s must NOT be clobbered by tools.deadline=now+100s!
            ask_explicit = runner_mod._follow_up(tools, deadline=now + 300.0, minutes=10.0)
            msg_explicit = ask_explicit(1, "stopped early")
            self.assertIsNotNone(msg_explicit)
            assert msg_explicit is not None
            self.assertIn("5.0 分钟", msg_explicit)

            # 2) Explicit deadline=now+100s (< 0.25*600s=150s) starts below threshold,
            #    then accruing +120s Mode B GPU warmup extension unlocks continuation!
            ask_gpu = runner_mod._follow_up(tools, deadline=now + 100.0, minutes=10.0)
            self.assertIsNone(ask_gpu(1, "short"))
            tools._record_warmup_wait_seconds(120.0)
            msg_after_gpu = ask_gpu(1, "after gpu wait")
            self.assertIsNotNone(msg_after_gpu)
            assert msg_after_gpu is not None
            self.assertIn("3.7 分钟", msg_after_gpu)

    def test_validate_core_purity_clean(self) -> None:
        from scripts.build_colab_release import validate_core_purity

        self.assertEqual(validate_core_purity(REPO_ROOT), [])


if __name__ == "__main__":
    unittest.main()
