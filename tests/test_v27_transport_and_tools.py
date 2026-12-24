"""V27 regression tests for transport/outage resilience, slow-wait decoupling, and baseline-aware tools gating.

Covers all 4 gateway-architect V27 workstreams:
1. Decouple active SSE token generation from provider slow-wait compensation (TTFB excess + intra-stream
   silent pauses only, tight independent cap) + Discovery+Builder combined ``extended_seconds`` hard cap.
2. Fix ``_provider_starved()`` cross-ledger offset & ``crashed``/``finished`` outage escape (replaying all
   6 escaped ``gh1_mode_b`` / ``cd1_mode_b`` V26 outage episodes + anti-false-positive guards).
3. Push ``ModelHealth`` / ``ServiceGate`` down into ``Gateway`` (pre-request clean pause -> ``asleep_seconds``
   without burning budget or ``failed_calls``, consecutive-failure trip) + 2-probe recovery hysteresis.
4. Baseline-aware ``pre_fold_regression`` composite floor on naive/probe-failing starts (replaying GH1 Gen 0/1
   strong models) + clear ``replaces_start=False`` rejection signaling on ``submit()``.
"""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.episodes import agent as agent_mod
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import (
    SESSION_TELEMETRY_KEYS,
    AgentSpec,
    Session,
    make_gateway,
    run_agent,
    session_telemetry_dict,
)
from ecogym.episodes.gateway import (
    SLOW_TTFB_THRESHOLD_SECONDS,
    SLOW_WAIT_COMPENSATION_MAX_SECONDS,
    SLOW_WAIT_COMPENSATION_SHARE,
    SLOW_WAIT_COMPENSATION_WEIGHT,
    STALL_COMPENSATION_MAX_SECONDS,
    STREAM_PAUSE_THRESHOLD_SECONDS,
    Gateway,
    GatewayTimeouts,
    get_model_health,
    register_model_health,
    unregister_model_health,
)
from ecogym.episodes.judge import Limits
from ecogym.episodes.runner import (
    _gateway_telemetry,
    _provider_starved,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import (
    NAIVE_START_PRE_CATASTROPHIC_FLOOR,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    walk_forward_selection,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation, StageData
from ecogym.evolution import lifecycle as lifecycle_mod
from ecogym.evolution.discovery import include_discovery
from ecogym.evolution.lifecycle import (
    RECOVERY_REQUIRED_PROBES,
    ModelHealth,
    ServiceGate,
    model_health,
)
from ecogym.kernel import clock
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell
from tests.ecogym.helpers import synthetic_bench, synthetic_frame


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = LOCAL_STAGE,
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
) -> Evaluation:
    """Create a synthetic Evaluation with baseline RMSE = 1.0 and exact per-block errors."""

    n_blocks = len(block_errors)
    n_origins = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_origins, dtype=np.int64)
    cells = tuple(Cell("air_temperature", h) for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_origins), dtype=np.float64)
    observed = np.ones((n_cells, n_origins), dtype=np.float64)
    err_arr = np.repeat(np.asarray(block_errors, dtype=np.float64), origins_per_block)
    predicted = np.tile(observed[0] - err_arr, (n_cells, 1))
    origins = SimpleNamespace(size=n_origins, time=times, _frame=SimpleNamespace(step="1h"))
    stage = StageData(
        name=stage_name,
        origins=origins,  # type: ignore[arg-type]
        cells=cells,
        observed=observed,
        baseline=baseline,
        blocks=blocks,
        scales=np.ones(n_cells, dtype=np.float64),
        weights=np.ones(n_cells, dtype=np.float64),
    )
    return Evaluation(Genome("synthetic"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _valid_reply(**extra: Any) -> dict[str, Any]:
    return {
        "status": 200,
        "path": "/v1/chat/completions",
        "reply": {"message": {"role": "assistant", "content": "ok"}},
        **extra,
    }


def _session_stub(**kw: Any) -> Session:
    defaults: dict[str, Any] = {
        "status": "finished",
        "exit_code": 0,
        "killed": False,
        "seconds": 1800.0,
        "tokens": 10_000,
        "metered_tokens": 5_000,
        "llm_calls": 20,
        "answered_calls": 20,
        "failed_calls": 0,
        "refused_calls": 0,
        "final_text": "",
        "trajectory": {"dir": "/tmp/t", "files": {}},
        "activity": {"sessions": 1, "subagents": 0, "tool_calls": {}, "usage": {}, "web_queries": []},
    }
    defaults.update(kw)
    return Session(**defaults)


# ---------------------------------------------------------------------------
# 1. Slow-Wait Compensation Decoupling + Joint Discovery Cap
# ---------------------------------------------------------------------------


class TestV27SlowWaitDecouplingAndJointCap(unittest.TestCase):
    def test_active_sse_generation_receives_zero_extension_while_ttfb_and_pauses_are_tightly_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 10_000.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "llm.jsonl", deadline=t0 + 1800.0)
            GatewayTimeouts().apply(gw, base_budget=1800.0)
            try:
                self.assertEqual(gw.stall_compensation_cap, STALL_COMPENSATION_MAX_SECONDS)
                self.assertEqual(gw.slow_wait_compensation_cap, SLOW_WAIT_COMPENSATION_MAX_SECONDS)

                # 1) Five normal actively-streaming 200s calls with fast TTFB (8s) and 0 silent pauses
                for i in range(5):
                    gw.record(
                        _valid_reply(seconds=200.0, upstream_seconds=200.0, first_byte_seconds=8.0),
                        started=t0 + i * 210.0,
                        ended=t0 + i * 210.0 + 200.0,
                    )
                self.assertEqual(gw.slow_call_count, 5)
                self.assertGreater(gw.excess_slow_wait_seconds, 0.0)
                self.assertEqual(gw.ttfb_excess_seconds, 0.0)
                self.assertEqual(gw.stream_pause_seconds, 0.0)
                self.assertEqual(gw.slow_wait_compensated_seconds(t0 + 1200.0), 0.0)
                self.assertEqual(gw.hard_stall_compensated_seconds(t0 + 1200.0), 0.0)
                self.assertEqual(gw.compensated_seconds(t0 + 1200.0), 0.0)
                self.assertEqual(gw.effective_deadline(t0 + 1200.0), t0 + 1800.0)

                # 2) Pre-first-byte queuing (TTFB=110s -> 50s excess) + intra-stream silent pause (60s)
                gw.record(
                    _valid_reply(
                        seconds=240.0,
                        upstream_seconds=240.0,
                        first_byte_seconds=110.0,
                        stream_pause_seconds=60.0,
                    ),
                    started=t0 + 1200.0,
                    ended=t0 + 1440.0,
                )
                self.assertAlmostEqual(gw.ttfb_excess_seconds, 50.0, places=2)
                self.assertAlmostEqual(gw.stream_pause_seconds, 60.0, places=2)
                self.assertAlmostEqual(
                    gw.slow_wait_compensated_seconds(t0 + 1500.0),
                    SLOW_WAIT_COMPENSATION_WEIGHT * 110.0,
                    places=2,
                )
                self.assertEqual(gw.hard_stall_compensated_seconds(t0 + 1500.0), 0.0)
                self.assertAlmostEqual(
                    gw.compensated_seconds(t0 + 1500.0),
                    SLOW_WAIT_COMPENSATION_WEIGHT * 110.0,
                    places=2,
                )

                # 3) Huge additional TTFB + stream pauses stay tightly capped at 240s (NOT 900s!)
                for k in range(4):
                    gw.record(
                        _valid_reply(
                            seconds=300.0,
                            upstream_seconds=300.0,
                            first_byte_seconds=160.0,
                            stream_pause_seconds=100.0,
                        ),
                        started=t0 + 1500.0 + k * 310.0,
                        ended=t0 + 1500.0 + k * 310.0 + 300.0,
                    )
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(t0 + 3000.0), 240.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(t0 + 3000.0), 240.0, places=2)

                # 4) Hard transport outage (502 streak for 500s, then recovered) gets full independent budget
                gw.record({"status": 502, "error": "bad gateway"}, started=t0 + 3000.0, ended=t0 + 3100.0)
                gw.record(_valid_reply(seconds=10.0, upstream_seconds=10.0, first_byte_seconds=2.0),
                          started=t0 + 3500.0, ended=t0 + 3510.0)
                self.assertAlmostEqual(gw.hard_stall_compensated_seconds(t0 + 3600.0), 500.0, places=2)
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(t0 + 3600.0), 240.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(t0 + 3600.0), 740.0, places=2)

                snap = gw.to_dict()
                self.assertAlmostEqual(snap["hard_stall_compensated_seconds"], 500.0, places=1)
                self.assertAlmostEqual(snap["slow_wait_compensated_seconds"], 240.0, places=1)
                self.assertGreater(snap["ttfb_excess_seconds"], 0.0)
                self.assertGreater(snap["stream_pause_seconds"], 0.0)
            finally:
                gw.close()

            # Short 10-minute budget: slow_wait cap scales proportionally (0.20 * 600 = 120s < 240s)
            gw_short = Gateway(key=None, token="tok", log_path=Path(tmp) / "short.jsonl", deadline=t0 + 600.0)
            GatewayTimeouts().apply(gw_short, base_budget=600.0)
            try:
                self.assertAlmostEqual(gw_short.stall_compensation_cap, 300.0, places=2)
                self.assertAlmostEqual(
                    gw_short.slow_wait_compensation_cap, 600.0 * SLOW_WAIT_COMPENSATION_SHARE, places=2
                )
            finally:
                gw_short.close()

    def test_sse_relay_records_intra_stream_pause_and_ignores_steady_streaming(self) -> None:
        mode = {"pause": 0.0}

        class _SseUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def _send(raw: bytes) -> None:
                    self.wfile.write(f"{len(raw):X}\r\n".encode() + raw + b"\r\n")
                    self.wfile.flush()

                _send(b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"hi "}}]}\n\n')
                if mode["pause"] > 0.0:
                    # Emit upstream keepalive comment mid-pause — must NOT reset silent gap!
                    time.sleep(mode["pause"] * 0.5)
                    _send(b": keepalive\n\n")
                    time.sleep(mode["pause"] * 0.5)
                else:
                    for _ in range(4):
                        time.sleep(0.01)
                        _send(b'data: {"choices":[{"index":0,"delta":{"content":"tok "}}]}\n\n')
                _send(b'data: {"choices":[{"index":0,"delta":{"content":"done"},"finish_reason":"stop"}]}\n\n')
                _send(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _SseUpstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key="k-real",
                    token="tok",
                    log_path=Path(tmp) / "sse.jsonl",
                    upstream=f"http://127.0.0.1:{server.server_address[1]}",
                    deadline=clock.now() + 600.0,
                    stall_compensation_cap=300.0,
                ).start()
                try:
                    def _call() -> None:
                        conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
                        body = json.dumps(
                            {"model": "m", "stream": True, "messages": [{"role": "user", "content": "x"}]}
                        ).encode()
                        conn.request(
                            "POST",
                            "/deepseek/chat/completions",
                            body=body,
                            headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        _ = resp.read()
                        conn.close()
                        self.assertEqual(resp.status, 200)

                    with (
                        mock.patch.object(gateway_mod, "STREAM_PAUSE_THRESHOLD_SECONDS", 0.08),
                        mock.patch.object(gateway_mod, "SLOW_TTFB_THRESHOLD_SECONDS", 5.0),
                    ):
                        # Steady streaming: zero stream_pause_seconds, zero compensation
                        mode["pause"] = 0.0
                        _call()
                        self.assertEqual(gw.stream_pause_seconds, 0.0)
                        self.assertEqual(gw.slow_wait_compensated_seconds(), 0.0)

                        # Silent 0.18s gap > 0.08s threshold -> ~0.10s pause recorded & compensated!
                        mode["pause"] = 0.18
                        _call()
                        self.assertGreater(gw.stream_pause_seconds, 0.05)
                        self.assertGreater(gw.slow_wait_compensated_seconds(), 0.03)
                finally:
                    gw.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_session_telemetry_contract_and_discovery_joint_extended_seconds_cap(self) -> None:
        for key in (
            "extended_seconds",
            "hard_stall_compensated_seconds",
            "slow_wait_compensated_seconds",
            "ttfb_excess_seconds",
            "stream_pause_seconds",
        ):
            self.assertIn(key, SESSION_TELEMETRY_KEYS)

        # Replay gh1_b #309 blowup: Discovery +270.8s + Builder +900.0s = 1170.8s -> capped at 900.0s!
        builder_legacy = _session_stub(extended_seconds=900.0)
        disc_legacy = _session_stub(extended_seconds=270.8)
        include_discovery(builder_legacy, disc_legacy)
        self.assertEqual(builder_legacy.extended_seconds, STALL_COMPENSATION_MAX_SECONDS)

        # Split V27 sessions: combined hard_stall capped at 900s, combined slow_wait capped at 240s!
        builder_slow = _session_stub(
            extended_seconds=180.0,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=180.0,
            ttfb_excess_seconds=160.0,
            stream_pause_seconds=80.0,
        )
        disc_slow = _session_stub(
            extended_seconds=150.0,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=150.0,
            ttfb_excess_seconds=120.0,
            stream_pause_seconds=80.0,
        )
        include_discovery(builder_slow, disc_slow)
        self.assertEqual(builder_slow.hard_stall_compensated_seconds, 0.0)
        self.assertEqual(builder_slow.slow_wait_compensated_seconds, SLOW_WAIT_COMPENSATION_MAX_SECONDS)
        self.assertEqual(builder_slow.extended_seconds, SLOW_WAIT_COMPENSATION_MAX_SECONDS)
        self.assertAlmostEqual(builder_slow.ttfb_excess_seconds, 280.0, places=1)
        self.assertAlmostEqual(builder_slow.stream_pause_seconds, 160.0, places=1)

        proj = session_telemetry_dict(builder_slow)
        self.assertEqual(proj["slow_wait_compensated_seconds"], SLOW_WAIT_COMPENSATION_MAX_SECONDS)
        self.assertEqual(proj["ttfb_excess_seconds"], 280.0)
        telem = _gateway_telemetry(builder_slow, gateway=None)
        self.assertEqual(telem["slow_wait_compensated_seconds"], SLOW_WAIT_COMPENSATION_MAX_SECONDS)
        self.assertEqual(telem["stream_pause_seconds"], 160.0)
        self.assertEqual(SLOW_TTFB_THRESHOLD_SECONDS, 60.0)
        self.assertEqual(STREAM_PAUSE_THRESHOLD_SECONDS, 30.0)


# ---------------------------------------------------------------------------
# 2. _provider_starved() Cross-Ledger Isolation & 6 Escaped V26 Outage Replays
# ---------------------------------------------------------------------------


class TestV27ProviderStarvedOutageReplay(unittest.TestCase):
    def test_all_six_v26_escaped_outage_episodes_classified_as_infra_failed(self) -> None:
        """Exact replay of the 6 crippled gh1_b / cd1_b outage episodes that escaped into V26 scoring."""
        cases = (
            # (label, status, exit_code, failed_calls, lost, ext, slow_excess, hard_comp, slow_comp, evals, err)
            (
                "gh1_b_484_iuacaas_crashed",
                "crashed", 1, 11, 880.9, 92.2, 122.9, 0.0, 92.2, 2,
                "no response: TimeoutError: _ssl.c:984: The handshake operation timed out",
            ),
            (
                "gh1_b_498_digilog_crashed",
                "crashed", 1, 12, 1346.4, 564.1, 501.0, 188.4, 375.7, 2,
                "no response: SSLEOFError: [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol",
            ),
            (
                "gh1_b_543_finished",
                "finished", 0, 10, 1382.0, 900.0, 379.7, 615.2, 284.8, 1,
                "200: TimeoutError: upstream stream idle timeout after 180s",
            ),
            (
                "gh1_b_549_finished",
                "finished", 0, 12, 1602.1, 900.0, 267.0, 699.8, 200.2, 2,
                "200: TimeoutError: upstream stream idle timeout after 180s",
            ),
            (
                "cd1_b_1515_timeout",
                "timeout", 1, 7, 987.3, 900.0, 361.0, 629.2, 270.8, 0,
                "200: TimeoutError: upstream stream idle timeout after 180s",
            ),
            (
                "cd1_b_1519_finished",
                "finished", 0, 13, 1592.2, 900.0, 149.2, 788.1, 111.9, 0,
                "no response: TimeoutError: _ssl.c:984: The handshake operation timed out",
            ),
        )
        for label, status, rc, fc, lost, ext, slow_ex, h_comp, s_comp, evals, err in cases:
            tools_no_sub = SimpleNamespace(
                evaluations=evals,
                submissions=[],
                kept_start=None,
                final=lambda: None,
                best_passing_eval=lambda: None,
            )
            # (a) V27 explicit split telemetry
            sess_v27 = _session_stub(
                status=status,
                exit_code=rc,
                failed_calls=fc,
                stalled_seconds=lost,
                lost_seconds=lost,
                extended_seconds=ext,
                hard_stall_compensated_seconds=h_comp,
                slow_wait_compensated_seconds=s_comp,
                excess_slow_wait_seconds=slow_ex,
                upstream_error=err,
            )
            with self.subTest(case=label, mode="v27_split"):
                diag = _provider_starved(sess_v27, tools_no_sub, budget=1800.0)
                self.assertIsNotNone(diag, f"{label} MUST classify as infra_failed under V27 split telemetry")

            # (b) Legacy V26 mixed telemetry (no hard/slow split fields populated)
            sess_legacy = SimpleNamespace(
                status=status,
                exit_code=rc,
                failed_calls=fc,
                stalled_seconds=lost,
                queued_seconds=0.0,
                lost_seconds=lost,
                extended_seconds=ext,
                excess_slow_wait_seconds=slow_ex,
                upstream_error=err,
            )
            with self.subTest(case=label, mode="v26_legacy"):
                diag_leg = _provider_starved(sess_legacy, tools_no_sub, budget=1800.0)
                self.assertIsNotNone(diag_leg, f"{label} MUST classify as infra_failed under legacy V26 telemetry")

    def test_slow_wait_extension_cannot_mask_hard_stall_and_guards_prevent_false_positives(self) -> None:
        tools_no_sub = SimpleNamespace(
            evaluations=2,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        # 1) 700s lost with 0s hard_comp & 240s slow_wait_comp on 1800s -> 700 > 0.35*1800 -> infra_failed!
        sess_cross = _session_stub(
            status="finished",
            exit_code=0,
            failed_calls=4,
            stalled_seconds=700.0,
            lost_seconds=700.0,
            extended_seconds=240.0,
            hard_stall_compensated_seconds=0.0,
            slow_wait_compensated_seconds=240.0,
        )
        self.assertIsNotNone(_provider_starved(sess_cross, tools_no_sub, budget=1800.0))

        # 2) Crashed session with 3 failed calls + SSL error + un-ratcheted passing eval -> infra_failed!
        tools_unsubmitted_eval = SimpleNamespace(
            evaluations=1,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: {"n": 1, "digest": "eval_only"},
        )
        sess_ssl_crash = _session_stub(
            status="crashed",
            exit_code=1,
            failed_calls=3,
            stalled_seconds=120.0,
            lost_seconds=120.0,
            extended_seconds=0.0,
            upstream_error="no response: SSLEOFError: unexpected eof",
        )
        self.assertIsNotNone(_provider_starved(sess_ssl_crash, tools_unsubmitted_eval, budget=1800.0))

        # 3) Local OOM crash (exit 137, 0 failed calls, no upstream error) -> NOT infra_failed!
        sess_oom = _session_stub(
            status="crashed",
            exit_code=137,
            failed_calls=0,
            stalled_seconds=0.0,
            lost_seconds=0.0,
            extended_seconds=0.0,
            upstream_error="",
        )
        self.assertIsNone(_provider_starved(sess_oom, tools_no_sub, budget=1800.0))

        # 4) Passing submission (gh1_b #521: 16 failed calls, 1537s lost, 900s hard_comp, 2 subs) -> NOT infra_failed!
        tools_passing = SimpleNamespace(
            evaluations=2,
            submissions=[{"n": 1}, {"n": 2}],
            kept_start=None,
            final=lambda: {"n": 2},
            best_passing_eval=lambda: None,
        )
        sess_passing = _session_stub(
            status="finished",
            exit_code=0,
            failed_calls=16,
            stalled_seconds=1537.8,
            lost_seconds=1537.8,
            extended_seconds=900.0,
            hard_stall_compensated_seconds=900.0,
            slow_wait_compensated_seconds=0.0,
            upstream_error="200: TimeoutError: upstream stream idle timeout after 180s",
        )
        self.assertIsNone(_provider_starved(sess_passing, tools_passing, budget=1800.0))


# ---------------------------------------------------------------------------
# 3. ModelHealth / ServiceGate Hysteresis + Gateway Pre-Request Pause
# ---------------------------------------------------------------------------


class TestV27OutageHysteresisAndGatewayIntegration(unittest.TestCase):
    def test_recovery_hysteresis_requires_two_consecutive_ok_probes_and_resets_on_flap(self) -> None:
        self.assertEqual(RECOVERY_REQUIRED_PROBES, 2)
        health = ModelHealth("v27test/hysteresis")
        logs: list[tuple[str, dict[str, Any]]] = []
        gate = ServiceGate("v27test/hysteresis", 5.0, lambda k, b: logs.append((k, b)), health=health)

        # Sequence: confirm->down, probe1->ok (recovering!), probe2->down (FLAP! resets!),
        # probe3->ok (recovering!), probe4->ok (2 consecutive OK -> RECOVERED!)
        seq = iter([
            ("down", "initial ssl error"),
            ("ok", "transient ok #1"),
            ("down", "flap back down"),
            ("ok", "stable ok #1"),
            ("ok", "stable ok #2"),
        ])
        probe_states: list[tuple[str, bool, str, int]] = []

        def fake_answers(_ref: str) -> tuple[str, str]:
            st, note = next(seq)
            return st, note

        orig_finish = health.finish_probe

        def spy_finish(outage_id: int, state: str, note: str) -> int:
            res = orig_finish(outage_id, state, note)
            probe_states.append((state, health.is_up, health.status, health.consecutive_ok_probes))
            return res

        with (
            mock.patch.object(lifecycle_mod, "PROBE_EVERY", 0.02),
            mock.patch.object(lifecycle_mod, "RECOVERY_CONFIRM_DELAY", 0.01),
            mock.patch("ecogym.evolution.lifecycle.providers.answers", side_effect=fake_answers),
            mock.patch.object(health, "finish_probe", side_effect=spy_finish),
        ):
            self.assertTrue(gate.confirm("ssl handshake timeout"))
            self.assertTrue(gate.is_down)
            gate.wait(threading.Event())
            self.assertFalse(gate.is_down)
            self.assertTrue(health.is_up)

        # Verify exact 4 recovery probes and hysteresis transitions
        self.assertEqual(
            probe_states,
            [
                ("ok", False, "recovering", 1),
                ("down", False, "down", 0),
                ("ok", False, "recovering", 1),
                ("ok", True, "ok", 0),
            ],
        )
        self.assertEqual([k for k, _ in logs], ["outage_started", "outage_ended"])
        self.assertTrue(logs[1][1]["recovered"])

    def test_gateway_pauses_cleanly_on_open_outage_without_burning_budget_or_failed_calls(self) -> None:
        upstream_hits: list[float] = []

        class _OkUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
                upstream_hits.append(time.monotonic())
                payload = json.dumps({
                    "id": "chatcmpl-ok",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _OkUpstream)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        health = ModelHealth("v27test/pause-model")
        outage_id = health.mark_down("ssl outage")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base_dl = clock.now() + 600.0
                gw = Gateway(
                    key="k-real",
                    token="tok",
                    log_path=Path(tmp) / "pause.jsonl",
                    upstream=f"http://127.0.0.1:{server.server_address[1]}",
                    deadline=base_dl,
                    stall_compensation_cap=300.0,
                    service_gate=health,
                ).start()
                try:
                    result: dict[str, Any] = {}

                    def _send_req() -> None:
                        conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=10)
                        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
                        conn.request(
                            "POST",
                            "/deepseek/chat/completions",
                            body=body,
                            headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        result["status"] = resp.status
                        result["body"] = resp.read().decode("utf-8")
                        conn.close()

                    th = threading.Thread(target=_send_req)
                    th.start()
                    time.sleep(0.12)
                    # While circuit breaker is open, 0 upstream hits, 0 failed_calls, and effective_deadline shifts!
                    self.assertEqual(len(upstream_hits), 0)
                    self.assertEqual(gw.failed, 0)
                    self.assertGreater(gw.outage_pause_seconds(include_ongoing=True), 0.05)
                    self.assertGreater(gw.effective_deadline() or 0.0, base_dl + 0.05)

                    # 1st OK probe -> STILL paused under 2-probe hysteresis!
                    health.finish_probe(outage_id, "ok", "ok-1")
                    time.sleep(0.08)
                    self.assertFalse(health.is_up)
                    self.assertEqual(len(upstream_hits), 0)

                    # 2nd consecutive OK probe -> lifts breaker -> request completes with HTTP 200!
                    health.finish_probe(outage_id, "ok", "ok-2")
                    th.join(timeout=5.0)
                    self.assertFalse(th.is_alive())
                    self.assertEqual(result.get("status"), 200)
                    self.assertEqual(len(upstream_hits), 1)
                    self.assertEqual(gw.answered, 1)
                    self.assertEqual(gw.failed, 0)
                    paused = gw.outage_pause_seconds(include_ongoing=False)
                    self.assertGreater(paused, 0.15)
                    self.assertEqual(gw.compensated_seconds(include_ongoing=False), 0.0)
                    self.assertAlmostEqual(gw.effective_deadline() or 0.0, base_dl + paused, delta=0.05)

                    logged = json.loads((Path(tmp) / "pause.jsonl").read_text(encoding="utf-8").splitlines()[0])
                    self.assertGreater(logged.get("outage_pause_seconds", 0.0), 0.15)
                finally:
                    gw.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_consecutive_hard_failures_trip_attached_gate_and_run_agent_folds_asleep_seconds(self) -> None:
        class _Fail503(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 0:
                    self.rfile.read(length)
                body = b'{"error":"service unavailable"}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Fail503)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        test_key = "v27test/trip-shared-model"
        health = ModelHealth(test_key)
        logs: list[tuple[str, dict[str, Any]]] = []
        gate = ServiceGate(test_key, 60.0, lambda k, b: logs.append((k, b)), health=health)
        register_model_health(test_key, health)
        try:
            self.assertIs(get_model_health(test_key), health)
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key="k-real",
                    token="tok",
                    log_path=Path(tmp) / "trip.jsonl",
                    upstream=f"http://127.0.0.1:{server.server_address[1]}",
                    model_ref=test_key,
                ).start()
                try:
                    with mock.patch("ecogym.evolution.lifecycle.providers.answers", return_value=("down", "503 down")):
                        for _ in range(3):
                            conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode()
                            conn.request(
                                "POST",
                                "/deepseek/chat/completions",
                                body=body,
                                headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                            )
                            resp = conn.getresponse()
                            _ = resp.read()
                            conn.close()
                            self.assertEqual(resp.status, 503)
                    # After 3 consecutive 503s, Gateway tripped the shared ModelHealth circuit breaker!
                    self.assertFalse(health.is_up)
                    self.assertTrue(gate.is_down)
                    self.assertEqual([k for k, _ in logs], ["outage_started"])
                finally:
                    gw.close()

            # Verify model_health() auto-registers in gateway registry and make_gateway threads model_ref
            mh = model_health("deepseek-v4-flash")
            self.assertIs(get_model_health("deepseek-v4-flash"), mh)
            with tempfile.TemporaryDirectory() as tmp:
                with (
                    mock.patch.object(agent_mod, "resolve_secret", return_value="sk-dummy"),
                    mock.patch.object(agent_mod, "has_secret", return_value=True),
                ):
                    mgw = make_gateway(
                        Path(tmp), tokens=100_000, deadline=clock.now() + 60.0, model="deepseek-v4-flash"
                    )
                self.assertIs(mgw._resolve_health_hook(), mh)

            # Verify run_agent folds gateway.outage_pause_seconds into Session.asleep_seconds
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                root, traj = base / "ep", base / "traj"
                traj.mkdir(parents=True)
                fake_dsh = base / "dsh"
                fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                fake_dsh.chmod(0o755)
                fake_node = base / "node"
                (fake_node / "bin").mkdir(parents=True)
                rt = Runtime(
                    python=Path(sys.executable),
                    python_roots=(Path(sys.prefix),),
                    node_root=fake_node,
                    dsh=fake_dsh,
                )
                now = clock.now()
                gw_asleep = Gateway(key="k", token="tok", log_path=traj / "llm_calls.jsonl", deadline=now + 600.0)
                gw_asleep.record(_valid_reply(seconds=10.0, upstream_seconds=10.0, first_byte_seconds=2.0),
                                 started=now - 20.0, ended=now - 10.0)
                gw_asleep._calls_started = 1
                gw_asleep._outage_pause_spans.append((now - 500.0, now - 100.0))  # 400s clean outage pause
                with (
                    mock.patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                    mock.patch.object(agent_mod, "agent_profile", return_value=""),
                    mock.patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
                ):
                    sess = run_agent(
                        root=root,
                        prompt="hi",
                        agent=AgentSpec(model="deepseek-v4-flash", web_search=False),
                        tools=[],
                        gateway=gw_asleep,
                        deadline=now + 600.0,
                        trajectory=traj,
                        runtime=rt,
                    )
                self.assertEqual(sess.status, "finished")
                self.assertGreaterEqual(sess.asleep_seconds, 400.0)
                self.assertEqual(sess.extended_seconds, 0.0)
        finally:
            unregister_model_health(test_key, health)
            server.shutdown()
            server.server_close()

    def test_gateway_close_unblocks_paused_outage_request_promptly(self) -> None:
        health = ModelHealth("v27test/close-unblock")
        health.mark_down("long outage")
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k-real",
                token="tok",
                log_path=Path(tmp) / "close.jsonl",
                upstream="http://127.0.0.1:1",
                service_gate=health,
            ).start()
            got_status: list[int] = []

            def _req() -> None:
                conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5)
                body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}).encode()
                try:
                    conn.request(
                        "POST",
                        "/deepseek/chat/completions",
                        body=body,
                        headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    got_status.append(resp.status)
                    _ = resp.read()
                except Exception:
                    pass
                finally:
                    conn.close()

            th = threading.Thread(target=_req)
            th.start()
            time.sleep(0.08)
            t_close = time.monotonic()
            unsettled = gw.close(timeout=2.0)
            elapsed = time.monotonic() - t_close
            th.join(timeout=2.0)
            self.assertEqual(unsettled, 0)
            self.assertLess(elapsed, 1.5)
            self.assertEqual(gw.failed, 0)


# ---------------------------------------------------------------------------
# 4. Baseline-Aware pre_fold_regression & Clear replaces_start=False Rejection
# ---------------------------------------------------------------------------


class TestV27BaselineAwarePreFoldAndSubmitRejection(unittest.TestCase):
    def test_gh1_gen0_strong_models_replace_broken_naive_baseline_while_catastrophic_and_non_naive_stay_blocked(
        self,
    ) -> None:
        s_uq = _make_block_eval([1.0] * 10, stage_name="calibration_uq")  # score = 0.0
        s_pre = _make_block_eval([1.0] * 10, stage_name="calibration_pre")  # pre_start = 0.0
        start_probes_broken = {"status": "failed", "evaluated": 4, "passed": 1, "pass_rate": 0.25, "all_passed": False}
        cand_probes_100 = {"status": "passed", "evaluated": 4, "passed": 4, "pass_rate": 1.0, "all_passed": True}
        cand_probes_67 = {"status": "failed", "evaluated": 6, "passed": 4, "pass_rate": 0.6667, "all_passed": False}
        cand_probes_bad = {"status": "failed", "evaluated": 4, "passed": 1, "pass_rate": 0.25, "all_passed": False}

        # Replay GH1 Gen 0/1 strong probe-passing models on starved 55% prefix: ALL PASS!
        # Note: symmetric skill = 1 - e for e <= 1, and (1 - e) / e = 1/e - 1 for e > 1 -> e = 1 / (1 + skill).
        for label, uq_score, pre_score, probes in (
            ("ep_62bf65980805", 0.2836, -0.2116, cand_probes_100),
            ("ep_549266bff800", 0.0812, -0.1347, cand_probes_100),
            ("ep_fa804befb275", 0.1852, -0.4245, cand_probes_100),
            ("ep_78dc5af3f5c5", 0.0236, -0.2562, cand_probes_100),
            ("ep_6187e9416795", 0.0378, -0.0502, cand_probes_67),
        ):
            with self.subTest(episode=label):
                c_uq = _make_block_eval([1.0 - uq_score] * 10, stage_name="calibration_uq")
                pre_err = (1.0 / (1.0 + pre_score)) if pre_score < 0.0 else (1.0 - pre_score)
                c_pre = _make_block_eval([pre_err] * 10, stage_name="calibration_pre")
                res = walk_forward_selection(
                    c_uq,
                    s_uq,
                    candidate_pre=c_pre,
                    start_pre=s_pre,
                    candidate_probes=probes,
                    start_probes=start_probes_broken,
                    require_probes=True,
                    min_probe_pass_rate=0.70,
                )
                self.assertTrue(res["passed"], (label, res))
                self.assertTrue(res.get("naive_start_composite_relaxed"), res)
                self.assertEqual(res["effective_pre_floor"], NAIVE_START_PRE_CATASTROPHIC_FLOOR)

        # Catastrophic pre collapse (< -0.50: e = 1 / (1 - 0.55) -> skill = -0.55) STILL BLOCKED!
        c_uq_hi = _make_block_eval([0.75] * 10, stage_name="calibration_uq")
        c_pre_cat = _make_block_eval([1.0 / 0.45] * 10, stage_name="calibration_pre")  # pre_score = -0.55
        res_cat = walk_forward_selection(
            c_uq_hi,
            s_uq,
            candidate_pre=c_pre_cat,
            start_pre=s_pre,
            candidate_probes=cand_probes_100,
            start_probes=start_probes_broken,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_cat["passed"], res_cat)
        self.assertEqual(res_cat["reason"], "pre_fold_regression")

        # Probe-failing candidate (25%) STILL BLOCKED even on naive 0.0 start!
        c_pre_mod = _make_block_eval([1.15] * 10, stage_name="calibration_pre")
        res_bad_p = walk_forward_selection(
            c_uq_hi,
            s_uq,
            candidate_pre=c_pre_mod,
            start_pre=s_pre,
            candidate_probes=cand_probes_bad,
            start_probes=start_probes_broken,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_bad_p["passed"], res_bad_p)
        self.assertEqual(res_bad_p["reason"], "pre_fold_regression")

        # Non-naive strong start (start=0.1901, pre_start=0.1225, uq=+0.03, pre_delta=-0.0311) STILL BLOCKED!
        s_uq_strong = _make_block_eval([0.8099] * 10, stage_name="calibration_uq")
        s_pre_strong = _make_block_eval([0.8775] * 10, stage_name="calibration_pre")
        c_uq_strong = _make_block_eval([0.7799] * 10, stage_name="calibration_uq")  # +0.0300 uq gain
        c_pre_strong = _make_block_eval([0.9086] * 10, stage_name="calibration_pre")  # -0.0311 pre drop
        res_strong = walk_forward_selection(
            c_uq_strong,
            s_uq_strong,
            candidate_pre=c_pre_strong,
            start_pre=s_pre_strong,
            candidate_probes=cand_probes_100,
            start_probes=cand_probes_100,
            require_probes=True,
            min_probe_pass_rate=0.70,
        )
        self.assertFalse(res_strong["passed"], res_strong)
        self.assertEqual(res_strong["reason"], "pre_fold_regression")

    def test_submit_replaces_start_false_emits_clear_rejection_signals_and_preserves_contracts(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=120))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "work" / "submission"
            sub.mkdir(parents=True)
            (sub / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            start = {"digest": "start_dig", "healthy": True, "local": {"score": 0.15}}
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start=start,
                selection_policy=WALK_FORWARD_SELECTION,
            )
            fake_summary = {
                "status": "ok",
                "score": 0.25,
                "interval": [0.22, 0.28],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
            }
            fake_sel_reject = {
                "policy": WALK_FORWARD_SELECTION,
                "passed": False,
                "reason": "pre_fold_regression",
                "delta": 0.10,
                "pre_delta": -0.06,
                "candidate_score": 0.25,
            }
            with (
                mock.patch.object(
                    tools,
                    "_run_local",
                    return_value=(1, "d_rej", sub, fake_summary, True, fake_sel_reject),
                ),
                mock.patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                rej = tools.submit("attempt 1")

            # Backward-compatible fields + prominent explicit non-passing rejection signals
            self.assertTrue(rej["accepted"])
            self.assertFalse(rej["replaces_start"])
            self.assertTrue(rej["selection_rejected"])
            self.assertEqual(rej["submission_status"], "rejected_does_not_replace_start")
            self.assertEqual(rej["rejection_reason"], "pre_fold_regression")
            self.assertIn("replaces_start=False", rej["rejection_warning"])
            self.assertIn("提交未通过替换门控", rej["verdict"])
            self.assertIn("replaces_start=false", rej["verdict"])
            self.assertIn("更早拟合折前滚检验", rej["verdict"])
            self.assertIn("现在评分用起始程序", rej["verdict"])

            # Passing submission has clean positive status and no rejection warning
            fake_sel_pass = {
                "policy": WALK_FORWARD_SELECTION,
                "passed": True,
                "reason": "passed",
                "delta": 0.10,
                "walk_forward_delta": 0.08,
                "candidate_score": 0.25,
            }
            with (
                mock.patch.object(
                    tools,
                    "_run_local",
                    return_value=(2, "d_pass", sub, fake_summary, True, fake_sel_pass),
                ),
                mock.patch.object(tools, "_audit_submission", return_value=([], None)),
            ):
                ok = tools.submit("attempt 2")
            self.assertTrue(ok["accepted"])
            self.assertTrue(ok["replaces_start"])
            self.assertFalse(ok["selection_rejected"])
            self.assertEqual(ok["submission_status"], "accepted_replaces_start")
            self.assertNotIn("rejection_warning", ok)
            self.assertNotIn("rejection_reason", ok)

    def test_recovery_path_with_invalid_start_uses_composite_pre_floor(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=120))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prog = root / "submission"
            prog.mkdir()
            (prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,  # type: ignore[arg-type]
                limits=Limits(),
                deadline=clock.now() + 600.0,
                usage=dict,
                event=lambda *_: None,
                start={"healthy": False},
                selection_policy=WALK_FORWARD_SELECTION,
            )
            c_uq = _make_block_eval([0.80] * 10, stage_name="calibration_uq")  # +0.20
            c_pre_mild = _make_block_eval([1.0 / 0.85] * 10, stage_name="calibration_pre")  # -0.15
            c_pre_cat = _make_block_eval([1.0 / 0.45] * 10, stage_name="calibration_pre")  # -0.55
            uq_rep = {"status": "ok", "origins": 80, "score": 0.20, "coverage": 1.0}
            pre_rep_ok = {"status": "ok", "origins": 80, "score": -0.15, "coverage": 1.0}
            pre_rep_cat = {"status": "ok", "origins": 80, "score": -0.55, "coverage": 1.0}

            with mock.patch.object(tools, "_judge_stage", return_value=(pre_rep_ok, c_pre_mild, False)):
                acc, sel_ok = tools._selection(uq_rep, c_uq, uq_rep, program=prog, digest="rec_ok")
            self.assertTrue(acc)
            self.assertTrue(sel_ok["passed"], sel_ok)
            self.assertTrue(sel_ok.get("naive_start_composite_relaxed"))

            with mock.patch.object(tools, "_judge_stage", return_value=(pre_rep_cat, c_pre_cat, False)):
                acc2, sel_cat = tools._selection(uq_rep, c_uq, uq_rep, program=prog, digest="rec_cat")
            self.assertTrue(acc2)
            self.assertFalse(sel_cat["passed"], sel_cat)
            self.assertEqual(sel_cat["reason"], "pre_fold_regression")
            self.assertEqual(sel_cat["pre_floor"], tools_mod.RECOVERY_SCORE_FLOOR)


if __name__ == "__main__":
    unittest.main()
