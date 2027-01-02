"""V46 Workstream 1 comprehensive regression tests:
- RC-1 [P0]: Quota-probe max_tokens/context parity with real session routes + cross-outage
  ModelHealth/ServiceGate flap suppression (cumulative outage clock preservation & bounded
  exponential backoff 120s -> 240s -> 480s -> 900s until real non-probe traffic succeeds).
- RC-2 [P1]: Slow-stream gateway resilience & local queue accounting:
  (a) local queue_timeout strictly segregated from upstream failed_calls/outage/provider_starved
      + bounded active-call-duration queue wait scaling;
  (b) live semantic SSE streaming progress distinguished from dead/keepalive-only trickle;
  (c) startup-burst resistant _ThroughputTracker + recency-aware recent_tps() without mutating
      V30/V40 600/900/1200 compensation cap math.
- RC-3 [P2]: Mid-session crash & non-zero exit bounded scrubbed stderr_tail capture on Session
  and emission in runner.py episode_finished (preserving Session.to_dict() compatibility).
"""

from __future__ import annotations

import http.client
import http.server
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
from urllib.parse import urlparse

from ecogym.episodes import agent as agent_mod
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import providers
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import sandbox as sandbox_mod
from ecogym.episodes.agent import (
    STDERR_TAIL_LIMIT,
    AgentCrashed,
    AgentSpec,
    Session,
    _scrub_stderr,
    run_agent,
)
from ecogym.episodes.gateway import (
    CALL_TIMEOUT,
    COMBINED_COMPENSATION_MAX_SECONDS,
    HARD_STALL_COMPENSATION_MAX_SECONDS,
    LOCAL_QUEUE_MAX_WAIT,
    LOCAL_QUEUE_SLOW_CALL_MAX_WAIT,
    MIN_STREAM_BYTES_PER_SEC,
    STREAM_TIMEOUT,
    THROTTLE_COMPENSATION_MAX_SECONDS,
    Gateway,
    _effective_queue_wait_timeout,
    _is_hard_outage_entry,
    _limiter_for,
    _SseProgressTracker,
    _ThroughputTracker,
    _UpstreamLimiter,
)
from ecogym.episodes.runner import EpisodeConfig, _gateway_telemetry, _provider_starved, run_episode
from ecogym.evolution import lifecycle
from ecogym.evolution.lifecycle import (
    PROBE_EVERY,
    QUOTA_FLAP_WINDOW_SECONDS,
    QUOTA_PROBE_MAX_EVERY,
    ModelHealth,
    ServiceDown,
    ServiceGate,
)
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

QUOTA_429_BODY = json.dumps({
    "error": {
        "message": "Not enough credit balance for this model.",
        "type": "quota_exceeded",
        "code": "quota_exceeded",
    }
})


class _QuietHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        return None


def _post_gateway(
    port: int, path: str, token: str, payload: dict | None = None, *, timeout: float = 10.0
) -> tuple[int, dict[str, str], bytes]:
    body = json.dumps(
        payload or {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    ).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        data = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, data
    finally:
        conn.close()


class TestRC1QuotaProbeParityAndFlapSuppression(unittest.TestCase):
    """RC-1: Quota-probe max_tokens parity with real routes + cross-outage flap backoff & clock."""

    def test_quota_probe_matches_route_max_tokens_and_rejects_micro_balance(self) -> None:
        self.assertEqual(providers.QUOTA_RECOVERY_MAX_TOKENS, providers.DEFAULT_ROUTE_MAX_TOKENS)
        self.assertEqual(providers.QUOTA_RECOVERY_MAX_TOKENS, 32_768)
        self.assertGreaterEqual(providers.QUOTA_RECOVERY_CONTEXT_CHARS, 8_000)

        seen: list[dict] = []
        mode = {"balance_tokens": 20_000}  # passes 256-token probe, fails real 32,768 pre-auth!

        class _PreAuthHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen.append(body)
                prompt_text = body["messages"][0]["content"]
                est_reserve = (len(prompt_text) // 4) + int(body.get("max_tokens") or 0)
                if est_reserve > mode["balance_tokens"]:
                    raw = QUOTA_429_BODY.encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                chunk = b'data: {"choices":[{"index":0,"delta":{"content":"OK"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, *_a) -> None:
                pass

        srv = _QuietHTTPServer(("127.0.0.1", 0), _PreAuthHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            route_default = providers.Route(
                provider="billing",
                name="Billing",
                api="openai-completions",
                base_url=f"http://127.0.0.1:{srv.server_address[1]}",
                key_env="TEST_BILLING_KEY",
                models=("m_default", "m_custom"),
                profile={"models": [{"id": "m_default"}, {"id": "m_custom", "maxTokens": 48_000}]},
            )
            self.assertEqual(route_default.effective_max_tokens("m_default"), providers.DEFAULT_ROUTE_MAX_TOKENS)
            self.assertEqual(route_default.effective_max_tokens("m_custom"), 48_000)

            with (
                patch.object(providers, "resolve", return_value=(route_default, "m_default")),
                patch.object(providers, "has_secret", return_value=True),
                patch.object(providers, "resolve_secret", return_value="sk-billing-test"),
            ):
                # Residual 20k micro-balance MUST fail quota_probe (real turn needs ~36.8k pre-auth)!
                st1, detail1 = providers.answers("billing/m_default", quota_probe=True, timeout=5.0)
                self.assertEqual(st1, "down")
                self.assertIn("quota_exhausted", detail1)
                self.assertEqual(seen[-1]["max_tokens"], providers.DEFAULT_ROUTE_MAX_TOKENS)
                self.assertGreaterEqual(
                    len(seen[-1]["messages"][0]["content"]), providers.QUOTA_RECOVERY_CONTEXT_CHARS
                )
                self.assertIn("Reply with OK.", seen[-1]["messages"][0]["content"])

                # Once balance is topped up above 40k, same probe passes cleanly on first chunk!
                mode["balance_tokens"] = 100_000
                st2, detail2 = providers.answers("billing/m_default", quota_probe=True, timeout=5.0)
                self.assertEqual((st2, detail2), ("ok", "ok"))

            # Route with custom maxTokens=48_000 sends exact 48_000 reservation
            with (
                patch.object(providers, "resolve", return_value=(route_default, "m_custom")),
                patch.object(providers, "has_secret", return_value=True),
                patch.object(providers, "resolve_secret", return_value="sk-billing-test"),
            ):
                self.assertEqual(providers.quota_probe_max_tokens("billing/m_custom"), 48_000)
                st3, _ = providers.answers("billing/m_custom", quota_probe=True, timeout=5.0)
                self.assertEqual(st3, "ok")
                self.assertEqual(seen[-1]["max_tokens"], 48_000)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cross_outage_flap_exponential_backoff_until_real_traffic_succeeds(self) -> None:
        self.assertEqual(PROBE_EVERY, 60.0)
        self.assertEqual(QUOTA_PROBE_MAX_EVERY, 900.0)
        now = [1000.0]
        health = ModelHealth("v46test/quota-flap-backoff", recovery_required_probes=2)

        with patch("ecogym.evolution.lifecycle.time.monotonic", side_effect=lambda: now[0]):
            # Outage #1 (fresh): initial probe delay = 120s
            oid1 = health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
            self.assertEqual(health.quota_flap_count, 0)
            self.assertAlmostEqual(health.next_probe_at - now[0], 120.0, places=3)
            origin_ts = health.quota_outage_origin_at
            self.assertAlmostEqual(origin_ts, 1000.0, places=3)

            # Purported recovery via 2 OK probes, NO real traffic succeeds
            now[0] += 120.0
            health.finish_probe(oid1, "ok", "ok")
            now[0] += 10.0
            health.finish_probe(oid1, "ok", "ok")
            self.assertTrue(health.is_up)
            self.assertFalse(health.real_success_since_recovery)

            # Flap #1 -> #4: delays escalate 240 -> 480 -> 900 -> 900 (capped) and origin is preserved!
            expected_delays = (240.0, 480.0, 900.0, 900.0)
            for idx, exp_delay in enumerate(expected_delays, start=1):
                now[0] += 1.0
                oid = health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
                self.assertEqual(health.quota_flap_count, idx)
                self.assertAlmostEqual(health.next_probe_at - now[0], exp_delay, places=3)
                self.assertAlmostEqual(health.quota_outage_origin_at, origin_ts, places=3)
                # Recover again without real traffic
                now[0] += exp_delay
                health.finish_probe(oid, "ok", "ok")
                now[0] += 10.0
                health.finish_probe(oid, "ok", "ok")
                self.assertTrue(health.is_up)

            # Real non-probe traffic succeeds -> resets flap memory cleanly!
            health.record_success()
            self.assertTrue(health.real_success_since_recovery)
            self.assertEqual(health.quota_flap_count, 0)

            now[0] += 600.0
            health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
            self.assertEqual(health.quota_flap_count, 0)
            self.assertAlmostEqual(health.next_probe_at - now[0], 120.0, places=3)
            self.assertAlmostEqual(health.quota_outage_origin_at, now[0], places=3)

    def test_service_gate_preserves_cumulative_since_across_flaps_and_enforces_limit(self) -> None:
        logs: list[tuple[str, dict]] = []
        health = ModelHealth("v46test/gate-flap-clock", recovery_required_probes=2)
        gate = ServiceGate("v46test/gate-flap-clock", 0.14, lambda k, b: logs.append((k, b)), health=health)

        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.015),
            patch.object(lifecycle, "PROBE_MAX_EVERY", 0.03),
            patch.object(lifecycle, "RECOVERY_CONFIRM_DELAY", 0.005),
            patch("ecogym.evolution.lifecycle.providers.answers", return_value=("ok", "ok")),
        ):
            # Cycle 1: enters outage, recovers via probes (~0.035s)
            self.assertTrue(gate.confirm(f"429: {QUOTA_429_BODY}"))
            first_since = gate._since
            self.assertGreater(first_since, 0.0)
            gate.wait(threading.Event())
            self.assertFalse(gate.is_down)
            seg1_total = gate.total_outage_seconds
            self.assertGreater(seg1_total, 0.01)

            # Cycle 2 (FLAP — no real traffic succeeded!): _since MUST stay == first_since!
            self.assertTrue(gate.confirm(f"429: {QUOTA_429_BODY}"))
            self.assertAlmostEqual(gate._since, first_since, places=6)
            self.assertEqual(health.quota_flap_count, 1)
            started_events = [b for k, b in logs if k == "outage_started"]
            self.assertEqual(started_events[-1].get("flap_count"), 1)

            # Cycle 2 recovers, then Cycle 3 pushes cumulative waited >= limit (0.14s) -> ServiceDown!
            with self.assertRaises(ServiceDown) as ctx:
                for _ in range(6):
                    gate.wait(threading.Event())
                    self.assertTrue(gate.confirm(f"429: {QUOTA_429_BODY}"))
                    self.assertAlmostEqual(gate._since, first_since, places=6)
            self.assertTrue(ctx.exception.outage)
            self.assertTrue(ctx.exception.quota_exhausted)

    def test_gateway_real_reply_resets_model_health_quota_flap_state(self) -> None:
        health = ModelHealth("v46test/gw-real-success", recovery_required_probes=1)
        oid = health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
        health.finish_probe(oid, "ok", "ok")
        self.assertTrue(health.is_up)
        self.assertFalse(health.real_success_since_recovery)

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "calls.jsonl",
                service_gate=health,
                model_ref="v46test/gw-real-success",
            )
            try:
                gw.record({
                    "status": 200,
                    "path": "/deepseek/chat/completions",
                    "reply": {"message": {"role": "assistant", "content": "real reply"}},
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                    "seconds": 1.2,
                })
                self.assertTrue(health.real_success_since_recovery)
                self.assertEqual(health.quota_flap_count, 0)
            finally:
                gw.close()

    def test_concurrent_waiter_and_multigate_race_preserves_quota_flap_clock_and_real_success_guard(self) -> None:
        """P1-1: Non-probing waiter waking after finish_probe clears health._quota_exhausted MUST NOT
        wipe ServiceGate._quota_flap_since or drop quota_exhausted from outage_ended; conversely, if a
        real non-probe reply succeeded before _finish_local_outage, _quota_flap_since MUST NOT be armed."""

        # Part A: Multi-threaded concurrent waiter racing ahead of prober after finish_probe()
        logs_a: list[tuple[str, dict]] = []
        health_a = ModelHealth("v46test/p1-1-concurrent-waiter", recovery_required_probes=1)
        gate_a = ServiceGate(
            "v46test/p1-1-concurrent-waiter", 60.0, lambda k, b: logs_a.append((k, b)), health=health_a
        )
        logs_b: list[tuple[str, dict]] = []
        gate_b = ServiceGate(
            "v46test/p1-1-concurrent-waiter", 60.0, lambda k, b: logs_b.append((k, b)), health=health_a
        )

        self.assertTrue(gate_a.confirm(f"429: {QUOTA_429_BODY}"))
        self.assertTrue(gate_b.confirm(f"429: {QUOTA_429_BODY}"))
        first_since_a = gate_a._since
        first_since_b = gate_b._since
        self.assertGreater(first_since_a, 0.0)
        self.assertGreater(first_since_b, 0.0)

        probe_finished_ev = threading.Event()
        waiters_done_ev = threading.Event()
        orig_finish_probe = health_a.finish_probe

        def _slow_prober_finish_probe(outage_id: int, state: str, note: str) -> int:
            seq = orig_finish_probe(outage_id, state, note)
            # Health is now UP with health._quota_exhausted == False! Hold the prober so concurrent
            # non-probing waiters wake up FIRST and call _finish_local_outage(..., quota_exhausted=False).
            probe_finished_ev.set()
            waiters_done_ev.wait(timeout=3.0)
            return seq

        waiter_errors: list[BaseException] = []

        def _run_waiter(g: ServiceGate) -> None:
            try:
                g.wait(threading.Event())
            except BaseException as exc:
                waiter_errors.append(exc)

        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.01),
            patch.object(lifecycle, "PROBE_MAX_EVERY", 0.02),
            patch.object(health_a, "finish_probe", side_effect=_slow_prober_finish_probe),
            patch("ecogym.evolution.lifecycle.providers.answers", return_value=("ok", "ok")),
        ):
            t_prober = threading.Thread(target=_run_waiter, args=(gate_a,))
            t_prober.start()
            self.assertTrue(probe_finished_ev.wait(timeout=3.0))
            # Now run a 2nd waiter on gate_a AND gate_b while prober is paused before _finish_local_outage!
            t_waiter_a2 = threading.Thread(target=_run_waiter, args=(gate_a,))
            t_waiter_b = threading.Thread(target=_run_waiter, args=(gate_b,))
            t_waiter_a2.start()
            t_waiter_b.start()
            t_waiter_a2.join(timeout=3.0)
            t_waiter_b.join(timeout=3.0)
            waiters_done_ev.set()
            t_prober.join(timeout=3.0)

        self.assertEqual(waiter_errors, [])
        ended_a = [b for k, b in logs_a if k == "outage_ended"]
        ended_b = [b for k, b in logs_b if k == "outage_ended"]
        self.assertEqual(len(ended_a), 1)
        self.assertEqual(len(ended_b), 1)
        self.assertTrue(ended_a[0].get("quota_exhausted"), ended_a[0])
        self.assertTrue(ended_b[0].get("quota_exhausted"), ended_b[0])
        self.assertAlmostEqual(gate_a._quota_flap_since, first_since_a, places=6)
        self.assertAlmostEqual(gate_b._quota_flap_since, first_since_b, places=6)

        # Next quota 429 flap MUST preserve cumulative _since on BOTH gates!
        self.assertTrue(gate_a.confirm(f"429: {QUOTA_429_BODY}"))
        self.assertTrue(gate_b.confirm(f"429: {QUOTA_429_BODY}"))
        self.assertAlmostEqual(gate_a._since, first_since_a, places=6)
        self.assertAlmostEqual(gate_b._since, first_since_b, places=6)

        # Part B: Opposite race — real non-probe traffic succeeds BEFORE _finish_local_outage runs:
        # _quota_flap_since MUST remain 0.0 (not falsely armed)!
        logs_c: list[tuple[str, dict]] = []
        health_c = ModelHealth("v46test/p1-1-real-success-race", recovery_required_probes=1)
        gate_c = ServiceGate(
            "v46test/p1-1-real-success-race", 60.0, lambda k, b: logs_c.append((k, b)), health=health_c
        )
        self.assertTrue(gate_c.confirm(f"429: {QUOTA_429_BODY}"))
        oid_c = gate_c._active_outage_id
        assert oid_c is not None
        health_c.finish_probe(oid_c, "ok", "ok")
        health_c.record_success()  # Real non-probe reply succeeds before gate_c calls _finish_local_outage!
        gate_c._finish_local_outage(oid_c, recovered=True, note="ok", quota_exhausted=True)
        self.assertEqual(gate_c._quota_flap_since, 0.0)

    def test_quota_flap_window_applies_to_short_lived_real_success_and_clears_after_window(self) -> None:
        """P2-1: Transient real reply followed by quota 429 within QUOTA_FLAP_WINDOW_SECONDS counts as a flap;
        sustained traffic past QUOTA_FLAP_WINDOW_SECONDS resets cleanly to a fresh outage."""

        now = [2000.0]
        health = ModelHealth("v46test/p2-1-flap-window", recovery_required_probes=1)
        with patch("ecogym.evolution.lifecycle.time.monotonic", side_effect=lambda: now[0]):
            oid1 = health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
            now[0] += 120.0
            health.finish_probe(oid1, "ok", "ok")
            # 1 real reply succeeds immediately, then quota 429 hits 60s later (<= 300s flap window)
            now[0] += 5.0
            health.record_success()
            self.assertEqual(health.quota_flap_count, 0)
            now[0] += 60.0
            oid2 = health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
            self.assertEqual(health.quota_flap_count, 1)
            self.assertAlmostEqual(health.next_probe_at - now[0], 240.0, places=3)

            # Recover again, real traffic succeeds and stays healthy > QUOTA_FLAP_WINDOW_SECONDS
            now[0] += 240.0
            health.finish_probe(oid2, "ok", "ok")
            now[0] += 10.0
            health.record_success()
            now[0] += QUOTA_FLAP_WINDOW_SECONDS + 30.0
            health.mark_down(QUOTA_429_BODY, quota_exhausted=True)
            self.assertEqual(health.quota_flap_count, 0)
            self.assertAlmostEqual(health.next_probe_at - now[0], 120.0, places=3)


class TestRC2SlowStreamGatewayAndLocalQueueAccounting(unittest.TestCase):
    """RC-2: Segregated local queue_timeout, active-duration queue scaling, semantic SSE trickle, tracker."""

    def test_local_queue_timeout_segregated_from_failed_calls_outage_and_provider_starved(self) -> None:
        upstream_url = "http://127.0.0.1:19993"
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "q_seg.jsonl"
            health = ModelHealth("v46test/q-seg")
            gw = Gateway(
                key="k",
                token="tok",
                log_path=log_path,
                upstream=upstream_url,
                deadline=clock.now() + 1800.0,
                stall_compensation_cap=600.0,
                service_gate=health,
            ).start()
            gw.queue_wait_timeout = 0.12
            limiter = _limiter_for(gw.pool_key(urlparse(upstream_url)))
            with limiter._lock:
                prev_limit, prev_inflight = limiter.limit, limiter.inflight
                limiter.limit, limiter.inflight = 1, 1
            try:
                status, headers, body = _post_gateway(gw.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                self.assertEqual(status, 429)
                self.assertIn("retry-after", headers)
                self.assertNotIn(b"quota exhausted", body.lower())

                # Strictly segregated from upstream failed_calls / last_failure / outage!
                self.assertEqual(gw.failed, 0)
                self.assertEqual(gw.last_failure, "")
                self.assertFalse(gw.failing)
                self.assertTrue(health.is_up)
                self.assertEqual(gw.local_queue_timeouts, 1)
                self.assertGreaterEqual(gw.local_queue_timeout_seconds(), 0.1)
                self.assertGreaterEqual(gw.queued_seconds(), 0.1)
                self.assertGreaterEqual(gw.lost_seconds(), 0.1)
                self.assertEqual(gw.stalled_seconds(), 0.0)

                gdict = gw.to_dict()
                self.assertEqual(gdict["failed_calls"], 0)
                self.assertEqual(gdict["local_queue_timeouts"], 1)
                self.assertGreaterEqual(gdict["local_queue_timeout_seconds"], 0.1)

                # Even with heavy local queue timeout wait (1000s of 1800s budget) and 0 upstream stalls,
                # _provider_starved MUST NOT misattribute local queue contention as provider starvation!
                t0 = clock.now() - 1100.0
                gw.record(
                    {"status": 429, "queue_timeout": True, "queued_seconds": 1000.0, "seconds": 1000.0,
                     "error": "local upstream queue busy after 210.0s; retryable"},
                    started=t0,
                    ended=t0 + 1000.0,
                )
                self.assertEqual(gw.failed, 0)
                self.assertEqual(gw.local_queue_timeouts, 2)
                sess_q = Session(
                    status="timeout",
                    exit_code=0,
                    killed=False,
                    seconds=1800.0,
                    tokens=10_000,
                    metered_tokens=4_000,
                    llm_calls=6,
                    answered_calls=4,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="",
                    trajectory={},
                    activity={},
                    stalled_seconds=0.0,
                    queued_seconds=1000.0,
                    lost_seconds=1000.0,
                    extended_seconds=600.0,
                    hard_stall_compensated_seconds=600.0,
                )
                empty_tools = SimpleNamespace(evaluations=0, submissions=[], kept_start=None)
                self.assertIsNone(_provider_starved(sess_q, empty_tools, 1800.0, gateway=gw))
                telem = _gateway_telemetry(sess_q, gw)
                self.assertEqual(telem["local_queue_timeouts"], 2)
                self.assertGreaterEqual(telem["local_queue_timeout_seconds"], 1000.0)

                # Contrast: real upstream hard stall (1000s stalled, 4 failed_calls) STILL triggers!
                sess_up = Session(
                    status="timeout",
                    exit_code=0,
                    killed=False,
                    seconds=1800.0,
                    tokens=10_000,
                    metered_tokens=4_000,
                    llm_calls=6,
                    answered_calls=2,
                    failed_calls=4,
                    refused_calls=0,
                    final_text="",
                    trajectory={},
                    activity={},
                    stalled_seconds=1000.0,
                    queued_seconds=0.0,
                    lost_seconds=1000.0,
                    extended_seconds=0.0,
                )
                self.assertIsNotNone(_provider_starved(sess_up, empty_tools, 1800.0))
            finally:
                with limiter._lock:
                    limiter.limit, limiter.inflight = prev_limit, prev_inflight
                gw.close()
            rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(rec.get("queue_timeout"))
            self.assertFalse(_is_hard_outage_entry(rec))

    def test_effective_queue_wait_scales_boundedly_with_slow_active_call_durations(self) -> None:
        self.assertLess(STREAM_TIMEOUT, LOCAL_QUEUE_MAX_WAIT)
        self.assertLess(LOCAL_QUEUE_MAX_WAIT, CALL_TIMEOUT)
        self.assertGreater(LOCAL_QUEUE_SLOW_CALL_MAX_WAIT, LOCAL_QUEUE_MAX_WAIT)

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "scale.jsonl")
            lim = _UpstreamLimiter(max_inflight=16, min_inflight=4, rate_limit_min_inflight=2)
            try:
                # Cold limiter (0 samples) -> exact LOCAL_QUEUE_MAX_WAIT (210s)
                self.assertEqual(_effective_queue_wait_timeout(gw, limiter=lim), LOCAL_QUEUE_MAX_WAIT)

                # Fast calls (12s each) -> stays at LOCAL_QUEUE_MAX_WAIT (210s)
                for _ in range(6):
                    lim.record_call_duration(12.0)
                self.assertEqual(_effective_queue_wait_timeout(gw, limiter=lim), LOCAL_QUEUE_MAX_WAIT)

                # Sustained slow active calls (95s each) under squeezed AIMD concurrency (eff_lim=3, 8 waiters)
                lim_slow = _UpstreamLimiter(max_inflight=16, min_inflight=4, rate_limit_min_inflight=2)
                for _ in range(8):
                    lim_slow.record_call_duration(95.0)
                lim_slow.aimd_controller._current = 3
                with lim_slow._lock:
                    for i in range(8):
                        lim_slow._waiters.append(gateway_mod._WaitTicket(float(i)))
                scaled = _effective_queue_wait_timeout(gw, limiter=lim_slow)
                self.assertGreater(scaled, LOCAL_QUEUE_MAX_WAIT)
                self.assertLessEqual(scaled, LOCAL_QUEUE_SLOW_CALL_MAX_WAIT)

                # Explicit queue_wait_timeout override always wins
                gw.queue_wait_timeout = 12.5
                self.assertEqual(_effective_queue_wait_timeout(gw, limiter=lim_slow), 12.5)
            finally:
                gw.close()

    def test_sse_progress_tracker_and_live_trickle_abort_vs_live_semantic_stream(self) -> None:
        # 1) Unit check: semantic vs non-semantic SSE frames
        tr = _SseProgressTracker()
        self.assertEqual(tr.feed(b": keepalive\n\n"), 0)
        self.assertEqual(tr.semantic_events, 0)
        self.assertEqual(tr.feed(b'data: {"choices":[{"index":0,"delta":{}}]}\n\n'), 0)
        self.assertEqual(tr.semantic_events, 0)
        self.assertEqual(tr.feed(b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'), 0)
        self.assertEqual(tr.semantic_events, 0)
        # Usage-only frame is substantive bytes but zero semantic token deltas
        self.assertGreater(tr.feed(b'data: {"choices":[],"usage":{"total_tokens":10}}\n\n'), 0)
        self.assertEqual(tr.semantic_events, 0)
        # Real reasoning_content / content / tool_calls deltas count semantic progress
        self.assertGreater(
            tr.feed(b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"step 1"}}]}\n\n'), 0
        )
        self.assertEqual(tr.semantic_events, 1)
        self.assertEqual(tr.semantic_chars, 6)
        self.assertGreater(
            tr.feed(b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":"run"}}]}}]}\n\n'), 0
        )
        self.assertEqual(tr.semantic_events, 2)
        self.assertEqual(tr.semantic_chars, 9)

        # 2) Live HTTP SSE test: live semantic slow stream survives past call_timeout,
        #    while non-semantic / metadata-only slow trickle (< 16 B/s, 0 semantic deltas) aborts!
        mode = {"kind": "live_semantic"}

        class _TrickleSSEHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    if mode["kind"] == "live_semantic":
                        # Emit 8 live semantic reasoning_content chunks spanning past call_timeout=0.08s
                        for idx in range(8):
                            frame = (
                                f'data: {{"choices":[{{"index":0,"delta":'
                                f'{{"reasoning_content":"tok{idx}"}}}}]}}\n\n'
                            ).encode()
                            self.wfile.write(f"{len(frame):X}\r\n".encode() + frame + b"\r\n")
                            self.wfile.flush()
                            time.sleep(0.03)
                        done = (
                            b'data: {"choices":[{"index":0,"delta":{"content":"done"},'
                            b'"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                        )
                        self.wfile.write(f"{len(done):X}\r\n".encode() + done + b"\r\n0\r\n\r\n")
                        self.wfile.flush()
                    elif mode["kind"] == "pause_resume_258b":
                        # Reproduces live slow-stream thinking pause + 3 resumed semantic chunks (258B/60s):
                        # Use non-repeating text so _RepetitionBreaker does not trip, pause >60s, then resume!
                        text_2k = "".join(f"s{i}={i * 17 % 97};" for i in range(250)).encode()
                        burst = (
                            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"'
                            + text_2k
                            + b'"}}]}\n\n'
                        )
                        self.wfile.write(f"{len(burst):X}\r\n".encode() + burst + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.06)
                        for idx in range(3):
                            chunk = (
                                f'data: {{"choices":[{{"index":0,"delta":'
                                f'{{"reasoning_content":"r{idx}"}}}}]}}\n\n'
                            ).encode()
                            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                            self.wfile.flush()
                            time.sleep(0.02)
                        done = (
                            b'data: {"choices":[{"index":0,"delta":{"content":"ok"},'
                            b'"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                        )
                        self.wfile.write(f"{len(done):X}\r\n".encode() + done + b"\r\n0\r\n\r\n")
                        self.wfile.flush()
                    elif mode["kind"] == "zombie_semantic_drip":
                        # Zombie proxy dripping 1 tiny semantic token every >30s from start (overall < 16 B/s,
                        # < 6 semantic events in 60s): MUST STILL abort as slow trickle stream!
                        for idx in range(25):
                            frame = (
                                f'data: {{"choices":[{{"index":0,"delta":'
                                f'{{"reasoning_content":"z{idx}"}}}}]}}\n\n'
                            ).encode()
                            self.wfile.write(f"{len(frame):X}\r\n".encode() + frame + b"\r\n")
                            self.wfile.flush()
                            time.sleep(0.03)
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    else:
                        # Non-semantic / metadata-only trickle: 0 semantic deltas, tiny raw bytes
                        for idx in range(25):
                            frame = f'data: {{"choices":[],"usage":{{"t":{idx}}}}}\n\n'.encode()
                            self.wfile.write(f"{len(frame):X}\r\n".encode() + frame + b"\r\n")
                            self.wfile.flush()
                            time.sleep(0.03)
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                except OSError:
                    pass

        upstream = _QuietHTTPServer(("127.0.0.1", 0), _TrickleSSEHandler)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # Case A: Live semantic stream succeeds cleanly even when MIN_STREAM_BYTES_PER_SEC is huge!
                gw_ok = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "live_sem.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                    call_timeout=0.08,
                    stream_call_timeout=5.0,
                ).start()
                try:
                    with patch.object(gateway_mod, "MIN_STREAM_BYTES_PER_SEC", 10_000.0):
                        st, _h, body = _post_gateway(gw_ok.port, "/deepseek/chat/completions", "tok", timeout=5.0)
                    self.assertEqual(st, 200)
                    self.assertIn(b'"done"', body)
                    self.assertEqual(gw_ok.answered, 1)
                    self.assertEqual(gw_ok.failed, 0)
                finally:
                    gw_ok.close()

                # Case B: Post-pause resume with 3 small semantic chunks (~258B in last 60s) past call_timeout
                # MUST NOT falsely abort as slow trickle stream!
                mode["kind"] = "pause_resume_258b"
                gw_pause = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "pause_resume.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                    call_timeout=10.0,
                    stream_call_timeout=1200.0,
                    stream_timeout=180.0,
                    upstream_timeout=180.0,
                ).start()
                try:
                    t_pr = [1000.0]
                    real_mono = time.monotonic
                    first_read = {"t0": None}

                    def _pause_mono() -> float:
                        now_r = real_mono()
                        if first_read["t0"] is None:
                            first_read["t0"] = now_r
                        # Map 0.06s real sleep to a 70s virtual thinking pause (past 60s trickle window
                        # and past 10s call_timeout, well under 180s stream_timeout!)
                        dt = now_r - first_read["t0"]
                        if dt >= 0.05:
                            return t_pr[0] + 75.0 + (dt - 0.05) * 10.0
                        return t_pr[0] + dt * 10.0

                    with patch("ecogym.episodes.gateway.time.monotonic", side_effect=_pause_mono):
                        st_p, _hp, body_p = _post_gateway(
                            gw_pause.port, "/deepseek/chat/completions", "tok", timeout=5.0
                        )
                    self.assertEqual(st_p, 200)
                    self.assertIn(b'"ok"', body_p)
                    self.assertEqual(gw_pause.answered, 1)
                    self.assertEqual(gw_pause.failed, 0)
                finally:
                    gw_pause.close()

                # Case C: Non-semantic trickle (0 semantic events) is aborted promptly as slow trickle stream!
                mode["kind"] = "dead_trickle"
                gw_dead = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "dead_trickle.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                    call_timeout=5.0,
                    stream_call_timeout=600.0,
                    stream_timeout=180.0,
                    upstream_timeout=180.0,
                ).start()
                try:
                    t_fake = [1000.0]

                    def _fast_mono() -> float:
                        t_fake[0] += 3.0
                        return t_fake[0]

                    with (
                        patch.object(gateway_mod, "MIN_STREAM_BYTES_PER_SEC", 10_000.0),
                        patch("ecogym.episodes.gateway.time.monotonic", side_effect=_fast_mono),
                        self.assertRaises((http.client.IncompleteRead, OSError)),
                    ):
                        _post_gateway(gw_dead.port, "/deepseek/chat/completions", "tok", timeout=5.0)
                    lines = (Path(tmp) / "dead_trickle.jsonl").read_text(encoding="utf-8").splitlines()
                    self.assertTrue(lines)
                    rec = json.loads(lines[-1])
                    self.assertIn("slow trickle stream", str(rec.get("error") or ""))
                    self.assertIn("semantic_events=0", str(rec.get("error") or ""))
                finally:
                    gw_dead.close()

                # Case C2 (P2-2): OpenAI Responses string deltas count as semantic SSE progress
                tr_resp = _SseProgressTracker()
                for ev_type, txt in (
                    ("response.output_text.delta", "hello "),
                    ("response.reasoning_summary_text.delta", "thinking..."),
                    ("response.function_call_arguments.delta", '{"x":1}'),
                ):
                    line = (
                        "data: "
                        + json.dumps({"type": ev_type, "delta": txt})
                        + "\n\n"
                    ).encode("utf-8")
                    tr_resp.feed(line)
                self.assertEqual(tr_resp.semantic_events, 3)
                self.assertEqual(tr_resp.semantic_chars, len("hello ") + len("thinking...") + len('{"x":1}'))
                # Non-delta string event types must NOT count as semantic delta
                tr_resp.feed(b'data: {"type":"response.created","delta":"ignored"}\n\n')
                self.assertEqual(tr_resp.semantic_events, 3)

                # Case D: Zombie proxy dripping 1 token every ~45s from the start (<16B/s, <6 events/60s)
                # MUST STILL abort as slow trickle stream (never masked by pause-resume grace)!
                mode["kind"] = "zombie_semantic_drip"
                gw_zombie = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "zombie_trickle.jsonl",
                    upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                    call_timeout=20.0,
                    stream_call_timeout=600.0,
                    stream_timeout=180.0,
                    upstream_timeout=180.0,
                ).start()
                try:
                    t_z = [1000.0]

                    def _zombie_mono() -> float:
                        t_z[0] += 12.0
                        return t_z[0]

                    with (
                        patch("ecogym.episodes.gateway.time.monotonic", side_effect=_zombie_mono),
                        self.assertRaises((http.client.IncompleteRead, OSError)),
                    ):
                        _post_gateway(gw_zombie.port, "/deepseek/chat/completions", "tok", timeout=5.0)
                    z_lines = (Path(tmp) / "zombie_trickle.jsonl").read_text(encoding="utf-8").splitlines()
                    self.assertTrue(z_lines)
                    z_rec = json.loads(z_lines[-1])
                    self.assertIn("slow trickle stream", str(z_rec.get("error") or ""))
                finally:
                    gw_zombie.close()
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_throughput_tracker_startup_burst_resistance_and_recent_tps(self) -> None:
        # Preserve V30/V40 cap math constants untouched!
        self.assertEqual(HARD_STALL_COMPENSATION_MAX_SECONDS, 600.0)
        self.assertEqual(THROTTLE_COMPENSATION_MAX_SECONDS, 900.0)
        self.assertEqual(COMBINED_COMPENSATION_MAX_SECONDS, 1200.0)
        self.assertEqual(MIN_STREAM_BYTES_PER_SEC, 16.0)

        # 4 early cold-start burst calls at 52 tok/s + 20 steady slow calls at 21 tok/s:
        # high_water_tps must NOT freeze at 52 tok/s!
        tracker = _ThroughputTracker()
        for _ in range(4):
            tracker.observe(52.0)
        for _ in range(20):
            tracker.observe(21.0)
        self.assertLessEqual(tracker.high_water_tps or 0.0, 30.0)
        self.assertAlmostEqual(tracker.recent_tps() or 0.0, 21.0, places=1)
        self.assertIsNotNone(tracker.ewma_tps)
        self.assertLess(tracker.ewma_tps or 99.0, 28.0)

        # Full Gateway surfaces both baseline_stream_tps and recent_stream_tps cleanly
        pool = ("https", f"v46-recency-{id(self)}.local", 443, "")
        model = "v46-slow-stream-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 100.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "rec.jsonl", model_ref=model)
            try:
                for i in range(12):
                    gw.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "ok"}},
                            "usage": {"completion_tokens": 2100},
                            "seconds": 100.0,
                        },
                        started=t0 + i,
                        ended=t0 + i + 0.1,
                        pool_key=pool,
                    )
                gdict = gw.to_dict()
                self.assertAlmostEqual(gdict["baseline_stream_tps"], 21.0, places=1)
                self.assertAlmostEqual(gdict["recent_stream_tps"], 21.0, places=1)
            finally:
                gw.close()


class TestRC3MidSessionCrashStderrTailDiagnostics(unittest.TestCase):
    """RC-3: Bounded scrubbed stderr_tail on Session and runner episode_finished."""

    def test_scrub_stderr_redacts_paths_uuids_addresses_and_secrets_and_bounds_tail(self) -> None:
        root = Path("/tmp/ecogym-ep-root-xyz")
        traj = Path("/tmp/ecogym-ep-traj-xyz")
        raw = (
            "Noise prefix " + ("x" * 2000) + "\n"
            f"Traceback in {root}/work/script.py (log {traj}/out.log) at 0x7ffeed123456\n"
            "Request 12345678-1234-5678-1234-567812345678 failed: Authorization: Bearer secretTok987654321\n"
            "api_key=sk-live1234567890abcdef session=custom-gw-token-999\n"
            "FATAL: uncaught runtime error in sandbox\n"
        )
        scrubbed = _scrub_stderr(
            raw,
            root=root,
            trajectory=traj,
            redact_tokens=("custom-gw-token-999",),
        )
        self.assertLessEqual(len(scrubbed), STDERR_TAIL_LIMIT)
        self.assertIn("<episode>/work/script.py", scrubbed)
        self.assertIn("<trajectory>/out.log", scrubbed)
        self.assertIn("0x…", scrubbed)
        self.assertIn("<id>", scrubbed)
        self.assertIn("FATAL: uncaught runtime error in sandbox", scrubbed)
        self.assertNotIn("secretTok987654321", scrubbed)
        self.assertNotIn("sk-live1234567890abcdef", scrubbed)
        self.assertNotIn("custom-gw-token-999", scrubbed)
        self.assertNotIn(str(root), scrubbed)
        self.assertNotIn("12345678-1234-5678-1234-567812345678", scrubbed)

    def test_run_agent_captures_scrubbed_stderr_tail_on_mid_session_crash_and_clears_on_clean_finish(self) -> None:
        class _OkChatHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                body = json.dumps({
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a) -> None:
                pass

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
                fake_dsh = fake_bin / "dsh"
                fake_dsh.write_text(
                    f"#!{sys.executable}\n"
                    "import json, os, sys, urllib.request\n"
                    "if '--version' in sys.argv:\n"
                    "    print('dsh-fake 0.1')\n"
                    "    sys.exit(0)\n"
                    "mode = os.environ.get('TEST_FAKE_DSH_MODE', 'crash_mid')\n"
                    "if mode != 'crash_startup':\n"
                    "    payload = json.dumps(\n"
                    "        {'model': 'deepseek-v4-pro', 'messages': [{'role': 'user', 'content': 'hi'}]}\n"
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
                    "if mode == 'clean':\n"
                    "    sys.stderr.write('harmless debug stderr\\n')\n"
                    "    print('all done')\n"
                    "    sys.exit(0)\n"
                    "sys.stderr.write(\n"
                    "    f'Error at {os.getcwd()}/bad.py uuid 11111111-2222-3333-4444-555555555555 '\n"
                    "    f'token={os.environ.get(\"DEEPSEEK_API_KEY\", \"\")} sk-leaked9999999999\\n'\n"
                    "    'FATAL: simulated dsh mid-session crash\\n'\n"
                    ")\n"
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

                def _run_case(mode_name: str, sub: str) -> Session:
                    root = base / f"root_{sub}"
                    traj = base / f"traj_{sub}"
                    gw = Gateway(
                        key="real-upstream-key",
                        token=f"gw-secret-token-{sub}-12345",
                        log_path=traj / "llm_calls.jsonl",
                        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
                        chat="/deepseek",
                        deadline=clock.now() + 60.0,
                    )

                    def _env_with_mode(*args, **kwargs):
                        env = orig_env(*args, **kwargs)
                        env["TEST_FAKE_DSH_MODE"] = mode_name
                        return env

                    orig_env = agent_mod.session_env

                    def _passthrough_confine(_r, _p, _rt, _sb, argv, logs=()):
                        return argv

                    with (
                        patch.object(agent_mod, "confine_agent", side_effect=_passthrough_confine),
                        patch.object(agent_mod, "agent_profile", return_value="unsandboxed-test"),
                        patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
                        patch.object(agent_mod, "session_env", side_effect=_env_with_mode),
                    ):
                        return run_agent(
                            root=root,
                            prompt="go",
                            agent=AgentSpec(model="deepseek-official/deepseek-v4-pro", web_search=False),
                            tools=[],
                            gateway=gw,
                            deadline=clock.now() + 60.0,
                            trajectory=traj,
                            runtime=runtime,
                        )

                # 1) Mid-session crash (answered=1, exit_code=1) -> status="crashed" + scrubbed stderr_tail!
                sess_crash = _run_case("crash_mid", "mid")
                self.assertEqual(sess_crash.status, "crashed")
                self.assertEqual(sess_crash.exit_code, 1)
                self.assertEqual(sess_crash.answered_calls, 1)
                self.assertIn("FATAL: simulated dsh mid-session crash", sess_crash.stderr_tail)
                self.assertIn("<episode>/work/bad.py", sess_crash.stderr_tail)
                self.assertIn("<id>", sess_crash.stderr_tail)
                self.assertNotIn("gw-secret-token-mid-12345", sess_crash.stderr_tail)
                self.assertNotIn("sk-leaked9999999999", sess_crash.stderr_tail)
                self.assertLessEqual(len(sess_crash.stderr_tail), STDERR_TAIL_LIMIT)
                self.assertEqual(sess_crash.to_dict()["stderr_tail"], sess_crash.stderr_tail)

                # 2) Clean finish (exit_code=0) -> stderr_tail stays empty ""!
                sess_ok = _run_case("clean", "ok")
                self.assertEqual(sess_ok.status, "finished")
                self.assertEqual(sess_ok.exit_code, 0)
                self.assertEqual(sess_ok.stderr_tail, "")

                # 3) Startup crash before first model call -> AgentCrashed carries scrubbed stderr_tail!
                with self.assertRaises(AgentCrashed) as ctx:
                    _run_case("crash_startup", "start")
                self.assertEqual(ctx.exception.session.status, "error")
                self.assertIn("FATAL: simulated dsh mid-session crash", ctx.exception.session.stderr_tail)
                self.assertNotIn("sk-leaked9999999999", ctx.exception.session.stderr_tail)
                self.assertNotIn("sk-leaked9999999999", str(ctx.exception))
        finally:
            upstream.shutdown()
            upstream.server_close()

    def test_run_episode_emits_stderr_tail_in_episode_finished_for_crash_and_agent_crashed(self) -> None:
        task = synthetic_task(id="syn.rc3@1", dataset="d_rc3")
        bench = synthetic_bench(task=task, frame=synthetic_frame(days=60, seed=7))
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

            class _FakeGW:
                port = 1
                tokens = 100
                metered = 50
                calls = 1
                answered = 1
                failed = 0
                refused = 0
                unsettled = 0
                token = "tok-ep"
                tool_loop_aborted = False
                tool_loop_reason = ""
                stall_aborted = False
                stall_abort_reason = ""
                deadline = clock.now() + 600.0
                stream_call_timeout = 1200.0
                grace_seconds = 0.0
                stall_compensation_cap = 0.0

                def to_dict(self) -> dict:
                    return {}

                def usage(self) -> dict:
                    return {"tokens_used": self.metered, "tokens_left": 1000, "tokens_total": self.tokens,
                            "llm_calls": self.calls}

                def close(self) -> int:
                    return 0

                def set_eval_progress_callback(self, *_a, **_kw) -> None:
                    pass

            # 1) Mid-session crash path (Session status="crashed", exit_code=1)
            crash_sess = Session(
                status="crashed",
                exit_code=1,
                killed=False,
                seconds=42.0,
                tokens=100,
                metered_tokens=50,
                llm_calls=1,
                answered_calls=1,
                failed_calls=0,
                refused_calls=0,
                final_text="",
                trajectory={"dir": str(root / "t1"), "files": {"workspace.tar.gz": "ok"}},
                activity={},
                termination_reason="crashed",
                stderr_tail="FATAL: unhandled rejection in agent runtime",
            )
            def _make_fake_run_agent(ret_or_exc):
                def _fake_ra(*_a, **kw):
                    on_start = kw.get("on_start")
                    if callable(on_start):
                        on_start({"dsh": "dsh-fake 0.1", "profile": "test"})
                    if isinstance(ret_or_exc, BaseException):
                        raise ret_or_exc
                    return ret_or_exc

                return _fake_ra

            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(root), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(runner_mod, "discover_runtime", return_value=runtime),
                patch.object(runner_mod, "starting_program", return_value=None),
                patch.object(runner_mod, "make_gateway", return_value=_FakeGW()),
                patch.object(runner_mod, "run_agent", side_effect=_make_fake_run_agent(crash_sess)),
                patch.object(runner_mod, "judge_steady") as mock_judge,
            ):
                from ecogym.episodes.workspace import SCORED_STAGE

                ev0 = runner_mod.missing(bench.stage(SCORED_STAGE))
                rep0 = runner_mod.report_of(bench, ev0, None)
                mock_judge.return_value = (rep0, ev0)
                res = run_episode(
                    EpisodeConfig(task=task.id, harness="seed", minutes=5.0, model="deepseek-v4-pro"),
                    lp,
                    bench=bench,
                )
            self.assertEqual(res["status"], "crashed")
            self.assertEqual(res["stderr_tail"], "FATAL: unhandled rejection in agent runtime")
            with Ledger(lp) as db:
                fins = db.events(res["episode"], "episode_finished")
            self.assertEqual(len(fins), 1)
            self.assertEqual(fins[0].body["stderr_tail"], "FATAL: unhandled rejection in agent runtime")
            self.assertEqual(fins[0].body["stats"]["stderr_tail"], "FATAL: unhandled rejection in agent runtime")

            # 2) AgentCrashed exception path (exit_code=1 before first model call)
            err_sess = Session(
                status="error",
                exit_code=1,
                killed=False,
                seconds=1.5,
                tokens=0,
                metered_tokens=0,
                llm_calls=0,
                answered_calls=0,
                failed_calls=0,
                refused_calls=0,
                final_text="",
                trajectory={"dir": str(root / "t2"), "files": {}},
                activity={},
                termination_reason="agent_crashed",
                stderr_tail="node: symbol lookup error at startup",
            )
            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(root), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(runner_mod, "discover_runtime", return_value=runtime),
                patch.object(runner_mod, "starting_program", return_value=None),
                patch.object(runner_mod, "make_gateway", return_value=_FakeGW()),
                patch.object(
                    runner_mod,
                    "run_agent",
                    side_effect=_make_fake_run_agent(AgentCrashed("startup fail", err_sess)),
                ),
                self.assertRaises(AgentCrashed) as exc_ctx,
            ):
                run_episode(
                    EpisodeConfig(task=task.id, harness="seed", minutes=5.0, model="deepseek-v4-pro"),
                    lp,
                    bench=bench,
                )
            ep_id2 = getattr(exc_ctx.exception, "episode", None)
            self.assertIsNotNone(ep_id2)
            with Ledger(lp) as db:
                fins2 = db.events(ep_id2, "episode_finished")
            self.assertEqual(len(fins2), 1)
            self.assertEqual(fins2[0].body["status"], "error")
            self.assertEqual(fins2[0].body["stderr_tail"], "node: symbol lookup error at startup")
            self.assertEqual(fins2[0].body["stats"]["stderr_tail"], "node: symbol lookup error at startup")

            # 3) Local queue contention (local_queue_timeout_seconds) does NOT leak into provider_starved
            class _LocalQueueGW(_FakeGW):
                local_queue_timeouts = 4

                def local_queue_timeout_seconds(self) -> float:
                    return 220.0

                def to_dict(self) -> dict:
                    return {"local_queue_timeouts": 4, "local_queue_timeout_seconds": 220.0}

            lq_sess = Session(
                status="timeout",
                exit_code=0,
                killed=False,
                seconds=300.0,
                tokens=5000,
                metered_tokens=2000,
                llm_calls=6,
                answered_calls=2,
                failed_calls=0,
                refused_calls=0,
                final_text="",
                trajectory={"dir": str(root / "t3"), "files": {"workspace.tar.gz": "ok"}},
                activity={},
                stalled_seconds=0.0,
                queued_seconds=220.0,
                lost_seconds=220.0,
                extended_seconds=0.0,
                termination_reason="wall_timeout",
            )
            with (
                patch.dict(os.environ, {"ECOGYM_HOME": str(root), "ECOGYM_SCRATCH": str(root / "scratch")}),
                patch.object(runner_mod, "discover_runtime", return_value=runtime),
                patch.object(runner_mod, "starting_program", return_value=None),
                patch.object(runner_mod, "make_gateway", return_value=_LocalQueueGW()),
                patch.object(runner_mod, "run_agent", side_effect=_make_fake_run_agent(lq_sess)),
                patch.object(runner_mod, "judge_steady") as mock_judge3,
            ):
                ev3 = runner_mod.missing(bench.stage(SCORED_STAGE))
                rep3 = runner_mod.report_of(bench, ev3, None)
                mock_judge3.return_value = (rep3, ev3)
                res3 = run_episode(
                    EpisodeConfig(task=task.id, harness="seed", minutes=5.0, model="deepseek-v4-pro"),
                    lp,
                    bench=bench,
                )
            self.assertEqual(res3["status"], "timeout")
            self.assertFalse(res3["provider_starved"])
            self.assertEqual(res3["local_queue_timeouts"], 4)
            self.assertAlmostEqual(res3["local_queue_timeout_seconds"], 220.0, places=1)
            self.assertFalse(res3["stats"]["provider_starved"])
            self.assertEqual(res3["stats"]["local_queue_timeouts"], 4)


if __name__ == "__main__":
    unittest.main()
