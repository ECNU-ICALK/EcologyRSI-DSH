"""Deterministic regression tests for forensic audit fixes (P0-1..P0-4, P1-1..P1-3)."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import random
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse

import ecogym.episodes.gateway as gateway_mod
from ecogym.episodes.agent import AgentSpec, Cancelled, Session, run_agent
from ecogym.episodes.gateway import (
    STALL_COMPENSATION_MAX_SECONDS,
    STALL_COMPENSATION_SHARE,
    UPSTREAM_MAX_INFLIGHT,
    Gateway,
    GatewayTimeouts,
    _limiter_for,
    _parse_retry_after,
    _UpstreamLimiter,
)
from ecogym.episodes.judge import Limits
from ecogym.episodes.runner import _follow_up, _provider_starved
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import WALK_FORWARD_SELECTION, instruction_warnings
from ecogym.evolution.discovery import discover_methods, include_discovery
from ecogym.evolution.evolver import EvolverSettings, EvolverTools, brief, copy_tree, evolver_follow_up
from ecogym.evolution.loop import (
    EPISODE_STAGGER_MAX_SECONDS,
    EPISODE_STAGGER_SECONDS,
    Evolution,
    EvolveConfig,
    Snapshot,
)
from ecogym.evolution.relay import select_finalists
from ecogym.harness import seed
from ecogym.kernel import clock

from .helpers import synthetic_bench, synthetic_frame


def _post_gateway(port: int, path: str, token: str, body: dict | None = None, *, timeout: float = 10.0
                  ) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(body or {"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}]})
        conn.request(
            "POST", path, body=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        data = resp.read()
        return resp.status, headers, data
    finally:
        conn.close()


class P01QueueDeadlineRefusalTests(unittest.TestCase):
    def test_refusal_deadline_vs_token_budget_and_forbidden_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Past deadline -> refused += 1 AND deadline_refused = True
            gw_dl = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "dl.jsonl",
                upstream="http://127.0.0.1:9", deadline=clock.now() - 10.0,
            ).start()
            try:
                status, _, body = _post_gateway(gw_dl.port, "/deepseek/v1/chat/completions", "tok")
                self.assertEqual(status, 429)
                self.assertIn(b"session quota exhausted", body)
                self.assertEqual(gw_dl.refused, 1)
                self.assertTrue(gw_dl.deadline_refused)
            finally:
                gw_dl.close()

            # 2) Token budget spent BEFORE deadline -> refused += 1, deadline_refused stays False
            gw_tok = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "tok.jsonl",
                upstream="http://127.0.0.1:9", token_budget=10, deadline=clock.now() + 600.0,
            ).start()
            try:
                gw_tok.metered = 10
                status, _, body = _post_gateway(gw_tok.port, "/deepseek/v1/chat/completions", "tok")
                self.assertEqual(status, 429)
                self.assertIn(b"token budget", body)
                self.assertEqual(gw_tok.refused, 1)
                self.assertFalse(gw_tok.deadline_refused)
            finally:
                gw_tok.close()

            # 3) Forbidden route (403) -> refused += 1, deadline_refused stays False
            gw_403 = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "403.jsonl",
                upstream="http://127.0.0.1:9", deadline=clock.now() + 600.0, chat="/deepseek",
            ).start()
            try:
                status, _, _ = _post_gateway(gw_403.port, "/deepseek/v1/models", "tok")
                self.assertEqual(status, 403)
                self.assertEqual(gw_403.refused, 1)
                self.assertFalse(gw_403.deadline_refused)
            finally:
                gw_403.close()

    def test_queue_deadline_cutoff_sets_refused_and_deadline_refused_despite_retroactive_compensation(self):
        """Reproduces live Wave-1 bug: a call cut off in the limiter queue at deadline logs aborted_in_queue
        (which extends effective_deadline via _stalled_spans); deadline_refused must still mark timeout."""

        upstream_url = "http://127.0.0.1:19991"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now()
            gw = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "q.jsonl",
                upstream=upstream_url, deadline=t0 + 0.15, stall_compensation_cap=600.0,
            ).start()
            limiter = _limiter_for(gw.pool_key(urlparse(upstream_url)))
            with limiter._cond:
                prev_limit, prev_inflight = limiter.limit, limiter.inflight
                limiter.limit, limiter.inflight = 1, 1  # block the queue
            try:
                status, _, body = _post_gateway(gw.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                ended = clock.now()
                self.assertEqual(status, 429)
                self.assertIn(b"session quota exhausted", body)
                self.assertEqual(gw.refused, 1)
                self.assertTrue(gw.deadline_refused)
                # Verify the exact failure mode: aborted_in_queue added to _stalled_spans so effective_deadline
                # jumped forward; deadline_refused ensures agent.py still classifies timed_out = True!
                final_deadline = gw.effective_deadline(ended)
                assert final_deadline is not None
                timed_out = False or bool(getattr(gw, "deadline_refused", False)) or (
                    gw.refused > 0 and ended >= final_deadline
                )
                self.assertTrue(timed_out)
            finally:
                with limiter._cond:
                    limiter.limit, limiter.inflight = prev_limit, prev_inflight
                gw.close()

    def test_closed_gateway_ident_none_does_not_double_increment_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Closed BEFORE deadline: refused == 1 (not 2), deadline_refused == False
            gw1 = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "c1.jsonl",
                upstream="http://127.0.0.1:9", deadline=clock.now() + 600.0,
            ).start()
            try:
                gw1._closed = True
                status, _, _ = _post_gateway(gw1.port, "/deepseek/v1/chat/completions", "tok")
                self.assertEqual(status, 429)
                self.assertEqual(gw1.refused, 1)
                self.assertFalse(gw1.deadline_refused)
            finally:
                gw1.close()

            # Closed AFTER deadline (race after refusal() check): refused == 1, deadline_refused == True
            gw2 = Gateway(
                key="k", token="tok", log_path=Path(tmp) / "c2.jsonl",
                upstream="http://127.0.0.1:9", deadline=clock.now() - 5.0,
            ).start()
            try:
                gw2._closed = True
                with patch.object(gw2, "refusal", return_value=None):
                    status, _, _ = _post_gateway(gw2.port, "/deepseek/v1/chat/completions", "tok")
                self.assertEqual(status, 429)
                self.assertEqual(gw2.refused, 1)
                self.assertTrue(gw2.deadline_refused)
            finally:
                gw2.close()

    def test_run_agent_classifies_deadline_refused_as_timeout_and_populates_queue_and_lost_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep"
            traj = Path(tmp) / "traj"
            fake_dsh = Path(tmp) / "fake_dsh"
            fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_dsh.chmod(0o755)
            fake_node = Path(tmp) / "node"
            (fake_node / "bin").mkdir(parents=True)
            rt = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=fake_node,
                dsh=fake_dsh,
            )
            now = clock.now()
            # Gateway had an answered call with 200s queue wait (so effective_deadline is far past now!),
            # AND deadline_refused=True (from a queue cutoff before retroactive compensation).
            gw = Gateway(
                key="k", token="tok", log_path=traj / "llm_calls.jsonl",
                upstream="http://127.0.0.1:9", deadline=now + 60.0, stall_compensation_cap=600.0,
            )
            traj.mkdir(parents=True, exist_ok=True)
            gw.record(
                {"status": 200, "queued_seconds": 200.0, "reply": {"message": {"content": "ok"}}},
                started=now - 210.0, ended=now - 5.0,
            )
            gw._calls_started = 1
            gw.refused = 1
            gw.deadline_refused = True
            with (
                patch("ecogym.episodes.agent.confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                patch("ecogym.episodes.agent.agent_profile", return_value="profile"),
                patch("ecogym.episodes.agent.store", return_value={"files": {}, "summary": {}}),
            ):
                sess = run_agent(
                    root=root, prompt="hi", agent=AgentSpec(model="deepseek-v4-flash"), tools=[],
                    gateway=gw, deadline=now + 60.0, trajectory=traj, runtime=rt,
                )
            self.assertEqual(sess.status, "timeout")
            self.assertAlmostEqual(sess.queued_seconds, 200.0, places=1)
            self.assertAlmostEqual(sess.lost_seconds, 200.0, places=1)
            self.assertAlmostEqual(sess.extended_seconds, 200.0, places=1)

    def test_run_agent_does_not_launch_zombie_continuation_after_deadline_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ep"
            traj = Path(tmp) / "traj"
            traj.mkdir(parents=True)
            fake_dsh = Path(tmp) / "fake_dsh"
            fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_dsh.chmod(0o755)
            fake_node = Path(tmp) / "node"
            (fake_node / "bin").mkdir(parents=True)
            rt = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=fake_node,
                dsh=fake_dsh,
            )
            now = clock.now()
            gw = Gateway(
                key="k", token="tok", log_path=traj / "llm_calls.jsonl",
                upstream="http://127.0.0.1:9", deadline=now - 1.0, stall_compensation_cap=600.0,
            )
            gw.record({"status": 200, "reply": {"message": {"content": "ok"}}}, started=now - 500.0, ended=now - 490.0)
            # Retroactive _stalled_spans pushes effective_deadline 400s past now (> 25% of 1200s)
            gw.record(
                {"status": 429, "queued_seconds": 401.0, "aborted_in_queue": True},
                started=now - 401.0, ended=now,
            )
            gw._calls_started = 2
            gw.refused = 1
            gw.deadline_refused = True
            tools = SimpleNamespace(
                evaluations=0, fresh_evaluations=0, submissions=[], selection_policy="walk_forward/1",
                best_local=lambda: None, final=lambda: None, scored_text=lambda: "模板",
            )
            fu = _follow_up(tools, deadline=now - 1.0, minutes=20.0, deadline_fn=gw.effective_deadline)
            with (
                patch("ecogym.episodes.agent.confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                patch("ecogym.episodes.agent.agent_profile", return_value="profile"),
                patch("ecogym.episodes.agent.store", return_value={"files": {}, "summary": {}}),
            ):
                sess = run_agent(
                    root=root, prompt="hi", agent=AgentSpec(model="deepseek-v4-flash"), tools=[],
                    gateway=gw, deadline=now - 1.0, trajectory=traj, runtime=rt, follow_up=fu,
                )
            self.assertEqual(sess.continuations, 0)
            self.assertEqual(sess.status, "timeout")


class P02QueueAccountingAndCompensationTests(unittest.TestCase):
    def test_queued_seconds_lost_seconds_and_stalled_seconds_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 50_000.0
            gw = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "llm.jsonl",
                deadline=t0 + 1200.0, stall_compensation_cap=600.0,
            )
            try:
                # Heavy queue wait on answered calls (1398s total) with 0 provider failures
                gw.record(
                    {"status": 200, "queued_seconds": 700.0, "reply": {"message": {"content": "a"}}},
                    started=t0, ended=t0 + 710.0,
                )
                gw.record(
                    {"status": 200, "queued_seconds": 698.0, "reply": {"message": {"content": "b"}}},
                    started=t0 + 800.0, ended=t0 + 1510.0,
                )
                self.assertEqual(gw.stalled_seconds(until=t0 + 1600.0), 0.0)
                self.assertAlmostEqual(gw.queued_seconds(until=t0 + 1600.0), 1398.0, places=2)
                self.assertAlmostEqual(gw.lost_seconds(until=t0 + 1600.0), 1398.0, places=2)
                self.assertAlmostEqual(
                    gw.compensated_seconds(until=t0 + 1600.0, include_ongoing=False), 600.0, places=2
                )
            finally:
                gw.close()

            # Overlapping spans (queued + failure + aborted_in_queue) merge cleanly without double counting
            gw2 = Gateway(
                key=None, token="tok", log_path=Path(tmp) / "llm2.jsonl",
                deadline=t0 + 1000.0, stall_compensation_cap=900.0,
            )
            try:
                gw2.record(
                    {"status": 200, "queued_seconds": 300.0, "reply": {"message": {"content": "ok"}}},
                    started=t0, ended=t0 + 310.0,
                )
                gw2.record({"status": 502, "error": "bad gateway"}, started=t0 + 200.0, ended=t0 + 350.0)
                gw2.record(
                    {"status": 200, "queued_seconds": 0.0, "reply": {"message": {"content": "ok2"}}},
                    started=t0 + 500.0, ended=t0 + 510.0,
                )
                gw2.record(
                    {"status": 429, "queued_seconds": 150.0, "aborted_in_queue": True},
                    started=t0 + 450.0, ended=t0 + 600.0,
                )
                # stalled_seconds = [200, 500] U [450, 600] = 400s
                self.assertAlmostEqual(gw2.stalled_seconds(until=t0 + 700.0), 400.0, places=2)
                # queued_seconds = [0, 300] = 300s
                self.assertAlmostEqual(gw2.queued_seconds(until=t0 + 700.0), 300.0, places=2)
                # lost_seconds = [0, 300] U [200, 500] U [450, 600] = [0, 600] = 600s
                self.assertAlmostEqual(gw2.lost_seconds(until=t0 + 700.0), 600.0, places=2)
                # Teardown-cutoff aborted_in_queue [450, 600] is NOT compensated (P1 #12):
                # compensated_seconds = [0, 300] U [200, 500] = 500s.
                self.assertAlmostEqual(
                    gw2.compensated_seconds(until=t0 + 700.0, include_ongoing=False), 500.0, places=2
                )
            finally:
                gw2.close()

    def test_provider_starved_catches_heavy_queue_starvation(self):
        tools_with_eval = SimpleNamespace(evaluations=2, submissions=[{"n": 1}])
        tools_empty = SimpleNamespace(evaluations=0, submissions=[])

        # Exact Wave-1 bug: 0s provider fails, 1398s queued, 600s compensated -> 798s uncompensated (> 50% of 1200s)
        s_queue_starved = Session(
            status="finished", exit_code=0, killed=False, seconds=1800.0,
            tokens=1000, metered_tokens=500, llm_calls=10, answered_calls=10, failed_calls=0, refused_calls=0,
            final_text="", trajectory={}, activity={},
            stalled_seconds=0.0, queued_seconds=1398.0, lost_seconds=1398.0, extended_seconds=600.0,
        )
        diag = _provider_starved(s_queue_starved, tools_with_eval, 1200.0)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertIn("queueing", diag)
        self.assertIn("1398", diag)

        # Zero-progress timeout with 800s queued - 600s compensated = 200s uncompensated (>= 15% of 1200s)
        s_zero_q = Session(
            status="timeout", exit_code=0, killed=False, seconds=1800.0,
            tokens=1000, metered_tokens=500, llm_calls=5, answered_calls=5, failed_calls=0, refused_calls=1,
            final_text="", trajectory={}, activity={},
            stalled_seconds=0.0, queued_seconds=800.0, lost_seconds=800.0, extended_seconds=600.0,
        )
        diag_z = _provider_starved(s_zero_q, tools_empty, 1200.0)
        self.assertIsNotNone(diag_z)
        assert diag_z is not None
        self.assertIn("queueing", diag_z)

        # Fully compensated queueing (lost == extended) is NOT starved
        s_ok = Session(
            status="finished", exit_code=0, killed=False, seconds=1500.0,
            tokens=1000, metered_tokens=500, llm_calls=10, answered_calls=10, failed_calls=0, refused_calls=0,
            final_text="", trajectory={}, activity={},
            stalled_seconds=0.0, queued_seconds=500.0, lost_seconds=500.0, extended_seconds=500.0,
        )
        self.assertIsNone(_provider_starved(s_ok, tools_empty, 1200.0))

    def test_default_calibration_and_include_discovery_preserves_queue_and_lost_seconds(self):
        self.assertEqual(STALL_COMPENSATION_SHARE, 0.5)
        self.assertEqual(STALL_COMPENSATION_MAX_SECONDS, 900.0)
        self.assertEqual(GatewayTimeouts().stall_compensation_seconds, 900.0)
        if not os.environ.get("ECOGYM_UPSTREAM_MAX_INFLIGHT"):
            self.assertEqual(UPSTREAM_MAX_INFLIGHT, 16)

        builder = Session(
            status="finished", exit_code=0, killed=False, seconds=100.0,
            tokens=100, metered_tokens=50, llm_calls=2, answered_calls=2, failed_calls=0, refused_calls=0,
            final_text="", trajectory={}, activity={},
            stalled_seconds=10.0, queued_seconds=25.5, lost_seconds=35.5, extended_seconds=30.0,
        )
        disc = Session(
            status="finished", exit_code=0, killed=False, seconds=40.0,
            tokens=50, metered_tokens=20, llm_calls=1, answered_calls=1, failed_calls=0, refused_calls=0,
            final_text="", trajectory={}, activity={},
            stalled_seconds=5.0, queued_seconds=12.5, lost_seconds=17.5, extended_seconds=15.0,
        )
        include_discovery(builder, disc)
        self.assertAlmostEqual(builder.queued_seconds, 38.0, places=2)
        self.assertAlmostEqual(builder.lost_seconds, 53.0, places=2)
        self.assertAlmostEqual(builder.extended_seconds, 45.0, places=2)


class P03LimiterPacingRecoveryQueueAndKeepaliveTests(unittest.TestCase):
    def test_fifo_fair_queue_order_and_middle_abort(self):
        lim = _UpstreamLimiter(max_inflight=1, min_inflight=1)
        self.assertTrue(lim.acquire(lambda: False))
        order: list[int] = []
        entered = [threading.Event() for _ in range(5)]
        abort_idx2 = threading.Event()

        def worker(idx: int) -> None:
            entered[idx].set()
            aborted_fn = abort_idx2.is_set if idx == 2 else (lambda: False)
            if lim.acquire(aborted_fn):
                order.append(idx)
                time.sleep(0.01)
                lim.release(ok=True)

        threads: list[threading.Thread] = []
        for i in range(5):
            t = threading.Thread(target=worker, args=(i,))
            t.start()
            threads.append(t)
            entered[i].wait(timeout=1.0)
            time.sleep(0.015)  # ensure deterministic FIFO enqueue order

        # Abort waiter #2 while queued; waiters 0, 1, 3, 4 must still proceed in strict FIFO order
        abort_idx2.set()
        time.sleep(0.02)
        lim.release(ok=True)
        for t in threads:
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(order, [0, 1, 3, 4])
        self.assertEqual(lim.inflight, 0)

    def test_parse_retry_after_and_shared_429_pacing_gate(self):
        self.assertAlmostEqual(_parse_retry_after("3") or 0.0, 3.0)
        self.assertAlmostEqual(_parse_retry_after("1.5") or 0.0, 1.5)
        self.assertAlmostEqual(_parse_retry_after("-2") or 0.0, 0.0)
        self.assertIsNone(_parse_retry_after(""))
        self.assertIsNone(_parse_retry_after("NaN"))
        self.assertIsNone(_parse_retry_after("not-a-date"))
        # RFC 7231 HTTP-date 10 seconds in the future
        self.assertAlmostEqual(
            _parse_retry_after("Fri, 04 Dec 2026 16:00:10 GMT", now_unix=1796399999.0 + 1.0) or 0.0,
            10.0,
            delta=2.0,
        )

        # Shared pacing gate delays concurrent dispatch until next_dispatch_at
        now = [100.0]
        lim = _UpstreamLimiter(max_inflight=4, min_inflight=2, clock_fn=lambda: now[0])
        self.assertTrue(lim.acquire(lambda: False))
        lim.release(ok=False, now=100.0, retry_after=2.5)
        self.assertAlmostEqual(lim.next_dispatch_at, 102.5, places=3)

        # Acquire with max_wait=0.5 while clock is still at 100.0 times out cleanly instead of bypassing pacing
        def advance_only_a_little():
            time.sleep(0.02)
            now[0] = 100.6

        t_short = threading.Thread(target=advance_only_a_little)
        t_short.start()
        self.assertEqual(lim.acquire_status(lambda: False, max_wait=0.5), "timeout")
        t_short.join(timeout=2.0)

        # Advancing clock past next_dispatch_at unblocks acquisition immediately
        now[0] = 102.6
        self.assertEqual(lim.acquire_status(lambda: False, max_wait=0.5), "acquired")
        lim.release(ok=True, now=103.0)

        # Real loopback HTTP 429 with Retry-After: 1 advances limiter.next_dispatch_at by [1.0, 1.5]
        class RateLimited(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = b'{"error":{"message":"rpm limit"}}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RateLimited)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "429.jsonl", upstream=url).start()
            try:
                limiter = _limiter_for(gw.pool_key(urlparse(url)))
                before = time.monotonic()
                status, _, _ = _post_gateway(gw.port, "/deepseek/v1/chat/completions", "tok")
                self.assertEqual(status, 429)
                delta = limiter.next_dispatch_at - before
                self.assertGreaterEqual(delta, 0.9)
                self.assertLessEqual(delta, 2.0)
            finally:
                gw.close()

    def test_recovery_breaks_12min_deadlock_via_consecutive_ok_and_10pct_rate(self):
        # 1) Back off 16 -> 8 on 20-call window with 4 failures (20% fail rate)
        lim = _UpstreamLimiter(
            max_inflight=16, min_inflight=4, window=20, backoff_rate=0.15,
            backoff_cooldown=10.0, recover_cooldown=15.0,
        )
        t = 100.0
        for ok in [True] * 16 + [False] * 4:
            self.assertTrue(lim.acquire(lambda: False))
            lim.release(ok=ok, now=t)
            t += 1.0
        self.assertEqual(lim.limit, 8)
        backoff_at = lim._last_adjust

        # 2) Previously: even 16 consecutive ok could not recover while 4->1 fails lingered (rate=1/20=0.05 not < 0.05).
        #    Now: 6 consecutive ok after recover_cooldown immediately bumps limit 8 -> 9!
        t = backoff_at + 20.0
        for _ in range(5):
            self.assertTrue(lim.acquire(lambda: False))
            lim.release(ok=True, now=t)
            t += 1.0
        self.assertEqual(lim.limit, 8)  # 5 ok not yet 6 (and window still has 4/20 = 20% fails)
        self.assertTrue(lim.acquire(lambda: False))
        lim.release(ok=True, now=t)
        self.assertEqual(lim.limit, 9)  # 6th consecutive ok recovers!

        # 3) Also verify <= 10% failure rate (2 fails in 20 = 0.10) recovers after cooldown even with < 6 consecutive ok
        lim2 = _UpstreamLimiter(
            max_inflight=16, min_inflight=4, window=20, backoff_rate=0.15,
            backoff_cooldown=0.0, recover_cooldown=15.0,
        )
        lim2.limit = 6
        lim2._last_adjust = 100.0
        # 18 ok + 2 fails (rate = 2/20 = 0.10), ending on 2 ok (< 6 consecutive)
        for ok in [True] * 16 + [False, False, True, True]:
            self.assertTrue(lim2.acquire(lambda: False))
            lim2.release(ok=ok, now=105.0)  # inside cooldown
        self.assertEqual(lim2.limit, 6)
        self.assertTrue(lim2.acquire(lambda: False))
        lim2.release(ok=True, now=125.0)  # past cooldown, rate = 2/20 = 0.10 <= 0.10
        self.assertEqual(lim2.limit, 7)

        # 4) Hysteresis check: 3 fails in 20 (rate = 0.15 > 0.10) with < 6 consecutive ok does NOT recover
        lim3 = _UpstreamLimiter(
            max_inflight=16, min_inflight=4, window=20, backoff_rate=0.15,
            backoff_cooldown=100.0, recover_cooldown=15.0,
        )
        lim3.limit = 6
        lim3._last_adjust = 100.0
        for ok in [True] * 14 + [False, False, False, True, True, True]:
            self.assertTrue(lim3.acquire(lambda: False))
            lim3.release(ok=ok, now=105.0)
        self.assertTrue(lim3.acquire(lambda: False))
        lim3.release(ok=True, now=125.0)  # 4 consecutive ok, rate = 3/20 = 0.15 > 0.10
        self.assertEqual(lim3.limit, 6)

    def test_bounded_local_queue_wait_returns_retryable_429_without_refused_or_failing(self):
        upstream_url = "http://127.0.0.1:19992"
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "qt.jsonl"
            gw = Gateway(
                key="k", token="tok", log_path=log_path,
                upstream=upstream_url, deadline=clock.now() + 600.0, stall_compensation_cap=600.0,
            ).start()
            gw.queue_wait_timeout = 0.12
            limiter = _limiter_for(gw.pool_key(urlparse(upstream_url)))
            with limiter._cond:
                prev_limit, prev_inflight = limiter.limit, limiter.inflight
                limiter.limit, limiter.inflight = 1, 1
            try:
                status, headers, body = _post_gateway(gw.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                self.assertEqual(status, 429)
                self.assertIn("retry-after", headers)
                self.assertNotIn(b"quota exhausted", body.lower())
                self.assertEqual(gw.refused, 0)
                self.assertFalse(gw.deadline_refused)
                self.assertFalse(gw.failing)
                self.assertEqual(gw.stalled_seconds(), 0.0)
                self.assertGreaterEqual(gw.queued_seconds(), 0.1)
                self.assertGreaterEqual(gw.lost_seconds(), 0.1)
            finally:
                with limiter._cond:
                    limiter.limit, limiter.inflight = prev_limit, prev_inflight
                gw.close()
            rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(rec.get("queue_timeout"))

    def test_sse_keepalive_slices_preserve_stream_enforce_idle_and_cut_at_deadline(self):
        mode = {"pause": 0.18}

        class SlowSSE(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                c1 = b'data: {"choices":[{"index":0,"delta":{"content":"hel"}}]}\n\n'
                self.wfile.write(f"{len(c1):X}\r\n".encode() + c1 + b"\r\n")
                self.wfile.flush()
                time.sleep(mode["pause"])
                try:
                    c2 = b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
                    c3 = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(c2):X}\r\n".encode() + c2 + b"\r\n")
                    self.wfile.write(f"{len(c3):X}\r\n".encode() + c3 + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        class _QuietUpstream(http.server.ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                return

        upstream = _QuietUpstream(("127.0.0.1", 0), SlowSSE)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        url = f"http://127.0.0.1:{upstream.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            # Case A: 0.18s pause with 0.05s keepalive slice and 2.0s stream_timeout -> keepalives + clean completion
            log_a = Path(tmp) / "sse_a.jsonl"
            gw_a = Gateway(
                key="k", token="tok", log_path=log_a, upstream=url,
                deadline=clock.now() + 30.0, stream_timeout=2.0,
            ).start()
            gw_a.sse_keepalive_interval = 0.05
            try:
                status, _, body = _post_gateway(gw_a.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
            finally:
                gw_a.close()
            self.assertEqual(status, 200)
            self.assertGreaterEqual(body.count(b": keepalive\n\n"), 2)
            rec_a = json.loads(log_a.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotIn("error", rec_a)
            self.assertEqual(rec_a["reply"]["message"]["content"], "hello")

            # Case B: silent pause exceeds stream_timeout (0.14s) -> aborted with TimeoutError promptly
            mode["pause"] = 0.6
            log_b = Path(tmp) / "sse_b.jsonl"
            gw_b = Gateway(
                key="k", token="tok", log_path=log_b, upstream=url,
                deadline=clock.now() + 30.0, stream_timeout=0.14,
            ).start()
            gw_b.sse_keepalive_interval = 0.04
            t_start = time.monotonic()
            try:
                with self.assertRaises((http.client.IncompleteRead, OSError, http.client.HTTPException)):
                    _post_gateway(gw_b.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                elapsed_b = time.monotonic() - t_start
            finally:
                gw_b.close()
            self.assertLess(elapsed_b, 0.35)
            rec_b = json.loads(log_b.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("TimeoutError", rec_b.get("error", ""))

            # Case C: stream_deadline expires at ~0.12s while stream_timeout is huge (5.0s) -> cuts off at deadline!
            mode["pause"] = 0.8
            log_c = Path(tmp) / "sse_c.jsonl"
            gw_c = Gateway(
                key="k", token="tok", log_path=log_c, upstream=url,
                deadline=clock.now() + 0.12, stream_timeout=5.0, grace_seconds=0.0,
            ).start()
            gw_c.sse_keepalive_interval = 0.04
            t_start = time.monotonic()
            try:
                with self.assertRaises((http.client.IncompleteRead, OSError, http.client.HTTPException)):
                    _post_gateway(gw_c.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                elapsed_c = time.monotonic() - t_start
            finally:
                gw_c.close()
            self.assertLess(elapsed_c, 0.35)
            self.assertTrue(gw_c.deadline_refused)
            rec_c = json.loads(log_c.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("deadline", rec_c.get("error", ""))

    def test_sse_keepalive_handles_split_crlf_tls_connection_close_and_read1_deadline(self):
        class _QuietSrv(http.server.ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                return

        # 1) Plain HTTP chunked SSE with 1-byte split '\r' then '\n' before long pause
        class Split1ByteCRLF(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                c1 = b'data: {"choices":[{"index":0,"delta":{"content":"hel"}}]}\n\n'
                self.wfile.write(f"{len(c1):X}\r\n".encode() + c1 + b"\r")
                self.wfile.flush()
                time.sleep(0.015)
                self.wfile.write(b"\n")
                self.wfile.flush()
                time.sleep(0.26)
                c2 = b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
                self.wfile.write(f"{len(c2):X}\r\n".encode() + c2 + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        srv_split = _QuietSrv(("127.0.0.1", 0), Split1ByteCRLF)
        threading.Thread(target=srv_split.serve_forever, daemon=True).start()
        self.addCleanup(srv_split.server_close)
        self.addCleanup(srv_split.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            log_s = Path(tmp) / "split.jsonl"
            gw_s = Gateway(
                key="k", token="tok", log_path=log_s,
                upstream=f"http://127.0.0.1:{srv_split.server_address[1]}",
                deadline=clock.now() + 30.0, stream_timeout=2.0,
            ).start()
            gw_s.sse_keepalive_interval = 0.05
            try:
                status, _, body = _post_gateway(gw_s.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
            finally:
                gw_s.close()
            self.assertEqual(status, 200)
            self.assertGreaterEqual(body.count(b": keepalive\n\n"), 3)
            rec_s = json.loads(log_s.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(rec_s["reply"]["message"]["content"], "hello")

        # 2) Non-SSE response whose read1() times out at session deadline must set deadline_refused & aborted_by_close
        class SlowJSON(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                p1 = b'{"choices":'
                self.wfile.write(f"{len(p1):X}\r\n".encode() + p1 + b"\r\n")
                self.wfile.flush()
                time.sleep(0.8)

        srv_json = _QuietSrv(("127.0.0.1", 0), SlowJSON)
        threading.Thread(target=srv_json.serve_forever, daemon=True).start()
        self.addCleanup(srv_json.server_close)
        self.addCleanup(srv_json.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            log_j = Path(tmp) / "json_dl.jsonl"
            gw_j = Gateway(
                key="k", token="tok", log_path=log_j,
                upstream=f"http://127.0.0.1:{srv_json.server_address[1]}",
                deadline=clock.now() + 0.14, upstream_timeout=5.0, stream_timeout=5.0, grace_seconds=0.0,
            ).start()
            try:
                with self.assertRaises((http.client.IncompleteRead, OSError, http.client.HTTPException)):
                    _post_gateway(gw_j.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
            finally:
                gw_j.close()
            self.assertTrue(gw_j.deadline_refused)
            self.assertFalse(gw_j.failing)
            rec_j = json.loads(log_j.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(rec_j.get("aborted_by_close"))
            self.assertIn("deadline", rec_j.get("error", ""))

        # 3) Real loopback HTTPS/TLS: split-CRLF chunked SSE, Connection:close unchunked SSE, & instant close abort
        openssl = shutil.which("openssl")
        if not openssl:
            return
        with tempfile.TemporaryDirectory() as tmp:
            cert, key = Path(tmp) / "cert.pem", Path(tmp) / "key.pem"
            subprocess.run(
                [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                 "-keyout", str(key), "-out", str(cert), "-days", "1", "-subj", "/CN=127.0.0.1"],
                check=True, capture_output=True,
            )
            sctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            sctx.load_cert_chain(str(cert), str(key))
            cctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            cctx.check_hostname = False
            cctx.verify_mode = ssl.CERT_NONE

            tls_mode = {"kind": "split_crlf"}

            class TLSHandler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format, *args):
                    return

                def do_POST(self):
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    kind = tls_mode["kind"]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    if kind == "split_crlf":
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        c1 = b'data: {"choices":[{"index":0,"delta":{"content":"hel"}}]}\n\n'
                        self.wfile.write(f"{len(c1):X}\r\n".encode() + c1)
                        self.wfile.flush()
                        time.sleep(0.015)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.24)
                        c2 = b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
                        self.wfile.write(f"{len(c2):X}\r\n".encode() + c2 + b"\r\n0\r\n\r\n")
                        self.wfile.flush()
                    elif kind == "conn_close":
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"hel"}}]}\n\n')
                        self.wfile.flush()
                        time.sleep(0.22)
                        self.wfile.write(
                            b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
                        )
                        self.wfile.flush()
                        self.close_connection = True
                    else:  # hang_close
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"hel"}}]}\n\n')
                        self.wfile.flush()
                        time.sleep(2.5)
                        self.close_connection = True

            tls_srv = _QuietSrv(("127.0.0.1", 0), TLSHandler)
            tls_srv.socket = sctx.wrap_socket(tls_srv.socket, server_side=True)
            threading.Thread(target=tls_srv.serve_forever, daemon=True).start()
            self.addCleanup(tls_srv.server_close)
            self.addCleanup(tls_srv.shutdown)
            tls_url = f"https://127.0.0.1:{tls_srv.server_address[1]}"

            with patch.object(gateway_mod, "_ssl_context", return_value=cctx):
                # 3a: TLS split CRLF
                log_t1 = Path(tmp) / "tls_split.jsonl"
                gw_t1 = Gateway(
                    key="k", token="tok", log_path=log_t1, upstream=tls_url,
                    deadline=clock.now() + 30.0, stream_timeout=2.0,
                ).start()
                gw_t1.sse_keepalive_interval = 0.05
                try:
                    st, _, body = _post_gateway(gw_t1.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                finally:
                    gw_t1.close()
                self.assertEqual(st, 200)
                self.assertGreaterEqual(body.count(b": keepalive\n\n"), 3)
                self.assertEqual(json.loads(log_t1.read_text().splitlines()[0])["reply"]["message"]["content"], "hello")

                # 3b: TLS Connection: close unchunked SSE
                tls_mode["kind"] = "conn_close"
                log_t2 = Path(tmp) / "tls_close.jsonl"
                gw_t2 = Gateway(
                    key="k", token="tok", log_path=log_t2, upstream=tls_url,
                    deadline=clock.now() + 30.0, stream_timeout=2.0,
                ).start()
                gw_t2.sse_keepalive_interval = 0.05
                try:
                    st, _, body = _post_gateway(gw_t2.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)
                finally:
                    gw_t2.close()
                self.assertEqual(st, 200)
                self.assertGreaterEqual(body.count(b": keepalive\n\n"), 3)
                self.assertEqual(json.loads(log_t2.read_text().splitlines()[0])["reply"]["message"]["content"], "hello")

                # 3c: TLS Connection: close instant gateway.close() abort (unsettled == 0, deadline_refused == False)
                tls_mode["kind"] = "hang_close"
                log_t3 = Path(tmp) / "tls_abort.jsonl"
                gw_t3 = Gateway(
                    key="k", token="tok", log_path=log_t3, upstream=tls_url,
                    deadline=clock.now() + 60.0, stream_timeout=60.0,
                ).start()
                gw_t3.sse_keepalive_interval = 10.0

                def _fire() -> None:
                    with contextlib.suppress(Exception):
                        _post_gateway(gw_t3.port, "/deepseek/v1/chat/completions", "tok", timeout=5.0)

                worker = threading.Thread(target=_fire)
                worker.start()
                time.sleep(0.12)
                t_close = time.monotonic()
                unsettled = gw_t3.close(timeout=2.0)
                close_dt = time.monotonic() - t_close
                worker.join(timeout=2.0)
                self.assertEqual(unsettled, 0)
                self.assertLess(close_dt, 1.0)
                self.assertFalse(gw_t3.deadline_refused)
                rec_t3 = json.loads(log_t3.read_text().splitlines()[0])
                self.assertTrue(rec_t3.get("aborted_by_close"))
                self.assertIn("ended", rec_t3.get("error", ""))

    def test_fast_path_post_429_drip_pacing_and_high_contention_stress(self):
        # Fast path must still apply _pace_step after a 429 until ok=True clears it
        clk = [100.0]
        lim = _UpstreamLimiter(max_inflight=4, min_inflight=2, clock_fn=lambda: clk[0])
        self.assertTrue(lim.acquire(lambda: False))
        lim.release(ok=False, now=100.0, retry_after=2.0)
        clk[0] = 102.0
        self.assertEqual(lim.acquire_status(lambda: False, max_wait=0.0), "acquired")
        self.assertEqual(lim.acquire_status(lambda: False, max_wait=0.0), "timeout")
        clk[0] = 102.16
        self.assertEqual(lim.acquire_status(lambda: False, max_wait=0.0), "acquired")
        lim.release(ok=True, now=102.2)
        lim.release(ok=True, now=102.2)
        self.assertEqual(lim.inflight, 0)

        # High-contention concurrent stress test: zero deadlocks, leaks, or limit violations
        stress = _UpstreamLimiter(
            max_inflight=6, min_inflight=2, window=12, backoff_cooldown=0.04, recover_cooldown=0.04,
        )
        lock = threading.Lock()
        active = 0
        violations = 0

        def worker(wid: int) -> None:
            nonlocal active, violations
            rng = random.Random(2000 + wid)
            for _ in range(10):
                aborted = threading.Event()
                timer = None
                if rng.random() < 0.2:
                    timer = threading.Timer(rng.uniform(0.004, 0.025), aborted.set)
                    timer.start()
                try:
                    st = stress.acquire_status(aborted.is_set, max_wait=rng.choice([None, 0.015, 0.04]))
                    if st == "acquired":
                        with lock:
                            active += 1
                            if active > stress.max_inflight:
                                violations += 1
                        time.sleep(rng.uniform(0.002, 0.01))
                        with lock:
                            active -= 1
                        r = rng.random()
                        if r < 0.15:
                            stress.release(ok=False, retry_after=rng.uniform(0.005, 0.02))
                        elif r < 0.25:
                            stress.release(ok=None)
                        else:
                            stress.release(ok=True)
                finally:
                    if timer is not None:
                        timer.cancel()

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(violations, 0)
        self.assertEqual(stress.inflight, 0)
        self.assertEqual(len(stress._waiters), 0)

    def test_episode_pool_startup_stagger_and_cancel_awareness(self):
        task = synthetic_bench().task
        suite = SimpleNamespace(
            id="synthetic.stagger", title="Stagger", train=[task.id], holdout=[], digest="d",
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
            tasks=lambda _: [task],
        )
        fake_h = SimpleNamespace(digest="h0")
        snap = Snapshot(until=1, guidance={task.id: None})

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.sqlite3"
            # High concurrency (> 4) with 8 episodes -> first wave idx 1..5 get 1.5*idx, wave-2 idx 6..7 get 0
            cfg_hi = EvolveConfig(suite="synthetic.stagger", concurrency=6, repeats=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_hi = Evolution(cfg_hi, ledger_path)
            waits: list[float] = []

            def fake_wait(delay: float) -> bool:
                waits.append(delay)
                return False

            batch = [(fake_h, "candidate", f"c{i}", task, i) for i in range(8)]
            with (
                patch.object(evo_hi.cancel, "wait", side_effect=fake_wait),
                patch.object(evo_hi, "_episode", side_effect=lambda *a, **k: {"ok": True}),
            ):
                res = evo_hi._run_episode_pool(batch, {}, {}, "evo:1", 1, snap, "plan1")
            self.assertEqual(len(res), 8)
            self.assertEqual(
                sorted(waits),
                [EPISODE_STAGGER_SECONDS * i for i in range(1, 6)],
            )

            # Cap at 30.0s when concurrency is very large (e.g. 25)
            cfg_25 = EvolveConfig(suite="synthetic.stagger", concurrency=25, repeats=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_25 = Evolution(cfg_25, ledger_path)
            waits_25: list[float] = []
            batch_25 = [(fake_h, "candidate", f"c{i}", task, i) for i in range(25)]
            with (
                patch.object(evo_25.cancel, "wait", side_effect=lambda d: waits_25.append(d) or False),
                patch.object(evo_25, "_episode", side_effect=lambda *a, **k: {"ok": True}),
            ):
                evo_25._run_episode_pool(batch_25, {}, {}, "evo:2", 1, snap, "plan2")
            self.assertEqual(max(waits_25), EPISODE_STAGGER_MAX_SECONDS)
            self.assertEqual(len(waits_25), 24)  # idx 1..24

            # Concurrency <= 4 -> no stagger at all
            cfg_lo = EvolveConfig(suite="synthetic.stagger", concurrency=4, repeats=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_lo = Evolution(cfg_lo, ledger_path)
            waits_lo: list[float] = []
            with (
                patch.object(evo_lo.cancel, "wait", side_effect=lambda d: waits_lo.append(d) or False),
                patch.object(evo_lo, "_episode", side_effect=lambda *a, **k: {"ok": True}),
            ):
                evo_lo._run_episode_pool(batch, {}, {}, "evo:3", 1, snap, "plan3")
            self.assertEqual(waits_lo, [])

            # Cancel set during stagger immediately aborts with Cancelled
            cfg_c = EvolveConfig(suite="synthetic.stagger", concurrency=6, repeats=1)
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo_c = Evolution(cfg_c, ledger_path)
            evo_c.cancel.set()
            with (
                patch.object(evo_c, "_episode", side_effect=lambda *a, **k: {"ok": True}),
                self.assertRaises(Cancelled),
            ):
                evo_c._run_episode_pool(batch, {}, {}, "evo:4", 1, snap, "plan4")


class P04RelayAnchorCalibrationTests(unittest.TestCase):
    def test_stage2_runner_up_beating_carried_leader_outranks_carried_leader_and_stage1_runner_up(self):
        """Eliminates stages_bonus bug: strict order must be r2b > r2a > r1a (carried) > r1b."""

        # Stage 1 (easy low baseline 0.08): r1a (+0.120) beats r1b (+0.100).
        # Stage 2 (harder baseline 0.25): r2b (+0.090) and r2a (+0.080) BOTH beat carried r1a (+0.070),
        # even though r1b's Stage-1 norm delta (0.100/0.92=0.1087) > r2a's Stage-2 norm delta (0.080/0.75=0.1067)!
        stages = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d_r1a", "behavior": "b_r1a"},
                    {"name": "r1b", "label": "g1r1b", "digest": "d_r1b", "behavior": "b_r1b"},
                ],
                "ranking": [
                    {
                        "name": "r1a", "label": "g1r1a", "digest": "d_r1a", "beats_incumbent": True,
                        "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.120, "win_rate": 1.0,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.08, "candidate": 0.200, "delta": 0.120},
                            {"task": "t1", "incumbent": 0.08, "candidate": 0.200, "delta": 0.120},
                        ],
                    },
                    {
                        "name": "r1b", "label": "g1r1b", "digest": "d_r1b", "beats_incumbent": True,
                        "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.100, "win_rate": 1.0,
                        "task_deltas": [
                            {"task": "t0", "incumbent": 0.08, "candidate": 0.180, "delta": 0.100},
                            {"task": "t1", "incumbent": 0.08, "candidate": 0.180, "delta": 0.100},
                        ],
                    },
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2b", "label": "g1r2b", "digest": "d_r2b", "behavior": "b_r2b"},
                    {"name": "r2a", "label": "g1r2a", "digest": "d_r2a", "behavior": "b_r2a"},
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_r1a",
                        "behavior": "b_r1a", "carried_leader": True,
                    },
                ],
                "ranking": [
                    {
                        "name": "r2b", "label": "g1r2b", "digest": "d_r2b", "beats_incumbent": True,
                        "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.090, "win_rate": 1.0,
                        "task_deltas": [
                            {"task": "t2", "incumbent": 0.25, "candidate": 0.340, "delta": 0.090},
                            {"task": "t3", "incumbent": 0.25, "candidate": 0.340, "delta": 0.090},
                        ],
                    },
                    {
                        "name": "r2a", "label": "g1r2a", "digest": "d_r2a", "beats_incumbent": True,
                        "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.080, "win_rate": 1.0,
                        "task_deltas": [
                            {"task": "t2", "incumbent": 0.25, "candidate": 0.330, "delta": 0.080},
                            {"task": "t3", "incumbent": 0.25, "candidate": 0.330, "delta": 0.080},
                        ],
                    },
                    {
                        "name": "r2_lead", "label": "g1r1a", "digest": "d_r1a", "beats_incumbent": True,
                        "paired": 2, "better": 2, "total_tasks": 2, "mean_delta": 0.070, "win_rate": 1.0,
                        "task_deltas": [
                            {"task": "t2", "incumbent": 0.25, "candidate": 0.320, "delta": 0.070},
                            {"task": "t3", "incumbent": 0.25, "candidate": 0.320, "delta": 0.070},
                        ],
                    },
                ],
            },
        ]
        # V30 Pillar 1.2: eliminated anchor self-cancellation, so carried leader d_r1a keeps its unshifted
        # pooled multi-stage location across S1+S2 (above single-stage runner-up d_r2a), while S2 H2H champion
        # d_r2b (+0.090) cleanly wins #1!
        all4 = select_finalists(stages, limit=4)
        self.assertEqual([item["digest"] for item in all4], ["d_r2b", "d_r1a", "d_r2a", "d_r1b"])
        top2 = select_finalists(stages, limit=2)
        self.assertEqual([item["digest"] for item in top2], ["d_r2b", "d_r1a"])
        self.assertTrue(all4[0]["relay_origin"]["h2h_champion"])
        self.assertGreater(
            all4[1]["relay_origin"]["calibrated_delta"],
            all4[2]["relay_origin"]["calibrated_delta"],
        )
        self.assertGreater(
            all4[2]["relay_origin"]["calibrated_delta"],
            all4[3]["relay_origin"]["calibrated_delta"],
        )

    def test_three_stage_transitive_anchor_calibration_and_aligned_tail_penalty(self):
        stages = [
            {
                "stage": 1,
                "candidates": [
                    {"name": "r1a", "label": "g1r1a", "digest": "d1a", "behavior": "b1a"},
                    {"name": "r1b", "label": "g1r1b", "digest": "d1b", "behavior": "b1b"},
                ],
                "ranking": [
                    {"name": "r1a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.14, "task_deltas": [{"task": "t0", "incumbent": 0.1, "delta": 0.14},
                                                         {"task": "t1", "incumbent": 0.1, "delta": 0.14}]},
                    {"name": "r1b", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.12, "task_deltas": [{"task": "t0", "incumbent": 0.1, "delta": 0.12},
                                                         {"task": "t1", "incumbent": 0.1, "delta": 0.12}]},
                ],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2a", "label": "g1r2a", "digest": "d2a", "behavior": "b2a"},
                    {"name": "r2_lead", "label": "g1r1a", "digest": "d1a", "behavior": "b1a", "carried_leader": True},
                ],
                "ranking": [
                    {"name": "r2a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.10, "task_deltas": [{"task": "t2", "incumbent": 0.2, "delta": 0.10},
                                                         {"task": "t3", "incumbent": 0.2, "delta": 0.10}]},
                    {"name": "r2_lead", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.08, "task_deltas": [{"task": "t2", "incumbent": 0.2, "delta": 0.08},
                                                         {"task": "t3", "incumbent": 0.2, "delta": 0.08}]},
                ],
            },
            {
                "stage": 3,
                "candidates": [
                    {"name": "r3a", "label": "g1r3a", "digest": "d3a", "behavior": "b3a"},
                    {"name": "r3b", "label": "g1r3b", "digest": "d3b", "behavior": "b3b"},
                    {"name": "r3_lead", "label": "g1r2a", "digest": "d2a", "behavior": "b2a", "carried_leader": True},
                ],
                "ranking": [
                    {"name": "r3b", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.07, "task_deltas": [{"task": "t4", "incumbent": 0.3, "delta": 0.07},
                                                         {"task": "t5", "incumbent": 0.3, "delta": 0.07}]},
                    {"name": "r3a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.06, "task_deltas": [{"task": "t4", "incumbent": 0.3, "delta": 0.06},
                                                         {"task": "t5", "incumbent": 0.3, "delta": 0.06}]},
                    {"name": "r3_lead", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                     "mean_delta": 0.05, "task_deltas": [{"task": "t4", "incumbent": 0.3, "delta": 0.05},
                                                         {"task": "t5", "incumbent": 0.3, "delta": 0.05}]},
                ],
            },
        ]
        # V30 Pillar 1.2: Stage 3 H2H champion d3b wins #1; carried leader d2a keeps its unshifted pooled
        # S2+S3 location (0.075, no self-cancellation down to 0.05!) ahead of d3a (0.06) and earlier-stage d1a/d1b.
        ranked = select_finalists(stages, limit=5)
        self.assertEqual([item["digest"] for item in ranked], ["d3b", "d2a", "d3a", "d1a", "d1b"])

        # V30 unified _robust_stage_delta uses noise-calibrated deadzone 0.25*task_cap = 0.0075 (shared with
        # rank_stage_candidates) and 0.5x raw tail penalty up to 2*task_cap:
        # hl_norm = 0.0625, worst_loss = 0.02 - 0.0075 = 0.0125 -> tail_penalty = 0.00625 -> 0.05625
        tail_stage = [{
            "stage": 1,
            "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "dt", "behavior": "bt"}],
            "ranking": [{
                "name": "r1a", "beats_incumbent": True, "paired": 3, "better": 2, "total_tasks": 3,
                "mean_delta": 0.02,
                "task_deltas": [
                    {"task": "t0", "incumbent": 0.6, "delta": 0.04},
                    {"task": "t1", "incumbent": 0.6, "delta": 0.04},
                    {"task": "t2", "incumbent": 0.6, "delta": -0.02},
                ],
            }],
        }]
        out = select_finalists(tail_stage, limit=1)
        expected_robust = round(0.0625 - 0.5 * (0.02 - 0.25 * 0.03), 6)
        self.assertAlmostEqual(out[0]["relay_origin"]["robust_norm_delta"], expected_robust, places=5)

    def test_relay_duplicate_behavior_same_stage_merges_without_overwriting(self):
        stages = [
            {
                "stage": 1,
                "candidates": [{"name": "r1a", "label": "g1r1a", "digest": "d1a", "behavior": "b1a"}],
                "ranking": [{
                    "name": "r1a", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                    "mean_delta": 0.10,
                    "task_deltas": [
                        {"task": "t0", "incumbent": 0.0, "delta": 0.10},
                        {"task": "t1", "incumbent": 0.0, "delta": 0.10},
                    ],
                }],
            },
            {
                "stage": 2,
                "candidates": [
                    {"name": "r2_lead", "label": "g1r1a", "digest": "d1a", "behavior": "b1a", "carried_leader": True},
                    {"name": "r2_dup", "label": "g1r2dup", "digest": "d2dup", "behavior": "b1a"},
                    {"name": "r2_other", "label": "g1r2o", "digest": "d2o", "behavior": "b2o"},
                ],
                "ranking": [
                    {
                        "name": "r2_lead", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                        "mean_delta": 0.08,
                        "task_deltas": [
                            {"task": "t2", "incumbent": 0.0, "delta": 0.08},
                            {"task": "t3", "incumbent": 0.0, "delta": 0.08},
                        ],
                    },
                    {
                        "name": "r2_dup", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                        "mean_delta": 0.04,
                        "task_deltas": [
                            {"task": "t2", "incumbent": 0.0, "delta": 0.04},
                            {"task": "t3", "incumbent": 0.0, "delta": 0.04},
                        ],
                    },
                    {
                        "name": "r2_other", "beats_incumbent": True, "paired": 2, "better": 2, "total_tasks": 2,
                        "mean_delta": 0.07,
                        "task_deltas": [
                            {"task": "t2", "incumbent": 0.0, "delta": 0.07},
                            {"task": "t3", "incumbent": 0.0, "delta": 0.07},
                        ],
                    },
                ],
            },
        ]
        # Merged b1a on Stage 2 has mean (0.08 + 0.04) / 2 = 0.06, so r2_other (0.07) wins Stage 2 H2H #1;
        # under V30 (no self-cancellation!), b1a's unshifted pooled 4-task HL across S1 (0.10) + S2 (0.06) is 0.08!
        ranked = select_finalists(stages, limit=2)
        self.assertEqual([item["digest"] for item in ranked], ["d2o", "d2dup"])
        self.assertAlmostEqual(ranked[1]["relay_origin"]["calibrated_delta"], 0.08, places=4)


class P11TemplateOnlyAndFollowUpTests(unittest.TestCase):
    def test_check_candidate_surfaces_template_only_and_follow_up_protects_it(self):
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            inc = seed()
            (ws / "work" / "candidates").mkdir(parents=True)
            (ws / "work" / "proposals").mkdir(parents=True)
            copy_tree(inc.root, ws / "work" / "candidates" / "a")
            copy_tree(inc.root, ws / "work" / "candidates" / "b")
            # Candidate a: pure template edit
            pred_a = ws / "work" / "candidates" / "a" / "template" / "predictor.py"
            pred_a.write_text(
                pred_a.read_text(encoding="utf-8") + "\n# structural comment\nX_FLAG = 1\n", encoding="utf-8"
            )
            (ws / "work" / "proposals" / "a.md").write_text("p" * 120, encoding="utf-8")
            # Candidate b: template edit PLUS memory/lessons.md edit
            pred_b = ws / "work" / "candidates" / "b" / "template" / "predictor.py"
            pred_b.write_text(
                pred_b.read_text(encoding="utf-8") + "\n# structural comment\nY_FLAG = 2\n", encoding="utf-8"
            )
            lessons_b = ws / "work" / "candidates" / "b" / "memory" / "lessons.md"
            lessons_b.write_text(lessons_b.read_text(encoding="utf-8") + "\n- extra lesson\n", encoding="utf-8")
            (ws / "work" / "proposals" / "b.md").write_text("p" * 120, encoding="utf-8")

            tools = EvolverTools(
                root=ws, incumbent=inc, names=["a", "b"], tag="run1", smoke=bench, runtime=None,
                limits=Limits(), forbidden=(), deadline=clock.now() + 600.0, usage=dict,
                event=lambda *_: None, generation=1,
            )
            fake_report = {
                bench.task.id: {
                    "status": "ok", "score": 0.12, "coverage": 1.0, "fit_seconds": 0.1, "seconds": 0.2,
                    "errors": [], "stderr": "", "cells": [{"cell": "t@1", "skill": 0.12}],
                }
            }
            with (
                patch.object(tools, "_judge_template", side_effect=[
                    {bench.task.id: {**fake_report[bench.task.id], "forecast_digest": "sig_a"}},
                    {bench.task.id: {**fake_report[bench.task.id], "forecast_digest": "sig_b"}},
                ]),
                patch.object(tools, "incumbent_smoke", return_value={
                    bench.task.id: {**fake_report[bench.task.id], "score": 0.0, "forecast_digest": "sig_inc"}
                }),
            ):
                res_a = tools.check_candidate("a")
                res_b = tools.check_candidate("b")
            self.assertTrue(res_a["ok"])
            self.assertTrue(res_a["template_only"])
            self.assertTrue(res_b["ok"])
            self.assertFalse(res_b["template_only"])

        # evolver_follow_up warns explicitly about template_only & note vs memory/lessons.md / instructions.md
        ask = evolver_follow_up(deadline=clock.now() + 1200.0, minutes=20.0, widest=("ep_hi", "ep_lo"))
        prompt = ask(1, "done")
        assert prompt is not None
        self.assertIn("template_only", prompt)
        self.assertIn("note", prompt)
        self.assertIn("memory/lessons.md", prompt)
        self.assertIn("instructions.md", prompt)


class P12BacktestAstWarningTests(unittest.TestCase):
    def _check_backtest(self, backtest_src: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "template" / "ecotk").mkdir(parents=True)
            (root / "template" / "ecotk" / "backtest.py").write_text(backtest_src, encoding="utf-8")
            return instruction_warnings(root, local_selection=WALK_FORWARD_SELECTION)

    def test_ast_recognizes_causal_truncation_names_and_rejects_comments_only(self):
        # Clean causal parameter / local names -> NO false positive
        for src in (
            "def windows(df, spec, fit_end=None):\n    return []\n",
            "def windows(df, *, cutoff=None):\n    return []\n",
            "def windows(df, end_at=None):\n    return []\n",
            (
                "def _resolve(spec):\n"
                "    return spec.get('local_fit_end')\n\n"
                "def windows(df, spec):\n"
                "    _ = _resolve(spec)\n"
                "    return []\n"
            ),
            "def rolling(df):\n    return []\n",  # no windows() function
        ):
            warns = self._check_backtest(src)
            self.assertFalse(any("backtest.py" in w for w in warns), msg=f"Unexpected warning for:\n{src}\n{warns}")

        # Seed harness backtest.py passes cleanly
        seed_bt = (seed().root / "template" / "ecotk" / "backtest.py").read_text(encoding="utf-8")
        self.assertFalse(any("backtest.py" in w for w in self._check_backtest(seed_bt)))

        # Missing causal truncation (even with comment/docstring mentioning local_fit_end) -> WARNS
        for bad_src in (
            "def windows(df, spec):\n    return []\n",
            (
                "def windows(df, spec):\n"
                "    '''mentions local_fit_end in docstring'''\n"
                "    # local_fit_end comment\n"
                "    return []\n"
            ),
        ):
            warns = self._check_backtest(bad_src)
            self.assertTrue(any("local_fit_end" in w for w in warns), msg=f"Expected warning for:\n{bad_src}")


class P13HardeningDiffTests(unittest.TestCase):
    def test_evolve_config_from_dict_handles_null_limits_and_timeouts(self):
        cfg = EvolveConfig.from_dict({"suite": "demo", "limits": None, "timeouts": None})
        self.assertEqual(cfg.limits, Limits())
        self.assertEqual(cfg.timeouts, GatewayTimeouts())

    def test_discovery_sets_tool_call_timeout_ms_consistently(self):
        bench = synthetic_bench()
        captured: dict[str, object] = {}

        class FakeGateway:
            def __init__(self, *a, **k):
                self.has_deepseek = False
                self.on_call = None

        def fake_run_agent(**kwargs):
            captured["gateway"] = kwargs["gateway"]
            return Session(
                status="finished", exit_code=0, killed=False, seconds=1.0,
                tokens=0, metered_tokens=0, llm_calls=0, answered_calls=0, failed_calls=0, refused_calls=0,
                final_text="", trajectory={"dir": str(kwargs["trajectory"]), "files": {}}, activity={},
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            limits = Limits(fit_seconds=900.0, forecast_seconds=90.0, total_seconds=2400.0)
            timeouts = GatewayTimeouts(stream_call_timeout=1800.0)
            settings = EvolverSettings(minutes=40.0, tokens=1_000_000, model="deepseek-v4-pro", timeouts=timeouts)
            discover_methods(
                root=root / "work_root", trajectory=root / "traj", runtime=SimpleNamespace(),
                settings=settings, tasks=[bench.task], benches={bench.task.id: bench}, limits=limits,
                started=clock.now(), cancel=None, observe_search=lambda _: None,
                make_gateway_fn=FakeGateway, run_agent_fn=fake_run_agent,
            )
        gw = captured["gateway"]
        self.assertEqual(gw.tool_call_timeout_ms, max(2_400_000, int(2400.0 * 1500), int(1800.0 * 1500)))

    def test_brief_reminds_screen_templates_scope_fast_first(self):
        bench = synthetic_bench()
        suite = SimpleNamespace(
            id="demo", title="Demo", train=[bench.task.id], holdout=[],
            gates=SimpleNamespace(test="t", confidence=0.95, min_delta=0.005, task_cap=0.03, max_horizon_loss=()),
        )
        text = brief(
            generation=1, suite=suite, tasks=[bench.task], benches={bench.task.id: bench},
            names=["a", "b"], repeats=2, episode_minutes=45.0, episode_tokens=5_000_000,
            model=None, incumbent=seed(), limits=Limits(), forbidden=(),
            minutes=60.0, tokens=6_000_000, deadline=clock.now() + 3600.0,
        )
        self.assertIn('scope="fast"', text)
        self.assertIn('scope="full"', text)

    def test_client_js_legacy_config_card_schema5_migration_and_concurrency_warning(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        client_js = Path(__file__).resolve().parents[2] / "src/ecogym/web/plugin/lib/client.js"
        script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const src = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const localStorage = {
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => { storage.set(k, String(v)); },
  removeItem: (k) => { storage.delete(k); },
};
let states = [];
let stateIdx = 0;
const resetHooks = () => { states = []; stateIdx = 0; };
const rerenderReset = () => { stateIdx = 0; };
const React = {
  Component: class {},
  createElement: (type, props, ...children) => ({ type, props: props || {}, children }),
  useState: (init) => {
    const idx = stateIdx++;
    if (!(idx in states)) states[idx] = typeof init === "function" ? init() : init;
    return [states[idx], (v) => { states[idx] = typeof v === "function" ? v(states[idx]) : v; }];
  },
  useEffect: () => {},
  useRef: (v) => ({ current: v }),
  useCallback: (fn) => fn,
  useMemo: (fn) => fn(),
};
let loadedDef = null;
const sandbox = {
  window: {
    __ModuleLoader__: { load: (def) => { loadedDef = def; } },
    location: { hash: "", search: "", pathname: "/", origin: "http://localhost" },
    addEventListener: () => {}, removeEventListener: () => {}, localStorage,
  },
  document: { head: { appendChild: () => {}, append: () => {} },
              createElement: () => ({ dataset: {}, style: {}, setAttribute: () => {}, textContent: "" }),
              getElementById: () => null, querySelector: () => null },
  localStorage,
  fetch: async () => ({
    ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}),
  }),
  console, setTimeout, clearTimeout, setInterval, clearInterval, URL, URLSearchParams,
  Math, Date, JSON, Number, String, Boolean, Array, Object, Set, Map, RegExp, Error, Promise, Intl, Symbol,
};
sandbox.globalThis = sandbox;
sandbox.self = sandbox.window;
const instrumented = src.replace(
  "return module.exports;",
  "exports.__test = { NewEvolutionForm, ConfigCard, stalledFor, SAVED }; return module.exports;"
);
vm.runInNewContext(instrumented, sandbox);
const exp = loadedDef.factory((id) => (id === "react" ? React : {})).__test;

const renderText = (node) => {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(renderText).join(" ");
  if (typeof node === "object") {
    if (typeof node.type === "function") {
      return renderText(node.type({ ...(node.props || {}), children: node.children }));
    }
    return renderText(node.children);
  }
  return "";
};
const findAll = (node, pred, out = []) => {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { node.forEach((n) => findAll(n, pred, out)); return out; }
  if (pred(node)) out.push(node);
  if (typeof node.type === "function") {
    findAll(node.type({ ...(node.props || {}), children: node.children }), pred, out);
  } else if (node.children) {
    findAll(node.children, pred, out);
  }
  return out;
};

const catalog = {
  suites: [{
    id: "demo", title: "Demo", train: ["t1"], holdout_tasks: 1, repeats: 2, recommended: true,
    gates: { min_delta: 0.005, confidence: 0.9, task_cap: 0.03 },
  }],
  evolve_defaults: {
    harness: "seed", generations: 3, candidates: 1, repeats: 2, minutes: 45, tokens: 5000000,
    model: null, evolver_minutes: 60, evolver_tokens: 6000000, evolver_model: "deepseek-v4-pro",
    evolver_models: [], concurrency: 4, retries: 1, outage_minutes: 120, auto_resume: true,
    check_adoptions: false, method_research: "autonomous", local_selection: "walk_forward/1",
    template_fast_track: false, auto_fast_track: true, early_prune: false, use_prior_runs: false,
    relay_stages: 1, relay_batch: 0, relay_candidates: 0,
    connect_timeout: 30, upstream_timeout: 180, stream_timeout: 180, call_timeout: 300,
    stream_call_timeout: 1200, wrap_up_grace: 180, stall_compensation_seconds: 900,
    fit_seconds: 600, forecast_seconds: 60, total_seconds: 1800,
  },
  models: { providers: [] },
};

// 1) ConfigCard shows clean defaults when config.timeouts / config.limits are omitted (no legacy branches)
const defaultTxt = renderText(exp.ConfigCard({
  go: () => {}, catalog,
  view: { config: { generations: 3, candidates: 1, minutes: 20, tokens: 3000000, evolver_model: "m",
                    evolver_minutes: 30, evolver_tokens: 4000000, concurrency: 4, retries: 1 },
          suite: { train: ["t1"] } },
}));
assert(defaultTxt.includes("流静音 180"), defaultTxt);
assert(defaultTxt.includes("fit 600"), defaultTxt);
assert(defaultTxt.includes("Top-K 束进化"), defaultTxt);

// 2) Stale schema (< 6) resets cleanly to recommended defaults (no multi-version migration chain)
localStorage.setItem(exp.SAVED, JSON.stringify({ _schema: 4, concurrency: 32, minutes: 45 }));
resetHooks();
exp.NewEvolutionForm({ go: () => {}, catalog });
let vals = states.find((s) => s && typeof s === "object" && "concurrency" in s);
assert.strictEqual(vals.concurrency, 4);

// 3) Current schema (6) with concurrency=24 shows RPM 429 warning, max=32, stall comp 默认 900
localStorage.setItem(exp.SAVED, JSON.stringify({ _schema: 6, concurrency: 24, minutes: 45 }));
resetHooks();
let tree = exp.NewEvolutionForm({ go: () => {}, catalog });
const detailsEls = findAll(
  tree,
  (n) => n.type === "details" && typeof n.props?.onToggle === "function"
);
assert(detailsEls.length >= 2, "Expected advanced & timeout Details elements");
for (const el of detailsEls) el.props.onToggle({ currentTarget: { open: true } });
rerenderReset();
tree = exp.NewEvolutionForm({ go: () => {}, catalog });
const expandedTxt = renderText(tree);
assert(expandedTxt.includes("RPM 限流"), expandedTxt);
assert(expandedTxt.includes("429"), expandedTxt);
assert(expandedTxt.includes("默认 900"), expandedTxt);
rerenderReset();
tree = exp.NewEvolutionForm({ go: () => {}, catalog });
const inputs = findAll(tree, (n) => n.type === "input");
const concInput = inputs.find((n) => n.props && Number(n.props.value) === 24 && n.props.type === "number");
assert(concInput, "Expected concurrency input in expanded tree");
assert.strictEqual(Number(concInput.props.max), 32);

// 4) stalledFor uses lost_seconds when queueing caused infra_failed with 0 provider stalled_seconds
assert.strictEqual(exp.stalledFor({ stalled_seconds: 0, queued_seconds: 1398, lost_seconds: 1398 }), "1398 秒");
assert.strictEqual(exp.stalledFor({ stalled_seconds: 420 }), "420 秒");
process.exit(0);
"""
        done = subprocess.run([node, "-e", script, str(client_js)], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, msg=f"stderr:\n{done.stderr}\nstdout:\n{done.stdout}")


if __name__ == "__main__":
    unittest.main()
