"""V40 regression & adversarial tests for runtime, gateway, Mode B trust, and evolver hygiene.

Covers:
- RC-P0-4: Exogenous ``not has_passing`` starvation guard (never peeks at hidden score Y),
  decoupled hard-429 stall (600s) vs active-SSE throttle (600s, 1200s combined ceiling),
  and slow-stream-aware ``effective_dispatch_concurrency`` (floor >= 2, single AIMD).
- RC-P0-5 part 1: Gateway slot-releasing bounded pre-header 429/502/503 retry honoring
  ``Retry-After``, bounded by ``call_timeout`` and ``effective_deadline``, releasing the
  ``_UpstreamLimiter`` slot BEFORE sleeping (proven under concurrency with max_inflight=1).
- RC-P1-1: Closing custom-script self-claimed ``action_policy_enforced=True`` loophole while
  preserving host ``control_blind=True`` (V39 P1-2) and host empirical perturbation certification.
- RC-P1-2: Post-cap ``safe_for_inference`` SSoT in ``policy_contract.evaluate_artifact_inference_safety``
  shared identically by ``evolver.py`` and ``broker.py`` (replaying ``realmlp`` dc8eb74b).
- RC-P1-3: Fixed ``borderline_probe_warning`` key precedence (``min_passing_compliance_margin`` first).
- RC-P1-5: Suite-aware ``zero_cell`` downgrade (preserving hard blocks for errors, low coverage,
  >75% collapse, and multi-task collapse) + strictly domain-/library-agnostic short-panel advisory.
- RC-P1-6: Host-side HF catalog fallback registry provenance (sandboxes strictly ``HF_HUB_OFFLINE=1``)
  + non-blocking ``ipc_calls_per_origin > 1`` advisory.
- RC-P2-1 & RC-P2-2: ``pareto_modularize`` visibility aligned to 500 LOC, ``antipatch.py``
  ``ast.JoinedStr`` scanning & narrowed internal feature-label list filter, auto-staging sibling
  ``template/ecotk/`` into ``variants/<v>/``, and stepping-stone ceteris-paribus noop summaries.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse

import numpy as np

from ecogym.episodes import gateway as gw_mod
from ecogym.episodes.gateway import (
    CALL_TIMEOUT,
    COMBINED_COMPENSATION_MAX_SECONDS,
    HARD_STALL_COMPENSATION_MAX_SECONDS,
    LOCAL_QUEUE_MAX_WAIT,
    STREAM_TIMEOUT,
    Gateway,
    GatewayTimeouts,
    _limiter_for,
    _UpstreamLimiter,
    effective_dispatch_concurrency,
)
from ecogym.episodes.judge import Limits
from ecogym.episodes.models import acquire as acquire_mod
from ecogym.episodes.models import artifacts as artifacts_mod
from ecogym.episodes.models import broker as broker_mod
from ecogym.episodes.models import cache as cache_mod
from ecogym.episodes.models import policy_contract as pc_mod
from ecogym.episodes.models import worker_main as wm_mod
from ecogym.episodes.outcome import classify_episode_outcome, is_provider_starved
from ecogym.episodes.sandbox import Runtime
from ecogym.evolution import antipatch as antipatch_mod
from ecogym.evolution import evidence as evidence_mod
from ecogym.evolution import evolver as evolver_mod
from ecogym.evolution import experience as experience_mod
from ecogym.evolution.evolver import (
    PREDICTOR_MODULARIZE_HINT_LINES,
    EvolverTools,
    _build_train_prefix_schema_preview,
    _evaluate_standalone_artifact_ood_gate,
    _format_borderline_probe_warning,
    _is_action_policy_enforced,
    _project_hidden_runtime,
    _zero_skill_cell_collapse_split,
    bloat_warnings,
    brief,
    template_warnings,
)
from ecogym.harness import seed
from ecogym.kernel import clock
from ecogym.task.suite import SuiteGates, SuiteSpec

from .helpers import synthetic_bench


def _dummy_runtime(root: Path) -> Runtime:
    fake_node = root / "node"
    (fake_node / "bin").mkdir(parents=True, exist_ok=True)
    fake_dsh = root / "dsh"
    if not fake_dsh.exists():
        fake_dsh.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_dsh.chmod(0o755)
    return Runtime(
        python=Path(sys.executable),
        python_roots=(Path(sys.prefix),),
        node_root=fake_node,
        dsh=fake_dsh,
    )


def _post_gw(
    port: int,
    path: str = "/deepseek/v1/chat/completions",
    token: str = "tok",
    payload: dict | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    body = json.dumps(payload or {"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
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
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


class TestV40RCP04StarvationAndDecoupledGateway(unittest.TestCase):
    """RC-P0-4: Exogenous has_passing starvation guard, decoupled 429/SSE caps, slow-stream pacing."""

    def test_is_provider_starved_exogenous_has_passing_guard_never_peeks_hidden_score(self) -> None:
        # Replay V39 lake1 timeouts WITH accepted_submissions >= 1 under low TPS & uncompensated throttle:
        # MUST classify provider_starved=False, infra_valid=True identically for bad (-0.5) & good (+0.5) score!
        base_accepted_timeout = {
            "status": "timeout",
            "exit_code": -9,
            "local_evaluations": 3,
            "submissions": 2,
            "accepted_submissions": 1,
            "ttfb_excess_seconds": 400.0,
            "stream_pause_seconds": 200.0,
            "throttle_excess_seconds": 720.0,
            "throttle_compensated_seconds": 120.0,
            "streaming_tokens_per_sec": 18.0,
            "baseline_stream_tps": 46.0,
            "llm_wait_seconds": 1200.0,
            "slow_call_count": 6,
            "answered_calls": 10,
            "budget_seconds": 1800.0,
        }
        self.assertFalse(is_provider_starved(base_accepted_timeout, budget_seconds=1800.0))
        out_neg = classify_episode_outcome(base_accepted_timeout, scored={"start": False, "score": -0.50})
        out_pos = classify_episode_outcome(base_accepted_timeout, scored={"start": False, "score": +0.50})
        self.assertFalse(out_neg.provider_starved)
        self.assertTrue(out_neg.infra_valid)
        self.assertEqual(out_neg, out_pos)  # Strictly exogenous: zero dependence on hidden Y!

        # Legacy pre-split stub WITH accepted_submissions=1 also stays non-starved
        legacy_with_acc = {
            "status": "timeout",
            "accepted_submissions": 1,
            "excess_slow_wait_seconds": 700.0,
            "slow_call_count": 5,
            "budget_seconds": 1800.0,
        }
        self.assertFalse(is_provider_starved(legacy_with_acc, budget_seconds=1800.0))

        # Zero-submission timeout (acc == 0) under low TPS / uncompensated stall MUST STILL return True!
        zero_acc_starved = {
            **base_accepted_timeout,
            "submissions": 0,
            "accepted_submissions": 0,
        }
        self.assertTrue(is_provider_starved(zero_acc_starved, budget_seconds=1800.0))
        out_zero = classify_episode_outcome(zero_acc_starved, scored={"start": True, "score": +0.50})
        self.assertTrue(out_zero.provider_starved)
        self.assertFalse(out_zero.infra_valid)
        self.assertEqual(out_zero.invalid_reason, "provider_starved")

    def test_decoupled_hard_429_and_sse_throttle_caps_preserve_sse_under_600s_storm(self) -> None:
        self.assertAlmostEqual(HARD_STALL_COMPENSATION_MAX_SECONDS, 600.0)
        self.assertAlmostEqual(COMBINED_COMPENSATION_MAX_SECONDS, 1200.0)
        self.assertLess(STREAM_TIMEOUT, LOCAL_QUEUE_MAX_WAIT)
        self.assertLess(LOCAL_QUEUE_MAX_WAIT, CALL_TIMEOUT)

        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 100.0
            base_budget = 1800.0
            gw = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "decoupled.jsonl",
                deadline=t0 + base_budget,
                model_ref="decoupled-test-model",
            )
            GatewayTimeouts().apply(gw, base_budget=base_budget)
            try:
                self.assertAlmostEqual(gw.stall_compensation_cap, 900.0)
                self.assertAlmostEqual(gw.hard_stall_compensation_cap, 600.0)
                self.assertAlmostEqual(gw.combined_compensation_cap, 1200.0)

                # Simulate 750s hard-429 stall storm + 700s active-SSE throttle excess + 1 answered call
                gw.answered = 5
                gw._stalled_spans.append((t0, t0 + 750.0))
                gw.throttle_excess_seconds = 700.0
                gw._throttle_events.append((t0 + 50.0, 700.0))

                # Hard stall caps at 600s; active-SSE throttle retains full 600s (NOT wiped out to 0s!)
                self.assertAlmostEqual(gw.hard_stall_compensated_seconds(include_ongoing=False), 600.0, places=2)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 600.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 1200.0, places=2)
                # V32 G4 monotonicity: 700s < 0.90*900s=810s stays False (no eff_cap hair-trigger!);
                # >= 810s (e.g., 850s) flips True monotonically!
                self.assertFalse(gw.throttle_cap_saturated(include_ongoing=False))
                gw.throttle_excess_seconds = 850.0
                gw._throttle_events = [(t0 + 50.0, 850.0)]
                self.assertTrue(gw.throttle_cap_saturated(include_ongoing=False))
                gw.throttle_excess_seconds = 700.0
                gw._throttle_events = [(t0 + 50.0, 700.0)]

                # Adding 400s TTFB slow_wait stays jointly bounded under 1200s (hard=600, slow=240, throttle=360)
                gw._compensated_slow_wait_seconds = 400.0
                gw._compensated_slow_wait_events.append((t0 + 60.0, 400.0))
                self.assertAlmostEqual(gw.slow_wait_compensated_seconds(include_ongoing=False), 240.0, places=2)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 360.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 1200.0, places=2)
            finally:
                gw.close()

    def test_effective_dispatch_concurrency_scales_down_under_sustained_slow_wait_with_floor_2(self) -> None:
        with patch.dict(gw_mod._UPSTREAM_LIMITERS, {}, clear=True):
            # Direct explicit excess_slow_wait_seconds scaling (monotone & floor >= 2)
            c0 = effective_dispatch_concurrency(12, excess_slow_wait_seconds=0.0)
            c1 = effective_dispatch_concurrency(12, excess_slow_wait_seconds=180.0)
            c2 = effective_dispatch_concurrency(12, excess_slow_wait_seconds=540.0)
            c3 = effective_dispatch_concurrency(12, excess_slow_wait_seconds=5000.0)
            self.assertGreaterEqual(c0, c1)
            self.assertGreaterEqual(c1, c2)
            self.assertGreaterEqual(c2, c3)
            self.assertLess(c1, 12)
            self.assertGreaterEqual(c3, 2)

            # Limiter sliding-window slow-wait tracking + fast-call recovery
            now = [1000.0]
            slow_key = ("https", "v40-slow-dispatch.invalid", 443, "")
            lim = _UpstreamLimiter(
                max_inflight=16,
                min_inflight=4,
                rate_limit_min_inflight=2,
                clock_fn=lambda: now[0],
            )
            with gw_mod._LIMITERS_LOCK:
                gw_mod._UPSTREAM_LIMITERS[slow_key] = lim
            self.assertEqual(effective_dispatch_concurrency(12), 12)
            lim.record_slow_wait(200.0, now=1000.0)
            lim.record_slow_wait(200.0, now=1010.0)
            paced = effective_dispatch_concurrency(12)
            self.assertLess(paced, 12)
            self.assertGreaterEqual(paced, 2)
            # 8 clean fast calls clear stale slow-stream pressure
            for i in range(8):
                lim.record_fast_call(now=1020.0 + i)
            self.assertEqual(effective_dispatch_concurrency(12), 12)


class TestV40RCP05GatewaySlotReleasingRetry(unittest.TestCase):
    """RC-P0-5 part 1: Gateway slot-releasing bounded pre-header 429/502/503 retry."""

    def test_gateway_retries_transient_429_503_before_headers_and_returns_200(self) -> None:
        attempts = {"count": 0}

        class Flaky429Then503Then200(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                attempts["count"] += 1
                n = attempts["count"]
                if n == 1:
                    body = b'{"error":{"message":"rate limited"}}'
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0.05")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif n == 2:
                    body = b'{"error":{"message":"service unavailable"}}'
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = json.dumps({
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Flaky429Then503Then200)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        pool_key = None
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "retry_ok.jsonl"
            gw = Gateway(
                key="k",
                token="tok",
                log_path=log_path,
                upstream=url,
                deadline=clock.now() + 60.0,
                upstream_retry_max_attempts=3,
                upstream_retry_base_delay=0.04,
            ).start()
            pool_key = gw.pool_key(urlparse(url))
            try:
                status, _hdrs, raw = _post_gw(gw.port)
                self.assertEqual(status, 200, raw)
                self.assertEqual(attempts["count"], 3)
                self.assertEqual(gw.answered, 1)
                self.assertEqual(gw.failed, 0)
                self.assertFalse(gw.failing)
                rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(rec["status"], 200)
                self.assertEqual(rec["upstream_retries"], 2)
                self.assertEqual(rec["upstream_retry_statuses"], [429, 503])
                self.assertEqual(_limiter_for(pool_key).inflight, 0)
            finally:
                gw.close()
                if pool_key is not None:
                    with gw_mod._LIMITERS_LOCK:
                        gw_mod._UPSTREAM_LIMITERS.pop(pool_key, None)

    def test_gateway_releases_limiter_slot_before_backoff_sleep(self) -> None:
        """CRITICAL INVARIANT: with max_inflight=1, a concurrent request MUST acquire the slot and finish
        WHILE an earlier request is sleeping in 429 retry backoff (never holding the slot during sleep!)."""

        events_log: list[str] = []
        a_first_429 = threading.Event()
        req_a_hits = {"n": 0}

        class SlotProofHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                msg = json.loads(raw).get("messages", [{}])[0].get("content", "")
                if msg == "req_A":
                    req_a_hits["n"] += 1
                    if req_a_hits["n"] == 1:
                        events_log.append("A_429")
                        body = b'{"error":{"message":"slow down"}}'
                        self.send_response(429)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Retry-After", "0.45")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        a_first_429.set()
                        return
                    events_log.append("A_200")
                else:
                    events_log.append("B_200")
                body = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": msg}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlotProofHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        pool_key = None
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "slot_release.jsonl",
                upstream=url,
                deadline=clock.now() + 60.0,
                upstream_retry_max_attempts=2,
                upstream_retry_base_delay=0.05,
            ).start()
            pool_key = gw.pool_key(urlparse(url))
            # Force a single-slot limiter with 0 retry-after dispatch gate blocking so B can enter immediately
            single_lim = _UpstreamLimiter(max_inflight=1, min_inflight=1, rate_limit_min_inflight=1)
            with gw_mod._LIMITERS_LOCK:
                gw_mod._UPSTREAM_LIMITERS[pool_key] = single_lim
            try:
                res_a: dict[str, int] = {}

                def _run_a() -> None:
                    st, _, _ = _post_gw(
                        gw.port,
                        payload={"model": "m", "messages": [{"role": "user", "content": "req_A"}]},
                    )
                    res_a["status"] = st

                t_a = threading.Thread(target=_run_a, daemon=True)
                t_a.start()
                self.assertTrue(a_first_429.wait(timeout=3.0))
                # Wait briefly for A to release the slot and enter backoff sleep
                deadline_poll = time.monotonic() + 1.0
                while single_lim.inflight > 0 and time.monotonic() < deadline_poll:
                    time.sleep(0.01)
                # Slot MUST be free (inflight == 0) WHILE A is sleeping!
                self.assertEqual(single_lim.inflight, 0)
                # Clear next_dispatch_at so B can test slot availability immediately while A sleeps
                with single_lim._lock:
                    single_lim.next_dispatch_at = 0.0
                st_b, _, _ = _post_gw(
                    gw.port,
                    payload={"model": "m", "messages": [{"role": "user", "content": "req_B"}]},
                )
                self.assertEqual(st_b, 200)
                t_a.join(timeout=5.0)
                self.assertEqual(res_a.get("status"), 200)
                # B MUST have finished BEFORE A's retry fired!
                self.assertEqual(events_log, ["A_429", "B_200", "A_200"])
                self.assertEqual(single_lim.inflight, 0)
            finally:
                gw.close()
                if pool_key is not None:
                    with gw_mod._LIMITERS_LOCK:
                        gw_mod._UPSTREAM_LIMITERS.pop(pool_key, None)

    def test_gateway_retry_honors_wall_deadline_and_call_timeout_without_oversleep(self) -> None:
        class Always429LongRetryAfter(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = b'{"error":{"message":"huge backoff"}}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "25")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Always429LongRetryAfter)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        pool_key = None
        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "bounded.jsonl",
                upstream=url,
                deadline=clock.now() + 1.0,
                call_timeout=1.0,
                upstream_retry_max_attempts=4,
            ).start()
            pool_key = gw.pool_key(urlparse(url))
            try:
                t0 = time.monotonic()
                status, _hdrs, _raw = _post_gw(gw.port, timeout=5.0)
                elapsed = time.monotonic() - t0
                # Retry-After=25s exceeds remaining deadline/call_timeout=1.0s -> immediate 429, no oversleep!
                self.assertEqual(status, 429)
                self.assertLess(elapsed, 0.8)
                self.assertEqual(_limiter_for(pool_key).inflight, 0)
            finally:
                gw.close()
                if pool_key is not None:
                    with gw_mod._LIMITERS_LOCK:
                        gw_mod._UPSTREAM_LIMITERS.pop(pool_key, None)


class TestV40RCP11CustomPolicyEnforcedLoophole(unittest.TestCase):
    """RC-P1-1: Close custom-script self-claimed action_policy_enforced=True loophole (V35 WS-5)."""

    def test_custom_script_self_claimed_metrics_rejected_while_host_certifications_preserved(self) -> None:
        pol_pos = {"y0": {"act0": "positive"}}
        pol_mask = {"y0": {"act0": "masked"}}

        # 1) Custom script writing action_policy_enforced=True into metrics.json (like 2b73c2c9) -> MUST be False!
        spoofed_manifest = {
            "metrics": {"action_policy_enforced": True, "probe_pass_rate": 0.598},
            "action_policy_enforced": True,
        }
        self.assertFalse(
            _is_action_policy_enforced(
                spoofed_manifest,
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_pos,
                control_blind=False,
                dry_run=None,
            )
        )

        # 2) Even a forged compiled_policy_proof in custom metrics.json with non-host mechanism -> MUST be False!
        forged_proof = {
            "metrics": {
                "compiled_policy_proof": {"enforced": True, "mechanism": "self_declared_fake"},
                "action_policy_enforced": True,
            }
        }
        self.assertFalse(
            _is_action_policy_enforced(
                forged_proof,
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_pos,
                control_blind=False,
                dry_run={"ok": True, "action_policy_checks_passed": False},
            )
        )

        # 3) V39 P1-2 preserved: host control_blind=True certifies pure masked policies
        self.assertTrue(
            _is_action_policy_enforced(
                {"metrics": {"action_policy_enforced": False}},
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_mask,
                control_blind=True,
                action_columns={"act0"},
            )
        )
        # Signed policy is NOT certified by control_blind=True
        self.assertFalse(
            _is_action_policy_enforced(
                {"metrics": {"action_policy_enforced": True}},
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_pos,
                control_blind=True,
                action_columns={"act0"},
            )
        )

        # 4) Host empirical counterfactual perturbation proof (dry_run action_policy_checks_passed=True) -> True!
        self.assertTrue(
            _is_action_policy_enforced(
                {"metrics": {}},
                is_builtin_trainer=False,
                is_sequence=False,
                eff_action_policy=pol_pos,
                control_blind=False,
                dry_run={"ok": True, "action_policy_checks_passed": True, "action_policy_rules_checked": 2},
            )
        )


class TestV40RCP12PostCapSafeForInferenceSSoT(unittest.TestCase):
    """RC-P1-2: Post-cap safe_for_inference SSoT shared identically by policy_contract, evolver, and broker."""

    def test_realmlp_capped_blend_curve_identical_in_policy_contract_evolver_and_broker(self) -> None:
        curve = [
            {"w": 0.10, "pre_gain": 0.015, "uq_gain": 0.0062},
            {"w": 0.20, "pre_gain": 0.028, "uq_gain": 0.0116},
            {"w": 0.35, "pre_gain": 0.041, "uq_gain": 0.0031},
            {"w": 0.50, "pre_gain": 0.052, "uq_gain": -0.0021},
        ]
        # 1) Direct policy_contract SSoT
        pc_res = pc_mod.evaluate_artifact_inference_safety(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=-0.0021,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.45,
            calibration_uq_mean=0.31,
            blend_w=0.50,
            blend_weight_curve=curve,
        )
        self.assertTrue(pc_res["safe_for_inference"])
        self.assertAlmostEqual(pc_res["recommended_blend_w"], 0.20, places=4)
        self.assertAlmostEqual(pc_res["effective_blend_uq_gain"], 0.0116, places=4)

        # 2) evolver._evaluate_standalone_artifact_ood_gate matches SSoT
        ev_res = _evaluate_standalone_artifact_ood_gate(
            action_policy_enforced=True,
            control_blind=False,
            blend_uq_gain=-0.0021,
            probe_passed=True,
            tasks_have_probes=True,
            calibration_pre_mean=0.45,
            calibration_uq_mean=0.31,
            blend_w=0.50,
            blend_weight_curve=curve,
        )
        self.assertEqual(ev_res["safe_for_inference"], pc_res["safe_for_inference"])
        self.assertEqual(ev_res["recommended_blend_w"], pc_res["recommended_blend_w"])
        self.assertEqual(ev_res["effective_blend_uq_gain"], pc_res["effective_blend_uq_gain"])
        self.assertIn("adapt_artifact_on_history", ev_res["ood_overfit_warning"])

        # 3) broker._list_compliant_artifacts matches SSoT identically for BOTH safe (realmlp) & non-improving!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            try:
                w = {"scale": np.array([1.0], dtype=np.float64)}
                arts.save(
                    name="realmlp_replay",
                    kind="tabular_regressor",
                    trainer="realmlp",
                    weights=w,
                    train_tasks=["t1"],
                    config={"action_policy": {"y": {"u": "negative"}}},
                    metrics={
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "probe_passed": True,
                        "probe_pass_rate": 1.0,
                        "calibration_pre_mean": 0.45,
                        "calibration_uq_mean": 0.31,
                        "blend_w": 0.50,
                        "blend_uq_gain": -0.0021,
                        "blend_weight_curve": curve,
                    },
                )
                arts.save(
                    name="all_negative_curve",
                    kind="tabular_regressor",
                    trainer="realmlp",
                    weights=w,
                    train_tasks=["t1"],
                    config={"action_policy": {"y": {"u": "negative"}}},
                    metrics={
                        "action_policy_enforced": True,
                        "has_action_policy": True,
                        "probe_passed": True,
                        "probe_pass_rate": 1.0,
                        "calibration_pre_mean": 0.45,
                        "calibration_uq_mean": 0.31,
                        "blend_w": 0.50,
                        "blend_uq_gain": -0.0050,
                        "blend_weight_curve": [
                            {"w": 0.10, "uq_gain": -0.0020},
                            {"w": 0.20, "uq_gain": -0.0030},
                            {"w": 0.50, "uq_gain": -0.0050},
                        ],
                    },
                )
                safe_list = broker._list_compliant_artifacts(arts, None, include_unsafe=False)
                self.assertEqual([a["name"] for a in safe_list], ["realmlp_replay"])
                self.assertTrue(safe_list[0]["safe_for_inference"])
                self.assertAlmostEqual(safe_list[0]["blend_w_hint"], 0.20, places=4)
                self.assertAlmostEqual(safe_list[0]["blend_uq_gain"], 0.0116, places=4)

                all_list = broker._list_compliant_artifacts(arts, None, include_unsafe=True)
                by_name = {a["name"]: a for a in all_list}
                self.assertFalse(by_name["all_negative_curve"]["safe_for_inference"])
            finally:
                broker.close()


class TestV40RCP13BorderlineProbeWarningPrecedence(unittest.TestCase):
    """RC-P1-3: min_passing_compliance_margin takes precedence over negative min_compliance_margin."""

    def test_failed_probe_negative_margin_never_spams_borderline_warning(self) -> None:
        # 1) Failed probe (-0.850) + healthy passing probe (+0.200) -> None!
        agg_healthy_pass = {
            "min_compliance_margin": -0.850,
            "min_passing_compliance_margin": 0.200,
            "borderline_probes": [],
        }
        self.assertIsNone(_format_borderline_probe_warning(agg_healthy_pass))

        # 2) Failed probe (-0.850) with no min_passing_compliance_margin key -> None (negative legacy ignored)!
        agg_legacy_failed = {
            "min_compliance_margin": -0.850,
            "borderline_probes": [],
        }
        self.assertIsNone(_format_borderline_probe_warning(agg_legacy_failed))

        # 3) Failed probe (-0.850) + borderline passing probe (+0.025) -> warns with +0.025, NEVER -0.850!
        agg_borderline = {
            "min_compliance_margin": -0.850,
            "min_passing_compliance_margin": 0.025,
            "borderline_probes": [
                {
                    "task": "t1",
                    "name": "ac_probe",
                    "compliance_rate": 0.875,
                    "min_compliance": 0.85,
                    "margin": 0.025,
                    "is_active_control": True,
                }
            ],
        }
        warn = _format_borderline_probe_warning(agg_borderline)
        self.assertIsNotNone(warn)
        assert warn is not None
        self.assertIn("+0.025", warn)
        self.assertNotIn("-0.850", warn)

        # 4) Legacy positive borderline margin (no min_passing key) still warns
        agg_legacy_pos = {"min_compliance_margin": 0.030, "borderline_probes": []}
        warn_leg = _format_borderline_probe_warning(agg_legacy_pos)
        self.assertIsNotNone(warn_leg)
        assert warn_leg is not None
        self.assertIn("+0.030", warn_leg)


class TestV40RCP15ZeroCellSuiteDowngradeAndShortPanelAdvisory(unittest.TestCase):
    """RC-P1-5: Suite-aware zero_cell downgrade & domain-/library-agnostic short-panel advisory."""

    @staticmethod
    def _rep(score: float, cell_skills: list[float], *, cov: float = 1.0, errors: list[str] | None = None) -> dict:
        return {
            "status": "ok",
            "score": score,
            "coverage": cov,
            "errors": list(errors or ()),
            "cells": [{"cell": f"c{i}", "skill": sk} for i, sk in enumerate(cell_skills)],
        }

    def test_suite_aware_zero_cell_downgrade_and_hard_block_invariants(self) -> None:
        naive_ref = {f"t{i}": self._rep(0.0, [0.0, 0.0, 0.0, 0.0]) for i in range(4)}

        # 1) Isolated noisy task (zero_share=0.50, t_sc=-0.015 >= -0.03, full_cov, no errors)
        #    on suite with strong mean gain (+0.056 >= +0.03) over naive incumbent -> DOWNGRADED to warning!
        reports_ok = {
            "t0": self._rep(0.08, [0.08, 0.09, 0.07, 0.08]),
            "t1": self._rep(0.08, [0.07, 0.08, 0.09, 0.08]),
            "t2": self._rep(0.08, [0.09, 0.08, 0.07, 0.08]),
            "t3": self._rep(-0.015, [0.0, 0.0, -0.02, -0.04]),
        }
        blk, warn = _zero_skill_cell_collapse_split(reports_ok, naive_ref)
        self.assertEqual(blk, [])
        self.assertEqual(len(warn), 1)
        self.assertIn("t3", warn[0])

        # 2) has_errors=True -> HARD-BLOCKED!
        reports_err = {**reports_ok, "t3": self._rep(-0.015, [0.0, 0.0, -0.02, -0.04], errors=["ValueError"])}
        blk_e, _ = _zero_skill_cell_collapse_split(reports_err, naive_ref)
        self.assertEqual(len(blk_e), 1)

        # 3) coverage < 1.0 -> HARD-BLOCKED!
        reports_cov = {**reports_ok, "t3": self._rep(-0.015, [0.0, 0.0, -0.02, -0.04], cov=0.90)}
        blk_c, _ = _zero_skill_cell_collapse_split(reports_cov, naive_ref)
        self.assertEqual(len(blk_c), 1)

        # 4) zero_share > 0.75 (or > 0.50 on negative task) -> HARD-BLOCKED!
        reports_hi = {**reports_ok, "t3": self._rep(-0.015, [0.0, 0.0, 0.0, -0.02])}
        blk_h, _ = _zero_skill_cell_collapse_split(reports_hi, naive_ref)
        self.assertEqual(len(blk_h), 1)

        # 5) Multi-task collapse (2 tasks with zero_share=0.50 and negative score) -> HARD-BLOCKED!
        reports_multi = {
            "t0": self._rep(0.10, [0.10, 0.10, 0.10, 0.10]),
            "t1": self._rep(0.10, [0.10, 0.10, 0.10, 0.10]),
            "t2": self._rep(-0.01, [0.0, 0.0, -0.01, -0.02]),
            "t3": self._rep(-0.01, [0.0, 0.0, -0.01, -0.02]),
        }
        blk_m, _ = _zero_skill_cell_collapse_split(reports_multi, naive_ref)
        self.assertEqual(len(blk_m), 2)

    def test_short_panel_advisory_is_strictly_domain_and_library_agnostic(self) -> None:
        b1 = synthetic_bench()
        n_rows = len(b1.frame.time)
        short_seg = np.arange(n_rows, dtype=np.int64) // 10
        fake_item = {
            "task_id": b1.task.id,
            "stage": "calibration_fit_prefix",
            "step": "1d",
            "columns": ["y"],
            "future_columns": [],
            "values": np.ones((n_rows, 1), dtype=np.float64),
            "time": np.arange(n_rows, dtype=np.int64),
            "segment_id": short_seg,
            "rows": n_rows,
            "spec": {"columns": [{"name": "y", "role": "target"}], "targets": ["y"], "horizons": [1, 2]},
        }
        with patch("ecogym.evolution.evolver.calibration_fit_prefix_data", return_value=fake_item):
            prev = _build_train_prefix_schema_preview([b1])
        adv = str(prev.get("short_panel_advisory") or "")
        self.assertTrue(adv)
        self.assertIn("p90_segment_len", adv)
        for forbidden_tok in (
            "lightgbm", "catboost", "xgboost", "tabm", "realmlp", "chronos",
            "transformer", "microcosm", "greenhouse", "neon", "aquatics",
        ):
            self.assertNotIn(forbidden_tok, adv.lower(), adv)


class TestV40RCP16HFFallbackProvenanceAndIPCLint(unittest.TestCase):
    """RC-P1-6: Host-side HF catalog fallback registry provenance & ipc_calls_per_origin > 1 lint."""

    def test_host_broker_records_hf_catalog_fallback_while_sandbox_stays_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            acq_dir = root / "acquired_models"
            snap_dir = root / "hf_cache_snap"
            snap_dir.mkdir(parents=True)
            (snap_dir / "model.safetensors").write_bytes(b"0" * 64)

            # Verify sandbox env remains strictly HF_HUB_OFFLINE=1 and strips HF_TOKEN
            sb_env = broker_mod._ensure_offline_acquired_env(
                {"HF_TOKEN": "hf_secret_should_never_leak", "PATH": os.environ.get("PATH", "")}
            )
            self.assertEqual(sb_env.get("HF_HUB_OFFLINE"), "1")
            self.assertNotIn("HF_TOKEN", sb_env)

            # Verify host broker atomically records HF catalog fallback in AcquiredResourceRegistry
            arts = artifacts_mod.ArtifactStore(root / "arts")
            cache = cache_mod.ModelCache(root / "cache")
            broker = broker_mod.ModelBroker(device="cpu", cache=cache, artifacts=arts, python_executable=sys.executable)
            try:
                with patch.dict(os.environ, {"ECOGYM_ACQUIRED_MODELS_DIR": str(acq_dir)}):
                    guard = {
                        "hf_fallback_provenance": {
                            "repo_id": "amazon/chronos-3-small",
                            "source": "hf_hub_fallback",
                            "local_path": str(snap_dir),
                            "resolved_revision": "rev123",
                            "device": "cuda",
                        }
                    }
                    rec = broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos3_cov")
                    self.assertIsNotNone(rec)
                    reg = acquire_mod.AcquiredResourceRegistry(acq_dir)
                    saved = reg.get_model("amazon/chronos-3-small")
                    self.assertIsNotNone(saved)
                    assert saved is not None
                    self.assertEqual(saved["repo_id"], "amazon/chronos-3-small")
                    self.assertEqual(saved["reason"], "host_catalog_hf_fallback:chronos3_cov")
                    self.assertEqual(saved["size_bytes"], 64)
                    self.assertEqual(saved["files_count"], 1)
                    self.assertTrue((acq_dir / "registry.json").is_file())
                    # Second call is idempotent
                    self.assertIsNone(broker._record_hf_catalog_fallback_provenance(guard, model_id="chronos3_cov"))
            finally:
                broker.close()

    def test_worker_load_chronos_records_hf_fallback_provenance_when_not_local(self) -> None:
        fake_pipe = object()
        fake_cls = SimpleNamespace(from_pretrained=lambda src, **kw: fake_pipe)
        fake_chronos = SimpleNamespace(BaseChronosPipeline=fake_cls)
        fake_torch = SimpleNamespace(
            float32="float32",
            bfloat16="bfloat16",
            cuda=SimpleNamespace(is_bf16_supported=lambda: False),
        )
        key = "chronos::amazon/chronos-3-small::cpu"
        wm_mod._MODEL_CACHE.pop(key, None)
        wm_mod._MODEL_HF_FALLBACK_INFO.pop(key, None)
        try:
            with (
                patch.dict(sys.modules, {"chronos": fake_chronos, "torch": fake_torch}),
                patch.object(wm_mod, "_resolve_acquired_hf_source", return_value="amazon/chronos-3-small"),
                patch.object(
                    wm_mod,
                    "_resolve_hf_cache_snapshot_info",
                    return_value={"repo_id": "amazon/chronos-3-small", "source": "hf_hub_fallback"},
                ),
            ):
                loaded = wm_mod._load_chronos("amazon/chronos-3-small", "cpu")
            self.assertIs(loaded, fake_pipe)
            self.assertIn(key, wm_mod._MODEL_HF_FALLBACK_INFO)
            self.assertEqual(wm_mod._MODEL_HF_FALLBACK_INFO[key]["repo_id"], "amazon/chronos-3-small")
        finally:
            wm_mod._MODEL_CACHE.pop(key, None)
            wm_mod._MODEL_HF_FALLBACK_INFO.pop(key, None)

    def test_ipc_calls_per_origin_gt_1_emits_non_blocking_library_agnostic_advisory(self) -> None:
        b1 = synthetic_bench()
        rep_9x = {
            b1.task.id: {
                "status": "ok",
                "origins": 10,
                "seconds": 2.0,
                "fit_seconds": 0.2,
                "median_ms_per_origin": 10.0,
                "ipc_calls": 90,
            }
        }
        proj = _project_hidden_runtime(rep_9x, [b1], limits=Limits(), mode_b=True)
        self.assertEqual(proj["blockers"], [])
        self.assertAlmostEqual(proj["worst_ipc_calls_per_origin"], 9.0, places=2)
        adv = str(proj.get("ipc_advisory") or "")
        self.assertTrue(adv)
        self.assertIn("(target, h)", adv)
        self.assertIn(adv, proj["warnings"])
        for ext_lib in ("chronos", "timesfm", "tirex", "tabm", "realmlp", "lightgbm", "torch"):
            self.assertNotIn(ext_lib, adv.lower(), adv)

        rep_1x = {b1.task.id: {**rep_9x[b1.task.id], "ipc_calls": 10}}
        proj_1x = _project_hidden_runtime(rep_1x, [b1], limits=Limits(), mode_b=True)
        self.assertIsNone(proj_1x["ipc_advisory"])


class TestV40RCP21AndP22ModularizeAntipatchEcotkAndExperience(unittest.TestCase):
    """RC-P2-1 & RC-P2-2: pareto_modularize (500L), antipatch f-strings/labels, ecotk staging, stepping-stone noop."""

    def test_pareto_modularize_surfaced_at_500_loc_in_warnings_modules_md_and_brief(self) -> None:
        self.assertEqual(PREDICTOR_MODULARIZE_HINT_LINES, 500)
        starter = evidence_mod.render_modules_starter_guide()
        self.assertIn("pareto_modularize", starter)
        self.assertIn("500", starter)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl = root / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text("\n".join(f"x_{i} = {i}" for i in range(505)) + "\n", encoding="utf-8")
            tw = template_warnings(
                {"t1": {"status": "ok", "coverage": 1.0, "score": 0.2, "seconds": 1.0}},
                {"t1": {"status": "ok", "coverage": 1.0, "score": 0.2}},
                main="t1",
                template_dir=tpl,
                predictor_changed=True,
            )
            self.assertTrue(any("pareto_modularize" in w and "500" in w for w in tw), tw)

            # bloat_warnings mentions pareto_modularize when > TEMPLATE_BLOAT_WARN_LINES
            (tpl / "predictor.py").write_text(
                "\n".join(f"x_{i} = {i}" for i in range(evolver_mod.TEMPLATE_BLOAT_WARN_LINES + 5)) + "\n",
                encoding="utf-8",
            )
            bw = bloat_warnings(root)
            self.assertTrue(any("pareto_modularize" in w for w in bw), bw)

            # brief() surfaces pareto_modularize at >= 500 lines
            b1 = synthetic_bench()
            suite = SuiteSpec(id="synth.mod@1", title="S", train=(b1.task.id,), holdout=(), gates=SuiteGates())
            inc = seed()
            inc_root = root / "inc_500"
            (inc_root / "template").mkdir(parents=True)
            (inc_root / "template" / "predictor.py").write_text(
                "\n".join(f"a_{i} = {i}" for i in range(500)) + "\n", encoding="utf-8"
            )
            fake_inc = SimpleNamespace(
                root=inc_root,
                digest=inc.digest,
                name="inc500",
                summary=inc.summary,
                agent=inc.agent,
            )
            b_txt = brief(
                generation=2,
                suite=suite,
                tasks=[b1.task],
                benches={b1.task.id: b1},
                names=("a",),
                repeats=1,
                episode_minutes=5.0,
                episode_tokens=100_000,
                model="deepseek-chat",
                incumbent=fake_inc,
                limits=Limits(),
                forbidden=(),
                minutes=15.0,
                tokens=200_000,
                deadline=clock.now() + 900.0,
            )
            self.assertIn("pareto_modularize", b_txt)
            self.assertIn("500", b_txt)

    def test_antipatch_scans_joined_str_and_narrows_internal_feature_label_list_fp(self) -> None:
        schema_tokens = ["inoc_alpha_frac", "log_alpha", "chamber_valve"]
        # 1) ast.JoinedStr column-name construction MUST be caught (non-blocking)
        fstr_src = textwrap.dedent(
            """\
            def find_col(stem, cols):
                col = f"inoc_{stem}_frac"
                return col if col in cols else None
            """
        )
        smells_f = antipatch_mod.analyze_patch_smells(
            fstr_src, path="template/predictor.py", schema_tokens=schema_tokens
        )
        self.assertTrue(any(s.kind == "schema_token_hardcoding" for s in smells_f), smells_f)

        # 2) Human-readable log/error f-string with whitespace MUST NOT false-flag
        log_src = textwrap.dedent(
            """\
            def check(val):
                if val is None:
                    raise ValueError(f"missing inoc_alpha_frac value: {val}")
            """
        )
        self.assertEqual(
            antipatch_mod.analyze_patch_smells(log_src, path="template/predictor.py", schema_tokens=schema_tokens),
            [],
        )

        # 3) Internal feature-name diagnostic label lists MUST NOT false-flag short sub-tokens like "inoc"
        label_src = textwrap.dedent(
            """\
            class Design:
                def _names(self):
                    return ["inoc", "fin_members", "lag1_delta"]
                def build(self):
                    feat_names = ["inoc", "fin_members", "ratio"]
                    return feat_names
            """
        )
        self.assertEqual(
            antipatch_mod.analyze_patch_smells(label_src, path="template/predictor.py", schema_tokens=schema_tokens),
            [],
        )

        # 4) Actual schema lookup tuples and membership comparisons MUST STILL be caught
        real_bad = textwrap.dedent(
            """\
            SPECIAL_COLS = ("inoc_alpha_frac", "chamber_valve")
            def pick(name):
                if name in {"inoc_alpha_frac", "log_alpha"}:
                    return True
                return False
            """
        )
        smells_bad = antipatch_mod.analyze_patch_smells(
            real_bad, path="template/predictor.py", schema_tokens=schema_tokens
        )
        self.assertGreaterEqual(len([s for s in smells_bad if s.kind == "schema_token_hardcoding"]), 2, smells_bad)

    def test_variants_auto_stage_unchanged_sibling_template_ecotk(self) -> None:
        b1 = synthetic_bench()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rt = _dummy_runtime(root)
            inc_root = root / "inc_with_ecotk"
            (inc_root / "template" / "ecotk").mkdir(parents=True)
            (inc_root / "template" / "ecotk" / "__init__.py").write_text("", encoding="utf-8")
            (inc_root / "template" / "ecotk" / "custom_math.py").write_text(
                "VAL = 42.0\n", encoding="utf-8"
            )
            (inc_root / "template" / "ecotk" / "override_me.py").write_text(
                "TAG = 'incumbent'\n", encoding="utf-8"
            )
            (inc_root / "template" / "predictor.py").write_text(
                "class Predictor:\n    pass\n", encoding="utf-8"
            )
            fake_inc = SimpleNamespace(root=inc_root, digest="inc_dig", name="inc")
            r_dir = root / "r_ecotk"
            work = r_dir / "work"
            (work / "candidates" / "a").mkdir(parents=True)
            tools = EvolverTools(
                root=r_dir,
                incumbent=fake_inc,
                names=("a",),
                tag="g1",
                smoke=b1,
                runtime=rt,
                limits=Limits(),
                forbidden=(),
                deadline=clock.now() + 600.0,
                usage=lambda: {},
                event=lambda _k, _p: None,
                generation=1,
            )
            # Case 1: Variant omitted ecotk/ completely -> auto-staged from incumbent!
            tpl1 = root / "stage1" / "template"
            tpl1.mkdir(parents=True)
            (tpl1 / "predictor.py").write_text("from ecotk.custom_math import VAL\n", encoding="utf-8")
            self.assertTrue(tools._stage_variant_ecotk(tpl1, tpl1))
            self.assertTrue((tpl1 / "ecotk" / "custom_math.py").is_file())
            self.assertIn("42.0", (tpl1 / "ecotk" / "custom_math.py").read_text(encoding="utf-8"))

            # Case 2: Variant edited one ecotk file -> preserves variant edit and fills missing siblings!
            tpl2 = root / "stage2" / "template"
            (tpl2 / "ecotk").mkdir(parents=True)
            (tpl2 / "ecotk" / "override_me.py").write_text("TAG = 'variant'\n", encoding="utf-8")
            self.assertTrue(tools._stage_variant_ecotk(tpl2, tpl2))
            self.assertIn("variant", (tpl2 / "ecotk" / "override_me.py").read_text(encoding="utf-8"))
            self.assertTrue((tpl2 / "ecotk" / "custom_math.py").is_file())

    def test_experience_distinguishes_stepping_stone_ceteris_paribus_noop_in_playbook_summary(self) -> None:
        # Replay MC2 Mode A Gen 7: g6a beats incumbent by +0.0112; g7b (base=g6a) adds +0.0003 over g6a
        # (+0.0115 over incumbent >= min_delta=0.005), while g7a (base=incumbent) is a true incumbent noop!
        inc_t = {"t1": 0.300, "t2": 0.300, "t3": 0.300, "t4": 0.300}
        g6a_t = {"t1": 0.312, "t2": 0.311, "t3": 0.311, "t4": 0.311}
        g7b_t = {"t1": 0.3123, "t2": 0.3113, "t3": 0.3113, "t4": 0.3113}
        g7a_t = {"t1": 0.3001, "t2": 0.3000, "t3": 0.2999, "t4": 0.3000}

        def _dec(inc_map: dict[str, float], cand_map: dict[str, float], interval: list[float]) -> dict:
            tasks = []
            for tid, inc_v in inc_map.items():
                cv = cand_map[tid]
                tasks.append({"task": tid, "incumbent": inc_v, "candidate": cv, "delta": round(cv - inc_v, 6)})
            mean_d = sum(t["delta"] for t in tasks) / len(tasks)
            return {
                "delta": round(mean_d, 6),
                "min_delta": 0.005,
                "interval": interval,
                "reason": "interval_crosses_zero",
                "tasks": tasks,
            }

        view = {
            "run_id": "evo:v40-step-noop",
            "seed": {"digest": "s0", "name": "seed"},
            "incumbent": "s0",
            "rounds": [
                {
                    "generation": 6,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g6a",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "外生特征融合",
                            "changes": [{"path": "template/predictor.py", "patch": "+known_future_columns = []\n"}],
                            "smoke": {"score": 0.312, "incumbent_score": 0.300},
                            "decision": _dec(inc_t, g6a_t, [-0.001, 0.020]),
                        }
                    ],
                    "episodes": [],
                },
                {
                    "generation": 7,
                    "incumbent": "s0",
                    "finished": True,
                    "candidates": [
                        {
                            "name": "a",
                            "digest": "d_g7a",
                            "parent": "s0",
                            "status": "not_adopted",
                            "summary": "无增量微调",
                            "changes": [{"path": "template/predictor.py", "patch": "+noop_const = 1.0\n"}],
                            "smoke": {"score": 0.3001, "incumbent_score": 0.300},
                            "decision": _dec(inc_t, g7a_t, [-0.005, 0.005]),
                        },
                        {
                            "name": "b",
                            "digest": "d_g7b",
                            "parent": "s0",
                            "base": {"label": "g6a", "digest": "d_g6a"},
                            "status": "not_adopted",
                            "summary": "在 g6a 踏脚石上增加 age 特征",
                            "changes": [{"path": "template/predictor.py", "patch": "+seasonal_anchor = 1.0\n"}],
                            "smoke": {"score": 0.3123, "incumbent_score": 0.300},
                            "decision": _dec(inc_t, g7b_t, [-0.001, 0.021]),
                        },
                    ],
                    "episodes": [],
                },
            ],
        }
        recs = experience_mod.build_attribution_records(view)
        rec_7a = next(r for r in recs if r["label"] == "g7a")
        rec_7b = next(r for r in recs if r["label"] == "g7b")
        self.assertEqual(rec_7a["verdict"], experience_mod.VERDICT_INEFFECTIVE_NOOP)
        self.assertFalse(rec_7a.get("stepping_stone_noop", False))
        self.assertEqual(rec_7b["verdict"], experience_mod.VERDICT_INEFFECTIVE_NOOP)
        self.assertTrue(rec_7b.get("stepping_stone_noop"))
        self.assertTrue(any("踏脚石增量空改" in fl for fl in rec_7b["verdict_flags"]), rec_7b["verdict_flags"])

        delta = experience_mod.curate_round_deltas(view, 7)
        self.assertIsNotNone(delta)
        assert delta is not None
        summary = delta["summary"]
        self.assertEqual(summary["stepping_stone_noop_count"], 1)
        self.assertEqual(summary["stepping_stone_noops"][0]["label"], "g7b")
        self.assertEqual(summary["stepping_stone_noops"][0]["base_label"], "g6a")
        self.assertGreaterEqual(summary["stepping_stone_noops"][0]["incumbent_delta"], 0.011)
        self.assertEqual(summary["verdicts_detail"]["INEFFECTIVE_NOOP_STEPPING_STONE"], 1)
        self.assertEqual(summary["verdicts_detail"]["INEFFECTIVE_NOOP_INCUMBENT"], 1)


class TestV40HardeningGatewayBriefAndLimiterIsolation(unittest.TestCase):
    """Targeted regressions for V40 hardening P1 #4, P1 #6, and P1 #8."""

    def test_p1_4_throttle_cap_saturated_monotonicity_preserved_with_decoupled_1200s_caps(self) -> None:
        """P1 #4: V32 G4 monotonicity (False at 700 < 810, True at >=810) across all hard_comp values."""

        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 1000.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "g4_v40.jsonl", deadline=t0 + 1800.0)
            GatewayTimeouts().apply(gw, base_budget=1800.0)
            try:
                gw.answered = 3
                for hc in (0.0, 300.0, 600.0, 900.0):
                    gw._stalled_spans = [(t0, t0 + hc)] if hc > 0 else []
                    # Below 0.90 * throttle_cap (700 < 810): MUST be False monotonically!
                    gw.throttle_excess_seconds = 700.0
                    gw._throttle_events = [(t0 + 900.0, 700.0)]
                    self.assertFalse(gw.throttle_cap_saturated(include_ongoing=False), f"700s at hc={hc}")
                    # At/above 0.90 * throttle_cap (810, 850): MUST be True monotonically!
                    for ex in (810.0, 850.0):
                        gw.throttle_excess_seconds = ex
                        gw._throttle_events = [(t0 + 900.0, ex)]
                        self.assertTrue(gw.throttle_cap_saturated(include_ongoing=False), f"{ex}s at hc={hc}")
                # Decoupled 600 + 600 = 1200s cap stays intact!
                gw._stalled_spans = [(t0, t0 + 750.0)]
                gw.throttle_excess_seconds = 850.0
                gw._throttle_events = [(t0 + 900.0, 850.0)]
                self.assertAlmostEqual(gw.hard_stall_compensated_seconds(include_ongoing=False), 600.0, places=2)
                self.assertAlmostEqual(gw.throttle_compensated_seconds(include_ongoing=False), 600.0, places=2)
                self.assertAlmostEqual(gw.compensated_seconds(include_ongoing=False), 1200.0, places=2)
            finally:
                gw.close()

    def test_p1_6_mode_b_brief_stays_under_10k_with_pareto_modularize_rules(self) -> None:
        """P1 #6: Full Mode B brief() stays <= 10,000 chars while keeping all pareto_modularize rules."""

        from ecogym.episodes.models import ModelToolsConfig, ModelToolsContext
        from ecogym.episodes.models.artifacts import ArtifactStore
        from ecogym.harness import resolve as resolve_harness
        from ecogym.task.suite import SuiteGates, SuiteSpec
        from tests.ecogym.helpers import synthetic_frame

        all_b = [synthetic_bench(frame=synthetic_frame(days=30, seed=10 + i)) for i in range(6)]
        tasks = [b.task for b in all_b]
        benches = {b.task.id: b for b in all_b}
        suite = SuiteSpec(
            id="v40.brief@1",
            title="V40",
            train=tuple(t.id for t in tasks),
            holdout=(),
            gates=SuiteGates(
                confidence=0.95,
                min_delta=0.005,
                task_cap=0.05,
                require_probes=True,
                min_probe_pass_rate=0.70,
                probe_regression_tol=0.02,
                max_diagnostic_violation_rate=0.05,
            ),
        )
        inc = resolve_harness("seed")
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ModelToolsContext.from_config(
                ModelToolsConfig(
                    model_tools_enabled=True,
                    model_pretrained_enabled=True,
                    model_training_enabled=True,
                    model_acquire_enabled=True,
                ),
                run_id="evo:v40_brief_cap",
                generation=3,
                artifacts=ArtifactStore(Path(tmp) / "arts"),
            )
            md = brief(
                generation=3,
                suite=suite,
                tasks=tasks,
                benches=benches,
                names=("a", "b"),
                repeats=2,
                episode_minutes=35.0,
                episode_tokens=1_000_000,
                model=None,
                incumbent=inc,
                limits=Limits(),
                forbidden=("term_x",),
                minutes=60.0,
                tokens=6_000_000,
                deadline=clock.now() + 3600.0,
                archived={"g1a": inc, "g2a": inc},
                has_crossover_brief=True,
                has_data_atlas=True,
                has_experience_bank=True,
                has_attribution_ledger=True,
                has_lineage_chain=True,
                has_trial_journal=True,
                model_context=ctx,
                has_model_artifacts=True,
                has_model_trainers=True,
                model_artifact_count=2,
                has_acquired_resources=True,
                model_acquire_enabled=True,
                stagnant_rounds=2,
                acquired_resource_count=1,
                agent_local_baseline={tasks[0].id: 0.22},
                has_sibling_screens=True,
                unused_acquired_packages=["custom_pkg==1.0.0"],
                is_model_family_branch=True,
            )
            self.assertLessEqual(len(md), 10_000, f"Full Mode B brief exceeded 10,000 chars: {len(md)}")
            for tok in ("pareto_modularize", "500", "15%", 'scope="predictor"', "rank 1"):
                self.assertIn(tok, md)

    def test_p1_8_gateway_close_evicts_idle_loopback_limiter_without_touching_remote_pools(self) -> None:
        """P1 #8: Closing a loopback Gateway clears its idle _UPSTREAM_LIMITERS entry so slow-wait never leaks."""

        remote_key = ("https", "v40-remote-pool.invalid", 443, "")
        with patch.dict(gw_mod._UPSTREAM_LIMITERS, {}, clear=True):
            remote_lim = _limiter_for(remote_key)
            with tempfile.TemporaryDirectory() as tmp:
                gw = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "loopback_clean.jsonl",
                    upstream="http://127.0.0.1:45123",
                )
                loop_key = gw.pool_key(urlparse("http://127.0.0.1:45123"))
                loop_lim = _limiter_for(loop_key)
                loop_lim.record_slow_wait(900.0)
                # While open, slow-wait paces effective_dispatch_concurrency down
                self.assertLess(effective_dispatch_concurrency(12), 12)
                gw.close()
                # Loopback limiter evicted on close -> no leak into subsequent tests!
                self.assertNotIn(loop_key, gw_mod._UPSTREAM_LIMITERS)
                self.assertEqual(effective_dispatch_concurrency(12), 12)
                # Remote non-loopback limiter remains untouched!
                self.assertIs(gw_mod._UPSTREAM_LIMITERS.get(remote_key), remote_lim)


if __name__ == "__main__":
    unittest.main()
