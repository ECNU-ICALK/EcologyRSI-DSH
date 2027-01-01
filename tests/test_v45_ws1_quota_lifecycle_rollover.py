"""V45 Workstream 1 regression tests:
- LC-1: Permanent billing/quota 429 classification vs transient rate limiting (providers, gateway,
  ServiceGate realistic recovery probes, verify_holdout circuit breaker + scored-episode preservation,
  and loop.py B8 mass provider_starved/quota pause).
- LC-3: VM-aware deadline clamping (start/resume/rollover) and safe same-VM rollover deferral.
- LC-4: Mid-round deadline_relay_checkpoint converted to clean wall_clock_deadline finish.
- LC-5: Active round wall_seconds emission/downtime exclusion and realistic low-concurrency wave bound.
- LC-6a/b/c & LC-8: Prompt cross-VM stale detection, evolutions() observability fields,
  holdout-incomplete unblock, and Service._launch rollover handoff guard against premature release_idle.
"""

from __future__ import annotations

import copy
import http.server
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import providers
from ecogym.episodes.gateway import Gateway, _UpstreamLimiter
from ecogym.episodes.judge import JUDGE_PROTOCOL, file_digest, save_predictions
from ecogym.episodes.workspace import SCORED_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.evolution import lifecycle
from ecogym.evolution import verify as verify_mod
from ecogym.evolution.lifecycle import ModelHealth, ServiceDown, ServiceGate, stale
from ecogym.evolution.loop import (
    Evolution,
    EvolveConfig,
    _DeadlineWindDown,
    _round_wall_duration_seconds,
    estimate_upcoming_round_seconds,
)
from ecogym.harness import Harness
from ecogym.kernel.ledger import Ledger
from ecogym.service import ApiError, Service
from ecogym.solvers.base import Genome
from ecogym.task.suite import SuiteGates
from tests.ecogym.helpers import synthetic_bench, synthetic_frame, synthetic_task

INK_POINT_429_BODY = json.dumps({
    "error": {
        "message": "Not enough Ink-Point balance for this model.",
        "type": "quota_exceeded",
        "param": None,
        "code": "quota_exceeded",
    }
})
TRANSIENT_429_BODY = json.dumps({
    "error": {
        "message": "Rate limit reached for requests per minute.",
        "type": "rate_limit_exceeded",
        "code": "rate_limit_exceeded",
    }
})


def _make_harness(root: Path, *, name: str = "h") -> Harness:
    root.mkdir(parents=True, exist_ok=True)
    (root / "template").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "template" / "predictor.py").write_text(
        "class Predictor:\n"
        "    def fit(self, history, spec): return self\n"
        "    def predict(self, history, future, spec): return {}\n",
        encoding="utf-8",
    )
    (root / "instructions.md").write_text("Follow protocol.\n", encoding="utf-8")
    (root / "memory" / "lessons.md").write_text("# Notes\n", encoding="utf-8")
    (root / "harness.toml").write_text(
        f'name = "{name}"\nsummary = "{name}"\n\n[agent]\nmodel = "deepseek-v4-pro"\n',
        encoding="utf-8",
    )
    return Harness.load(root)


def _make_eval(bench, target_skill: float = 0.25) -> Evaluation:
    stage = bench.stage(SCORED_STAGE)
    obs = stage.observed
    base = stage.baseline
    pred = obs + (base - obs) * max(0.05, 1.0 - float(target_skill))
    return Evaluation(Genome("m", {}), stage, pred, np.zeros(len(stage.cells), dtype=int))


def _seed_finished_rollover_run(
    ledger_path: Path,
    run_id: str,
    *,
    suite_id: str = "syn.suite@1",
    seed_digest: str = "1" * 64,
    incumbent_digest: str = "2" * 64,
    planned_generations: int = 10,
    last_generation: int = 2,
    auto_rollover: bool = True,
    rollover_index: int = 0,
    max_rollovers: int = 8,
    auto_verify_on_finish: bool = True,
    holdout_tasks: int = 2,
    holdout_verified: bool = True,
    reason: str = "wall_clock_deadline",
    label: str = "GH1 Mode B",
) -> None:
    cfg = EvolveConfig(
        suite=suite_id,
        harness=seed_digest,
        generations=planned_generations,
        concurrency=8,
        repeats=2,
        auto_verify_on_finish=auto_verify_on_finish,
        auto_rollover=auto_rollover,
        rollover_session_hours=24.0,
        max_rollovers=max_rollovers,
        rollover_index=rollover_index,
    )
    with Ledger(ledger_path) as db:
        db.append(run_id, "evolve_started", {
            "label": label,
            "config": cfg.to_dict(),
            "auto_rollover": auto_rollover,
            "rollover_session_hours": 24.0,
            "max_rollovers": max_rollovers,
            "rollover_index": rollover_index,
            "suite": {"id": suite_id, "train": ["syn:t0"], "holdout_tasks": holdout_tasks},
            "seed": {"digest": seed_digest, "name": "seed", "behavior": "b_seed"},
        })
        db.append(run_id, "round_started", {"generation": last_generation, "incumbent": seed_digest})
        db.append(run_id, "round_finished", {
            "generation": last_generation,
            "incumbent": incumbent_digest,
            "adopted": "a" if incumbent_digest != seed_digest else None,
            "outcome": "adopted" if incumbent_digest != seed_digest else "kept",
        })
        db.append(run_id, "evolve_finished", {
            "seed": seed_digest,
            "final": incumbent_digest,
            "ended_early": True,
            "reason": reason,
            "planned_generations": planned_generations,
            "last_generation": last_generation,
        })
        if holdout_verified:
            db.append(run_id, "holdout_verified", {
                "complete": True,
                "decision": {"adopted": True, "delta": 0.05, "interval": [0.01, 0.09], "reason": "improved"},
            })


class TestLC1QuotaClassificationAndGateway(unittest.TestCase):
    """LC-1: Classify billing/quota 429 vs transient rate limits and wire Gateway -> ServiceGate immediately."""

    def test_is_quota_exhausted_error_distinguishes_billing_from_transient_and_internal(self) -> None:
        self.assertTrue(providers.is_quota_exhausted_error(429, INK_POINT_429_BODY))
        self.assertTrue(providers.is_quota_exhausted_error(None, f"429: {INK_POINT_429_BODY}"))
        self.assertTrue(providers.is_quota_exhausted_error(429, '{"error":{"code":"insufficient_quota"}}'))
        self.assertTrue(
            providers.is_quota_exhausted_error(429, '{"error":{"message":"Your credit balance is too low"}}')
        )
        self.assertTrue(providers.is_quota_exhausted_error(429, "账户余额不足，请充值"))
        self.assertTrue(providers.is_quota_exhausted_error(402, "Payment Required"))

        # Transient RPM/TPM rate limits MUST remain False
        self.assertFalse(providers.is_quota_exhausted_error(429, TRANSIENT_429_BODY))
        self.assertFalse(providers.is_quota_exhausted_error(429, "Too Many Requests"))
        self.assertFalse(providers.is_quota_exhausted_error(503, "Service Unavailable"))

        # Internal EcoGym synthetic 429 messages MUST remain False
        self.assertFalse(
            providers.is_quota_exhausted_error(
                429, "session quota exhausted: the session deadline has passed"
            )
        )
        self.assertFalse(providers.is_quota_exhausted_error(429, "429: local upstream queue busy"))

    def test_gateway_billing_429_skips_retries_preserves_aimd_and_trips_service_gate(self) -> None:
        hits: list[dict[str, str]] = []
        mode = {"kind": "quota"}

        class _UpstreamHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                hits.append({"kind": mode["kind"], "path": self.path})
                if mode["kind"] == "quota":
                    body = INK_POINT_429_BODY.encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif mode["kind"] == "transient" and len(hits) == 1:
                    body = TRANSIENT_429_BODY.encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "0.02")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = json.dumps({
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def log_message(self, *_a) -> None:
                pass

        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
        up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        up_thread.start()
        up_port = upstream.server_address[1]

        try:
            with tempfile.TemporaryDirectory() as tmp:
                logs: list[tuple[str, dict]] = []
                health = ModelHealth("v45test/quota-gw")
                gate = ServiceGate("v45test/quota-gw", 60.0, lambda k, b: logs.append((k, b)), health=health)

                gw = Gateway(
                    key="real-key",
                    token="tok-q",
                    log_path=Path(tmp) / "gw.jsonl",
                    upstream=f"http://127.0.0.1:{up_port}",
                    chat="/deepseek",
                    upstream_retry_max_attempts=3,
                    upstream_retry_base_delay=0.02,
                    upstream_retry_max_delay=0.05,
                    service_gate=gate,
                ).start()
                try:
                    import urllib.error
                    import urllib.request

                    req = urllib.request.Request(
                        f"http://127.0.0.1:{gw.port}/deepseek/chat/completions",
                        data=json.dumps({"model": "m1", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                        headers={"Authorization": "Bearer tok-q", "Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req, timeout=5)
                    self.assertEqual(ctx.exception.code, 429)
                    err_body = ctx.exception.read().decode("utf-8")
                    self.assertIn("Ink-Point", err_body)

                    # 1) ZERO wasted retries on permanent billing 429!
                    self.assertEqual(len(hits), 1)
                    # 2) Structured telemetry recorded on Gateway!
                    self.assertTrue(gw.quota_exhausted)
                    self.assertEqual(gw.quota_exhausted_calls, 1)
                    self.assertTrue(gw.to_dict()["quota_exhausted"])
                    # 3) AIMD limiter was NOT poisoned!
                    up_entry = gw.upstream_for("/deepseek/chat/completions")
                    assert up_entry is not None
                    pk = gw.pool_key(up_entry[1][0])
                    limiter = gateway_mod._limiter_for(pk)
                    self.assertIsInstance(limiter, _UpstreamLimiter)
                    self.assertEqual(limiter.consecutive_429, 0)
                    # 4) ServiceGate immediately entered outage mode with quota_exhausted=True!
                    self.assertTrue(gate.is_down)
                    self.assertTrue(gate.quota_exhausted)
                    outage_starts = [b for k, b in logs if k == "outage_started"]
                    self.assertEqual(len(outage_starts), 1)
                    self.assertTrue(outage_starts[0].get("quota_exhausted"))
                finally:
                    gw.close()

                # Now verify transient RPM 429 STILL retries transparently and succeeds!
                hits.clear()
                mode["kind"] = "transient"
                gw2 = Gateway(
                    key="real-key",
                    token="tok-t",
                    log_path=Path(tmp) / "gw2.jsonl",
                    upstream=f"http://127.0.0.1:{up_port}",
                    chat="/deepseek",
                    upstream_retry_max_attempts=3,
                    upstream_retry_base_delay=0.02,
                    upstream_retry_max_delay=0.05,
                ).start()
                try:
                    import urllib.request

                    req2 = urllib.request.Request(
                        f"http://127.0.0.1:{gw2.port}/deepseek/chat/completions",
                        data=json.dumps({"model": "m1", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                        headers={"Authorization": "Bearer tok-t", "Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload["choices"][0]["message"]["content"], "ok")
                    self.assertEqual(len(hits), 2)
                    self.assertFalse(gw2.quota_exhausted)
                finally:
                    gw2.close()
        finally:
            upstream.shutdown()
            upstream.server_close()


class TestLC1ServiceGateQuotaProbeAndRecovery(unittest.TestCase):
    """LC-1: ServiceGate never lets a 16-token ping falsely clear a billing/quota outage."""

    def test_quota_confirm_skips_16_token_ping_and_recovers_only_on_realistic_probes(self) -> None:
        logs: list[tuple[str, dict]] = []
        health = ModelHealth("v45test/ink-balance", recovery_required_probes=2)
        gate = ServiceGate("v45test/ink-balance", 10.0, lambda k, b: logs.append((k, b)), health=health)

        probe_calls: list[dict] = []

        def _fake_answers(ref: str, *, context_chars: int = 0, max_tokens: int = 16, quota_probe: bool = False):
            probe_calls.append({
                "ref": ref,
                "context_chars": context_chars,
                "max_tokens": max_tokens,
                "quota_probe": quota_probe,
            })
            # Reproduce residual Ink-Point balance: tiny 16-token ping ALWAYS passes HTTP 200!
            if context_chars < 1000 or max_tokens <= 16:
                return "ok", "ok"
            # Realistic probe fails until balance is topped up on call #3!
            if len(probe_calls) <= 2:
                return "down", f"quota_exhausted (429): {INK_POINT_429_BODY}"
            return "ok", "ok"

        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.01),
            patch.object(lifecycle, "PROBE_MAX_EVERY", 0.02),
            patch.object(lifecycle, "RECOVERY_CONFIRM_DELAY", 0.01),
            patch("ecogym.evolution.lifecycle.providers.answers", side_effect=_fake_answers),
        ):
            # confirm() MUST enter outage directly without calling 16-token ping to dismiss it!
            entered = gate.confirm(f"429: {INK_POINT_429_BODY}")
            self.assertTrue(entered)
            self.assertEqual(probe_calls, [], "confirm() on quota_exhausted must NOT let a 16-token ping override it")
            self.assertTrue(gate.is_down)
            self.assertTrue(gate.quota_exhausted)
            self.assertEqual(logs[0][0], "outage_started")
            self.assertTrue(logs[0][1].get("quota_exhausted"))

            # wait() sleeps and sends ONLY realistic recovery probes until balance is topped up!
            cancel = threading.Event()
            gate.wait(cancel)
            self.assertFalse(gate.is_down)
            self.assertGreaterEqual(len(probe_calls), 4)
            for call in probe_calls:
                self.assertTrue(call["quota_probe"])
                self.assertGreaterEqual(call["context_chars"], providers.QUOTA_RECOVERY_CONTEXT_CHARS)
                self.assertGreaterEqual(call["max_tokens"], providers.QUOTA_RECOVERY_MAX_TOKENS)
            ended = [b for k, b in logs if k == "outage_ended"]
            self.assertEqual(len(ended), 1)
            self.assertTrue(ended[0]["recovered"])
            self.assertTrue(ended[0].get("quota_exhausted"))

    def test_quota_outage_timeout_raises_service_down_with_quota_exhausted_flag(self) -> None:
        logs: list[tuple[str, dict]] = []
        health = ModelHealth("v45test/ink-timeout", recovery_required_probes=2)
        gate = ServiceGate("v45test/ink-timeout", 0.06, lambda k, b: logs.append((k, b)), health=health)

        with (
            patch.object(lifecycle, "PROBE_EVERY", 0.01),
            patch.object(lifecycle, "PROBE_MAX_EVERY", 0.02),
            patch(
                "ecogym.evolution.lifecycle.providers.answers",
                return_value=("down", "quota_exhausted (429): Not enough Ink-Point balance"),
            ),
        ):
            self.assertTrue(gate.confirm(f"429: {INK_POINT_429_BODY}"))
            with self.assertRaises(ServiceDown) as ctx:
                gate.wait(threading.Event())
            self.assertTrue(ctx.exception.outage)
            self.assertTrue(ctx.exception.quota_exhausted)

    def test_providers_answers_quota_probe_sends_realistic_body_and_returns_down_on_429(self) -> None:
        seen_bodies: list[dict] = []

        class _QuotaServer(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                seen_bodies.append(json.loads(self.rfile.read(length).decode("utf-8")))
                body = INK_POINT_429_BODY.encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a) -> None:
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuotaServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            route = providers.Route(
                provider="ink",
                name="Ink",
                api="openai-completions",
                base_url=f"http://127.0.0.1:{srv.server_address[1]}",
                key_env="TEST_INK_KEY",
                models=("m1",),
            )
            with (
                patch.object(providers, "resolve", return_value=(route, "m1")),
                patch.object(providers, "has_secret", return_value=True),
                patch.object(providers, "resolve_secret", return_value="sk-test"),
            ):
                state, detail = providers.answers("ink/m1", quota_probe=True, timeout=5.0)
            self.assertEqual(state, "down")
            self.assertIn("quota_exhausted", detail)
            self.assertEqual(len(seen_bodies), 1)
            self.assertGreaterEqual(seen_bodies[0]["max_tokens"], providers.QUOTA_RECOVERY_MAX_TOKENS)
            self.assertGreaterEqual(
                len(seen_bodies[0]["messages"][0]["content"]), providers.QUOTA_RECOVERY_CONTEXT_CHARS
            )
        finally:
            srv.shutdown()
            srv.server_close()


class TestLC1HoldoutCircuitBreakerAndRoundStarvation(unittest.TestCase):
    """LC-1 holdout circuit breaker & loop.py B8 mass provider_starved/quota pause."""

    def test_verify_holdout_quota_circuit_breaker_preserves_scored_and_resumes_cleanly(self) -> None:
        h0 = synthetic_task(id="syn.hold0@1", dataset="dh")
        h1 = synthetic_task(id="syn.hold1@1", dataset="dh")
        b0 = synthetic_bench(task=h0, frame=synthetic_frame(days=90, seed=11))
        b1 = synthetic_bench(task=h1, frame=synthetic_frame(days=90, seed=22))
        benches_map = {h0.id: b0, h1.id: b1}
        suite = SimpleNamespace(
            id="syn.ho_cb@1",
            digest="sdig_cb",
            train=(),
            holdout=(h0.id, h1.id),
            tasks=lambda kind="train": [h0, h1] if kind == "holdout" else [],
            gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        cfg = EvolveConfig(
            suite=suite.id,
            generations=1,
            minutes=5.0,
            repeats=1,
            retries=2,  # Without circuit breaker: 4 slots * 3 attempts = 12 episodes!
            concurrency=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            with Ledger(lp) as db:
                db.append("evo:ho_cb", "evolve_started", {
                    "seed": {"digest": "d_seed"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": [], "holdout": [h0.id, h1.id]},
                    "config": cfg.to_dict(),
                })
                db.append("evo:ho_cb", "evolve_finished", {"final": "d_fin"})

            calls_wave1: list[tuple[str, str]] = []

            def _record_episode_in_ledger(
                ep_id: str, ep_cfg, bench, score_val: float, npz_path: Path
            ) -> dict:
                ev = _make_eval(bench, score_val)
                save_predictions(npz_path, bench, ev)
                p_dig = file_digest(npz_path)
                with Ledger(lp) as db:
                    db.append(ep_id, "episode_started", {
                        "task_id": ep_cfg.task,
                        "harness": {"digest": ep_cfg.harness},
                        "model": ep_cfg.model,
                        "minutes": ep_cfg.minutes,
                        "tokens": ep_cfg.tokens,
                        "local_selection": ep_cfg.local_selection,
                        "require_probes": ep_cfg.require_probes,
                        "context": dict(ep_cfg.context or {}),
                    })
                    db.append(ep_id, "episode_scored", {
                        "status": "ok",
                        "score": score_val,
                        "predictions": npz_path.name,
                        "predictions_digest": p_dig,
                        "judge_protocol": JUDGE_PROTOCOL,
                    })
                    db.append(ep_id, "episode_finished", {
                        "status": "finished",
                        "score": score_val,
                        "trajectory": {"dir": str(npz_path.parent)},
                    })
                return {
                    "episode": ep_id,
                    "status": "finished",
                    "score": score_val,
                    "predictions": str(npz_path),
                    "scored": {
                        "status": "ok",
                        "score": score_val,
                        "predictions_digest": p_dig,
                        "judge_protocol": JUDGE_PROTOCOL,
                    },
                }

            def _wave1_run_episode(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                calls_wave1.append((ep_cfg.harness, ep_cfg.task))
                if len(calls_wave1) == 1:
                    return _record_episode_in_ledger(
                        "ep:ho_ok_1", ep_cfg, bench, 0.295, root / "ho_ok_1.npz"
                    )
                # Job #2 hits permanent Ink-Point 429!
                return {
                    "episode": f"ep:ho_429_{len(calls_wave1)}",
                    "status": "infra_failed",
                    "score": None,
                    "predictions": None,
                    "upstream_error": f"429: {INK_POINT_429_BODY}",
                    "quota_exhausted": True,
                    "scored": {},
                }

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_wave1_run_episode),
            ):
                body1 = verify_mod.verify_holdout(lp, "evo:ho_cb", concurrency=1)

            # Circuit breaker stopped immediately on job #2 (total calls == 2, NOT 12!)
            self.assertEqual(len(calls_wave1), 2)
            self.assertFalse(body1["complete"])
            self.assertTrue(body1.get("quota_exhausted"))
            self.assertEqual(body1.get("aborted_reason"), "quota_exhausted")
            self.assertIn("Ink-Point", body1.get("quota_error", ""))
            # Already-scored job #1 (seed on h0) is PRESERVED!
            seed_h0 = body1["versions"]["seed"]["episodes"][h0.id]
            self.assertEqual(seed_h0["episode"], "ep:ho_ok_1")
            self.assertAlmostEqual(seed_h0["score"], 0.295, places=4)
            self.assertTrue(all(m["reason"] == "quota_exhausted" for m in body1["missing"]))

            # Wave 2 (after Ink-Point top-up): reuses ep:ho_ok_1 and runs ONLY the 3 remaining slots!
            calls_wave2: list[tuple[str, str]] = []

            def _wave2_run_episode(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                calls_wave2.append((ep_cfg.harness, ep_cfg.task))
                idx = len(calls_wave2)
                sc = 0.295 if ep_cfg.harness == "d_seed" else 0.36
                return _record_episode_in_ledger(
                    f"ep:ho_ok_w2_{idx}", ep_cfg, bench, sc, root / f"ho_ok_w2_{idx}.npz"
                )

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "task_spec", side_effect=lambda tid: {h0.id: h0, h1.id: h1}[tid]),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_wave2_run_episode),
            ):
                body2 = verify_mod.verify_holdout(lp, "evo:ho_cb", concurrency=1)

            self.assertEqual(len(calls_wave2), 3, "Must reuse already-scored slot from wave 1!")
            self.assertTrue(body2["complete"])
            self.assertNotIn("quota_exhausted", body2)
            self.assertEqual(body2["versions"]["seed"]["episodes"][h0.id]["episode"], "ep:ho_ok_1")
            self.assertTrue(body2["versions"]["seed"]["episodes"][h0.id]["reused"])

    def test_verify_holdout_service_down_exception_trips_breaker_preserving_scored(self) -> None:
        h0 = synthetic_task(id="syn.sd0@1", dataset="dh")
        h1 = synthetic_task(id="syn.sd1@1", dataset="dh")
        b0 = synthetic_bench(task=h0, frame=synthetic_frame(days=90, seed=31))
        b1 = synthetic_bench(task=h1, frame=synthetic_frame(days=90, seed=32))
        benches_map = {h0.id: b0, h1.id: b1}
        suite = SimpleNamespace(
            id="syn.ho_sd@1",
            digest="sdig_sd",
            train=(),
            holdout=(h0.id, h1.id),
            tasks=lambda kind="train": [h0, h1] if kind == "holdout" else [],
            gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        cfg = EvolveConfig(suite=suite.id, generations=1, minutes=5.0, repeats=1, retries=2, concurrency=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            with Ledger(lp) as db:
                db.append("evo:ho_sd", "evolve_started", {
                    "seed": {"digest": "d_seed"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": [], "holdout": [h0.id, h1.id]},
                    "config": cfg.to_dict(),
                })
                db.append("evo:ho_sd", "evolve_finished", {"final": "d_fin"})

            calls = 0

            def _fake_ep(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                nonlocal calls
                calls += 1
                if calls == 1:
                    ev = _make_eval(bench, 0.31)
                    npz = root / "sd_ok.npz"
                    save_predictions(npz, bench, ev)
                    p_dig = file_digest(npz)
                    return {
                        "episode": "ep:sd_ok",
                        "status": "finished",
                        "score": 0.31,
                        "predictions": str(npz),
                        "scored": {
                            "status": "ok",
                            "score": 0.31,
                            "predictions_digest": p_dig,
                            "judge_protocol": JUDGE_PROTOCOL,
                        },
                    }
                raise ServiceDown("429: Not enough Ink-Point balance", outage=True, quota_exhausted=True)

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_fake_ep),
            ):
                body = verify_mod.verify_holdout(lp, "evo:ho_sd", concurrency=1)

            self.assertEqual(calls, 2)
            self.assertFalse(body["complete"])
            self.assertTrue(body.get("quota_exhausted"))
            self.assertEqual(body["versions"]["seed"]["episodes"][h0.id]["episode"], "ep:sd_ok")

    def test_loop_mass_provider_starved_pauses_instead_of_emitting_partial_missing_tasks(self) -> None:
        tasks = [synthetic_task(id=f"syn:t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="syn_b8",
            title="syn_b8",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_b8",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            inc_h = _make_harness(root / "inc", name="inc")
            cand_h = _make_harness(root / "cand", name="cand")
            cfg = EvolveConfig(
                suite="syn_b8",
                generations=2,
                candidates=1,
                repeats=2,
                relay_stages=1,
                outage_minutes=5.0,
                auto_fast_track=False,
                reuse_incumbent=False,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {}
            run_id = "evo:b8_starved"
            with Ledger(lp) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": inc_h.digest, "name": "seed"},
                    "suite": {"id": "syn_b8", "digest": "sd_b8", "train": [t.id for t in tasks]},
                    "config": cfg.to_dict(),
                })
                db.append(run_id, "round_started", {"generation": 0, "incumbent": inc_h.digest})
                db.append(run_id, "round_finished", {"generation": 0, "incumbent": inc_h.digest, "outcome": "baseline"})

            # Half finished, half hit provider_starved + Ink-Point 429 (reproducing v44_mc2_mode_b G3).
            starved_entries = []
            for idx, task in enumerate(tasks):
                for rep in range(2):
                    if idx < 2:
                        starved_entries.append({
                            "episode": f"ep:ok:inc:{idx}:{rep}", "task": task.id, "harness": inc_h.digest,
                            "role": "incumbent", "candidate": None, "replicate": rep, "status": "finished",
                            "score": 0.25, "predictions": "p.npz", "score_status": "ok",
                        })
                        starved_entries.append({
                            "episode": f"ep:ok:cand:{idx}:{rep}", "task": task.id, "harness": cand_h.digest,
                            "role": "candidate", "candidate": "a", "replicate": rep, "status": "finished",
                            "score": 0.30, "predictions": "p.npz", "score_status": "ok",
                        })
                    else:
                        starved_entries.append({
                            "episode": f"ep:st:inc:{idx}:{rep}", "task": task.id, "harness": inc_h.digest,
                            "role": "incumbent", "candidate": None, "replicate": rep, "status": "infra_failed",
                            "score": None, "provider_starved": True,
                            "upstream_error": f"429: {INK_POINT_429_BODY}", "quota_exhausted": True,
                        })
                        starved_entries.append({
                            "episode": f"ep:st:cand:{idx}:{rep}", "task": task.id, "harness": cand_h.digest,
                            "role": "candidate", "candidate": "a", "replicate": rep, "status": "infra_failed",
                            "score": None, "provider_starved": True,
                            "upstream_error": f"429: {INK_POINT_429_BODY}", "quota_exhausted": True,
                        })

            gate_logs: list[tuple[str, dict]] = []
            health = ModelHealth("v45test/b8-model")
            gate = ServiceGate("v45test/b8-model", 0.04, lambda k, b: gate_logs.append((k, b)), health=health)
            with (
                patch.object(lifecycle, "PROBE_EVERY", 0.01),
                patch.object(lifecycle, "PROBE_MAX_EVERY", 0.02),
                patch(
                    "ecogym.evolution.lifecycle.providers.answers",
                    return_value=("down", f"quota_exhausted (429): {INK_POINT_429_BODY}"),
                ),
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: inc_h if d == inc_h.digest else cand_h),
                patch.object(evo, "_measurement", return_value="m_b8"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_b8"),
                patch.object(evo, "_gate", return_value=gate),
                patch.object(
                    evo,
                    "_propose",
                    return_value=[{"name": "a", "digest": cand_h.digest, "harness": cand_h}],
                ),
                patch.object(evo, "_episodes", return_value=starved_entries),
            ):
                view = evo.view(run_id)
                with self.assertRaises(ServiceDown) as ctx:
                    evo._round(run_id, view, evo.state(view))

            self.assertTrue(ctx.exception.outage)
            self.assertTrue(ctx.exception.quota_exhausted)
            # Crucially: ZERO partial missing_tasks candidate_compared or round_finished emitted!
            with Ledger(lp) as db:
                self.assertEqual(db.events(run_id, "candidate_compared"), [])
                self.assertEqual(len(db.events(run_id, "round_finished")), 1)  # only Gen 0!
            self.assertTrue(any(k == "outage_started" and b.get("quota_exhausted") for k, b in gate_logs))

    def test_loop_mass_provider_starved_recovers_after_outage_sleep(self) -> None:
        tasks = [synthetic_task(id=f"syn:t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="syn_b8_rec",
            title="syn_b8_rec",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_b8_rec",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            inc_h = _make_harness(root / "inc", name="inc")
            cand_h = _make_harness(root / "cand", name="cand")
            cfg = EvolveConfig(
                suite="syn_b8_rec",
                generations=2,
                candidates=1,
                repeats=2,
                relay_stages=1,
                outage_minutes=5.0,
                auto_fast_track=False,
                reuse_incumbent=False,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {}
            run_id = "evo:b8_recover"
            with Ledger(lp) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": inc_h.digest, "name": "seed"},
                    "suite": {"id": "syn_b8_rec", "digest": "sd_b8_rec", "train": [t.id for t in tasks]},
                    "config": cfg.to_dict(),
                })
                db.append(run_id, "round_started", {"generation": 0, "incumbent": inc_h.digest})
                db.append(run_id, "round_finished", {"generation": 0, "incumbent": inc_h.digest, "outcome": "baseline"})

            starved_pass = []
            healthy_pass = []
            for idx, task in enumerate(tasks):
                for rep in range(2):
                    healthy_pass.append({
                        "episode": f"ep:rec:inc:{idx}:{rep}", "task": task.id, "harness": inc_h.digest,
                        "role": "incumbent", "candidate": None, "replicate": rep, "status": "finished",
                        "score": 0.25, "predictions": "p.npz", "score_status": "ok",
                    })
                    healthy_pass.append({
                        "episode": f"ep:rec:cand:{idx}:{rep}", "task": task.id, "harness": cand_h.digest,
                        "role": "candidate", "candidate": "a", "replicate": rep, "status": "finished",
                        "score": 0.30, "predictions": "p.npz", "score_status": "ok",
                    })
                    if idx < 2:
                        starved_pass.append(healthy_pass[-2])
                        starved_pass.append(healthy_pass[-1])
                    else:
                        starved_pass.append({
                            "episode": f"ep:st:inc:{idx}:{rep}", "task": task.id, "harness": inc_h.digest,
                            "role": "incumbent", "candidate": None, "replicate": rep, "status": "infra_failed",
                            "score": None, "provider_starved": True,
                            "upstream_error": f"429: {INK_POINT_429_BODY}", "quota_exhausted": True,
                        })
                        starved_pass.append({
                            "episode": f"ep:st:cand:{idx}:{rep}", "task": task.id, "harness": cand_h.digest,
                            "role": "candidate", "candidate": "a", "replicate": rep, "status": "infra_failed",
                            "score": None, "provider_starved": True,
                            "upstream_error": f"429: {INK_POINT_429_BODY}", "quota_exhausted": True,
                        })

            ep_calls = [0]

            def _two_pass_episodes(*_a, **_kw):
                ep_calls[0] += 1
                return starved_pass if ep_calls[0] == 1 else healthy_pass

            gate_logs: list[tuple[str, dict]] = []
            health = ModelHealth("v45test/b8-recover", recovery_required_probes=2)
            gate = ServiceGate("v45test/b8-recover", 10.0, lambda k, b: gate_logs.append((k, b)), health=health)

            benches_dummy = {t.id: synthetic_bench(task=t, frame=synthetic_frame(days=90, seed=idx + 1))
                             for idx, t in enumerate(tasks)}
            evo.benches = benches_dummy
            eval_inc = {t.id: _make_eval(benches_dummy[t.id], 0.25) for t in tasks}
            eval_cand = {t.id: _make_eval(benches_dummy[t.id], 0.32) for t in tasks}

            def _fake_eval(entry):
                return eval_inc[entry["task"]] if entry["role"] == "incumbent" else eval_cand[entry["task"]]

            with (
                patch.object(lifecycle, "PROBE_EVERY", 0.01),
                patch.object(lifecycle, "PROBE_MAX_EVERY", 0.02),
                patch.object(lifecycle, "RECOVERY_CONFIRM_DELAY", 0.01),
                patch("ecogym.evolution.lifecycle.providers.answers", return_value=("ok", "ok")),
                patch("ecogym.evolution.loop.resolve", side_effect=lambda d: inc_h if d == inc_h.digest else cand_h),
                patch.object(evo, "_measurement", return_value="m_b8_rec"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_b8_rec"),
                patch.object(evo, "_gate", return_value=gate),
                patch.object(
                    evo,
                    "_propose",
                    return_value=[{"name": "a", "digest": cand_h.digest, "harness": cand_h}],
                ),
                patch.object(evo, "_episodes", side_effect=_two_pass_episodes),
                patch.object(evo, "_evaluation", side_effect=_fake_eval),
                patch.object(evo, "_prefetch_round_v2_metadata", return_value={}),
                patch.object(evo, "_record_template_attribution"),
                patch.object(evo, "_record_round_playbook"),
            ):
                view = evo.view(run_id)
                evo._round(run_id, view, evo.state(view))

            # Outage entered, recovered, re-ran episodes, and finished cleanly with ZERO missing_tasks!
            self.assertEqual(ep_calls[0], 2)
            self.assertTrue(any(k == "outage_started" and b.get("quota_exhausted") for k, b in gate_logs))
            self.assertTrue(any(k == "outage_ended" and b.get("recovered") for k, b in gate_logs))
            with Ledger(lp) as db:
                comps = db.events(run_id, "candidate_compared")
                self.assertEqual(len(comps), 1)
                self.assertEqual(comps[0].body["missing"], [])


class TestLC3VmAwareDeadlineAndRolloverDeferral(unittest.TestCase):
    """LC-3: VM-aware deadline clamping across start/resume/rollover + safe same-VM rollover deferral."""

    def test_start_and_resume_clamp_deadline_to_vm_safe_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            svc = Service(lp)
            try:
                now = time.time()
                vm_born = now - 6.0 * 3600.0  # 6h-old VM
                vm_safe_dl = vm_born + 23.0 * 3600.0  # 17h left
                req_dl = now + 24.0 * 3600.0  # overshoots vm_safe_dl by 7h!

                captured_cfgs: list[EvolveConfig] = []

                class _FakeEvo:
                    def __init__(self, cfg: EvolveConfig, _lp: Path) -> None:
                        captured_cfgs.append(cfg)
                        self.config = cfg
                        self.cancel = threading.Event()
                        self.stop_reason = None

                    def start(self, *, label: str = "") -> str:
                        with Ledger(lp) as db:
                            db.append("evo:clamped", "evolve_started", {
                                "label": label,
                                "config": self.config.to_dict(),
                                "suite": {"id": self.config.suite, "train": ["syn:t0"], "holdout_tasks": 0},
                                "seed": {"digest": "a" * 64, "name": "seed"},
                            })
                            db.append("evo:clamped", "evolve_failed", {
                                "error": "stopped",
                                "stopped": True,
                                "reason": "shutdown",
                            })
                        return "evo:clamped"

                fake_suite = SimpleNamespace(id="syn_vm", repeats=2)
                with (
                    patch("ecogym.task.suite.suite_spec", return_value=fake_suite),
                    patch("ecogym.service._suite_readiness", return_value={"train_data_ready": True}),
                    patch("ecogym.evolution.Evolution", side_effect=_FakeEvo),
                    patch.object(svc, "_launch"),
                ):
                    svc.start_evolution({
                        "suite": "syn_vm",
                        "deadline_unix": req_dl,
                        "vm_born_ts": vm_born,
                        "vm_hard_cap_hours": 23.0,
                    })
                self.assertEqual(len(captured_cfgs), 1)
                self.assertAlmostEqual(captured_cfgs[0].deadline_unix, vm_safe_dl, delta=1.0)

                # Now test POST /resume clamping via env vars (ECOGYM_VM_BORN_TS / ECOGYM_VM_HARD_CAP_HOURS)
                vm_born_2 = now - 10.0 * 3600.0
                vm_safe_dl_2 = vm_born_2 + 23.0 * 3600.0  # 13h left
                with (
                    patch.dict(
                        os.environ,
                        {
                            "ECOGYM_VM_BORN_TS": str(vm_born_2),
                            "ECOGYM_VM_HARD_CAP_HOURS": "23.0",
                        },
                        clear=False,
                    ),
                    patch("ecogym.evolution.Evolution", side_effect=_FakeEvo),
                    patch("ecogym.evolution.loop._preflight_model_tools"),
                    patch.object(svc, "_launch"),
                ):
                    res = svc.resume_evolution("evo:clamped", {"deadline_unix": now + 24.0 * 3600.0})
                self.assertAlmostEqual(res["deadline_unix"], vm_safe_dl_2, delta=1.0)
                self.assertAlmostEqual(captured_cfgs[-1].deadline_unix, vm_safe_dl_2, delta=1.0)
            finally:
                svc.close(timeout=2.0)

    def test_same_vm_rollover_defers_on_expiring_vm_and_clamps_or_spawns_on_fresh_vm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            _seed_finished_rollover_run(lp, "evo:p_vm", planned_generations=10, last_generation=3)
            svc = Service(lp)
            try:
                launched: list[dict] = []

                def _fake_start(body: dict) -> dict:
                    launched.append(copy.deepcopy(body))
                    cid = f"evo:child_{len(launched)}"
                    with Ledger(lp) as db:
                        db.append(cid, "evolve_started", {
                            "label": body.get("label", ""),
                            "config": EvolveConfig(
                                suite=body["suite"],
                                harness=body["harness"],
                                generations=int(body["generations"]),
                                deadline_unix=float(body["deadline_unix"]),
                                parent_run_id=body["parent_run_id"],
                                rollover_index=int(body["rollover_index"]),
                            ).to_dict(),
                            "parent_run_id": body["parent_run_id"],
                            "rollover_index": int(body["rollover_index"]),
                            "suite": {"id": body["suite"], "train": ["syn:t0"], "holdout_tasks": 2},
                            "seed": {"digest": body["harness"], "name": "inc"},
                        })
                    return {"run_id": cid}

                now = time.time()
                # Case 1: Aging 20.5h-old VM (only 2.5h < 4.0h left) -> DEFER cleanly, spawn ZERO children!
                old_vm_born = now - 20.5 * 3600.0
                with patch.object(svc, "start_evolution", side_effect=_fake_start):
                    resp_defer = svc.reconcile_rollovers_api({
                        "vm_born_ts": old_vm_born,
                        "vm_hard_cap_hours": 23.0,
                        "min_rollover_vm_hours": 4.0,
                    })
                self.assertEqual(launched, [])
                self.assertEqual(len(resp_defer["rollovers"]), 1)
                defer_item = resp_defer["rollovers"][0]
                self.assertFalse(defer_item["triggered"])
                self.assertTrue(defer_item["deferred"])
                self.assertEqual(defer_item["reason"], "insufficient_vm_lifetime")
                self.assertAlmostEqual(defer_item["vm_remaining_hours"], 2.5, delta=0.1)

                # Exposed in evolutions() and evolution(run_id)!
                evos = {item["run_id"]: item for item in svc.evolutions()}
                self.assertTrue(evos["evo:p_vm"]["rollover_deferred"])
                self.assertEqual(evos["evo:p_vm"]["rollover_deferred_reason"], "insufficient_vm_lifetime")
                self.assertTrue(svc.evolution("evo:p_vm")["rollover_deferred"])

                # Case 2: Fresh Colab VM boots (vm_born = now - 0.5h -> 22.5h left) -> spawns IMMEDIATELY
                # AND clamps child deadline_unix to vm_born + 23.0h (NEVER vm_born + 42.0h)!
                fresh_vm_born = now - 0.5 * 3600.0
                expected_fresh_dl = fresh_vm_born + 23.0 * 3600.0
                with patch.object(svc, "start_evolution", side_effect=_fake_start):
                    resp_fresh = svc.reconcile_rollovers_api({
                        "vm_born_ts": fresh_vm_born,
                        "vm_hard_cap_hours": 23.0,
                        "min_rollover_vm_hours": 4.0,
                    })
                self.assertEqual(len(launched), 1)
                self.assertTrue(resp_fresh["rollovers"][0]["triggered"])
                self.assertAlmostEqual(launched[0]["deadline_unix"], expected_fresh_dl, delta=2.0)

                # Deferral flag cleared once child exists!
                evos_after = {item["run_id"]: item for item in svc.evolutions()}
                self.assertFalse(evos_after["evo:p_vm"]["rollover_deferred"])
                self.assertEqual(evos_after["evo:p_vm"]["rollover_child_run_id"], "evo:child_1")
            finally:
                svc.close(timeout=2.0)


class TestLC4RelayCheckpointCleanFinish(unittest.TestCase):
    """LC-4: Mid-round deadline_relay_checkpoint finishes cleanly as wall_clock_deadline."""

    def test_mid_round_deadline_relay_checkpoint_finishes_cleanly_and_enables_verify_and_rollover(self) -> None:
        tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        holdout_tasks = [synthetic_task(id="h0", dataset="dh")]
        suite = SimpleNamespace(
            id="syn_lc4",
            title="syn_lc4",
            train=[t.id for t in tasks],
            holdout=[t.id for t in holdout_tasks],
            digest="sd_lc4",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": tasks if kind == "train" else holdout_tasks,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            seed_h = _make_harness(root / "seed", name="seed")
            adopted_h = _make_harness(root / "adopted", name="adopted")
            cfg = EvolveConfig(
                suite="syn_lc4",
                generations=5,
                candidates=2,
                repeats=2,
                relay_stages=2,
                auto_verify_on_finish=True,
                auto_rollover=True,
                deadline_unix=time.time() + 1800.0,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            run_id = "evo:lc4_clean"
            with Ledger(lp) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": seed_h.digest, "name": "seed"},
                    "suite": {
                        "id": "syn_lc4", "digest": "sd_lc4",
                        "train": [t.id for t in tasks], "holdout_tasks": 1,
                    },
                    "config": cfg.to_dict(),
                    "auto_rollover": True,
                })
                db.append(run_id, "round_started", {"generation": 0, "incumbent": seed_h.digest})
                db.append(run_id, "round_finished", {
                    "generation": 0, "incumbent": seed_h.digest, "outcome": "baseline",
                })
                db.append(run_id, "round_started", {"generation": 1, "incumbent": seed_h.digest})
                db.append(run_id, "candidate_proposed", {
                    "generation": 1, "name": "a", "digest": adopted_h.digest,
                })
                db.append(run_id, "harness_adopted", {
                    "generation": 1, "name": "a", "digest": adopted_h.digest, "delta": 0.08,
                })
                db.append(run_id, "round_finished", {
                    "generation": 1, "incumbent": adopted_h.digest, "adopted": "a", "outcome": "adopted",
                })

            verify_called: list[str] = []

            def _fake_round(rid, v, st, **_kw):
                self.assertEqual(st.generation, 2)
                evo.stop_reason = "deadline_relay_checkpoint"
                raise _DeadlineWindDown(
                    "relay stage 1/2 checkpointed before deadline",
                    generation=2,
                    stage=1,
                    total_stages=2,
                    remaining_seconds=1800.0,
                    next_stage_est=3600.0,
                    reserve_seconds=2400.0,
                )

            def _fake_verify(rid, res, *, stop=None):
                verify_called.append(rid)
                with Ledger(lp) as db:
                    db.append(rid, "holdout_verified", {
                        "complete": True,
                        "decision": {"adopted": True, "delta": 0.07, "interval": [0.02, 0.12], "reason": "improved"},
                    })
                return res

            with (
                patch.object(evo, "_open_benches"),
                patch.object(evo, "_watch"),
                patch.object(evo, "_deadline_wind_down_needed", return_value=None),
                patch.object(evo, "_round", side_effect=_fake_round),
                patch.object(evo, "_maybe_auto_verify_holdout", side_effect=_fake_verify),
                patch(
                    "ecogym.evolution.loop.resolve",
                    side_effect=lambda d: adopted_h if d == adopted_h.digest else seed_h,
                ),
            ):
                result = evo.run(run_id)

            # 1) Clean finish (NOT status="stopped"!), preserving last adopted incumbent!
            self.assertEqual(result["reason"], "wall_clock_deadline")
            self.assertEqual(result["wind_down_origin"], "deadline_relay_checkpoint")
            self.assertEqual(result["final"], adopted_h.digest)
            self.assertEqual(result["last_generation"], 1)
            self.assertEqual(verify_called, [run_id])

            view = evo.view(run_id)
            self.assertEqual(view["status"], "finished")
            self.assertEqual(view["incumbent"], adopted_h.digest)

            # 2) Eligible for auto_rollover with remaining generations = 5 - 1 = 4!
            svc = Service(lp)
            try:
                plan = svc.rollover_eligible(view)
                self.assertIsNotNone(plan)
                assert plan is not None
                self.assertEqual(plan["harness"], adopted_h.digest)
                self.assertEqual(plan["generations"], 4)
                self.assertEqual(plan["rollover_index"], 1)
            finally:
                svc.close(timeout=2.0)


class TestLC5ActiveRoundTimingAndLowConcurrencyWaveBound(unittest.TestCase):
    """LC-5: Active wall_seconds excludes outage/crash downtime; c=4 wave bound stays realistic."""

    def test_round_wall_duration_prefers_wall_seconds_and_excludes_outage_and_crash_gap(self) -> None:
        # 1) Explicit wall_seconds wins over raw 16h timestamp span!
        rd_explicit = {
            "generation": 1,
            "finished": True,
            "wall_seconds": 7200.0,
            "started_at": "2026-12-30T00:00:00+00:00",
            "finished_at": "2026-12-30T16:00:00+00:00",
        }
        self.assertEqual(_round_wall_duration_seconds(rd_explicit), 7200.0)

        # 2) Folded resumed round (NO wall_seconds field) with 14h VM crash gap + 1h outage!
        #    Stage 1 ran 00:00->00:45 (45m), VM crashed for 14h, resumed at 14:45, ran outage 15:00->16:00 (1h),
        #    finished at 17:00 -> active = 45m + (2h15m - 1h) = 2h00m (7200s), NOT 17h (61200s)!
        rd_resumed = {
            "generation": 2,
            "finished": True,
            "started_at": "2026-12-30T00:00:00+00:00",
            "resumed_at": "2026-12-30T14:45:00+00:00",
            "finished_at": "2026-12-30T17:00:00+00:00",
            "relay_stages": [
                {
                    "stage": 1,
                    "started_at": "2026-12-30T00:00:00+00:00",
                    "finished_at": "2026-12-30T00:45:00+00:00",
                    "episodes": [],
                }
            ],
            "outages": [
                {"at": "2026-12-30T15:00:00+00:00", "kind": "outage_started", "model": "m1"},
                {"at": "2026-12-30T16:00:00+00:00", "kind": "outage_ended", "model": "m1", "seconds": 3600},
            ],
        }
        active_s = _round_wall_duration_seconds(rd_resumed)
        self.assertIsNotNone(active_s)
        self.assertAlmostEqual(active_s, 7200.0, delta=5.0)

        # 3) Uninterrupted round with a 3h outage sleep inside it excludes the 3h outage!
        rd_outage = {
            "generation": 3,
            "finished": True,
            "started_at": "2026-12-30T00:00:00+00:00",
            "finished_at": "2026-12-30T05:00:00+00:00",
            "outages": [
                {"at": "2026-12-30T01:00:00+00:00", "kind": "outage_started", "model": "m1"},
                {"at": "2026-12-30T04:00:00+00:00", "kind": "outage_ended", "model": "m1", "seconds": 10800},
            ],
        }
        self.assertAlmostEqual(_round_wall_duration_seconds(rd_outage), 7200.0, delta=5.0)

    def test_estimate_upcoming_round_seconds_realistic_at_low_concurrency_c4(self) -> None:
        cfg_t4 = EvolveConfig(
            suite="gh1_t4",
            evolver_minutes=75.0,
            minutes=35.0,
            repeats=2,
            concurrency=4,  # V43 PF-4 T4 hardware clamp
            relay_stages=2,
            beam_width=2,
            candidates=2,
            reuse_incumbent=False,
        )
        # 1) Cold-start c=4 stochastic relay must NOT explode to 9.4-11.5h (33,840-41,256s)!
        est_cold = estimate_upcoming_round_seconds(
            {"suite": {"train": [f"t{i}" for i in range(8)]}, "rounds": []},
            cfg_t4,
            generation=1,
            fast_track_expected=False,
            n_tasks=8,
            stage_fast=False,
        )
        self.assertLess(est_cold, 25_000.0, f"c=4 cold estimate {est_cold}s still inflated!")

        # 2) With >=2 observed 3.0h active rounds and 15m episodes, estimate stays near ~3.0-3.8h!
        view_obs = {
            "suite": {"train": [f"t{i}" for i in range(8)]},
            "rounds": [
                {
                    "generation": g,
                    "finished": True,
                    "wall_seconds": 10_800.0,  # 3.0h active
                    "plan": {"fast_track": False},
                    "evolver": {"seconds": 1800.0},
                    "relay_stages": [
                        {
                            "stage": 1,
                            "fast_track": False,
                            "evolver": {"seconds": 1800.0},
                            "episodes": [{"episode": f"ep:g{g}:r{i}", "seconds": 900.0} for i in range(4)],
                        }
                    ],
                    "episodes": [{"episode": f"ep:g{g}:e{i}", "seconds": 900.0} for i in range(8)],
                }
                for g in (1, 2)
            ],
        }
        est_obs = estimate_upcoming_round_seconds(
            view_obs,
            cfg_t4,
            generation=3,
            fast_track_expected=False,
            n_tasks=8,
            stage_fast=False,
        )
        self.assertGreaterEqual(est_obs, 10_800.0)
        self.assertLessEqual(est_obs, 14_400.0)  # <= 4.0h, never 9.4-11.5h!

    def test_round_finished_emits_wall_seconds_and_deadline_hydrates_from_ledger(self) -> None:
        tasks = [synthetic_task(id=f"t{i}", dataset="d0") for i in range(4)]
        suite = SimpleNamespace(
            id="syn_ws",
            title="syn_ws",
            train=[t.id for t in tasks],
            holdout=[],
            digest="sd_ws",
            gates=SuiteGates(min_delta=0.005),
            tasks=lambda kind="train": tasks if kind == "train" else [],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            seed_h = _make_harness(root / "seed", name="seed")
            cfg = EvolveConfig(
                suite="syn_ws",
                generations=3,
                candidates=1,
                repeats=1,
                relay_stages=1,
                concurrency=4,
                deadline_unix=time.time() + 18_000.0,
            )
            with patch("ecogym.evolution.loop.suite_spec", return_value=suite):
                evo = Evolution(cfg, lp)
            evo.benches = {}
            run_id = "evo:ws_hydrate"
            with Ledger(lp) as db:
                db.append(run_id, "evolve_started", {
                    "seed": {"digest": seed_h.digest, "name": "seed"},
                    "suite": {"id": "syn_ws", "digest": "sd_ws", "train": [t.id for t in tasks]},
                    "config": cfg.to_dict(),
                })
                # Simulate round 1 that started 16h ago, crashed, resumed, and emitted active wall_seconds=3600.0
                db.append(run_id, "round_started", {"generation": 1, "incumbent": seed_h.digest})
                db.append(run_id, "round_finished", {
                    "generation": 1,
                    "incumbent": seed_h.digest,
                    "outcome": "kept",
                    "wall_seconds": 3600.0,
                })
            # Also verify a live no-candidates round emits positive wall_seconds on round_finished!
            with (
                patch("ecogym.evolution.loop.resolve", return_value=seed_h),
                patch.object(evo, "_measurement", return_value="m_ws"),
                patch.object(evo, "_base_measurement", return_value=None),
                patch.object(evo, "_orchestration_digest", return_value="o_ws"),
                patch.object(evo, "_propose", return_value=[]),
            ):
                v = evo.view(run_id)
                evo._round(run_id, v, evo.state(v))
            with Ledger(lp) as db:
                rf_events = db.events(run_id, "round_finished")
            self.assertEqual(len(rf_events), 2)
            self.assertGreater(float(rf_events[-1].body.get("wall_seconds") or 0.0), 0.0)

            hydrated = evo._hydrate_round_wall_seconds(evo.view(run_id))
            self.assertEqual(hydrated["rounds"][0]["wall_seconds"], 3600.0)


class TestLC6AndLC8StaleObservabilityUnblockAndRace(unittest.TestCase):
    """LC-6a/b/c and LC-8: cross-VM stale detection, evolutions() fields, holdout unblock, rollover handoff."""

    def test_LC6a_cross_vm_stale_prompt_and_vm_born_immediate(self) -> None:
        now = datetime.now(UTC)
        base_cfg = {"minutes": 35.0, "evolver_minutes": 75.0, "outage_minutes": 180.0}
        # Foreign-host run quiet for 65 minutes (NOT in active outage) -> stale promptly (not 6.0h)!
        v_quiet_65m = {
            "status": "running",
            "owner": {"pid": 1234, "host": "old-colab-vm-abc"},
            "updated_at": (now - timedelta(minutes=65)).isoformat(),
            "config": base_cfg,
        }
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_VM_BORN_TS", None)
            os.environ.pop("ECOGYM_CROSS_HOST_STALE_SECONDS", None)
            self.assertTrue(stale(v_quiet_65m))

        # Foreign-host run quiet for 20 minutes while NOT in outage -> still live on another machine.
        v_quiet_20m = {**v_quiet_65m, "updated_at": (now - timedelta(minutes=20)).isoformat()}
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_VM_BORN_TS", None)
            os.environ.pop("ECOGYM_CROSS_HOST_STALE_SECONDS", None)
            self.assertFalse(stale(v_quiet_20m))

        # Same 20-minute-quiet foreign-host run on a FRESH Colab VM booted 5 minutes ago -> IMMEDIATELY stale!
        with patch.dict(
            os.environ,
            {"ECOGYM_VM_BORN_TS": str((now - timedelta(minutes=5)).timestamp())},
            clear=False,
        ):
            self.assertTrue(stale(v_quiet_20m))

        # Foreign-host run actively waiting on a recorded outage respects outage_minutes!
        v_waiting = {
            **v_quiet_65m,
            "waiting": {"model": "m1", "since": (now - timedelta(minutes=65)).isoformat()},
        }
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ECOGYM_VM_BORN_TS", None)
            os.environ.pop("ECOGYM_CROSS_HOST_STALE_SECONDS", None)
            self.assertFalse(stale(v_waiting))

    def test_LC6b_evolutions_surfaces_rollover_error_deferred_resumable_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            cfg_q = EvolveConfig(suite="syn.q@1", auto_resume=True, generations=5)
            with Ledger(lp) as db:
                db.append("evo:q_fail", "evolve_started", {
                    "seed": {"digest": "a" * 64, "name": "seed"},
                    "suite": {"id": "syn.q@1", "train": ["syn:t0"], "holdout_tasks": 0},
                    "config": cfg_q.to_dict(),
                })
                db.append("evo:q_fail", "evolve_failed", {
                    "error": f"ServiceDown: 429: {INK_POINT_429_BODY}",
                    "reason": "service_down",
                    "quota_exhausted": True,
                })
            _seed_finished_rollover_run(lp, "evo:r_err", suite_id="syn.r@1", planned_generations=10, last_generation=2)

            svc = Service(lp)
            try:
                with patch.object(svc, "start_evolution", side_effect=ApiError(500, "probe glitch")):
                    res = svc.reconcile_rollovers()
                self.assertEqual(len(res), 1)
                self.assertFalse(res[0]["triggered"])

                by_id = {item["run_id"]: item for item in svc.evolutions()}
                self.assertEqual(by_id["evo:q_fail"]["resumable"], "service_down")
                self.assertTrue(by_id["evo:q_fail"]["quota_exhausted"])
                self.assertIsNone(by_id["evo:q_fail"]["rollover_error"])
                self.assertFalse(by_id["evo:q_fail"]["rollover_deferred"])

                self.assertIn("probe glitch", by_id["evo:r_err"]["rollover_error"])
                self.assertFalse(by_id["evo:r_err"]["quota_exhausted"])
                self.assertIn("probe glitch", svc.evolution("evo:r_err")["rollover_error"])

                # Also verify model_check(quota_probe=True) AND automatic cache-bypassing quota probe
                # when ModelHealth for that model is marked quota_exhausted!
                with (
                    patch("ecogym.episodes.providers.check", return_value="ink/m1"),
                    patch(
                        "ecogym.episodes.providers.answers",
                        return_value=("down", f"quota_exhausted (429): {INK_POINT_429_BODY}"),
                    ) as mock_ans,
                ):
                    chk = svc.model_check({"model": "ink/m1", "quota_probe": True})
                self.assertFalse(chk["ok"])
                self.assertTrue(chk["quota_exhausted"])
                mock_ans.assert_called_once_with("ink/m1", quota_probe=True)

                # Even with a stale cached "ok" and plain {"model": "ink/m1"} (as Colab Cell 4 sends),
                # active ModelHealth.quota_exhausted automatically upgrades to realistic quota_probe!
                svc._model_checks["ink/m1"] = (time.monotonic(), {"model": "ink/m1", "ok": True, "note": "ok"})
                q_health = ModelHealth("ink/m1")
                q_health.mark_down(INK_POINT_429_BODY, quota_exhausted=True)
                gateway_mod.register_model_health("ink/m1", q_health)
                try:
                    with (
                        patch("ecogym.episodes.providers.check", return_value="ink/m1"),
                        patch(
                            "ecogym.episodes.providers.answers",
                            return_value=("down", f"quota_exhausted (429): {INK_POINT_429_BODY}"),
                        ) as mock_ans_auto,
                    ):
                        chk_auto = svc.model_check({"model": "ink/m1"})
                    self.assertFalse(chk_auto["ok"])
                    self.assertTrue(chk_auto["quota_exhausted"])
                    mock_ans_auto.assert_called_once_with("ink/m1", quota_probe=True)
                finally:
                    gateway_mod.unregister_model_health("ink/m1", q_health)
            finally:
                svc.close(timeout=2.0)

    def test_LC6c_holdout_incomplete_unblocks_rollover_after_exhausted_retries_only_for_non_quota(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            _seed_finished_rollover_run(lp, "evo:inc_ho", holdout_verified=False)
            svc = Service(lp)
            try:
                # 1st & 2nd incomplete holdout attempts still block rollover (giving retries a chance)
                with Ledger(lp) as db:
                    db.append("evo:inc_ho", "holdout_verified", {"complete": False, "missing": [{"task": "h0"}]})
                    db.append("evo:inc_ho", "holdout_verified", {"complete": False, "missing": [{"task": "h0"}]})
                self.assertEqual(svc.reconcile_rollovers(dry=True), [])

                # Explicit allow_incomplete_holdout=True unblocks it cleanly
                explicit_plan = svc.reconcile_rollovers(dry=True, allow_incomplete_holdout=True)
                self.assertEqual([p["parent_run_id"] for p in explicit_plan], ["evo:inc_ho"])

                # 3rd non-quota incomplete holdout attempt auto-unblocks rollover!
                with Ledger(lp) as db:
                    db.append("evo:inc_ho", "holdout_verified", {"complete": False, "missing": [{"task": "h0"}]})
                auto_plan = svc.reconcile_rollovers(dry=True)
                self.assertEqual([p["parent_run_id"] for p in auto_plan], ["evo:inc_ho"])

                # Quota-exhausted incomplete holdout NEVER auto-unblocks into a doomed child!
                _seed_finished_rollover_run(lp, "evo:q_ho", suite_id="syn.qho@1", holdout_verified=False)
                with Ledger(lp) as db:
                    for _ in range(3):
                        db.append("evo:q_ho", "holdout_verified", {
                            "complete": False,
                            "quota_exhausted": True,
                            "aborted_reason": "quota_exhausted",
                            "missing": [{"task": "h0", "reason": "quota_exhausted"}],
                        })
                self.assertEqual(svc.reconcile_rollovers(dry=True, suites=["syn.qho@1"]), [])
            finally:
                svc.close(timeout=2.0)

    def test_LC8_launch_handoff_keeps_active_and_blocks_release_idle_during_rollover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            svc = Service(lp)
            try:
                in_rollover = threading.Event()
                release_rollover = threading.Event()
                done_rollover = threading.Event()

                class _FakeEvolution:
                    def __init__(self) -> None:
                        self.cancel = threading.Event()
                        self.stop_reason = None

                    def run(self, run_id: str, *, stop=None) -> dict:
                        _seed_finished_rollover_run(lp, run_id, holdout_verified=True)
                        return {"final": "2" * 64, "reason": "wall_clock_deadline"}

                def _slow_rollover(_rid: str, **_kw):
                    in_rollover.set()
                    release_rollover.wait(timeout=5.0)
                    done_rollover.set()
                    return None

                with patch.object(svc, "_maybe_trigger_rollover", side_effect=_slow_rollover):
                    with svc._jobs:
                        svc._launch("evo:lc8_run", _FakeEvolution())
                    self.assertTrue(in_rollover.wait(timeout=5.0))

                    # During rollover handoff: evolutions() MUST still report active=True & rolling_over=True,
                    # AND release_idle_models() MUST refuse to tear down GPU workers!
                    items = {i["run_id"]: i for i in svc.evolutions()}
                    self.assertTrue(items["evo:lc8_run"]["active"])
                    self.assertTrue(items["evo:lc8_run"]["rolling_over"])
                    rel = svc.release_idle_models()
                    self.assertFalse(rel["released"])
                    self.assertEqual(rel["reason"], "service_busy")

                    release_rollover.set()
                    self.assertTrue(done_rollover.wait(timeout=5.0))
                    # Wait briefly for finally cleanup
                    for _ in range(50):
                        if not svc._is_rolling_over("evo:lc8_run"):
                            break
                        time.sleep(0.01)
                    items_after = {i["run_id"]: i for i in svc.evolutions()}
                    self.assertFalse(items_after["evo:lc8_run"]["active"])
                    self.assertFalse(items_after["evo:lc8_run"]["rolling_over"])
            finally:
                svc.close(timeout=2.0)

    def test_p0_verify_holdout_cancelled_queued_futures_and_non_quota_servicedown(self) -> None:
        h0 = synthetic_task(id="syn.fc0@1", dataset="dh")
        h1 = synthetic_task(id="syn.fc1@1", dataset="dh")
        b0 = synthetic_bench(task=h0, frame=synthetic_frame(days=90, seed=41))
        b1 = synthetic_bench(task=h1, frame=synthetic_frame(days=90, seed=42))
        benches_map = {h0.id: b0, h1.id: b1}
        suite = SimpleNamespace(
            id="syn.ho_fc@1",
            digest="sdig_fc",
            train=(),
            holdout=(h0.id, h1.id),
            tasks=lambda kind="train": [h0, h1] if kind == "holdout" else [],
            gates=SuiteGates(min_delta=0.005, confidence=0.95),
        )
        cfg = EvolveConfig(suite=suite.id, generations=1, minutes=5.0, repeats=3, retries=1, concurrency=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp = root / "ledger.sqlite3"
            with Ledger(lp) as db:
                db.append("evo:ho_fc", "evolve_started", {
                    "seed": {"digest": "d_seed"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": [], "holdout": [h0.id, h1.id]},
                    "config": cfg.to_dict(),
                })
                db.append("evo:ho_fc", "evolve_finished", {"final": "d_fin"})

            # 1) Multi-worker concurrency=2 with 12 jobs: first job succeeds, second trips quota,
            #    remaining queued futures get future.cancel() == True (raising FutureCancelledError).
            #    verify_holdout must catch FutureCancelledError cleanly & record holdout_verified!
            first_done = threading.Event()
            lock = threading.Lock()
            started_n = 0

            def _fake_ep_cancel(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                nonlocal started_n
                with lock:
                    started_n += 1
                    idx = started_n
                if idx == 1:
                    ev = _make_eval(bench, 0.33)
                    npz = root / "fc_ok.npz"
                    save_predictions(npz, bench, ev)
                    p_dig = file_digest(npz)
                    first_done.set()
                    return {
                        "episode": "ep:fc_ok",
                        "status": "finished",
                        "score": 0.33,
                        "predictions": str(npz),
                        "scored": {
                            "status": "ok",
                            "score": 0.33,
                            "predictions_digest": p_dig,
                            "judge_protocol": JUDGE_PROTOCOL,
                        },
                    }
                first_done.wait(timeout=5.0)
                time.sleep(0.05)
                return {
                    "episode": f"ep:fc_q_{idx}",
                    "status": "infra_failed",
                    "score": None,
                    "predictions": None,
                    "quota_exhausted": True,
                    "upstream_error": "429: Not enough Ink-Point balance (quota_exceeded)",
                    "scored": {},
                }

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_fake_ep_cancel),
            ):
                body = verify_mod.verify_holdout(lp, "evo:ho_fc", concurrency=2)

            self.assertFalse(body["complete"])
            self.assertTrue(body.get("quota_exhausted"))
            self.assertEqual(body.get("aborted_reason"), "quota_exhausted")
            self.assertLess(started_n, 12)
            with Ledger(lp) as db:
                hv_evs = db.events("evo:ho_fc", "holdout_verified")
            self.assertEqual(len(hv_evs), 1)
            self.assertTrue(hv_evs[0].body.get("quota_exhausted"))

            # 2) Non-quota ServiceDown(quota_exhausted=False) must NOT stamp quota_exhausted=True
            lp2 = root / "ledger2.sqlite3"
            cfg2 = EvolveConfig(suite=suite.id, generations=1, minutes=5.0, repeats=1, retries=1, concurrency=1)
            with Ledger(lp2) as db:
                db.append("evo:ho_nq", "evolve_started", {
                    "seed": {"digest": "d_seed"},
                    "suite": {"id": suite.id, "digest": suite.digest, "train": [], "holdout": [h0.id, h1.id]},
                    "config": cfg2.to_dict(),
                })
                db.append("evo:ho_nq", "evolve_finished", {"final": "d_fin"})

            def _fake_ep_non_quota(ep_cfg, ledger_path, *, bench=None, cancel=None, **_kw):
                raise ServiceDown("502 Bad Gateway upstream outage", outage=True, quota_exhausted=False)

            with (
                patch.object(verify_mod, "suite_spec", return_value=suite),
                patch.object(verify_mod, "holdout_leakage", return_value=[]),
                patch.object(verify_mod, "_open", side_effect=lambda tid, bm: bm.setdefault(tid, benches_map[tid])),
                patch.object(verify_mod, "run_episode", side_effect=_fake_ep_non_quota),
            ):
                body2 = verify_mod.verify_holdout(lp2, "evo:ho_nq", concurrency=1)

            self.assertFalse(body2["complete"])
            self.assertFalse(bool(body2.get("quota_exhausted")))
            self.assertNotEqual(body2.get("aborted_reason"), "quota_exhausted")

    def test_p1_service_retains_vm_lifetime_overrides_on_background_rollover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "ledger.sqlite3"
            now = time.time()
            # Host serve env has 23.0h cap, while request body passed GPU safe cap 11.0h on a 10h-old VM
            vm_born = now - 10.0 * 3600.0
            with patch.dict(
                os.environ,
                {
                    "ECOGYM_VM_BORN_TS": f"{vm_born:.3f}",
                    "ECOGYM_VM_HARD_CAP_HOURS": "23.0",
                    "ECOGYM_MIN_ROLLOVER_VM_HOURS": "4.0",
                },
                clear=False,
            ):
                svc = Service(lp)
                try:
                    _seed_finished_rollover_run(lp, "evo:gpu_cap", holdout_verified=True)
                    # Record explicit request-body override (as start_evolution / resume_evolution do)
                    with svc._state_lock:
                        svc._vm_lifetime_overrides["evo:gpu_cap"] = {
                            "vm_born_ts": vm_born,
                            "vm_hard_cap_hours": 11.0,
                            "min_rollover_vm_hours": 4.0,
                        }
                    # Internal background _maybe_trigger_rollover(run_id) with NO kwargs must honor 11.0h cap
                    # (1.0h left < 4.0h -> defer cleanly instead of using env's 23.0h = 13.0h left!)
                    res = svc._maybe_trigger_rollover("evo:gpu_cap")
                    self.assertIsNotNone(res)
                    self.assertFalse(res["triggered"])
                    self.assertTrue(res["deferred"])
                    self.assertEqual(res["reason"], "insufficient_vm_lifetime")
                    self.assertLess(float(res["vm_remaining_hours"]), 1.5)
                    items = {i["run_id"]: i for i in svc.evolutions()}
                    self.assertTrue(items["evo:gpu_cap"]["rollover_deferred"])
                finally:
                    svc.close(timeout=2.0)

    def test_p1_detect_mass_provider_starvation_excludes_zvp_skip_candidate_tasks(self) -> None:
        from ecogym.evolution.loop import _detect_mass_provider_starvation

        tasks = [synthetic_task(id="syn:t0", dataset="d0"), synthetic_task(id="syn:t1", dataset="d0")]
        # Candidate c1 ran cleanly on t0 and was intentionally ZVP-skipped on t1 (no episode for t1).
        # Even if an unrelated candidate or stale retry had provider_starved entries, skipping (c1, t1)
        # must NOT treat t1 as missing!
        entries = [
            {
                "role": "incumbent", "task": "syn:t0", "status": "finished", "score": 0.25,
                "predictions": "p0.npz", "score_status": "ok",
            },
            {
                "role": "incumbent", "task": "syn:t1", "status": "finished", "score": 0.25,
                "predictions": "p1.npz", "score_status": "ok",
            },
            {
                "role": "candidate", "candidate": "c1", "task": "syn:t0", "status": "finished", "score": 0.28,
                "predictions": "c1_0.npz", "score_status": "ok",
            },
            # Two extra provider_starved entries on a pruned candidate should not trigger when c1's non-ZVP tasks ok
            {"role": "candidate", "candidate": "c2", "task": "syn:t0", "status": "pruned"},
            {
                "role": "candidate",
                "candidate": "c2",
                "task": "syn:t1",
                "status": "infra_failed",
                "provider_starved": True,
                "upstream_error": "503 Service Unavailable",
            },
            {
                "role": "candidate",
                "candidate": "c2",
                "task": "syn:t1",
                "status": "infra_failed",
                "provider_starved": True,
                "upstream_error": "503 Service Unavailable",
            },
        ]
        cands = [{"name": "c1"}, {"name": "c2"}]
        hit_no_skip, _, _ = _detect_mass_provider_starvation(entries, tasks, cands, required_replicates=1)
        self.assertTrue(hit_no_skip)
        hit_with_skip, _, _ = _detect_mass_provider_starvation(
            entries, tasks, cands, required_replicates=1, skip_candidate_tasks={("c1", "syn:t1")}
        )
        self.assertFalse(hit_with_skip)


if __name__ == "__main__":
    unittest.main()
