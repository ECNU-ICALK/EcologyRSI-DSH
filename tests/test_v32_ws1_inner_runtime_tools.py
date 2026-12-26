"""V32 WS-1 regression tests for inner episode runtime, gateway, outcome, tools, export, workspace & backtest.

Covers all 13 WS-1 items from the V32 plan:
1. G1: Exact ``active_stream_seconds`` / ``qualifying_output_tokens`` throughput denominator across
   ``gateway.py``, ``runner.py``, and ``outcome.py`` (excluding 0..60s prefill TTFB and ``aborted_by_close``).
2. O5: Nested ``stats`` lookup for ``local_evaluations``, ``submissions``, and ``exit_code`` in
   ``outcome.classify_episode_outcome()``.
3. G2: Throttle & active-stream telemetry fields in ``Session``, ``SESSION_TELEMETRY_KEYS``,
   ``_SESSION_TELEMETRY_DEFAULTS``, and ``session_telemetry_dict()``.
4. G3: Canonicalized ``provider/model`` vs bare ``model`` throughput tracker lookup in ``Gateway``.
5. G4: Monotonic ``Gateway.throttle_cap_saturated()`` across ``remaining_total == 0 / 1 / cap``.
6. G5: Malformed SSE payload guards in ``gateway.assemble()`` / ``usage_of()`` / ``_finalize_entry()``.
7. G6: Per-conversation-thread ``_ToolLoopBreaker`` isolation (subagents cannot poison main agent)
   and ``reset_tool_loop_breakers()`` between fresh continuations in ``agent.run_agent()``.
8. G7: ``export.export()`` excludes ``tool_loop_aborted`` (both new status and legacy flag) from SFT.
9. E1: ``tools.apply_probe_non_regression_guard()`` passes ``incumbent_probes`` into ``evaluate_probe_gate``
   and preserves 0% active-control collapse protection under floor-inversion escape.
10. E4: ``evaluate_local(n=10) -> submit(n=24)`` probe-repair parity, accurate ``_pacing_notice`` wording,
    and wall-timeout auto-ratchet ``n=10 -> n=24`` upgrade in ``runner.py`` / ``tools.py``.
11. E5: ``workspace.export_visible()`` exports ``min_history_finite`` to ``data/spec.json`` and
    ``ecotk.backtest.run()`` matches ``protocol.origins.eligible_cells()`` on sparse staggered series.
12. DI-1: ``workspace._model_tools_section()`` dynamically recommends only available models and reports
    cached vs on-demand host weight downloads accurately.
13. Dead-code cleanup in ``gateway.py`` (``EARLY_PACING_MIN_ELAPSED_SECONDS`` removed; ``_UpstreamLimiter._cond``
    lightweight lock alias preserving legacy white-box context-manager tests).
"""

from __future__ import annotations

import gzip
import http.client
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from ecogym.data.spec import ColumnSpec
from ecogym.episodes import agent as agent_mod
from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes import workspace as workspace_mod
from ecogym.episodes.agent import SESSION_TELEMETRY_KEYS, Session, run_agent, session_telemetry_dict
from ecogym.episodes.export import export as export_dataset
from ecogym.episodes.gateway import (
    Gateway,
    GatewayTimeouts,
    _throughput_tracker_for,
    _UpstreamLimiter,
    assemble,
)
from ecogym.episodes.judge import Limits, ProbeScenario, Run
from ecogym.episodes.models.config import ModelToolsConfig, ModelToolsContext
from ecogym.episodes.outcome import classify_episode_outcome, is_provider_starved
from ecogym.episodes.runner import EpisodeConfig, _gateway_telemetry, run_episode
from ecogym.episodes.sandbox import Runtime, SandboxUnavailable, discover_runtime
from ecogym.episodes.tools import (
    LOCAL_EVAL_PROBE_SAMPLE_SIZE,
    LOCAL_SUBMIT_PROBE_SAMPLE_SIZE,
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    apply_probe_non_regression_guard,
)
from ecogym.episodes.workspace import LOCAL_STAGE, export_visible
from ecogym.evaluation.harness import Bench, Evaluation, StageData
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.protocol.origins import eligible_cells
from ecogym.solvers.base import Genome
from ecogym.task.spec import Cell, Target
from tests.ecogym.helpers import synthetic_bench, synthetic_frame

_TEMPLATE_ROOT = Path(__file__).resolve().parents[1] / "src" / "ecogym" / "harness" / "seed" / "template"


def _make_block_eval(
    block_errors: list[float],
    *,
    stage_name: str = LOCAL_STAGE,
    origins_per_block: int = 8,
    horizons: tuple[int, ...] = (1,),
    targets: tuple[str, ...] = ("signal_a",),
    horizon_errors: dict[int, list[float]] | None = None,
) -> Evaluation:
    n_blocks = len(block_errors)
    n_orig = n_blocks * origins_per_block
    blocks = np.repeat(np.arange(n_blocks, dtype=np.int64), origins_per_block)
    times = np.arange(n_orig, dtype=np.int64)
    cells = tuple(Cell(t, h) for t in targets for h in horizons)
    n_cells = len(cells)
    baseline = np.zeros((n_cells, n_orig), dtype=np.float64)
    observed = np.ones((n_cells, n_orig), dtype=np.float64)
    rows: list[np.ndarray] = []
    for _t in targets:
        for h in horizons:
            errs = horizon_errors[h] if (horizon_errors is not None and h in horizon_errors) else block_errors
            err_arr = np.repeat(np.asarray(errs, dtype=np.float64), origins_per_block)
            rows.append(observed[0] - err_arr)
    predicted = np.vstack(rows)
    origins = SimpleNamespace(size=n_orig, time=times, _frame=SimpleNamespace(step="1h"))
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
    return Evaluation(Genome("v32-synth"), stage, predicted, np.zeros(n_cells, dtype=np.int64))


def _make_probe_summary(
    *,
    sample_size: int = 24,
    passed: int = 4,
    total: int = 4,
    ac_passed: int | None = None,
    ac_total: int | None = None,
    inv_passed: int | None = None,
    inv_total: int | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    failed = max(0, total - passed)
    eff_status = status or ("passed" if failed == 0 else "failed")
    pass_rate = None if eff_status in ("error", "skipped_low_budget") else round(float(passed) / float(total), 4)
    ac_t = total if ac_total is None else ac_total
    ac_p = passed if ac_passed is None else ac_passed
    ac_r = None if (ac_t <= 0 or pass_rate is None) else round(float(ac_p) / float(ac_t), 4)
    out: dict[str, Any] = {
        "passed": passed,
        "failed": failed,
        "skipped": 0,
        "evaluated": total if eff_status != "skipped_low_budget" else 0,
        "total": total,
        "pass_rate": pass_rate,
        "all_passed": (failed == 0) if eff_status not in ("error", "skipped_low_budget") else False,
        "status": eff_status,
        "sample_size": int(sample_size),
        "failed_probes": [],
        "active_control_passed": ac_p,
        "active_control_total": ac_t,
        "active_control_pass_rate": ac_r,
    }
    if inv_total is not None:
        inv_p = inv_total if inv_passed is None else inv_passed
        out["invariance_total"] = inv_total
        out["invariance_passed"] = inv_p
        out["invariance_pass_rate"] = round(float(inv_p) / float(inv_total), 4) if inv_total > 0 else None
    return out


def _make_report(score: float, *, origins: int = 64) -> dict[str, Any]:
    return {
        "stage": LOCAL_STAGE,
        "status": "ok",
        "origins": origins,
        "score": float(score),
        "interval": [float(score) - 0.01, float(score) + 0.01],
        "coverage": 1.0,
        "cells": [
            {
                "cell": "signal_a@1",
                "skill": float(score),
                "rmse": 1.0 - float(score),
                "baseline_rmse": 1.0,
                "n": origins,
            }
        ],
        "fit_seconds": 0.2,
        "seconds": 0.4,
        "errors": [],
        "stderr": "",
    }


def _post_json(port: int, path: str, payload: dict[str, Any], token: str) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        return resp.status, json.loads(raw) if raw.strip() else {}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# G1, O5, G2, G3, G4, Dead-Code Cleanup
# ---------------------------------------------------------------------------


class TestV32WS1GatewayOutcomeAndTelemetry(unittest.TestCase):
    def test_g1_active_stream_denominator_immune_to_ttfb_and_aborted_by_close(self) -> None:
        """20 healthy long-context calls (15s TTFB + 25s stream @ 40 tok/s) + 1 aborted_by_close stay infra_valid."""

        pool = ("https", f"v32-g1-{id(self)}.local", 443, "")
        model = "g1-long-ctx-model"
        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 1000.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "g1.jsonl", deadline=t0 + 1800.0, model_ref=model)
            try:
                for i in range(20):
                    gw.record(
                        {
                            "status": 200,
                            "model": model,
                            "reply": {"message": {"content": "ok"}},
                            "usage": {"completion_tokens": 1000, "total_tokens": 5000},
                            "seconds": 40.0,
                            "upstream_seconds": 40.0,
                            "first_byte_seconds": 15.0,
                        },
                        started=t0 + i * 42.0,
                        ended=t0 + i * 42.0 + 40.0,
                        pool_key=pool,
                    )
                # Trailing aborted_by_close call with 0 output tokens and 300s wait MUST NOT dilute streaming TPS!
                gw.record(
                    {
                        "status": 499,
                        "model": model,
                        "seconds": 300.0,
                        "upstream_seconds": 300.0,
                        "first_byte_seconds": 10.0,
                        "aborted_by_close": True,
                        "error": "deadline cut",
                    },
                    started=t0 + 900.0,
                    ended=t0 + 1200.0,
                    pool_key=pool,
                )

                gdict = gw.to_dict()
                self.assertAlmostEqual(gdict["active_stream_seconds"], 500.0, places=1)
                self.assertEqual(gdict["qualifying_output_tokens"], 20_000)
                self.assertAlmostEqual(gdict["baseline_stream_tps"], 40.0, places=1)

                telem = _gateway_telemetry(SimpleNamespace(), gw)
                self.assertAlmostEqual(telem["active_stream_seconds"], 500.0, places=1)
                self.assertEqual(telem["qualifying_output_tokens"], 20_000)
                self.assertAlmostEqual(telem["streaming_tokens_per_sec"], 40.0, places=1)

                ep_payload = {
                    **telem,
                    "status": "timeout",
                    "termination_reason": "wall_timeout",
                    "answered_calls": 20,
                    "accepted_submissions": 1,
                    "submissions": 1,
                    "local_evaluations": 3,
                }
                self.assertFalse(is_provider_starved(ep_payload, budget_seconds=1800.0))
                outcome = classify_episode_outcome(ep_payload, budget_seconds=1800.0)
                self.assertFalse(outcome.provider_starved)
                self.assertTrue(outcome.infra_valid)

                # Direct outcome check on raw Gateway.to_dict() (without precomputed streaming_tokens_per_sec)
                raw_payload = {**gdict, "status": "timeout", "accepted_submissions": 1}
                self.assertFalse(is_provider_starved(raw_payload, budget_seconds=1800.0))

                # Contrast: genuinely throttled streaming (15 tok/s < 0.65 * 40 = 26) IS flagged starved!
                throttled_payload = {
                    "status": "timeout",
                    "answered_calls": 20,
                    "llm_wait_seconds": 1400.0,
                    "active_stream_seconds": 1000.0,
                    "qualifying_output_tokens": 15_000,
                    "output_tokens": 15_000,
                    "baseline_stream_tps": 40.0,
                    "ttfb_excess_seconds": 0.0,
                    "stream_pause_seconds": 0.0,
                }
                self.assertTrue(is_provider_starved(throttled_payload, budget_seconds=1800.0))

                # Legacy ledger fallback (without active_stream_seconds/qualifying_output_tokens) preserved!
                legacy_starved = {
                    "status": "timeout",
                    "answered_calls": 10,
                    "llm_wait_seconds": 1000.0,
                    "output_tokens": 15_000,
                    "baseline_stream_tps": 40.0,
                    "ttfb_excess_seconds": 0.0,
                    "stream_pause_seconds": 0.0,
                }
                self.assertTrue(is_provider_starved(legacy_starved, budget_seconds=1800.0))
            finally:
                gw.close()

    def test_o5_classify_episode_outcome_reads_nested_stats(self) -> None:
        """Nested-stats zero-work and nonzero-exit records cannot bypass classify_episode_outcome."""

        nested_zero_work = {
            "status": "finished",
            "stats": {"local_evaluations": 0, "submissions": 0, "exit_code": 0},
        }
        out_zw = classify_episode_outcome(nested_zero_work)
        self.assertFalse(out_zw.infra_valid)
        self.assertEqual(out_zw.invalid_reason, "zero_work_premature_exit")

        nested_nonzero_exit = {
            "status": "finished",
            "stats": {"local_evaluations": 2, "submissions": 0, "exit_code": 137},
        }
        out_nz = classify_episode_outcome(nested_nonzero_exit)
        self.assertFalse(out_nz.infra_valid)
        self.assertEqual(out_nz.invalid_reason, "nonzero_exit_without_accepted_submission")

        # Top-level positive counts override nested zeros cleanly
        top_override = {
            "status": "finished",
            "local_evaluations": 2,
            "submissions": 1,
            "exit_code": 0,
            "stats": {"local_evaluations": 0, "submissions": 0, "exit_code": 1},
        }
        out_ok = classify_episode_outcome(top_override)
        self.assertTrue(out_ok.infra_valid)

    def test_g2_session_telemetry_dict_exports_throttle_and_active_stream_fields(self) -> None:
        required = (
            "throttle_excess_seconds",
            "throttle_compensated_seconds",
            "baseline_stream_tps",
            "throttle_cap_saturated",
            "active_stream_seconds",
            "qualifying_output_tokens",
        )
        for key in required:
            self.assertIn(key, SESSION_TELEMETRY_KEYS)

        sess = Session(
            status="timeout",
            exit_code=0,
            killed=False,
            seconds=600.0,
            tokens=12000,
            metered_tokens=6000,
            llm_calls=12,
            answered_calls=12,
            failed_calls=0,
            refused_calls=0,
            final_text="done",
            trajectory={},
            activity={},
            throttle_excess_seconds=210.5,
            throttle_compensated_seconds=180.0,
            baseline_stream_tps=42.5,
            throttle_cap_saturated=True,
            active_stream_seconds=310.2,
            qualifying_output_tokens=11_500,
        )
        proj = session_telemetry_dict(sess)
        self.assertEqual(tuple(proj.keys()), SESSION_TELEMETRY_KEYS)
        self.assertAlmostEqual(proj["throttle_excess_seconds"], 210.5)
        self.assertAlmostEqual(proj["throttle_compensated_seconds"], 180.0)
        self.assertAlmostEqual(proj["baseline_stream_tps"], 42.5)
        self.assertTrue(proj["throttle_cap_saturated"])
        self.assertAlmostEqual(proj["active_stream_seconds"], 310.2)
        self.assertEqual(proj["qualifying_output_tokens"], 11_500)

        # Partial mapping fallback supplies clean defaults
        partial = session_telemetry_dict({"status": "finished"})
        self.assertEqual(partial["throttle_excess_seconds"], 0.0)
        self.assertEqual(partial["throttle_compensated_seconds"], 0.0)
        self.assertIsNone(partial["baseline_stream_tps"])
        self.assertFalse(partial["throttle_cap_saturated"])
        self.assertEqual(partial["active_stream_seconds"], 0.0)
        self.assertEqual(partial["qualifying_output_tokens"], 0)

    def test_g3_baseline_stream_tps_canonicalizes_provider_prefix(self) -> None:
        """New session with model_ref='provider/model' finds tracker calibrated under bare 'model'."""

        pool = ("https", f"v32-g3-{id(self)}.local", 443, "")
        bare_model = f"v32-g3-model-{id(self)}"
        prefixed_model = f"deepseek-official/{bare_model}"
        multi_slash_model = f"openrouter/anthropic/{bare_model}"
        tr = _throughput_tracker_for(pool, bare_model)
        for _ in range(10):
            tr.observe(48.0)
        with tempfile.TemporaryDirectory() as tmp:
            for ref in (prefixed_model, multi_slash_model, bare_model):
                gw = Gateway(
                    key="k",
                    token="tok",
                    log_path=Path(tmp) / "g3.jsonl",
                    upstream=f"https://{pool[1]}",
                    model_ref=ref,
                )
                try:
                    self.assertIsNone(gw._last_throughput_key)
                    self.assertAlmostEqual(gw.baseline_stream_tps or 0.0, 48.0, places=1)
                finally:
                    gw.close()

    def test_g4_throttle_cap_saturated_monotonic_at_remaining_total_zero_and_one(self) -> None:
        """No hair-trigger at eff_cap=1.0 and no false-drop cliff at eff_cap=0.0."""

        with tempfile.TemporaryDirectory() as tmp:
            t0 = clock.now() - 1000.0
            gw = Gateway(key=None, token="tok", log_path=Path(tmp) / "g4.jsonl", deadline=t0 + 1800.0)
            GatewayTimeouts().apply(gw, base_budget=1800.0)  # stall_cap=900, throttle_cap=900
            try:
                gw.answered = 1
                # Case 1: hard_comp=899 (remaining_total=1.0), throttle_excess=1.0 -> MUST be False (no hair-trigger)
                gw._stalled_spans = [(t0, t0 + 899.0)]
                gw.throttle_excess_seconds = 1.0
                gw._throttle_events = [(t0 + 900.0, 1.0)]
                self.assertFalse(gw.throttle_cap_saturated(include_ongoing=False))

                # Case 2: hard_comp=900 (remaining_total=0.0, eff_cap=0.0), throttle_excess=810.0 -> MUST be True!
                gw._stalled_spans = [(t0, t0 + 900.0)]
                gw.throttle_excess_seconds = 810.0
                gw._throttle_events = [(t0 + 900.0, 810.0)]
                self.assertTrue(gw.throttle_cap_saturated(include_ongoing=False))

                # Monotonicity sweep across hard_comp in [0, 300, 600, 899, 900] at throttle_excess=850.0
                gw.throttle_excess_seconds = 850.0
                gw._throttle_events = [(t0 + 900.0, 850.0)]
                for hc in (0.0, 300.0, 600.0, 899.0, 900.0):
                    gw._stalled_spans = [(t0, t0 + hc)] if hc > 0 else []
                    self.assertTrue(gw.throttle_cap_saturated(include_ongoing=False), f"failed at hard_comp={hc}")

                # Below 90% of throttle_cap (700 < 810) stays False even when remaining_total == 0
                gw._stalled_spans = [(t0, t0 + 900.0)]
                gw.throttle_excess_seconds = 700.0
                gw._throttle_events = [(t0 + 900.0, 700.0)]
                self.assertFalse(gw.throttle_cap_saturated(include_ongoing=False))
            finally:
                gw.close()

    def test_dead_code_cleanup_gateway(self) -> None:
        self.assertFalse(hasattr(gateway_mod, "EARLY_PACING_MIN_ELAPSED_SECONDS"))
        self.assertNotIn("EARLY_PACING_MIN_ELAPSED_SECONDS", gateway_mod.__all__)
        lim = _UpstreamLimiter()
        # _cond stays a lightweight lock alias so legacy white-box ``with limiter._cond:`` still works
        self.assertIs(lim._cond, lim._lock)
        with lim._cond:
            self.assertGreaterEqual(lim.limit, 1)


# ---------------------------------------------------------------------------
# G5 & G6: Malformed SSE Assembly & Subagent Loop-Breaker Isolation
# ---------------------------------------------------------------------------


class TestV32WS1GatewayAssembleAndLoopIsolation(unittest.TestCase):
    def test_g5_assemble_guards_null_index_and_list_content_and_finalize_never_drops_record(self) -> None:
        # 1) Direct assemble() on null index & list/dict content blocks
        sse_text = "\n\n".join([
            'data: {"choices":[{"delta":{"content":[{"type":"text","text":"hello "},"world"]}}]}',
            (
                'data: {"choices":[{"delta":{"tool_calls":[{"index":null,"id":"call_1",'
                '"function":{"name":"bash","arguments":"{\\"cmd\\":"}}]}}]}'
            ),
            'data: {"choices":[{"delta":{"tool_calls":[{"index":null,"function":{"arguments":"\\"ls\\"}"}}]}}]}',
            'data: {"choices":[{"delta":{"content":{"text":"!"}},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]) + "\n\n"
        assembled = assemble(sse_text, "text/event-stream")
        self.assertIsNotNone(assembled)
        assert assembled is not None
        self.assertEqual(assembled["message"]["content"], "hello world!")
        self.assertEqual(len(assembled["message"]["tool_calls"]), 1)
        self.assertEqual(assembled["message"]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(assembled["message"]["tool_calls"][0]["function"]["name"], "bash")
        self.assertEqual(assembled["message"]["tool_calls"][0]["function"]["arguments"], '{"cmd":"ls"}')

        # 2) End-to-end loopback SSE proxy: even if assemble() raises unexpectedly, _finalize_entry()
        #    still executes gateway.record() and flushes chunked EOF without hanging/crashing!
        class MalformedSSEUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                payload = sse_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MalformedSSEUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "g5_sse.jsonl"
            gw = Gateway(key="k", token="tok", log_path=log_path, upstream=url).start()
            self.addCleanup(gw.close)
            body = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
            with mock.patch.object(gateway_mod, "assemble", side_effect=TypeError("simulated proxy bug")):
                conn = http.client.HTTPConnection("127.0.0.1", gw.port, timeout=5.0)
                conn.request(
                    "POST",
                    "/deepseek/chat/completions",
                    body=body,
                    headers={"Authorization": "Bearer tok", "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                raw = resp.read()
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertIn(b"data: [DONE]", raw)
            # gateway.record() MUST have been called and logged the entry!
            self.assertEqual(gw.calls, 1)
            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)

    def test_g6_subagent_loop_isolation_and_continuation_reset(self) -> None:
        """Subagent no-ops cannot leak hints to main agent or trip episode-wide tool_loop_aborted."""

        replies: list[dict[str, Any]] = [
            # 1: main turn 1 (normal tool)
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "m1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}
            ]}, "finish_reason": "tool_calls"}]},
            # 2: subagent turn 1 (noop 1)
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"echo s1"}'}}
            ]}, "finish_reason": "tool_calls"}]},
            # 3: subagent turn 2 (noop 2 -> schedules hint ONLY for subagent!)
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s2", "type": "function", "function": {"name": "bash", "arguments": '{"command":"true"}'}}
            ]}, "finish_reason": "tool_calls"}]},
            # 4: main turn 2 (MUST NOT receive subagent's hint!)
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "m2", "type": "function", "function": {"name": "read", "arguments": '{"path":"b.py"}'}}
            ]}, "finish_reason": "tool_calls"}]},
            # 5: subagent turn 3 (receives ITS hint, still emits noop 3 -> aborts ONLY subagent!)
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "s3", "type": "function", "function": {"name": "bash", "arguments": '{"command":":"}'}}
            ]}, "finish_reason": "tool_calls"}]},
            # 6: main turn 3 (MUST STILL succeed with 200 after subagent aborted!)
            {"choices": [{"message": {"role": "assistant", "content": "main finished"}, "finish_reason": "stop"}]},
        ]
        seen_requests: list[dict[str, Any]] = []
        idx_lock = threading.Lock()
        idx_state = [0]

        class ScriptedUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                req = json.loads(raw.decode("utf-8"))
                with idx_lock:
                    seen_requests.append(req)
                    pos = idx_state[0]
                    idx_state[0] += 1
                rep = replies[pos]
                data = json.dumps(rep).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ScriptedUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        main_sys = {"role": "system", "content": "main system"}
        sub_sys = {"role": "system", "content": "subagent system"}

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "g6.jsonl", upstream=url).start()
            self.addCleanup(gw.close)

            # 1: main turn 1 establishes main thread
            st, _ = _post_json(
                gw.port, "/deepseek/chat/completions",
                {"model": "m", "messages": [main_sys, {"role": "user", "content": "main task"}]}, "tok"
            )
            self.assertEqual(st, 200)

            # 2 & 3: subagent 2 no-ops
            for sid in ("s0", "s1"):
                st, _ = _post_json(
                    gw.port, "/deepseek/chat/completions",
                    {"model": "m", "messages": [
                        sub_sys, {"role": "user", "content": "sub task"},
                        {"role": "tool", "tool_call_id": sid, "content": "ok"},
                    ]}, "tok"
                )
                self.assertEqual(st, 200)

            # 4: main turn 2 must NOT get subagent's pending hint!
            st, _ = _post_json(
                gw.port, "/deepseek/chat/completions",
                {"model": "m", "messages": [
                    main_sys, {"role": "user", "content": "main task"},
                    {"role": "tool", "tool_call_id": "m1", "content": "file content"},
                ]}, "tok"
            )
            self.assertEqual(st, 200)
            self.assertNotIn("[ecogym notice]", seen_requests[3]["messages"][-1]["content"])
            self.assertEqual(gw.noop_hints_emitted, 0)

            # 5: subagent turn 3 gets its own hint and trips subagent breaker (NOT episode-wide!)
            st, _ = _post_json(
                gw.port, "/deepseek/chat/completions",
                {"model": "m", "messages": [
                    sub_sys, {"role": "user", "content": "sub task"},
                    {"role": "tool", "tool_call_id": "s2", "content": ""},
                ]}, "tok"
            )
            self.assertEqual(st, 200)
            self.assertIn("[ecogym notice]", seen_requests[4]["messages"][-1]["content"])
            self.assertEqual(gw.noop_hints_emitted, 1)
            self.assertFalse(gw.tool_loop_aborted)

            # Subagent turn 4 is refused 429, WITHOUT polluting gw.failed or gw.failing!
            st_sub4, body_sub4 = _post_json(
                gw.port, "/deepseek/chat/completions",
                {"model": "m", "messages": [sub_sys, {"role": "user", "content": "sub task"}]}, "tok"
            )
            self.assertEqual(st_sub4, 429)
            self.assertIn("subagent", body_sub4["error"]["message"].lower())
            self.assertFalse(gw.tool_loop_aborted)
            self.assertFalse(gw.failing)
            self.assertEqual(gw.failed, 0)

            # 6: main turn 3 STILL runs and succeeds with 200!
            st_m3, _ = _post_json(
                gw.port, "/deepseek/chat/completions",
                {"model": "m", "messages": [
                    main_sys, {"role": "user", "content": "main task"},
                    {"role": "tool", "tool_call_id": "m2", "content": "done"},
                ]}, "tok"
            )
            self.assertEqual(st_m3, 200)
            self.assertFalse(gw.tool_loop_aborted)

        # Verify run_agent() calls reset_tool_loop_breakers() between continuations!
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, traj = base / "ep_cont", base / "traj_cont"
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
            gw_c = Gateway(key="k", token="tok", log_path=traj / "llm_calls.jsonl", deadline=now + 600.0)
            gw_c.record(
                {
                    "status": 200,
                    "request": {"messages": [{"role": "user", "content": "turn 1"}]},
                    "reply": {"message": {"tool_calls": [
                        {"function": {"name": "bash", "arguments": '{"command":"echo 1"}'}}
                    ]}},
                },
                started=now - 2.0,
                ended=now - 1.0,
            )
            gw_c._calls_started = 1
            self.assertEqual(len(gw_c._tool_loop_breaker._history), 1)

            follow_calls = [0]

            def _follow_up(n: int, _reply: str) -> str | None:
                follow_calls[0] += 1
                return "continue once" if n == 1 else None

            with (
                mock.patch.object(agent_mod, "confine_agent", side_effect=lambda _r, _p, _rt, _sb, cmd, **_k: cmd),
                mock.patch.object(agent_mod, "agent_profile", return_value=""),
                mock.patch.object(agent_mod, "store", return_value={"files": {}, "summary": {}}),
            ):
                sess = run_agent(
                    root=root,
                    prompt="initial",
                    agent=agent_mod.AgentSpec(model="deepseek-v4-flash", web_search=False),
                    tools=[],
                    gateway=gw_c,
                    deadline=now + 600.0,
                    trajectory=traj,
                    runtime=rt,
                    follow_up=_follow_up,
                )
            self.assertEqual(sess.continuations, 1)
            self.assertEqual(len(gw_c._tool_loop_breaker._history), 0)
            self.assertIsNone(gw_c._main_thread_key)


# ---------------------------------------------------------------------------
# G7: SFT Export Excludes tool_loop_aborted
# ---------------------------------------------------------------------------


class TestV32WS1ExportExcludesToolLoopAborted(unittest.TestCase):
    def test_g7_sft_export_excludes_tool_loop_aborted_episodes_and_evolver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_path = root / "ledger.sqlite"
            out_dir = root / "export_out"

            def _write_calls(traj_dir: Path, tool_call_id: str, digest: str) -> None:
                traj_dir.mkdir(parents=True, exist_ok=True)
                call = {
                    "seq": 1,
                    "path": "/deepseek/v1/chat/completions",
                    "status": 200,
                    "model": "deepseek-v4-flash",
                    "request": {
                        "messages": [
                            {"role": "user", "content": "solve"},
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": tool_call_id, "type": "function",
                                     "function": {"name": "mcp__ecogym__submit", "arguments": "{}"}}
                                ],
                            },
                            {
                                "role": "tool",
                                "tool_call_id": tool_call_id,
                                "content": json.dumps({"n": 1, "accepted": True, "digest": digest}),
                            },
                        ],
                        "tools": [],
                    },
                    "reply": {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"},
                }
                with gzip.open(traj_dir / "llm_calls.jsonl.gz", "wt", encoding="utf-8") as fh:
                    fh.write(json.dumps(call) + "\n")

            traj_good = root / "traj_good"
            traj_tla = root / "traj_tla"
            traj_legacy_tla = root / "traj_legacy_tla"
            traj_ev_tla = root / "traj_ev_tla"
            _write_calls(traj_good, "tc_good", "dig_good_1234")
            _write_calls(traj_tla, "tc_tla", "dig_tla_1234")
            _write_calls(traj_legacy_tla, "tc_ltla", "dig_ltla_1234")
            _write_calls(traj_ev_tla, "tc_evtla", "dig_evtla_1234")

            with Ledger(ledger_path) as ledger:
                for ep_id, status, extra_fin, traj, dig in (
                    ("ep:good", "finished", {}, traj_good, "dig_good_1234"),
                    ("ep:tla", "tool_loop_aborted", {"tool_loop_aborted": True}, traj_tla, "dig_tla_1234"),
                    (
                        "ep:legacy_tla",
                        "timeout",
                        {"tool_loop_aborted": True, "termination_reason": "tool_loop_aborted"},
                        traj_legacy_tla,
                        "dig_ltla_1234",
                    ),
                ):
                    ledger.append(ep_id, "episode_started", {
                        "task_id": "synthetic.task@1",
                        "model": "deepseek-v4-flash",
                        "harness": {"digest": "h1"},
                    })
                    ledger.append(ep_id, "episode_submitted", {
                        "n": 1, "digest": dig, "accepted": True, "local": {"score": 0.4},
                    })
                    ledger.append(ep_id, "episode_scored", {
                        "n": 1, "digest": dig, "status": "ok", "score": 0.4, "start": False,
                    })
                    ledger.append(ep_id, "episode_finished", {
                        "status": status,
                        "trajectory": {"dir": str(traj), "files": {"llm_calls.jsonl.gz": "ok"}},
                        "tokens": 500,
                        "seconds": 30.0,
                        **extra_fin,
                    })

                ledger.append("evo:run1", "evolver_finished", {
                    "generation": 1,
                    "status": "tool_loop_aborted",
                    "tool_loop_aborted": True,
                    "candidates": [{"status": "proposed", "digest": "c1"}],
                    "trajectory": {"dir": str(traj_ev_tla), "files": {"llm_calls.jsonl.gz": "ok"}},
                    "tokens": 500,
                    "seconds": 30.0,
                })

            manifest = export_dataset(ledger_path, out_dir, min_score=0.0, evolver=True)
            sft_lines = [
                json.loads(line)
                for line in (out_dir / "sft.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sessions_exported = [row["meta"]["session"] for row in sft_lines]
            self.assertEqual(sessions_exported, ["ep:good"])
            self.assertEqual(manifest["counts"]["sft"], 1)


# ---------------------------------------------------------------------------
# E1 & E4: Probe Non-Regression Guard, Two-Tier Parity, Pacing & Auto-Ratchet
# ---------------------------------------------------------------------------


class TestV32WS1ProbeGuardAndTwoTierParity(unittest.TestCase):
    def test_e1_double_improving_ac_passes_and_zero_ac_collapse_blocked(self) -> None:
        """E1: Passing incumbent_probes fixes false rejection & blocks 0% AC collapse under floor escape."""

        sel_ok = {"policy": WALK_FORWARD_SELECTION, "passed": True, "reason": "passed"}

        # Case 1 (Bug 1 repro): start 11/15 (73.3%, ac=1/5=20%) -> cand 12/15 (80.0%, ac=2/5=40%), min=0.70 -> PASSES!
        start_1 = _make_probe_summary(passed=11, total=15, ac_passed=1, ac_total=5, inv_passed=10, inv_total=10)
        cand_1 = _make_probe_summary(passed=12, total=15, ac_passed=2, ac_total=5, inv_passed=10, inv_total=10)
        res_1, warn_1 = apply_probe_non_regression_guard(
            sel_ok, cand_1, start_1, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(res_1["passed"], (res_1, warn_1))
        self.assertIsNone(warn_1)

        # Case 2 (Bug 2 repro): start 3/10 (30%, ac=0/5=0%) -> cand 5/10 (50%, ac=0/5=0%), min=0.70 -> BLOCKED!
        start_2 = _make_probe_summary(passed=3, total=10, ac_passed=0, ac_total=5, inv_passed=3, inv_total=5)
        cand_2 = _make_probe_summary(passed=5, total=10, ac_passed=0, ac_total=5, inv_passed=5, inv_total=5)
        res_2, warn_2 = apply_probe_non_regression_guard(
            sel_ok, cand_2, start_2, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(res_2["passed"], res_2)
        self.assertIn("probe_zero_task_collapse", res_2["failed_gates"])
        self.assertIsNotNone(warn_2)

        # Case 3: start 3/10 (30%, ac=1/5=20%) -> cand 5/10 (50%, ac=2/5=40%), min=0.70 -> strict double improve PASSES!
        start_3 = _make_probe_summary(passed=3, total=10, ac_passed=1, ac_total=5, inv_passed=2, inv_total=5)
        cand_3 = _make_probe_summary(passed=5, total=10, ac_passed=2, ac_total=5, inv_passed=3, inv_total=5)
        res_3, warn_3 = apply_probe_non_regression_guard(
            sel_ok, cand_3, start_3, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertTrue(res_3["passed"], (res_3, warn_3))

        # Case 4: overall improves (30% -> 50%) while active-control collapses (60% -> 20%) -> BLOCKED!
        start_4 = _make_probe_summary(passed=3, total=10, ac_passed=3, ac_total=5, inv_passed=0, inv_total=5)
        cand_4 = _make_probe_summary(passed=5, total=10, ac_passed=1, ac_total=5, inv_passed=4, inv_total=5)
        res_4, _ = apply_probe_non_regression_guard(
            sel_ok, cand_4, start_4, require_probes=True, min_probe_pass_rate=0.70
        )
        self.assertFalse(res_4["passed"], res_4)
        self.assertIn("probe_active_control_regression", res_4["failed_gates"])

    def _make_probed_tools(
        self,
        tmp: Path,
        *,
        start_eval: Evaluation,
        start_probes: dict[str, Any],
        require_probes: bool = True,
        min_probe_pass_rate: float | None = 0.70,
        target_probe_bar: float | None = None,
        with_probes: bool = True,
    ) -> EpisodeTools:
        base_bench = synthetic_bench(frame=synthetic_frame(days=40))
        probes_tuple = (
            (SimpleNamespace(name="ctrl_to_y", column="u", target="y", delta=1.0, expected_sign=1),)
            if with_probes
            else ()
        )
        fake_task = SimpleNamespace(
            id=base_bench.task.id,
            targets=base_bench.task.targets,
            target_names=base_bench.task.target_names,
            horizons=base_bench.task.horizons,
            max_horizon=base_bench.task.max_horizon,
            cells=base_bench.task.cells,
            probes=probes_tuple,
        )
        bench = SimpleNamespace(task=fake_task, frame=base_bench.frame, digest=base_bench.digest)
        root = tmp / "ep"
        sub_dir = root / "work" / "submission"
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "predictor.py").write_text(
            "class Predictor:\n"
            "    def __init__(self, spec): self.spec = spec\n"
            "    def fit(self, history): pass\n"
            "    def forecast(self, history):\n"
            "        return {t: [0.0 for _ in self.spec['horizons']] for t in self.spec['targets']}\n",
            encoding="utf-8",
        )
        start_prog = tmp / "start_prog"
        start_prog.mkdir(parents=True, exist_ok=True)
        (start_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
        start_rep = _make_report(start_eval.score())
        start_rec = {
            "n": None,
            "digest": "start_dig_v32",
            "program": str(start_prog),
            "start": True,
            "local": tools_mod._summary(start_rep),
            "report": start_rep,
            "evaluation": start_eval,
            "probes": start_probes,
            "healthy": True,
        }
        rt = Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=None, dsh=None)
        return EpisodeTools(
            bench=bench,
            root=root,
            runtime=rt,
            limits=Limits(fit_seconds=10.0, forecast_seconds=5.0, total_seconds=30.0),
            deadline=clock.now() + 600.0,
            usage=lambda: {"tokens": 0},
            event=lambda _k, _b: None,
            start=start_rec,
            programs=tmp / "programs",
            selection_policy=WALK_FORWARD_SELECTION,
            reuse_local=True,
            require_probes=require_probes,
            min_probe_pass_rate=min_probe_pass_rate,
            target_probe_bar=target_probe_bar,
            budget_minutes=20.0,
        )

    def test_e4_evaluate_local_10_to_submit_24_repair_parity_and_pacing_wording(self) -> None:
        """Cases 5A (horizon_loss_above_cap) & 5B (calibrated_bar_active=False) keep eval->submit parity."""

        # Case 5A: strong start (0.25), h=6 dips -0.045 (exceeds 0.03 strong cap, within 0.05 repair cap),
        # probes improve 0.60 -> 0.90. evaluate_local(10) passes -> submit(24) MUST upgrade & PASS!
        with tempfile.TemporaryDirectory() as tmp:
            horizons = (1, 6, 24)
            s_uq = _make_block_eval([0.75] * 10, stage_name=LOCAL_STAGE, horizons=horizons)
            c_uq = _make_block_eval(
                [0.75] * 10,
                stage_name=LOCAL_STAGE,
                horizons=horizons,
                horizon_errors={1: [0.68] * 10, 6: [0.795] * 10, 24: [0.68] * 10},
            )
            start_probes = _make_probe_summary(sample_size=24, passed=6, total=10)
            tools = self._make_probed_tools(
                Path(tmp), start_eval=s_uq, start_probes=start_probes, min_probe_pass_rate=0.70
            )
            probe_sizes: list[int] = []

            def fake_plan(_b: Any, _s: str = LOCAL_STAGE, *, sample_size: int = 24) -> list[ProbeScenario]:
                return [ProbeScenario(ask=np.arange(int(sample_size), dtype=np.int64), stage_future=None)]

            def fake_judge(_b: Any, _p: Path, _s: str, _rt: Any, *, probe_scenarios: Any = None, **_kw: Any) -> Any:
                rep = _make_report(c_uq.score())
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return rep, c_uq, runs
                return rep, c_uq

            def fake_run_probes(_b: Any, _p: Path, _rt: Any, *, sample_size: int = 24, **_kw: Any) -> dict[str, Any]:
                probe_sizes.append(int(sample_size))
                return _make_probe_summary(sample_size=int(sample_size), passed=9, total=10)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", side_effect=fake_plan),
                mock.patch.object(tools_mod, "judge_program", side_effect=fake_judge),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes),
            ):
                ev = tools.evaluate_local()
                self.assertTrue(ev["local_selection"]["passed"], ev)
                self.assertEqual(probe_sizes, [10])
                sub = tools.submit("repair submit 5A")
                self.assertEqual(probe_sizes, [10, 24])
                self.assertTrue(sub["replaces_start"], sub)
                self.assertTrue(sub["local_selection"]["passed"], sub)
                self.assertEqual(sub["probes"]["sample_size"], 24)

            # _pacing_notice wording when task has probes MUST NOT claim "零额外耗时"!
            tools.deadline = clock.now() + 60.0
            tools.submissions.clear()
            notice_probed = tools._pacing_notice()
            self.assertIsNotNone(notice_probed)
            self.assertNotIn("零额外耗时", notice_probed or "")
            self.assertIn("24", notice_probed or "")

        # Case 5B: strict mode (min_probe_pass_rate=None, target_probe_bar=None, calibrated_bar_active=False),
        # start=0.25, uq_delta=+0.002, probes repair 0.70 -> 1.00 (meets strict 1.0 parity with outer gate).
        with tempfile.TemporaryDirectory() as tmp:
            s_uq = _make_block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
            c_uq = _make_block_eval([0.748] * 10, stage_name=LOCAL_STAGE)  # +0.002 (< 0.003 margin)
            start_probes = _make_probe_summary(sample_size=24, passed=7, total=10)
            tools_b = self._make_probed_tools(
                Path(tmp),
                start_eval=s_uq,
                start_probes=start_probes,
                min_probe_pass_rate=None,
                target_probe_bar=None,
            )
            probe_sizes_b: list[int] = []

            def fake_plan_b(_b: Any, _s: str = LOCAL_STAGE, *, sample_size: int = 24) -> list[ProbeScenario]:
                return [ProbeScenario(ask=np.arange(int(sample_size), dtype=np.int64), stage_future=None)]

            def fake_judge_b(_b: Any, _p: Path, _s: str, _rt: Any, *, probe_scenarios: Any = None, **_kw: Any) -> Any:
                rep = _make_report(c_uq.score())
                if probe_scenarios:
                    runs = [
                        Run(
                            status="ok",
                            predicted=np.zeros((1, 1, int(sc.ask.size)), dtype=np.float64),
                            fit_seconds=0.1,
                            seconds=0.1,
                            errors=[],
                            stderr="",
                        )
                        for sc in probe_scenarios
                    ]
                    return rep, c_uq, runs
                return rep, c_uq

            def fake_run_probes_b(_b: Any, _p: Path, _rt: Any, *, sample_size: int = 24, **_kw: Any) -> dict[str, Any]:
                probe_sizes_b.append(int(sample_size))
                return _make_probe_summary(sample_size=int(sample_size), passed=10, total=10)

            with (
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
                mock.patch.object(tools_mod, "plan_local_probe_scenarios", side_effect=fake_plan_b),
                mock.patch.object(tools_mod, "judge_program", side_effect=fake_judge_b),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=fake_run_probes_b),
            ):
                ev_b = tools_b.evaluate_local()
                self.assertTrue(ev_b["local_selection"]["passed"], ev_b)
                sub_b = tools_b.submit("repair submit 5B")
                self.assertEqual(probe_sizes_b, [10, 24])
                self.assertTrue(sub_b["replaces_start"], sub_b)
                self.assertTrue(sub_b["local_selection"]["passed"], sub_b)

            # Contrast: probeless task retains "零额外耗时" wording
            tools_noprobe = self._make_probed_tools(
                Path(tmp) / "np", start_eval=s_uq, start_probes=start_probes, with_probes=False
            )
            tools_noprobe.deadline = clock.now() + 60.0
            notice_np = tools_noprobe._pacing_notice()
            self.assertIn("零额外耗时", notice_np or "")

    def _run_wall_timeout_ratchet_upgrade_case(self, n24_passed_count: int, expect_ratchet: bool) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            base_bench = synthetic_bench(frame=synthetic_frame(days=30))
            dummy_probe = SimpleNamespace(name="u_to_y", column="u", target="y", delta=1.0, expected_sign=1)
            probed_task = replace(base_bench.task, probes=(dummy_probe,))  # type: ignore[arg-type]
            bench = Bench(probed_task, base_bench.frame, optimization=list(base_bench.frame.episode_ids))
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw.jsonl", stall_compensation_cap=0.0)
            fake_gw.answered = 4

            s_uq = _make_block_eval([0.90] * 10, stage_name=LOCAL_STAGE)
            c_uq = _make_block_eval([0.75] * 10, stage_name=LOCAL_STAGE)
            cand_prog = tmp_path / "cand_prog"
            cand_prog.mkdir(parents=True)
            (cand_prog / "predictor.py").write_text("class Predictor:\n    pass\n", encoding="utf-8")
            upgrade_probe_calls: list[int] = []

            def _fake_start(_b: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                rep = _make_report(s_uq.score())
                return {
                    "n": None,
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": tools_mod._summary(rep),
                    "report": rep,
                    "evaluation": s_uq,
                    "probes": _make_probe_summary(sample_size=24, passed=4, total=4),
                    "start": True,
                }

            orig_init = tools_mod.EpisodeTools.__init__

            def _patched_init(self_t: Any, *args: Any, **kwargs: Any) -> None:
                orig_init(self_t, *args, **kwargs)
                cand_rep = _make_report(c_uq.score())
                self_t._local_cache[("fast_eval_dig", LOCAL_STAGE)] = (cand_rep, c_uq)
                self_t._local_probe_cache[("fast_eval_dig", LOCAL_EVAL_PROBE_SAMPLE_SIZE)] = _make_probe_summary(
                    sample_size=LOCAL_EVAL_PROBE_SAMPLE_SIZE, passed=4, total=4
                )
                fast_cand = {
                    "n": 1,
                    "digest": "fast_eval_dig",
                    "program": str(cand_prog),
                    "auto_ratchet": True,
                    "local": tools_mod._summary(cand_rep),
                    "local_selection": {
                        "policy": WALK_FORWARD_SELECTION,
                        "passed": True,
                        "reason": "passed",
                        "candidate_score": c_uq.score(),
                        "walk_forward_score": c_uq.score(),
                        "probe_pass_rate": 1.0,
                        "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                        "probe_tier": "fast_eval",
                        "unique_evaluations": 1,
                    },
                    "probe_sample_size": LOCAL_EVAL_PROBE_SAMPLE_SIZE,
                    "probe_tier": "fast_eval",
                    "probes": _make_probe_summary(sample_size=LOCAL_EVAL_PROBE_SAMPLE_SIZE, passed=4, total=4),
                }
                self_t._passing_evals = [fast_cand]
                self_t._best_passing_eval = fast_cand
                self_t.evaluations = 1

            def _fake_run_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                return Session(
                    status="timeout",
                    exit_code=1,
                    killed=True,
                    seconds=600.0,
                    tokens=2000,
                    metered_tokens=1000,
                    llm_calls=4,
                    answered_calls=4,
                    failed_calls=0,
                    refused_calls=0,
                    final_text="",
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    termination_reason="wall_timeout",
                )

            def _fake_probes(_b: Any, _p: Path, _rt: Any, *, sample_size: int = 24, **_kw: Any) -> dict[str, Any]:
                upgrade_probe_calls.append(int(sample_size))
                return _make_probe_summary(sample_size=int(sample_size), passed=n24_passed_count, total=4)

            scored_rep = {
                "stage": "model_selection",
                "judge_protocol": "causal_stream/2",
                "status": "ok",
                "origins": 10,
                "score": 0.25,
                "interval": [0.2, 0.3],
                "coverage": 1.0,
                "cells": {},
                "fit_seconds": 0.1,
                "seconds": 0.2,
                "errors": [],
            }
            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(
                    runner_mod,
                    "export_visible",
                    return_value={"rows": 100, "boundaries": workspace_mod.boundaries(bench)},
                ),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(tools_mod, "calibration_pre_stage", return_value=None),
                mock.patch.object(tools_mod, "run_local_counterfactual_probes", side_effect=_fake_probes),
                mock.patch.object(tools_mod.EpisodeTools, "__init__", _patched_init),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_run_agent),
                mock.patch.object(runner_mod, "judge_steady", return_value=(dict(scored_rep), object())),
                mock.patch.object(runner_mod, "reference_scores", return_value={}),
                mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                mock.patch.object(runner_mod, "file_digest", return_value="pd"),
            ):
                (tmp_path / "scored.npz").write_bytes(b"npz")
                res = run_episode(
                    EpisodeConfig(
                        task="synthetic",
                        minutes=10.0,
                        require_probes=True,
                        min_probe_pass_rate=0.70,
                    ),
                    ledger_path,
                    bench=bench,  # type: ignore[arg-type]
                )
            fake_gw.close()

            self.assertEqual(upgrade_probe_calls, [LOCAL_SUBMIT_PROBE_SAMPLE_SIZE])
            if expect_ratchet:
                self.assertTrue(res["scored"]["auto_ratchet"])
                self.assertEqual(res["scored"]["digest"], "fast_eval_dig")
            else:
                self.assertFalse(res["scored"]["auto_ratchet"])
                self.assertTrue(res["scored"]["start"])

    def test_e4_wall_timeout_auto_ratchet_upgrades_fast_eval_to_n24_in_runner(self) -> None:
        """Wall-timeout auto-ratchet upgrades fast_eval (n=10) -> submit_full (n=24) & fails closed on n=24 fail."""

        self._run_wall_timeout_ratchet_upgrade_case(4, True)
        self._run_wall_timeout_ratchet_upgrade_case(1, False)


# ---------------------------------------------------------------------------
# E5 & DI-1: Sparse min_history_finite Backtest & Dynamic TASK.md Capabilities
# ---------------------------------------------------------------------------


class TestV32WS1SparseBacktestAndTaskDoc(unittest.TestCase):
    def test_e5_export_visible_and_backtest_sparse_min_history_finite_parity(self) -> None:
        """export_visible exports min_history_finite; ecotk.backtest matches protocol.origins.eligible_cells()."""

        base_frame = synthetic_frame(days=40)
        # Create a sparse staggered two-target dataset where y_a and y_b are NEVER jointly dense across
        # all 8 history steps, and y_b has intermittent missing gaps.
        n_rows = len(base_frame.time)
        t_idx = np.arange(n_rows, dtype=np.float64)
        y_a = 10.0 + np.sin(2.0 * np.pi * t_idx / 24.0)
        y_b = 20.0 + np.cos(2.0 * np.pi * t_idx / 24.0)
        # Drop every 5th sample of y_a and every 5th+2 sample of y_b -> dense 8-step conjunction is 0%!
        y_a[::5] = np.nan
        y_b[2::5] = np.nan
        cols = {
            "y_a": y_a,
            "y_b": y_b,
            "driver": np.sin(2.0 * np.pi * t_idx / 12.0),
        }
        specs = {
            "y_a": ColumnSpec("y_a", "Target A", "target", "u"),
            "y_b": ColumnSpec("y_b", "Target B", "target", "u"),
            "driver": ColumnSpec("driver", "Driver", "environment", "u"),
        }
        sparse_frame = replace(
            base_frame,
            dataset_id="v32_sparse_synth",
            columns=cols,
            specs=specs,
            digest="v32_sparse_dig",
        )
        base_bench = synthetic_bench(frame=base_frame)
        sparse_task = replace(
            base_bench.task,
            id="v32.sparse@1",
            dataset="v32_sparse_synth",
            targets=(Target("y_a", 1.0), Target("y_b", 1.0)),
            horizons=(1, 6),
            history_steps=8,
            season_steps=24,
            history_scope="episode",
            protocol=replace(base_bench.task.protocol, embargo=0, min_history_finite=4),
        )
        bench = Bench(sparse_task, sparse_frame, optimization=list(sparse_frame.episode_ids))

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            export_visible(bench, data_dir)
            spec = json.loads((data_dir / "spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec.get("min_history_finite"), 4)

            # Score the exact calibration_uq stage window and compare cell counts with eligible_cells()!
            cal_stage = bench.stage(LOCAL_STAGE)
            elig_mat = eligible_cells(cal_stage.origins, sparse_task)
            expected_n = {
                f"{cell.target}@{cell.horizon}": int(elig_mat[c_idx].sum())
                for c_idx, cell in enumerate(sparse_task.cells)
            }
            self.assertTrue(all(v > 0 for v in expected_n.values()), expected_n)

            try:
                rt = discover_runtime()
            except (SandboxUnavailable, PermissionError):
                self.skipTest("agent runtime with pandas not available")

            bounds = workspace_mod.boundaries(bench)
            local_start, local_end = bounds["local_check"]
            script = (
                "import json, pathlib, sys\n"
                "import numpy as np\n"
                "import pandas as pd\n"
                f"sys.path.insert(0, {str(_TEMPLATE_ROOT)!r})\n"
                "from ecotk import backtest\n"
                f"data_dir = pathlib.Path({str(data_dir)!r})\n"
                "spec = json.loads((data_dir / 'spec.json').read_text(encoding='utf-8'))\n"
                "history = pd.read_csv(data_dir / 'history.csv', index_col='time', parse_dates=True)\n"
                "class MeanPredictor:\n"
                "    def __init__(self, sp):\n"
                "        self.targets = sp['targets']\n"
                "        self.horizons = sp['horizons']\n"
                "        self.means = {}\n"
                "    def fit(self, df):\n"
                "        for t in self.targets:\n"
                "            vals = df[t].dropna().to_numpy(dtype=float)\n"
                "            self.means[t] = float(np.mean(vals)) if vals.size else 0.0\n"
                "    def forecast(self, df):\n"
                "        return {t: [self.means[t] for _ in self.horizons] for t in self.targets}\n"
                f"s_start, s_end = {local_start!r}, {local_end!r}\n"
                "res_sparse = backtest.run(MeanPredictor, spec, history, s_start, s_end)\n"
                "dense_spec = {k: v for k, v in spec.items() if k != 'min_history_finite'}\n"
                "res_dense = backtest.run(MeanPredictor, dense_spec, history, s_start, s_end)\n"
                "print(json.dumps({'sparse': res_sparse, 'dense': res_dense}))\n"
            )
            proc = subprocess.run(
                [str(rt.python), "-c", script],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            res_sparse = payload["sparse"]
            res_dense = payload["dense"]

            self.assertIsNotNone(res_sparse["score"])
            for cell_key, exp_count in expected_n.items():
                self.assertIsNotNone(res_sparse["cells"][cell_key], cell_key)
                self.assertEqual(res_sparse["cells"][cell_key]["n"], exp_count, cell_key)
            # Contrast: removing min_history_finite reverts to strict dense conjunction -> 0 eligible origins!
            self.assertIsNone(res_dense["score"])

    def test_di1_task_doc_model_tools_section_dynamic_capabilities_and_cache_accuracy(self) -> None:
        """DI-1: pretrained_on=True lists only available models and never claims uncached weights are cached."""

        allowed = (
            "chronos3_cov",
            "chronos3_univar",
            "chronos2_cov",
            "chronos_bolt",
            "tirex2",
            "tabpfn_v2",
            "tabicl_v2",
            "catboost",
            "dlinear_revin",
        )
        fake_caps = {
            "hardware": {"label": "NVIDIA L4", "effective_device": "cuda", "cuda_available": True},
            "model_runtime_ready": True,
            "models": {
                "chronos3_cov": {"status": "missing_dep", "weights_cached": False},
                "chronos3_univar": {"status": "missing_dep", "weights_cached": False},
                "chronos2_cov": {"status": "ready", "weights_cached": False},
                "chronos_bolt": {"status": "ready", "weights_cached": True},
                "tirex2": {"status": "missing_dep", "weights_cached": False},
                "tabpfn_v2": {"status": "missing_dep", "weights_cached": False},
                "tabicl_v2": {"status": "missing_dep", "weights_cached": False},
                "catboost": {"status": "ready", "weights_cached": True},
                "dlinear_revin": {"status": "ready", "weights_cached": True},
            },
        }
        ctx = ModelToolsContext(
            config=ModelToolsConfig(
                model_tools_enabled=True,
                model_pretrained_enabled=True,
                model_training_enabled=True,
                model_device="cuda",
                enabled_models=allowed,
            ),
            allowed_models=allowed,
        )
        with mock.patch("ecogym.episodes.models.catalog.probe_capabilities", return_value=fake_caps):
            md = workspace_mod._model_tools_section(ctx)

        # Must dynamically recommend installed models
        self.assertIn("`chronos2_cov`", md)
        self.assertIn("`chronos_bolt`", md)
        self.assertIn("`catboost`", md)
        # Must NOT claim all weights are pre-installed & cached
        self.assertNotIn("已预装并缓存了以下基座模型", md)
        self.assertIn("按需", md)

        # Uninstalled models MUST appear only in the unavailable line, NEVER in recommendation/API lines!
        rec_and_api_lines = [
            line for line in md.splitlines() if "当前不可用" not in line
        ]
        rec_text = "\n".join(rec_and_api_lines)
        for unavail_id in ("chronos3_cov", "chronos3_univar", "tirex2", "tabpfn_v2", "tabicl_v2"):
            self.assertNotIn(unavail_id, rec_text, f"{unavail_id} leaked outside unavailable_notes:\n{rec_text}")


if __name__ == "__main__":
    unittest.main()
