"""V33 Cluster 4 regression tests for inner-loop runtime resilience.

Covers:
1. Early provider SSE degenerate-stream abort (`_RepetitionBreaker`) isolation & turn-level recovery:
   - Per-thread SSE repetition tracking + bounded turn-level recovery nudge injection on retry
     (preserving unmodified logged requests and 100% compatibility with `degenerate_graceful_stop`);
   - Clean per-turn streak reset on distinct subsequent turns after `degenerate_graceful_stop`,
     strict `MAX_SSE_DEGENERATE_RECOVERY_RETRIES` bound, and subagent thread isolation;
   - `_follow_up()` scrubbing repeating garbage replies and resetting gateway SSE state on
     degenerate-stream early exits;
   - `_provider_starved()` & `run_episode()` classifying zero-progress provider SSE repetition
     terminations as unscored `infra_failed` (`termination_reason="infra_degenerate_stream"`) while
     strictly preserving tool-loop aborts, recovered episodes, and substantive edits.
2. Mid-episode zero-`evaluate_local` & metered token-budget structural pacing checkpoints:
   - One-shot midpoint zero-eval checkpoint (`< 50%` wall left with 0 evals, tailored to weak vs
     strong starting templates) and one-shot `<= 25%` token-budget warning in `_make_budget_hint_callback`,
     prioritized cleanly below `urgent`/`warn`/`early_pacing` with gateway telemetry export;
   - Additive `zero_eval_checkpoint` and `token_budget_warning` surfacing in `EpisodeTools.task_info()`
     and `EpisodeTools.note()`.
3. Combined uncompensated hard-stall + slow-stream starvation guard (closing the silo crack between
   standalone hard-stall and slow-stream thresholds) and `_ToolLoopBreaker` pre-abort corrective hints
   + iterative sweep safety.
"""

from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from ecogym.episodes import gateway as gateway_mod
from ecogym.episodes import runner as runner_mod
from ecogym.episodes import tools as tools_mod
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import (
    MAX_SSE_DEGENERATE_RECOVERY_RETRIES,
    Gateway,
    _ToolLoopBreaker,
)
from ecogym.episodes.judge import Limits
from ecogym.episodes.outcome import classify_episode_outcome
from ecogym.episodes.runner import (
    BUDGET_HINT_MIDPOINT_ZERO_EVAL_SHARE,
    BUDGET_HINT_TOKEN_WARN_SHARE,
    COMBINED_PROVIDER_LOSS_SHARE,
    EARLY_SSE_DEGENERATE_BUDGET_SHARE,
    EpisodeConfig,
    _follow_up,
    _gateway_telemetry,
    _is_combined_provider_starved,
    _make_budget_hint_callback,
    _provider_starved,
    run_episode,
)
from ecogym.episodes.sandbox import Runtime
from ecogym.episodes.tools import EpisodeTools
from ecogym.kernel import clock
from tests.ecogym.helpers import synthetic_bench, synthetic_frame


def _post_raw(port: int, path: str, payload: dict[str, Any], token: str) -> tuple[int, bytes]:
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
        raw = b""
        with contextlib.suppress(http.client.IncompleteRead, OSError):
            raw = resp.read()
        return resp.status, raw
    finally:
        conn.close()


def _bash_reply(cmd: str, call_id: str = "tc1") -> dict[str, Any]:
    return {
        "message": {
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                }
            ]
        }
    }


def _tool_reply(name: str, args: dict[str, Any], call_id: str = "tc1") -> dict[str, Any]:
    return {
        "message": {
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ]
        }
    }


# ---------------------------------------------------------------------------
# 1. Provider SSE Degenerate-Stream Recovery & Per-Thread Isolation (gateway.py)
# ---------------------------------------------------------------------------


class TestV33SseDegenerateRecoveryGateway(unittest.TestCase):
    def test_sse_degenerate_abort_turn_level_retry_perturbation_and_clean_recovery(self) -> None:
        """Call 1 SSE repetition aborts & schedules recovery hint; Call 2 receives perturbed prompt & recovers."""

        repeat_phrase = "care" * 8
        received_requests: list[dict[str, Any]] = []
        call_num = [0]

        class RecoveringSseUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                self.close_connection = True
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                req = json.loads(raw.decode("utf-8"))
                received_requests.append(req)
                call_num[0] += 1

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(data: bytes) -> None:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                try:
                    last_txt = str(req["messages"][-1].get("content") or "")
                    if call_num[0] == 1 or "[ecogym stream-recovery]" not in last_txt:
                        for _ in range(15):
                            evt = json.dumps({"choices": [{"index": 0, "delta": {"content": repeat_phrase}}]})
                            send_chunk(f"data: {evt}\n\n".encode())
                    else:
                        ok_evt = json.dumps(
                            {
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": "clean recovered reply"},
                                        "finish_reason": "stop",
                                    }
                                ]
                            }
                        )
                        send_chunk(f"data: {ok_evt}\n\n".encode())
                        send_chunk(b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RecoveringSseUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "sse_recover.jsonl"
            gw = Gateway(key="k", token="tok", log_path=log_path, upstream=url).start()
            try:
                req = {
                    "model": "deepseek-v4-flash",
                    "stream": True,
                    "messages": [{"role": "user", "content": "build model"}],
                }
                # Call 1: hits SSE repetition -> aborted & schedules recovery hint
                _st1, _ = _post_raw(gw.port, "/deepseek/v1/chat/completions", req, "tok")
                self.assertEqual(gw.sse_degenerate_aborts, 1)
                self.assertEqual(gw.main_sse_degenerate_aborts, 1)
                self.assertEqual(gw.degenerate_aborts, 1)
                self.assertEqual(gw.sse_degenerate_retries, 0)
                self.assertTrue(gw.last_chat_was_sse_degenerate)

                # Call 2: retry of identical prompt receives recovery nudge -> recovers cleanly!
                st2, raw2 = _post_raw(gw.port, "/deepseek/v1/chat/completions", req, "tok")
                self.assertEqual(st2, 200)
                self.assertIn(b"clean recovered reply", raw2)
                self.assertEqual(gw.answered, 1)
                self.assertEqual(gw.sse_degenerate_aborts, 1)
                self.assertEqual(gw.sse_degenerate_retries, 1)
                self.assertEqual(gw.sse_degenerate_graceful_stops, 0)
                self.assertFalse(gw.last_chat_was_sse_degenerate)
                self.assertEqual(gw._degenerate_streak, 0)

                # Outbound Call 2 carried the recovery hint, while logged entry["request"] stayed unmodified!
                self.assertIn("[ecogym stream-recovery]", received_requests[1]["messages"][-1]["content"])
                gdict = gw.to_dict()
                self.assertEqual(gdict["sse_degenerate_aborts"], 1)
                self.assertEqual(gdict["sse_degenerate_retries"], 1)
                self.assertEqual(gdict["sse_degenerate_graceful_stops"], 0)
                self.assertFalse(gdict["last_chat_was_sse_degenerate"])
            finally:
                gw.close()

            entries = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(entries), 2)
            self.assertTrue(entries[0]["degenerate_loop"])
            self.assertTrue(entries[1]["sse_degenerate_retry_injected"])
            self.assertEqual(entries[1]["request"]["messages"][-1]["content"], "build model")

    def test_sse_degenerate_bounded_retries_graceful_stop_and_new_turn_reset(self) -> None:
        """Consecutive repeat triggers graceful stop; a brand-new turn gets a fresh bounded retry up to cap."""

        self.assertEqual(MAX_SSE_DEGENERATE_RECOVERY_RETRIES, 2)
        repeat_phrase = "loop" * 8
        received_requests: list[dict[str, Any]] = []

        class AlwaysLoopUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                self.close_connection = True
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                req = json.loads(raw.decode("utf-8"))
                received_requests.append(req)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(data: bytes) -> None:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                try:
                    prefix = b'data: {"choices":[{"index":0,"delta":{"content":"head "}}]}\n\n'
                    send_chunk(prefix)
                    for _ in range(15):
                        evt = json.dumps({"choices": [{"index": 0, "delta": {"content": repeat_phrase}}]})
                        send_chunk(f"data: {evt}\n\n".encode())
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), AlwaysLoopUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "sse_bounded.jsonl"
            gw = Gateway(key="k", token="tok", log_path=log_path, upstream=url).start()
            try:
                turn1_req = {
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "user", "content": "turn 1"}],
                }
                # Turn 1, Call 1: aborted (retry scheduled)
                _post_raw(gw.port, "/deepseek/v1/chat/completions", turn1_req, "tok")
                # Turn 1, Call 2: retry hint injected (#1), still loops -> graceful stop
                _st2, raw2 = _post_raw(gw.port, "/deepseek/v1/chat/completions", turn1_req, "tok")
                self.assertIn(b'"finish_reason":"length"', raw2)
                self.assertEqual(gw.sse_degenerate_retries, 1)
                self.assertEqual(gw.sse_degenerate_graceful_stops, 1)

                # Turn 2 (brand-new message fingerprint) gets fresh Call 1 retry (NOT immediate graceful stop!)
                turn2_req = {
                    "model": "m",
                    "stream": True,
                    "messages": [
                        {"role": "user", "content": "turn 1"},
                        {"role": "assistant", "content": "head"},
                        {"role": "user", "content": [{"type": "text", "text": "turn 2 list content"}]},
                    ],
                }
                _st3, raw3 = _post_raw(gw.port, "/deepseek/v1/chat/completions", turn2_req, "tok")
                self.assertNotIn(b'"finish_reason":"length"', raw3)  # fresh turn cut instead of immediate truncate!
                # Turn 2, Call 2: retry hint injected (#2, list-content user msg), still loops -> graceful stop
                _st4, raw4 = _post_raw(gw.port, "/deepseek/v1/chat/completions", turn2_req, "tok")
                self.assertIn(b'"finish_reason":"length"', raw4)
                self.assertEqual(gw.sse_degenerate_retries, 2)
                self.assertEqual(gw.sse_degenerate_graceful_stops, 2)
                self.assertTrue(
                    any(
                        isinstance(blk, dict) and "[ecogym stream-recovery]" in str(blk.get("text") or "")
                        for blk in received_requests[3]["messages"][-1]["content"]
                    )
                )

                # Turn 3: retry cap (MAX_SSE_DEGENERATE_RECOVERY_RETRIES == 2) reached -> no 3rd hint injected!
                turn3_req = {
                    "model": "m",
                    "stream": True,
                    "messages": [
                        {"role": "user", "content": "turn 1"},
                        {"role": "user", "content": "turn 3"},
                    ],
                }
                _post_raw(gw.port, "/deepseek/v1/chat/completions", turn3_req, "tok")
                _post_raw(gw.port, "/deepseek/v1/chat/completions", turn3_req, "tok")
                self.assertEqual(gw.sse_degenerate_retries, 2)
                self.assertNotIn("[ecogym stream-recovery]", str(received_requests[5]["messages"][-1]["content"]))
            finally:
                gw.close()

    def test_sse_degenerate_subagent_thread_isolation(self) -> None:
        """Subagent SSE repetition abort never leaks recovery hints or streak into the main thread."""

        repeat_phrase = "sub" * 10
        received_requests: list[dict[str, Any]] = []

        class SubagentLoopUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                self.close_connection = True
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                req = json.loads(raw.decode("utf-8"))
                received_requests.append(req)
                sys_txt = str(req["messages"][0].get("content") or "")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(data: bytes) -> None:
                    self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                try:
                    if "subagent" in sys_txt:
                        for _ in range(15):
                            evt = json.dumps({"choices": [{"index": 0, "delta": {"content": repeat_phrase}}]})
                            send_chunk(f"data: {evt}\n\n".encode())
                    else:
                        ok_evt = json.dumps(
                            {"choices": [{"index": 0, "delta": {"content": "main ok"}, "finish_reason": "stop"}]}
                        )
                        send_chunk(f"data: {ok_evt}\n\n".encode())
                        send_chunk(b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SubagentLoopUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "sub_iso.jsonl", upstream=url).start()
            try:
                main_req = {
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "system", "content": "main"}, {"role": "user", "content": "start"}],
                }
                sub_req = {
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "system", "content": "subagent"}, {"role": "user", "content": "explore"}],
                }
                # Establish main thread
                st1, _ = _post_raw(gw.port, "/deepseek/v1/chat/completions", main_req, "tok")
                self.assertEqual(st1, 200)
                # Subagent hits SSE repetition loop
                _post_raw(gw.port, "/deepseek/v1/chat/completions", sub_req, "tok")
                self.assertEqual(gw.sse_degenerate_aborts, 1)
                self.assertEqual(gw.main_sse_degenerate_aborts, 0)
                self.assertFalse(gw.last_chat_was_sse_degenerate)
                self.assertEqual(gw._degenerate_streak, 0)

                # Main thread's next call MUST NOT receive subagent's stream-recovery hint!
                st_main2, _ = _post_raw(gw.port, "/deepseek/v1/chat/completions", main_req, "tok")
                self.assertEqual(st_main2, 200)
                self.assertNotIn("[ecogym stream-recovery]", received_requests[2]["messages"][-1]["content"])
                self.assertEqual(gw.sse_degenerate_retries, 0)

                # Subagent's retry DOES receive its own stream-recovery hint!
                _post_raw(gw.port, "/deepseek/v1/chat/completions", sub_req, "tok")
                self.assertIn("[ecogym stream-recovery]", received_requests[3]["messages"][-1]["content"])
                self.assertEqual(gw.sse_degenerate_retries, 1)
                self.assertEqual(gw.main_sse_degenerate_aborts, 0)
            finally:
                gw.close()


# ---------------------------------------------------------------------------
# 2. Early Degenerate-Abort Isolation & Clean Follow-Up Reset (runner.py)
# ---------------------------------------------------------------------------


class TestV33RunnerSseDegenerateIsolationAndFollowUp(unittest.TestCase):
    def test_follow_up_scrubs_repeating_tail_and_resets_sse_state(self) -> None:
        now = clock.now()
        tools = SimpleNamespace(
            start={"healthy": True, "local": {"score": 0.0}},
            evaluations=0,
            fresh_evaluations=0,
            submissions=[],
            notes=[],
            selection_policy="walk_forward/1",
            best_local=lambda: None,
            final=lambda: None,
            scored_text=lambda: "起始程序",
        )
        reset_called = [0]
        ask_deg = _follow_up(
            tools,  # type: ignore[arg-type]
            deadline=now + 1500.0,
            minutes=30.0,
            sse_degenerate_fn=lambda: True,
            on_sse_recovery_reset=lambda: reset_called.__setitem__(0, reset_called[0] + 1),
        )
        prompt = ask_deg(1, "care" * 500)
        self.assertIsNotNone(prompt)
        assert prompt is not None
        self.assertEqual(reset_called[0], 1)
        self.assertNotIn("carecarecare", prompt)
        self.assertIn("复读循环", prompt)

        # Normal non-degenerate exit preserves reply excerpt
        ask_norm = _follow_up(
            tools,  # type: ignore[arg-type]
            deadline=now + 1500.0,
            minutes=30.0,
            sse_degenerate_fn=lambda: False,
        )
        prompt_norm = ask_norm(1, "Normal progress summary xyz123")
        self.assertIsNotNone(prompt_norm)
        self.assertIn("Normal progress summary xyz123", prompt_norm or "")

    def test_early_single_sse_degenerate_abort_isolated_as_infra_failed(self) -> None:
        """Early provider SSE abort with 0 evals & 0 subs classifies as infra_failed without burning judge CPU."""

        self.assertAlmostEqual(EARLY_SSE_DEGENERATE_BUDGET_SHARE, 0.50, places=4)
        empty_tools = SimpleNamespace(
            evaluations=0,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        progressed_tools = SimpleNamespace(
            evaluations=1,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )

        # Case 1: Early crashed session after 1 SSE degenerate abort (261s of 1800s, 0 evals, 0 subs) -> infra_failed!
        sess_early_crash = SimpleNamespace(
            status="crashed",
            exit_code=1,
            seconds=261.3,
            stalled_seconds=12.0,
            lost_seconds=12.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            failed_calls=1,
            answered_calls=6,
            degenerate_aborts=1,
            sse_degenerate_aborts=1,
            last_chat_was_sse_degenerate=True,
            tool_loop_aborted=False,
            termination_reason="crashed",
        )
        diag1 = _provider_starved(sess_early_crash, empty_tools, 1800.0, workspace_edited=False)
        self.assertIsNotNone(diag1)
        self.assertIn("provider SSE repetition abort", diag1 or "")

        # Case 2: Clean finish after degenerate_graceful_stop (261s, 0 evals, 0 subs) -> ALSO infra_failed!
        sess_graceful_finish = SimpleNamespace(
            **{
                **sess_early_crash.__dict__,
                "status": "finished",
                "exit_code": 0,
                "termination_reason": "finished",
                "degenerate_aborts": 2,
                "sse_degenerate_aborts": 2,
                "sse_degenerate_graceful_stops": 1,
                "last_chat_was_sse_degenerate": True,
            }
        )
        diag2 = _provider_starved(sess_graceful_finish, empty_tools, 1800.0, workspace_edited=False)
        self.assertIsNotNone(diag2)
        self.assertIn("provider SSE repetition abort", diag2 or "")

        # Safety 1: Agent recovered and ran >= 1 evaluate_local -> NOT infra_failed!
        self.assertIsNone(_provider_starved(sess_early_crash, progressed_tools, 1800.0, workspace_edited=False))

        # Safety 2: Tool-loop abort (NOT SSE abort) -> NEVER infra_failed!
        sess_tla = SimpleNamespace(
            **{
                **sess_early_crash.__dict__,
                "status": "tool_loop_aborted",
                "tool_loop_aborted": True,
                "termination_reason": "tool_loop_aborted",
                "sse_degenerate_aborts": 0,
                "last_chat_was_sse_degenerate": False,
            }
        )
        self.assertIsNone(_provider_starved(sess_tla, empty_tools, 1800.0, workspace_edited=False))

        # Safety 3: Subagent-only SSE abort (main_sse_degenerate_aborts == 0) -> main episode NOT infra_failed!
        with tempfile.TemporaryDirectory() as tmp:
            gw_sub = Gateway(key=None, token="tok", log_path=Path(tmp) / "gw_sub.jsonl")
            try:
                gw_sub.sse_degenerate_aborts = 1
                gw_sub.main_sse_degenerate_aborts = 0
                gw_sub.degenerate_aborts = 1
                gw_sub.last_chat_was_sse_degenerate = False
                sess_sub = SimpleNamespace(
                    **{
                        **sess_early_crash.__dict__,
                        "status": "finished",
                        "exit_code": 0,
                        "last_chat_was_sse_degenerate": False,
                    }
                )
                self.assertIsNone(
                    _provider_starved(sess_sub, empty_tools, 1800.0, gateway=gw_sub, workspace_edited=False)
                )
            finally:
                gw_sub.close()

        # Safety 4: Single early transient SSE abort that recovered (last_chat_was_sse_degenerate=False) and later
        # substantively edited predictor.py until timeout at 1800s -> NOT infra_failed (preserves auto-ratchet)!
        sess_recovered_late = SimpleNamespace(
            **{
                **sess_early_crash.__dict__,
                "status": "timeout",
                "seconds": 1800.0,
                "last_chat_was_sse_degenerate": False,
            }
        )
        self.assertIsNone(_provider_starved(sess_recovered_late, empty_tools, 1800.0, workspace_edited=True))

        # End-to-end run_episode: zero-progress early SSE abort -> infra_failed / infra_degenerate_stream,
        # judge_steady NEVER called, score=None, outcome.infra_valid=False!
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / "gw_sse_e2e.jsonl")
            fake_gw.answered = 6
            fake_gw.degenerate_aborts = 2
            fake_gw.sse_degenerate_aborts = 2
            fake_gw.main_sse_degenerate_aborts = 2
            fake_gw.sse_degenerate_retries = 1
            fake_gw.sse_degenerate_graceful_stops = 1
            fake_gw.last_chat_was_sse_degenerate = True

            def _fake_start(_b: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any) -> dict[str, Any]:
                sdir = programs / "start"
                sdir.mkdir(parents=True, exist_ok=True)
                dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                return {
                    "digest": dig,
                    "healthy": True,
                    "program": str(sdir),
                    "local": {"score": 0.0, "status": "ok"},
                    "report": {"stage": "calibration_uq", "score": 0.0, "status": "ok"},
                    "start": True,
                }

            def _fake_agent(*, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                on_start({"dsh": "0.1", "profile": "test"})
                on_close()
                return Session(
                    status="finished",
                    exit_code=0,
                    killed=False,
                    seconds=261.3,
                    tokens=468_965,
                    metered_tokens=88_919,
                    llm_calls=8,
                    answered_calls=7,
                    failed_calls=1,
                    refused_calls=0,
                    final_text="care" * 40,
                    trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                    activity={},
                    degenerate_aborts=2,
                    termination_reason="finished",
                )

            judge_mock = mock.MagicMock()
            with (
                mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                mock.patch.object(runner_mod, "judge_steady", judge_mock),
            ):
                res = run_episode(EpisodeConfig(task="synthetic", minutes=30.0), ledger_path, bench=bench)
            fake_gw.close()

            judge_mock.assert_not_called()
            self.assertEqual(res["status"], "infra_failed")
            self.assertEqual(res["termination_reason"], "infra_degenerate_stream")
            self.assertIsNone(res["score"])
            self.assertTrue(res["provider_starved"])
            self.assertEqual(res["sse_degenerate_aborts"], 2)
            self.assertEqual(res["sse_degenerate_retries"], 1)
            self.assertEqual(res["sse_degenerate_graceful_stops"], 1)
            outcome = classify_episode_outcome(res, budget_seconds=1800.0)
            self.assertFalse(outcome.infra_valid)
            self.assertEqual(outcome.invalid_reason, "status_infra_failed")


# ---------------------------------------------------------------------------
# 3. Mid-Episode Zero-Eval & Token-Budget Checkpoints (runner.py, gateway.py, tools.py)
# ---------------------------------------------------------------------------


class TestV33MidEpisodeZeroEvalAndTokenCheckpoints(unittest.TestCase):
    def test_midpoint_zero_eval_checkpoint_weak_vs_strong_and_gateway_telemetry(self) -> None:
        self.assertAlmostEqual(BUDGET_HINT_MIDPOINT_ZERO_EVAL_SHARE, 0.50, places=4)
        self.assertAlmostEqual(BUDGET_HINT_TOKEN_WARN_SHARE, 0.25, places=4)

        t0 = 10_000.0
        budget = 1800.0
        dl = t0 + budget

        # 1) Weak/naive start (0.0) with 0 evals: silent at >=50% left, fires once at <50% left!
        tools_weak = SimpleNamespace(
            final=lambda: None,
            evaluations=0,
            kept_start=None,
            start={"healthy": True, "local": {"score": 0.0}},
            scored_text=lambda: "起始程序",
            _ladder_free_evals=lambda: 3,
        )
        cb_weak = _make_budget_hint_callback(tools_weak, base_budget=budget, deadline_fn=lambda: dl)
        with mock.patch.object(clock, "now", return_value=dl - 900.0):  # exactly 50% left -> silent
            self.assertIsNone(cb_weak())
        with mock.patch.object(clock, "now", return_value=dl - 850.0):  # <50% left -> fires once!
            h_mid = cb_weak()
            self.assertIsNotNone(h_mid)
            self.assertIn("[ecogym 中段检查点", h_mid or "")
            self.assertIn("朴素/弱基线", h_mid or "")
            self.assertIn("evaluate_local", h_mid or "")
            self.assertIsNone(cb_weak())  # strictly one-shot!
        # Later warn (<= 360s) and urgent (<= 120s) still fire cleanly!
        with mock.patch.object(clock, "now", return_value=dl - 300.0):
            self.assertIn("预算提醒", cb_weak() or "")
        with mock.patch.object(clock, "now", return_value=dl - 60.0):
            self.assertIn("预算告急", cb_weak() or "")

        # 2) Strong start (0.28) with 0 evals -> mentions both evaluate_local and keep_start!
        tools_strong = SimpleNamespace(
            final=lambda: None,
            evaluations=0,
            kept_start=None,
            start={"healthy": True, "local": {"score": 0.28}},
            scored_text=lambda: "起始程序",
            _ladder_free_evals=lambda: 3,
        )
        cb_strong = _make_budget_hint_callback(tools_strong, base_budget=budget, deadline_fn=lambda: dl)
        with mock.patch.object(clock, "now", return_value=dl - 800.0):
            h_str = cb_strong()
            self.assertIn("[ecogym 中段检查点", h_str or "")
            self.assertIn("keep_start", h_str or "")
            self.assertIn("+0.2800", h_str or "")

        # 3) Already evaluated (evaluations >= 1) or kept_start set -> midpoint checkpoint stays silent!
        tools_evaled = SimpleNamespace(**{**tools_strong.__dict__, "evaluations": 1})
        cb_evaled = _make_budget_hint_callback(tools_evaled, base_budget=budget, deadline_fn=lambda: dl)
        with mock.patch.object(clock, "now", return_value=dl - 800.0):
            self.assertIsNone(cb_evaled())

        tools_kept = SimpleNamespace(**{**tools_strong.__dict__, "kept_start": {"reason": "done"}})
        cb_kept = _make_budget_hint_callback(tools_kept, base_budget=budget, deadline_fn=lambda: dl)
        with mock.patch.object(clock, "now", return_value=dl - 800.0):
            self.assertIsNone(cb_kept())

        # 4) Token-budget <= 25% remaining fires one-shot even with >50% wall time left!
        with tempfile.TemporaryDirectory() as tmp:
            gw_tok = Gateway(
                key=None,
                token="tok",
                log_path=Path(tmp) / "tok_warn.jsonl",
                token_budget=1_000_000,
                deadline=dl,
            )
            try:
                gw_tok.metered = 760_000  # 24% remaining <= 25%
                cb_tok = _make_budget_hint_callback(
                    tools_weak, base_budget=budget, deadline_fn=lambda: dl, gateway=gw_tok
                )
                with mock.patch.object(clock, "now", return_value=dl - 1200.0):  # 67% wall left
                    ht1 = cb_tok()
                    ht2 = cb_tok()
                self.assertIn("[ecogym Token 预算提醒", ht1 or "")
                self.assertIn("24%", ht1 or "")
                self.assertIsNone(ht2)
            finally:
                gw_tok.close()

        # 5) End-to-end Gateway loopback: injects midpoint checkpoint on bash turn & records telemetry cleanly!
        received: list[dict[str, Any]] = []

        class OkUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: object) -> None:
                return

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                received.append(json.loads(raw.decode("utf-8")))
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OkUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "gw_cp.jsonl"
            gw = Gateway(key="k", token="tok", log_path=log_path, upstream=url, deadline=dl).start()
            gw.budget_hint_callback = _make_budget_hint_callback(
                tools_strong, base_budget=budget, deadline_fn=lambda: dl, gateway=gw
            )
            try:
                bash_turn = {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "go"},
                        {
                            "role": "assistant",
                            "tool_calls": [{"id": "b1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}],
                        },
                        {"role": "tool", "tool_call_id": "b1", "content": "file1"},
                    ],
                }
                with (
                    mock.patch.object(gateway_mod.clock, "now", return_value=dl - 800.0),
                    mock.patch.object(runner_mod.clock, "now", return_value=dl - 800.0),
                ):
                    st, _ = _post_raw(gw.port, "/deepseek/v1/chat/completions", bash_turn, "tok")
                self.assertEqual(st, 200)
                self.assertIn("[ecogym 中段检查点", received[0]["messages"][-1]["content"])
                self.assertEqual(gw.zero_eval_checkpoints_emitted, 1)
                self.assertEqual(gw.budget_hints_emitted, 1)
                telem = _gateway_telemetry(SimpleNamespace(), gw)
                self.assertEqual(telem["zero_eval_checkpoints_emitted"], 1)
                self.assertEqual(telem["token_budget_hints_emitted"], 0)
            finally:
                gw.close()

            logged = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(logged["request"]["messages"][-1]["content"], "file1")
            self.assertIn("zero_eval_checkpoint_injected", logged)

    def test_tools_task_info_and_note_surface_zero_eval_checkpoint_and_token_warning(self) -> None:
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t0 = 20_000.0
            budget_min = 30.0
            dl = t0 + budget_min * 60.0
            usage_state = {"tokens_used": 200_000, "tokens_left": 800_000}
            tools = EpisodeTools(
                bench=bench,
                root=root,
                runtime=None,
                limits=Limits(),
                deadline=dl,
                usage=lambda: dict(usage_state),
                event=lambda *_: None,
                start={"digest": "s", "healthy": True, "local": {"score": 0.25}},
                budget_minutes=budget_min,
            )

            # Early (75% left, 80% tokens left) -> neither checkpoint nor token warning
            with mock.patch.object(tools_mod.clock, "now", return_value=t0 + 450.0):
                info_early = tools.task_info()
            self.assertNotIn("zero_eval_checkpoint", info_early)
            self.assertNotIn("token_budget_warning", info_early)

            # Past midpoint (60% elapsed, 0 evals) -> zero_eval_checkpoint surfaces in task_info() & note()!
            with mock.patch.object(tools_mod.clock, "now", return_value=t0 + 1080.0):
                info_mid = tools.task_info()
                note_mid = tools.note("finding", "exploring")
            self.assertIn("zero_eval_checkpoint", info_mid)
            self.assertIn("keep_start", info_mid["zero_eval_checkpoint"])
            self.assertIn("zero_eval_checkpoint", note_mid)

            # Token budget <= 25% remaining -> token_budget_warning surfaces!
            usage_state["tokens_used"] = 800_000
            usage_state["tokens_left"] = 200_000
            with mock.patch.object(tools_mod.clock, "now", return_value=t0 + 1080.0):
                info_tok = tools.task_info()
                note_tok = tools.note("finding", "low tokens")
            self.assertIn("token_budget_warning", info_tok)
            self.assertIn("20%", info_tok["token_budget_warning"])
            self.assertIn("token_budget_warning", note_tok)

            # Once an evaluation is done, zero_eval_checkpoint disappears cleanly!
            tools.evaluations = 1
            with mock.patch.object(tools_mod.clock, "now", return_value=t0 + 1080.0):
                info_after = tools.task_info()
            self.assertNotIn("zero_eval_checkpoint", info_after)
            self.assertIn("token_budget_warning", info_after)


# ---------------------------------------------------------------------------
# 4. Combined Hard-Stall + Slow-Stream Guard & _ToolLoopBreaker Steering Hints
# ---------------------------------------------------------------------------


class TestV33CombinedStarvationAndLoopBreakerHints(unittest.TestCase):
    def test_combined_hard_stall_and_slow_stream_starvation_closes_silo_crack(self) -> None:
        self.assertAlmostEqual(COMBINED_PROVIDER_LOSS_SHARE, 0.45, places=4)
        progressed_tools = SimpleNamespace(
            evaluations=1,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )
        empty_tools = SimpleNamespace(
            evaluations=0,
            submissions=[],
            kept_start=None,
            final=lambda: None,
            best_passing_eval=lambda: None,
        )

        # 450s uncomp hard stall (25% < 35%) + 400s uncomp slow stall (22.2% < 30%) = 850s (47.2% >= 45%)!
        # Neither standalone threshold fires, yet combined uncompensated provider loss = 47.2%!
        silo_sess = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=450.0,
            lost_seconds=450.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            failed_calls=2,
            answered_calls=12,
            slow_call_count=2,
            ttfb_excess_seconds=250.0,
            stream_pause_seconds=150.0,
            slow_wait_compensated_seconds=0.0,
            throttle_excess_seconds=0.0,
            throttle_compensated_seconds=0.0,
            excess_slow_wait_seconds=400.0,
            llm_wait_seconds=1100.0,
            output_tokens=20_000,
        )
        comb_flag, uh, us, tot = _is_combined_provider_starved(silo_sess, progressed_tools, 1800.0)
        self.assertTrue(comb_flag)
        self.assertAlmostEqual(uh, 450.0)
        self.assertAlmostEqual(us, 400.0)
        self.assertAlmostEqual(tot, 850.0)

        # With partial progress & combined <= 50% (850 <= 900): _provider_starved preserves auto-ratchet opportunity
        self.assertIsNone(_provider_starved(silo_sess, progressed_tools, 1800.0, workspace_edited=True))
        # Zero-progress silo crack: hard=260s (<15%=270s) + throttle_excess=560s (tps=30 >= 0.65*45, so neither
        # standalone hard-stall nor standalone slow_starved fires!), yet combined = 820s >= 45% (810s) -> infra_failed!
        zero_silo_sess = SimpleNamespace(
            status="timeout",
            exit_code=-9,
            stalled_seconds=260.0,
            lost_seconds=260.0,
            extended_seconds=0.0,
            queued_seconds=0.0,
            failed_calls=2,
            answered_calls=12,
            slow_call_count=2,
            ttfb_excess_seconds=0.0,
            stream_pause_seconds=0.0,
            slow_wait_compensated_seconds=0.0,
            throttle_excess_seconds=560.0,
            throttle_compensated_seconds=0.0,
            excess_slow_wait_seconds=560.0,
            llm_wait_seconds=1100.0,
            output_tokens=33_000,  # 30.0 tok/s >= 0.65 * 45.0 = 29.25
            baseline_stream_tps=45.0,
        )
        diag_zero = _provider_starved(zero_silo_sess, empty_tools, 1800.0, workspace_edited=False)
        self.assertIsNotNone(diag_zero)
        self.assertIn("combined uncompensated provider stalls", diag_zero or "")

        # When combined exceeds >50% of budget (450 + 500 = 950 > 900): even with partial edits -> infra_failed!
        severe_silo = SimpleNamespace(**{**silo_sess.__dict__, "ttfb_excess_seconds": 350.0})
        diag_sev = _provider_starved(severe_silo, progressed_tools, 1800.0, workspace_edited=True)
        self.assertIsNotNone(diag_sev)
        self.assertIn("combined uncompensated provider stalls", diag_sev or "")

        # Healthy thinking stream (ttfb=0, pause=0, throttle=0) + 450s hard stall -> NOT combined starved!
        healthy_think = SimpleNamespace(
            **{
                **silo_sess.__dict__,
                "ttfb_excess_seconds": 0.0,
                "stream_pause_seconds": 0.0,
                "excess_slow_wait_seconds": 600.0,
            }
        )
        self.assertFalse(_is_combined_provider_starved(healthy_think, progressed_tools, 1800.0)[0])

        # End-to-end run_episode: partial edits + combined 450s hard + 400s slow_stall (850s = 47.2% >= 45%)
        # keeps timeout + sets provider_starved=True (infra_valid=False); at 450s + 500s (950s > 50%) -> infra_failed!
        bench = synthetic_bench(frame=synthetic_frame(days=30))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger_path = tmp_path / "ledger.sqlite"
            fake_runtime = Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=tmp_path / "node",
                dsh=tmp_path / "dsh",
            )
            fake_runtime.dsh.write_text("#!/bin/sh\n", encoding="utf-8")

            def _run_combined(ttfb_ex: float) -> tuple[dict[str, Any], mock.MagicMock]:
                fake_gw = Gateway(key="k", token="tok", log_path=tmp_path / f"gw_c_{int(ttfb_ex)}.jsonl")
                fake_gw.answered = 12
                fake_gw.slow_call_count = 2
                fake_gw.ttfb_excess_seconds = ttfb_ex
                fake_gw.stream_pause_seconds = 150.0
                fake_gw.excess_slow_wait_seconds = ttfb_ex + 150.0
                fake_gw.llm_wait_seconds = 1100.0
                fake_gw.output_tokens = 20_000

                def _fake_start(
                    _b: Any, root: Path, _rt: Any, _lim: Any, *, programs: Path, **_kw: Any
                ) -> dict[str, Any]:
                    sdir = programs / "start"
                    sdir.mkdir(parents=True, exist_ok=True)
                    dig = tools_mod.snapshot(root / "work" / "submission", sdir)
                    return {
                        "digest": dig,
                        "healthy": True,
                        "program": str(sdir),
                        "local": {"score": 0.0, "status": "ok"},
                        "report": {"stage": "calibration_uq", "score": 0.0, "status": "ok"},
                        "start": True,
                    }

                def _fake_agent(*, root: Path, on_start: Any, on_close: Any, **_kw: Any) -> Session:
                    on_start({"dsh": "0.1", "profile": "test"})
                    (root / "work" / "submission" / "predictor.py").write_text(
                        "class Predictor:\n"
                        "    def __init__(self, spec): self.spec = spec\n"
                        "    def fit(self, history): self.val = 1.23\n"
                        "    def forecast(self, history): return {}\n",
                        encoding="utf-8",
                    )
                    on_close()
                    return Session(
                        status="timeout",
                        exit_code=-9,
                        killed=True,
                        seconds=1800.0,
                        tokens=50_000,
                        metered_tokens=10_000,
                        llm_calls=14,
                        answered_calls=12,
                        failed_calls=2,
                        refused_calls=1,
                        final_text="",
                        trajectory={"dir": str(tmp_path / "traj"), "files": {"workspace.tar.gz": "ok"}},
                        activity={},
                        stalled_seconds=450.0,
                        lost_seconds=450.0,
                        extended_seconds=0.0,
                        termination_reason="wall_timeout",
                    )

                scored_rep = {
                    "stage": "model_selection",
                    "judge_protocol": "causal_stream/2",
                    "status": "ok",
                    "origins": 10,
                    "score": 0.0,
                    "interval": [0.0, 0.0],
                    "coverage": 1.0,
                    "cells": {},
                    "fit_seconds": 0.1,
                    "seconds": 0.2,
                    "errors": [],
                }
                jmock = mock.MagicMock(return_value=(dict(scored_rep), object()))
                orig_tools_init = tools_mod.EpisodeTools.__init__

                def _init_with_one_eval(self_t: Any, *args: Any, **kwargs: Any) -> None:
                    orig_tools_init(self_t, *args, **kwargs)
                    self_t.evaluations = 1

                with (
                    mock.patch.dict(os.environ, {"ECOGYM_HOME": str(tmp_path / "home")}, clear=False),
                    mock.patch.object(runner_mod, "discover_runtime", return_value=fake_runtime),
                    mock.patch.object(runner_mod, "make_gateway", return_value=fake_gw),
                    mock.patch.object(runner_mod, "starting_program", side_effect=_fake_start),
                    mock.patch.object(tools_mod.EpisodeTools, "__init__", _init_with_one_eval),
                    mock.patch.object(runner_mod, "run_agent", side_effect=_fake_agent),
                    mock.patch.object(runner_mod, "judge_steady", jmock),
                    mock.patch.object(runner_mod, "reference_scores", return_value={}),
                    mock.patch.object(runner_mod, "save_predictions", return_value=tmp_path / "scored.npz"),
                    mock.patch.object(runner_mod, "file_digest", return_value="pd"),
                    mock.patch.object(tools_mod.EpisodeTools, "evaluate_ratchet_snapshot", return_value=None),
                ):
                    (tmp_path / "scored.npz").write_bytes(b"npz")
                    res = run_episode(EpisodeConfig(task="synthetic", minutes=30.0), ledger_path, bench=bench)
                fake_gw.close()
                return res, jmock

            # 450 hard + 400 slow = 850 (47.2%): timeout + provider_starved=True -> infra_valid=False!
            res_mid, _ = _run_combined(250.0)
            self.assertEqual(res_mid["status"], "timeout")
            self.assertTrue(res_mid["provider_starved"])
            self.assertFalse(classify_episode_outcome(res_mid, budget_seconds=1800.0).infra_valid)

            # 450 hard + 500 slow = 950 (52.8% > 50%): infra_failed directly without burning judge CPU!
            res_sev, jmock_sev = _run_combined(350.0)
            jmock_sev.assert_not_called()
            self.assertEqual(res_sev["status"], "infra_failed")
            self.assertEqual(res_sev["termination_reason"], "infra_starved")
            self.assertTrue(res_sev["provider_starved"])
            self.assertIsNone(res_sev["score"])

    def test_tool_loop_breaker_pre_abort_steering_hints_and_sweep_safety(self) -> None:
        # 1) Legitimate iterative script & hyperparameter sweeps NEVER trip repeat_threshold or abort!
        #    (V43 RC-D adds a gentle non-aborting zero-progress notice at 30 consecutive shell-only turns.)
        b_sweep = _ToolLoopBreaker(repeat_threshold=10)
        for idx in range(1, 16):
            self.assertIsNone(b_sweep.observe(_bash_reply(f"python3 notes/wf.py notes/pred_v{idx}.py"), now=float(idx)))
            self.assertIsNone(b_sweep.pending_hint)
        b_sweep_alpha = _ToolLoopBreaker(repeat_threshold=10)
        for idx in range(1, 16):
            self.assertIsNone(
                b_sweep_alpha.observe(_bash_reply(f"ALPHA={idx * 0.05:.2f} python3 notes/cv.py"), now=20.0 + idx)
            )
            self.assertIsNone(b_sweep_alpha.pending_hint)
        # Continuing the same breaker to 30 shell-only turns emits only the V43 zero-progress notice (never aborts).
        for idx in range(1, 16):
            self.assertIsNone(
                b_sweep.observe(_bash_reply(f"ALPHA={idx * 0.05:.2f} python3 notes/cv.py"), now=20.0 + idx)
            )
            if idx < 15:
                self.assertIsNone(b_sweep.pending_hint)
        self.assertIn("30 consecutive shell-only turns", b_sweep.pending_hint or "")

        # 2) Action-error streak emits 1-turn-early steering hint at error #2 of 3; changing call recovers!
        b_err = _ToolLoopBreaker(error_repeat_threshold=3)
        edit_args = {"path": "submission/predictor.py", "old_string": "missing", "new_string": "fixed"}
        edit_rep = _tool_reply("edit", edit_args)
        err_req = {
            "messages": [
                {"role": "user", "content": "fix"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "e1", "function": {"name": "edit", "arguments": json.dumps(edit_args)}}],
                },
                {"role": "tool", "tool_call_id": "e1", "content": "Error: old_string not found in file"},
            ]
        }
        self.assertIsNone(b_err.observe(edit_rep, request=err_req))
        self.assertIsNone(b_err.pending_hint)
        self.assertIsNone(b_err.observe(edit_rep, request=err_req))
        # Warning hint scheduled before 3rd identical failure aborts (and NOT wiped by any_progress=True!)
        hint_err = b_err.consume_hint()
        self.assertIsNotNone(hint_err)
        self.assertIn("[ecogym notice]", hint_err or "")
        # Heeding hint by changing action on turn 3 recovers cleanly without aborting!
        fixed_rep = _tool_reply("edit", {"path": "submission/predictor.py", "old_string": "real", "new_string": "ok"})
        self.assertIsNone(b_err.observe(fixed_rep, request=err_req))

        # 3) Identical non-noop repeat streak warns on turn 9 of 10 before turn 10 aborts!
        b_rep = _ToolLoopBreaker(repeat_threshold=10)
        for t in range(1, 9):
            self.assertIsNone(b_rep.observe(_bash_reply("python3 notes/same.py"), now=float(t)))
            self.assertIsNone(b_rep.pending_hint)
        self.assertIsNone(b_rep.observe(_bash_reply("python3 notes/same.py"), now=9.0))
        hint_rep = b_rep.consume_hint()
        self.assertIsNotNone(hint_rep)
        self.assertIn("9 consecutive times", hint_rep or "")
        self.assertIsNotNone(b_rep.observe(_bash_reply("python3 notes/same.py"), now=10.0))

        # 4) Edit oscillation warns after 2 full A<->B cycles before 3rd cycle aborts!
        b_osc = _ToolLoopBreaker(edit_oscillation_cycles=3)
        ea = _tool_reply("edit", {"path": "p.py", "old_string": "a", "new_string": "b"})
        eb = _tool_reply("edit", {"path": "p.py", "old_string": "b", "new_string": "a"})
        self.assertIsNone(b_osc.observe(ea))
        self.assertIsNone(b_osc.observe(eb))
        self.assertIsNone(b_osc.observe(ea))
        self.assertIsNone(b_osc.pending_hint)
        self.assertIsNone(b_osc.observe(eb))
        hint_osc = b_osc.consume_hint()
        self.assertIsNotNone(hint_osc)
        self.assertIn("oscillation", (hint_osc or "").lower())
        # 3rd cycle aborts!
        self.assertIsNone(b_osc.observe(ea))
        self.assertIsNotNone(b_osc.observe(eb))


if __name__ == "__main__":
    unittest.main()
