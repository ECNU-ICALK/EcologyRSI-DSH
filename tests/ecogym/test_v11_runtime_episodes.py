"""Unit and regression tests for V11 runtime-episodes fixes (#04, #08, #09, #14, #28)."""

from __future__ import annotations

import http.client
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ecogym.episodes import governor, runner
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.agent import Session
from ecogym.episodes.gateway import Gateway, _is_valid_model_reply
from ecogym.episodes.judge import PRE_LOCAL_STAGE, Limits, Run, calibration_pre_stage, report_of
from ecogym.episodes.runner import ZERO_PROGRESS_STALL_SHARE, _provider_starved
from ecogym.episodes.tools import (
    WALK_FORWARD_SELECTION,
    EpisodeTools,
    StartCache,
    template_structure_warnings,
)
from ecogym.episodes.workspace import LOCAL_STAGE
from ecogym.evaluation.harness import Evaluation
from ecogym.kernel import clock
from ecogym.kernel.ledger import Ledger
from ecogym.solvers import Genome

from .helpers import synthetic_bench, synthetic_frame


def _post_raw(
    port: int, path: str, token: str, body: dict | None = None, *, timeout: float = 5.0
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(body or {"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hi"}]})
        conn.request(
            "POST",
            path,
            body=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class V11RunnerProviderStarvedAndDurabilityTests(unittest.TestCase):
    def test_provider_starved_triggers_on_nonzero_exit_zero_progress(self) -> None:
        # Exact V10 greenhouse G0 (ep:0bcee7a19fdb) failure pattern:
        # exit_code=1, status="finished", 0 evals, 0 submissions, 1330.7s uncompensated (<50% of 2700s)
        tools_empty = SimpleNamespace(evaluations=0, submissions=[])
        s_crash = Session(
            status="finished", exit_code=1, killed=False, seconds=2100.0,
            tokens=50_000, metered_tokens=20_000, llm_calls=8, answered_calls=2, failed_calls=6,
            refused_calls=0, final_text="", trajectory={}, activity={},
            stalled_seconds=1330.7, queued_seconds=0.0, lost_seconds=1330.7, extended_seconds=0.0,
        )
        diag = _provider_starved(s_crash, tools_empty, 2700.0)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertIn("exit code 1", diag)
        self.assertIn("before any local evaluation or submission", diag)

        # Non-zero exit with upstream queueing also reports queueing + exit code
        s_crash_queued = replace(s_crash, exit_code=-9, stalled_seconds=200.0, queued_seconds=400.0, lost_seconds=600.0)
        diag_q = _provider_starved(s_crash_queued, tools_empty, 2700.0)
        self.assertIsNotNone(diag_q)
        assert diag_q is not None
        self.assertIn("queueing", diag_q)
        self.assertIn("exit code -9", diag_q)

        # Clean exit_code=0 with status="finished" and <50% stall is NOT classified as provider-starved
        s_clean = replace(s_crash, exit_code=0)
        self.assertIsNone(_provider_starved(s_clean, tools_empty, 2700.0))

        # Mock session lacking exit_code attribute (backwards compatibility) does not raise
        s_legacy = SimpleNamespace(status="finished", stalled_seconds=600.0, extended_seconds=0.0)
        self.assertIsNone(_provider_starved(s_legacy, tools_empty, 2700.0))

        # Non-zero exit with stall below ZERO_PROGRESS_STALL_SHARE is not provider-starved
        below = ZERO_PROGRESS_STALL_SHARE * 2700.0 - 10.0
        s_low_stall = replace(s_crash, stalled_seconds=below, lost_seconds=below)
        self.assertIsNone(_provider_starved(s_low_stall, tools_empty, 2700.0))

        # Non-zero exit that DID make progress (evaluations > 0) stays valid below STALL_SHARE
        tools_with_eval = SimpleNamespace(evaluations=1, submissions=[])
        self.assertIsNone(_provider_starved(s_crash, tools_with_eval, 2700.0))

        # Timeout still uses "to timeout" wording
        s_timeout = replace(s_crash, status="timeout", exit_code=0)
        diag_t = _provider_starved(s_timeout, tools_empty, 2700.0)
        self.assertIsNotNone(diag_t)
        assert diag_t is not None
        self.assertIn("to timeout", diag_t)

    def test_run_episode_emits_episode_finished_error_when_save_predictions_raises(self) -> None:
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as home:
            ledger_path = Path(home) / "ledger.sqlite3"
            runtime = sbx.Runtime(
                python=Path(sys.executable),
                python_roots=(Path(sys.prefix),),
                node_root=Path(home),
                dsh=Path(home) / "dsh",
            )
            gateway = Gateway(key=None, token="t", log_path=Path(home) / "calls.jsonl")

            def fake_run_agent(**kwargs):
                kwargs["on_start"]({"dsh": "test", "profile": ""})
                if kwargs.get("on_close"):
                    kwargs["on_close"]()
                return Session(
                    status="finished", exit_code=0, killed=False, seconds=5.0,
                    tokens=100, metered_tokens=50, llm_calls=2, answered_calls=2, failed_calls=0,
                    refused_calls=0, final_text="done",
                    trajectory={"dir": str(kwargs["trajectory"]), "files": {"workspace.tar.gz": "deadbeef"}},
                    activity={},
                )

            with (
                patch.dict(os.environ, {"ECOGYM_HOME": home, "ECOGYM_SCRATCH": str(Path(home) / "scratch")}),
                patch.object(runner, "discover_runtime", return_value=runtime),
                patch.object(runner, "make_gateway", return_value=gateway),
                patch.object(runner, "starting_program", return_value=None),
                patch.object(runner, "run_agent", side_effect=fake_run_agent),
                patch.object(runner, "save_predictions", side_effect=OSError("disk full")),
            ):
                with self.assertRaises(OSError) as caught:
                    runner.run_episode(
                        runner.EpisodeConfig(task=bench.task.id, minutes=1, tokens=1000),
                        ledger_path,
                        bench=bench,
                    )
                ep_id = getattr(caught.exception, "episode", None)
                self.assertIsNotNone(ep_id)
                with Ledger(ledger_path) as ledger:
                    evts = list(ledger.events(ep_id))
                    started_evts = [e for e in evts if e.kind == "episode_started"]
                    finished_evts = [e for e in evts if e.kind == "episode_finished"]
                    scored_evts = [e for e in evts if e.kind == "episode_scored"]

            self.assertEqual(len(started_evts), 1)
            self.assertEqual(len(scored_evts), 0)
            self.assertEqual(len(finished_evts), 1)
            body = finished_evts[0].body
            self.assertEqual(body["status"], "error")
            self.assertIn("OSError: disk full", body["error"])
            self.assertEqual(body["exit_code"], 0)
            self.assertEqual(body["trajectory"]["files"], {"workspace.tar.gz": "deadbeef"})


class V11GatewayIsolationAndValidReplyTests(unittest.TestCase):
    def test_search_calls_isolated_from_model_answered_failed_and_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 10_000.0
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "calls.jsonl", deadline=t0 + 600.0)
            try:
                # 1) Main model fails first -> failing=True, answered=0
                gw.record({"path": "/v1/chat/completions", "status": 502, "error": "bad gateway"}, started=t0)
                self.assertEqual((gw.answered, gw.failed), (0, 1))
                self.assertTrue(gw.failing)
                self.assertEqual(len(gw._outcomes), 1)

                # 2) Search returns 200 OK -> must NOT increment answered or append True to _outcomes
                gw.record(
                    {"path": "/anthropic/v1/messages", "status": 200, "response": '{"results": ["a"]}'},
                    started=t0 + 10.0,
                )
                self.assertEqual(gw._search_http_200, 1)
                self.assertEqual(gw.answered, 0)
                self.assertEqual(gw.failed, 1)
                self.assertTrue(gw.failing)  # main model is still failing!
                self.assertEqual(len(gw._outcomes), 1)

                # 3) Main model recovers with valid reply -> answered=1, failing=False
                gw.record(
                    {
                        "path": "/v1/chat/completions",
                        "status": 200,
                        "reply": {"message": {"role": "assistant", "content": "ready"}},
                    },
                    started=t0 + 20.0,
                )
                self.assertEqual((gw.answered, gw.failed), (1, 1))
                self.assertFalse(gw.failing)
                self.assertEqual(len(gw._outcomes), 2)
                prev_failure = gw.last_failure

                # 4) Search fails with 401 and 500 -> must NOT pollute _outcomes, failing, failed, or last_failure
                gw.record(
                    {"path": "/anthropic/v1/messages", "status": 401, "response": '{"error":"bad key"}'},
                    started=t0 + 30.0,
                )
                gw.record(
                    {"path": "/anthropic/v1/messages", "status": 500, "response": "server err"},
                    started=t0 + 40.0,
                )
                self.assertEqual(gw._search_auth_failed, 1)
                self.assertEqual((gw.answered, gw.failed), (1, 1))
                self.assertFalse(gw.failing)
                self.assertEqual(len(gw._outcomes), 2)
                self.assertEqual(gw.last_failure, prev_failure)
            finally:
                gw.close()

    def test_valid_model_reply_helper_and_record_accounting(self) -> None:
        # Invalid 200 payloads
        invalid_entries = [
            {"status": 200},
            {"status": 200, "reply": {"message": {"role": "assistant", "content": ""}}},
            {"status": 200, "reply": {"message": {"role": "assistant", "content": "  \n\t "}}},
            {"status": 200, "reply": {"message": {"role": "assistant", "content": "", "tool_calls": []}}},
            {"status": 200, "response": ""},
            {"status": 200, "response": "   \n  "},
            {"status": 200, "response": ": keepalive\n\n: keepalive\n\n"},
            {"status": 200, "response": ": keepalive\n\ndata: [DONE]\n\n"},
            {"status": 200, "response": "<!DOCTYPE html><html><body>502 Bad Gateway</body></html>"},
            {"status": 200, "response": "<html><head><title>Error</title></head></html>"},
            {"status": 200, "response": "{not valid json"},
            {"status": 200, "response": "{}"},
            {"status": 200, "response": '{"choices": []}'},
            {"status": 200, "response": '{"content": []}'},
            {"status": 200, "response": '{"error": {"message": "overloaded"}}'},
            {"status": 200, "response": 'data: {"type": "ping"}\n\n'},
            {
                "status": 200,
                "error": "TimeoutError",
                "reply": {"message": {"role": "assistant", "content": "partial"}},
            },
        ]
        for entry in invalid_entries:
            with self.subTest(invalid=entry):
                self.assertFalse(_is_valid_model_reply(entry))

        # Valid 200 payloads
        valid_entries = [
            {"status": 200, "reply": {"message": {"role": "assistant", "content": "hello"}}},
            {"status": 200, "reply": {"message": {"role": "assistant", "content": "", "reasoning_content": "plan"}}},
            {
                "status": 200,
                "reply": {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                        ],
                    }
                },
            },
            {
                "status": 200,
                "response": '{"type":"message","content":[{"type":"text","text":"ok"}]}',
            },
            {
                "status": 200,
                "response": '{"type":"message","content":[{"type":"tool_use","id":"tu_1","name":"bash","input":{}}]}',
            },
            {
                "status": 200,
                "response": 'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n',
            },
        ]
        for entry in valid_entries:
            with self.subTest(valid=entry):
                self.assertTrue(_is_valid_model_reply(entry))

        # Recording invalid 200s must increment failed (not answered) and record diagnostic last_failure
        with tempfile.TemporaryDirectory() as tmp:
            t0 = 20_000.0
            gw = Gateway(key="k", token="tok", log_path=Path(tmp) / "c.jsonl", deadline=t0 + 600.0)
            try:
                gw.record({"path": "/v1/chat/completions", "status": 200, "response": ": keepalive\n\n"}, started=t0)
                gw.record(
                    {"path": "/v1/chat/completions", "status": 200, "reply": {"message": {"content": ""}}},
                    started=t0 + 5.0,
                )
                gw.record({"path": "/v1/chat/completions", "status": 200, "response": "{bad json"}, started=t0 + 10.0)
                self.assertEqual((gw.answered, gw.failed), (0, 3))
                self.assertTrue(gw.failing)
                self.assertIn("empty/invalid 200 reply", gw.last_failure)

                # Pure tool_calls 200 DOES increment answered and clears failing
                gw.record(
                    {
                        "path": "/v1/chat/completions",
                        "status": 200,
                        "reply": {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "submit", "arguments": "{}"}}
                                ],
                            }
                        },
                    },
                    started=t0 + 15.0,
                )
                self.assertEqual((gw.answered, gw.failed), (1, 3))
                self.assertFalse(gw.failing)
            finally:
                gw.close()

    def test_gateway_http_end_to_end_keepalive_malformed_tool_calls_and_search_isolation(self) -> None:
        mode = {"kind": "keepalive"}

        class MockUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                return None

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                if "/anthropic/v1/" in self.path:
                    if mode["kind"] == "search_401":
                        body = b'{"error":{"message":"invalid search key"}}'
                        self.send_response(401)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    body = b'{"results":[{"title":"ok"}]}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                kind = mode["kind"]
                if kind == "keepalive":
                    body = b": keepalive\n\n: keepalive\n\n"
                    ctype = "text/event-stream"
                elif kind == "malformed_json":
                    body = b"{truncated json"
                    ctype = "application/json"
                elif kind == "empty_msg":
                    body = b'{"choices":[{"message":{"role":"assistant","content":""},"finish_reason":"stop"}]}'
                    ctype = "application/json"
                else:  # pure tool_calls SSE
                    body = (
                        b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9",'
                        b'"type":"function","function":{"name":"evaluate_local","arguments":"{}"}}]},'
                        b'"finish_reason":"tool_calls"}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    ctype = "text/event-stream"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with tempfile.TemporaryDirectory() as tmp:
            gw = Gateway(
                key="k",
                token="tok",
                log_path=Path(tmp) / "calls.jsonl",
                upstream=url,
                chat="/deepseek",
                deadline=clock.now() + 300.0,
            ).start()
            self.addCleanup(gw.close)

            # 1) Search 200 does not increment answered or _outcomes
            mode["kind"] = "search_200"
            st, _ = _post_raw(gw.port, "/deepseek/anthropic/v1/messages", "tok")
            self.assertEqual(st, 200)
            self.assertEqual((gw.answered, gw.failed, len(gw._outcomes)), (0, 0, 0))
            self.assertEqual(gw._search_http_200, 1)

            # 2) SSE keepalive-only 200 -> failed, NOT answered
            mode["kind"] = "keepalive"
            st, _ = _post_raw(gw.port, "/deepseek/chat/completions", "tok")
            self.assertEqual(st, 200)
            self.assertEqual((gw.answered, gw.failed), (0, 1))

            # 3) Malformed JSON 200 -> failed, NOT answered
            mode["kind"] = "malformed_json"
            st, _ = _post_raw(gw.port, "/deepseek/chat/completions", "tok")
            self.assertEqual(st, 200)
            self.assertEqual((gw.answered, gw.failed), (0, 2))

            # 4) Empty OpenAI message 200 -> failed, NOT answered
            mode["kind"] = "empty_msg"
            st, _ = _post_raw(gw.port, "/deepseek/chat/completions", "tok")
            self.assertEqual(st, 200)
            self.assertEqual((gw.answered, gw.failed), (0, 3))

            # 5) Pure tool_calls SSE 200 -> answered!
            mode["kind"] = "tool_calls"
            st, _ = _post_raw(gw.port, "/deepseek/chat/completions", "tok")
            self.assertEqual(st, 200)
            self.assertEqual((gw.answered, gw.failed), (1, 3))
            self.assertFalse(gw.failing)

            # 6) Search 401 does NOT pollute _outcomes or failed or failing
            mode["kind"] = "search_401"
            st, _ = _post_raw(gw.port, "/deepseek/anthropic/v1/messages", "tok")
            self.assertEqual(st, 401)
            self.assertEqual((gw.answered, gw.failed), (1, 3))
            self.assertFalse(gw.failing)
            self.assertEqual(gw._search_auth_failed, 1)


class V11ToolsPreFoldAndEcotkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bench = synthetic_bench(frame=synthetic_frame(days=120))
        uq_raw = self.bench.stage(LOCAL_STAGE)
        self.uq_stage = replace(uq_raw, observed=uq_raw.baseline + 1.0)
        pre_built = calibration_pre_stage(self.bench)
        assert pre_built is not None
        _, pre_raw = pre_built
        self.pre_stage = replace(pre_raw, observed=pre_raw.baseline + 1.0)

        self.start_uq = Evaluation(
            Genome("start-uq"), self.uq_stage, self.uq_stage.observed - np.ones(self.uq_stage.size),
            np.zeros(len(self.uq_stage.cells), dtype=int),
        )
        self.cand_uq = Evaluation(
            Genome("cand-uq"), self.uq_stage, self.uq_stage.observed - np.full(self.uq_stage.size, 0.90),
            np.zeros(len(self.uq_stage.cells), dtype=int),
        )
        self.start_pre = Evaluation(
            Genome("start-pre"), self.pre_stage, self.pre_stage.observed - np.ones(self.pre_stage.size),
            np.zeros(len(self.pre_stage.cells), dtype=int),
        )
        self.cand_pre = Evaluation(
            Genome("cand-pre"), self.pre_stage, self.pre_stage.observed - np.full(self.pre_stage.size, 0.90),
            np.zeros(len(self.pre_stage.cells), dtype=int),
        )

    def _ok_report(self, ev: Evaluation) -> dict:
        return report_of(self.bench, ev, Run(np.empty(0), "ok", [], 0.1, 0.2, ""))

    def _timeout_report(self, ev: Evaluation) -> dict:
        return report_of(self.bench, ev, Run(np.empty(0), "fit_timeout", ["fit timed out"], 30.0, 30.0, ""))

    def test_start_pre_evaluation_no_none_cache_on_transient_fail_and_no_single_fold_downgrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_prog = root / "submissions" / "start" / "program"
            start_prog.mkdir(parents=True)
            (start_prog / "predictor.py").write_text("# start\n", encoding="utf-8")
            sub_dir = root / "work" / "submission"
            sub_dir.mkdir(parents=True)
            (sub_dir / "predictor.py").write_text("# cand v1\n", encoding="utf-8")

            cache = StartCache()
            start = {
                "digest": "start-dig",
                "program": str(start_prog),
                "healthy": True,
                "local": {"score": 0.0},
                "evaluation": self.start_uq,
            }
            tools = EpisodeTools(
                bench=self.bench, root=root, runtime=None, limits=Limits(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None,
                start=start, start_cache=cache, selection_policy=WALK_FORWARD_SELECTION,
                reuse_local=True,
            )

            pre_calls = {"start": 0, "cand": 0}

            def fake_judge(bench, program, stage, runtime, limits, *, sealed=None, cancel=None):
                prog_str = str(program)
                if stage == LOCAL_STAGE:
                    return self._ok_report(self.cand_uq), self.cand_uq
                if stage == PRE_LOCAL_STAGE:
                    if prog_str == str(start_prog):
                        pre_calls["start"] += 1
                        # Fail transiently on attempt 1 (and judge_steady re-judge attempt 2), then succeed on attempt 3
                        if pre_calls["start"] <= 2:
                            return self._timeout_report(self.start_pre), self.start_pre
                        return self._ok_report(self.start_pre), self.start_pre
                    pre_calls["cand"] += 1
                    return self._ok_report(self.cand_pre), self.cand_pre
                raise AssertionError(f"unexpected stage {stage}")

            with patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge):
                # 1st call: transient fit_timeout on start pre-fold -> MUST NOT pass as passed_single_fold,
                #    and MUST NOT poison self.start["pre_evaluation"] with None!
                ev1 = tools.evaluate_local()
                sel1 = ev1["local_selection"]
                self.assertFalse(sel1["passed"])
                self.assertTrue(sel1["pre_available"])
                self.assertEqual(sel1["reason"], "pre_fold_unavailable")
                self.assertTrue(sel1.get("pre_retryable"))
                self.assertNotIn("pre_evaluation", start)

                # 2nd call: transient failure cleared -> retries start pre-fold, caches healthy eval, and passes!
                sub2 = tools.submit("retry after transient pre-fold timeout")
                sel2 = sub2["local_selection"]
                self.assertTrue(sub2["replaces_start"])
                self.assertTrue(sel2["passed"])
                self.assertEqual(sel2["reason"], "passed")
                self.assertIs(start.get("pre_evaluation"), self.start_pre)

                # 3rd call: cached start_pre is reused (no extra start pre-fold judge call)
                prev_start_calls = pre_calls["start"]
                self.assertIs(tools._start_pre_evaluation(), self.start_pre)
                self.assertEqual(pre_calls["start"], prev_start_calls)

        # Genuine no-pre-fold short bench still passes as passed_single_fold
        short_bench = synthetic_bench(frame=synthetic_frame(days=32))
        self.assertIsNone(calibration_pre_stage(short_bench))
        short_stage = short_bench.stage(LOCAL_STAGE)
        short_start = Evaluation(
            Genome("s"), short_stage, short_stage.baseline, np.zeros(len(short_stage.cells), dtype=int)
        )
        short_cand = replace(short_start, predicted=short_stage.observed)
        short_rep = report_of(short_bench, short_cand, Run(np.empty(0), "ok", [], 0.1, 0.2, ""))
        short_tools = EpisodeTools(
            bench=short_bench, root=Path("."), runtime=None, limits=Limits(), deadline=0,
            usage=dict, event=lambda *_: None, start={"healthy": True, "evaluation": short_start},
            selection_policy=WALK_FORWARD_SELECTION,
        )
        _, short_sel = short_tools._selection(short_rep, short_cand, short_rep)
        self.assertTrue(short_sel["passed"])
        self.assertEqual(short_sel["reason"], "passed_single_fold")
        self.assertFalse(short_sel["pre_available"])

    def test_evaluate_ratchet_snapshot_after_close_does_not_leak_closing_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start_prog = root / "submissions" / "start" / "program"
            start_prog.mkdir(parents=True)
            (start_prog / "predictor.py").write_text("# start\n", encoding="utf-8")
            ws_prog = root / "timeout-workspace" / "program"
            ws_prog.mkdir(parents=True)
            (ws_prog / "predictor.py").write_text("# improved workspace\n", encoding="utf-8")

            start = {
                "digest": "start-dig",
                "program": str(start_prog),
                "healthy": True,
                "local": {"score": 0.0},
                "evaluation": self.start_uq,
            }
            tools = EpisodeTools(
                bench=self.bench, root=root, runtime=None, limits=Limits(),
                deadline=clock.now() + 600.0, usage=dict, event=lambda *_: None,
                start=start, selection_policy=WALK_FORWARD_SELECTION,
                reuse_local=True,
            )
            # Simulate runner.py close_tools() closing EpisodeTools BEFORE evaluate_ratchet_snapshot runs
            tools.close()
            self.assertTrue(tools.closing.is_set())

            seen_cancels: list[tuple[str, str, threading.Event | None]] = []

            def fake_judge(bench, program, stage, runtime, limits, *, sealed=None, cancel=None):
                seen_cancels.append((stage, Path(program).parent.name, cancel))
                # If an already-set cancel event leaked through, judge_program would cancel immediately!
                self.assertFalse(cancel is not None and cancel.is_set(), f"leaked set cancel on {stage}")
                if stage == LOCAL_STAGE:
                    return self._ok_report(self.cand_uq), self.cand_uq
                if str(program) == str(start_prog):
                    return self._ok_report(self.start_pre), self.start_pre
                return self._ok_report(self.cand_pre), self.cand_pre

            with patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge):
                ratchet = tools.evaluate_ratchet_snapshot(ws_prog, "ws-digest-1", cancel=None)
            self.assertIsNotNone(ratchet)
            assert ratchet is not None
            self.assertTrue(ratchet["auto_workspace_ratchet"])
            self.assertEqual(ratchet["local_selection"]["reason"], "passed")
            # Every judge call received cancel=None (NOT tools.closing)
            self.assertEqual(len(seen_cancels), 3)
            self.assertTrue(all(ev is None for _, _, ev in seen_cancels))

            # Explicit external cancel event is still forwarded when provided
            explicit_cancel = threading.Event()
            seen_cancels.clear()
            with patch("ecogym.episodes.tools.judge_program", side_effect=fake_judge):
                ratchet2 = tools.evaluate_ratchet_snapshot(ws_prog, "ws-digest-2", cancel=explicit_cancel)
            self.assertIsNotNone(ratchet2)
            self.assertTrue(all(ev is explicit_cancel for _, _, ev in seen_cancels))

    def test_template_structure_warnings_skips_stock_ecotk_but_flags_new_or_modified_ecotk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpl = Path(tmp) / "template"
            tpl.mkdir()
            (tpl / "predictor.py").write_text(
                "class Predictor:\n"
                "    def __init__(self, spec): self.spec = spec\n"
                "    def fit(self, history): pass\n"
                "    def forecast(self, history): return {}\n",
                encoding="utf-8",
            )
            with resources.as_file(resources.files("ecogym.harness").joinpath("seed/template/ecotk")) as stock_dir:
                shutil.copytree(stock_dir, tpl / "ecotk")

            # 1) Unmodified stock ecotk/*.py produces zero warnings
            self.assertEqual(template_structure_warnings(tpl, target_count=3), [])

            # 2) Newly added ecotk/hybrid.py with O(T^2) rebuild, sort_index, low shrink, & target exclusion IS flagged!
            (tpl / "ecotk" / "hybrid.py").write_text(
                "PROFILE_SHRINK = 0.15\n"
                "DIRECT_W = {1: 0.7, 6: 0.2}\n"
                "class Hybrid:\n"
                "    def _pick_exog(self, df):\n"
                "        return [c for c in df.columns if c not in self.targets]\n"
                "    def _build(self, hist):\n"
                "        return hist.to_numpy()\n"
                "    def _one(self, hist):\n"
                "        hist = hist.sort_index()\n"
                "        return self._build(hist)[-1:]\n",
                encoding="utf-8",
            )
            warns = "\n".join(template_structure_warnings(tpl, target_count=3))
            self.assertIn("template/ecotk/hybrid.py", warns)
            self.assertIn("O(T²)", warns)
            self.assertIn("sort_index", warns)
            self.assertIn("结构衰减提醒", warns)
            self.assertIn("跨目标", warns)

            # 3) Modified stock ecotk/models.py is also inspected (digest differs from built-in stock)
            (tpl / "ecotk" / "hybrid.py").unlink()
            (tpl / "ecotk" / "models.py").write_text(
                "class Model:\n"
                "    def _build(self, hist):\n"
                "        return hist.to_numpy()\n"
                "    def forecast(self, hist):\n"
                "        return self._build(hist)[-1:]\n",
                encoding="utf-8",
            )
            warns_mod = "\n".join(template_structure_warnings(tpl, target_count=1))
            self.assertIn("template/ecotk/models.py", warns_mod)
            self.assertIn("O(T²)", warns_mod)


class V11JudgeGovernorTests(unittest.TestCase):
    def test_configure_judge_limit_never_shrinks_below_higher_limit_and_caps_at_cpus(self) -> None:
        shared = governor.judge_governor()
        self.addCleanup(shared.configure, shared.capacity)
        shared.configure(4)
        with patch.dict(os.environ, {"ECOGYM_MAX_JUDGES": ""}), patch.object(governor.os, "cpu_count", return_value=12):
            # First explicit configure can set a low concurrency limit cleanly
            governor.configure_judge_limit(2)
            self.assertEqual(shared.capacity, 2)
            governor.configure_judge_limit(8)
            self.assertEqual(shared.capacity, 8)
            # Second lower-concurrency run must NOT shrink the shared process-wide judge cap!
            governor.configure_judge_limit(4)
            self.assertEqual(shared.capacity, 8)
            # Higher-concurrency run raises up to CPU count
            governor.configure_judge_limit(32)
            self.assertEqual(shared.capacity, 12)
            # Another lower-concurrency run still must NOT shrink below 12
            governor.configure_judge_limit(2)
            self.assertEqual(shared.capacity, 12)
        # Explicit ECOGYM_MAX_JUDGES still pins the exact value
        with patch.dict(os.environ, {"ECOGYM_MAX_JUDGES": "6"}):
            governor.configure_judge_limit(32)
            self.assertEqual(shared.capacity, 6)
        with patch.dict(os.environ, {"ECOGYM_MAX_JUDGES": "40"}):
            governor.configure_judge_limit(8)
            self.assertEqual(shared.capacity, 40)
        # Unpinning after an explicit env override respects the new call bounded by CPU count
        with patch.dict(os.environ, {"ECOGYM_MAX_JUDGES": ""}), patch.object(governor.os, "cpu_count", return_value=12):
            governor.configure_judge_limit(6)
            self.assertEqual(shared.capacity, 6)
            governor.configure_judge_limit(20)
            self.assertEqual(shared.capacity, 12)
            governor.configure_judge_limit(4)
            self.assertEqual(shared.capacity, 12)


if __name__ == "__main__":
    unittest.main()
