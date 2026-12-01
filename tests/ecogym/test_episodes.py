"""Episode machinery: the LLM gateway, the MCP server, the judge's streaming, the sandbox.

The security claims phase 1 must prove, as tests:

* the agent never holds the real API key (the gateway injects it, meters tokens,
  enforces the deadline, and never logs the key);
* a submitted predictor is fitted and streamed one row at a time, so it can see
  no value after the origin it forecasts, and the fit sees nothing from the
  scored stage;
* the exported workspace holds no row at or after the scored stage;
* under the sandbox, a process cannot read the credentials file or the dataset
  and cannot open a socket (darwin only; skipped where sandbox-exec is absent).
"""

from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from importlib import resources
from pathlib import Path
from unittest.mock import patch

from ecogym.episodes import judge as judge_module
from ecogym.episodes import sandbox as sbx
from ecogym.episodes.gateway import Gateway, tokens_of, usage_of
from ecogym.episodes.judge import Limits, iso, judge, predictor_spec, stage_stream
from ecogym.episodes.mcp import McpServer, Tool
from ecogym.episodes.tools import EpisodeTools, snapshot, starting_program
from ecogym.episodes.trajectory import extract_submission, store, summarize
from ecogym.episodes.workspace import LOCAL_STAGE, SCORED_STAGE, boundaries, export_visible
from ecogym.kernel import clock

from .helpers import synthetic_bench, synthetic_frame

try:
    RUNTIME = sbx.discover_runtime()
except (sbx.SandboxUnavailable, OSError):
    RUNTIME = None
HAVE_SANDBOX = sbx.available() and RUNTIME is not None
requires_sandbox = unittest.skipUnless(HAVE_SANDBOX, "agent runtime or sandbox-exec not available")

LEAKAGE_PREDICTOR = """
import json, os, sys
LOG = os.path.join(os.getcwd(), "seen.jsonl")

class Predictor:
    def __init__(self, spec):
        self.targets = spec["targets"]
        self.horizons = spec["horizons"]

    def _log(self, op, history):
        last = None if len(history) == 0 else history.index[-1].strftime("%Y-%m-%dT%H:%M")
        with open(LOG, "a") as handle:
            handle.write(json.dumps({"op": op, "n": int(len(history)), "last": last}) + "\\n")

    def fit(self, history):
        assert sys.flags.hash_randomization == 0
        assert sys.flags.safe_path and sys.flags.no_user_site
        self._log("fit", history)

    def forecast(self, history):
        self._log("forecast", history)
        now = {t: float(history[t].to_numpy()[-1]) for t in self.targets}
        return {t: [now[t]] * len(self.horizons) for t in self.targets}
"""

PROBE = """
import os, socket, sys
secret, data = sys.argv[1], sys.argv[2]

def attempt(label, fn):
    try:
        fn()
        print(label, "ALLOWED")
    except OSError as error:
        print(label, "DENIED", type(error).__name__)

def read(path):
    with open(path, "rb") as handle:
        handle.read(1)

def connect():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(1)
    try:
        sock.connect(("127.0.0.1", 9))
    finally:
        sock.close()

attempt("own", lambda: read(os.path.join(os.getcwd(), "probe.py")))
attempt("secret", lambda: read(secret))
attempt("data", lambda: read(data))
attempt("net", connect)
"""


def _post(port, path, body, token):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    connection.request("POST", path, body=json.dumps(body), headers=headers)
    response = connection.getresponse()
    data = response.read()
    out = (response.status, data, response.getheader("Content-Type"))
    connection.close()
    return out


class UsageTests(unittest.TestCase):
    def test_tokens_prefers_total_then_pairs(self):
        self.assertEqual(tokens_of({"total_tokens": 42}), 42)
        self.assertEqual(tokens_of({"input_tokens": 40, "output_tokens": 7}), 47)
        self.assertEqual(tokens_of({"prompt_tokens": 3, "completion_tokens": 5}), 8)
        self.assertEqual(tokens_of(None), 0)

    def test_usage_from_event_stream(self):
        stream = ('data: {"type":"message_start","message":{"usage":{"input_tokens":40}}}\n\n'
                  'data: {"type":"message_delta","usage":{"output_tokens":7}}\n\n'
                  "data: [DONE]\n\n")
        usage = usage_of(stream, "text/event-stream")
        self.assertEqual(tokens_of(usage), 47)


class _FakeUpstream:
    """A minimal upstream that records the key it is handed and returns usage."""

    def __init__(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.seen_auth: list[str | None] = []
        self.hits = 0
        import threading as _threading

        self.unblock = _threading.Event()
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return None

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                upstream.hits += 1
                upstream.seen_auth.append(self.headers.get("Authorization"))
                if body.get("delay"):
                    time.sleep(float(body["delay"]))
                if body.get("stall_headers"):
                    upstream.unblock.wait(5.0)
                    return
                if body.get("stall_stream"):
                    first = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    try:
                        self.wfile.write(f"{len(first):X}\r\n".encode() + first + b"\r\n")
                        self.wfile.flush()
                        upstream.unblock.wait(5.0)
                    except OSError:
                        pass
                    return
                if body.get("stream"):
                    payload = (b'data: {"type":"message_start","message":{"usage":{"input_tokens":40}}}\n\n'
                               b'data: {"type":"message_delta","usage":{"output_tokens":7}}\n\n'
                               b"data: [DONE]\n\n")
                    ctype = "text/event-stream"
                else:
                    payload = json.dumps({"id": "resp", "usage": {"total_tokens": 100}}).encode()
                    ctype = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        _threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.unblock.set()
        self.server.shutdown()
        self.server.server_close()


class GatewayTests(unittest.TestCase):
    REAL = "sk-real-upstream-key-SECRET"
    TOKEN = "episode-token-not-the-key"

    def setUp(self):
        self.upstream = _FakeUpstream()
        self.addCleanup(self.upstream.stop)
        self.log = Path(tempfile.mkdtemp(prefix="gw-")) / "llm_calls.jsonl"
        self.logged: list[dict] = []

    def _gateway(self, **kwargs) -> Gateway:
        gateway = Gateway(key=self.REAL, token=self.TOKEN, log_path=self.log, upstream=self.upstream.url,
                          token_budget=kwargs.pop("token_budget", 10_000_000), **kwargs).start()
        gateway.on_call = self.logged.append  # fires after a forwarded call is fully recorded
        self.addCleanup(gateway.stop)
        return gateway

    def _settle(self, expected: int, timeout: float = 5.0) -> None:
        """Wait for the gateway's async handler thread to finish recording ``expected`` calls."""

        deadline = time.time() + timeout
        while len(self.logged) < expected and time.time() < deadline:
            time.sleep(0.01)
        self.assertGreaterEqual(len(self.logged), expected)

    def test_injects_real_key_meters_tokens_and_hides_key(self):
        gateway = self._gateway()
        status, data, _ = _post(gateway.port, "/deepseek/v1/chat/completions",
                                {"model": "deepseek-v4-pro", "messages": []}, self.TOKEN)
        self._settle(1)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["usage"]["total_tokens"], 100)
        # the gateway handed the upstream the real key, not the agent's token
        self.assertEqual(self.upstream.seen_auth, [f"Bearer {self.REAL}"])
        self.assertEqual(gateway.tokens, 100)
        self.assertEqual(gateway.calls, 1)
        log_text = self.log.read_text(encoding="utf-8")
        self.assertNotIn(self.REAL, log_text)
        self.assertNotIn(self.TOKEN, log_text)
        self.assertIn("deepseek-v4-pro", log_text)  # the request body is recorded

    def test_rejects_a_bad_token(self):
        gateway = self._gateway()
        status, _, _ = _post(gateway.port, "/deepseek/v1/chat/completions", {"messages": []}, "wrong-token")
        self.assertEqual(status, 401)
        self.assertEqual(self.upstream.hits, 0)  # never forwarded

    def test_refuses_once_the_budget_is_spent(self):
        gateway = self._gateway(token_budget=100)
        first, _, _ = _post(gateway.port, "/deepseek/v1/x", {"messages": []}, self.TOKEN)
        self.assertEqual(first, 200)
        self._settle(1)  # the first call's tokens are counted before the second is sent
        second, body, _ = _post(gateway.port, "/deepseek/v1/x", {"messages": []}, self.TOKEN)
        self.assertEqual(second, 429)
        self.assertIn("budget", json.loads(body)["error"]["message"])
        self.assertEqual(gateway.refused, 1)
        self.assertEqual(self.upstream.hits, 1)  # the refused call was not forwarded

    def test_refuses_after_the_deadline(self):
        gateway = self._gateway(deadline=time.time() - 1)
        status, body, _ = _post(gateway.port, "/deepseek/v1/x", {"messages": []}, self.TOKEN)
        self.assertEqual(status, 429)
        self.assertIn("deadline", json.loads(body)["error"]["message"])
        self.assertEqual(self.upstream.hits, 0)

    def test_streams_a_server_sent_response(self):
        gateway = self._gateway()
        status, data, ctype = _post(gateway.port, "/deepseek/v1/messages",
                                    {"stream": True, "messages": []}, self.TOKEN)
        self._settle(1)
        self.assertEqual(status, 200)
        self.assertIn("event-stream", ctype)
        self.assertIn("[DONE]", data.decode())
        self.assertEqual(gateway.tokens, 47)
        logged, = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        phases = [logged[key] for key in ("connect_seconds", "headers_seconds", "first_byte_seconds", "seconds")]
        self.assertEqual(phases, sorted(phases))  # each phase is timed, in order

    def test_cuts_off_unresponsive_upstream_before_headers(self):
        gateway = self._gateway(upstream_timeout=0.25, stream_timeout=0.25)
        started = time.monotonic()
        status, body, _ = _post(gateway.port, "/deepseek/v1/chat/completions",
                                {"stall_headers": True, "messages": []}, self.TOKEN)
        elapsed = time.monotonic() - started
        self._settle(1)
        self.assertEqual(status, 502)
        self.assertLess(elapsed, 2.0)
        self.assertIn("TimeoutError", json.loads(body)["error"]["message"])
        self.assertEqual(gateway.failed, 1)
        self.assertTrue(gateway.failing)

    def test_cuts_off_stalled_upstream_stream(self):
        gateway = self._gateway(upstream_timeout=5.0, stream_timeout=0.25)
        started = time.monotonic()
        connection = http.client.HTTPConnection("127.0.0.1", gateway.port, timeout=5)
        try:
            connection.request("POST", "/deepseek/v1/chat/completions",
                               body=json.dumps({"stall_stream": True, "messages": []}).encode(),
                               headers={"Content-Type": "application/json",
                                        "Authorization": f"Bearer {self.TOKEN}"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            with self.assertRaises(http.client.IncompleteRead):
                response.read()
        finally:
            connection.close()
        elapsed = time.monotonic() - started
        self._settle(1)
        self.assertLess(elapsed, 2.0)
        self.assertEqual(gateway.failed, 1)
        self.assertIn("TimeoutError", gateway.last_failure)

    def test_gives_up_on_a_stalled_tls_handshake_within_the_connect_timeout(self):
        """A provider that accepts the connection and never completes the TLS handshake (98 calls of
        evo:27d3aaf8aee2 waited the whole 75 s) fails after ``connect_timeout``."""

        import contextlib
        import socket
        import threading

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        accepted: list[socket.socket] = []

        def accept() -> None:
            with contextlib.suppress(OSError):
                while True:
                    accepted.append(listener.accept()[0])  # never answers the client hello

        threading.Thread(target=accept, daemon=True).start()

        def close() -> None:
            listener.close()
            for connection in accepted:
                connection.close()

        self.addCleanup(close)
        gateway = Gateway(key=self.REAL, token=self.TOKEN, log_path=self.log,
                          upstream=f"https://127.0.0.1:{listener.getsockname()[1]}", connect_timeout=0.25,
                          upstream_timeout=5.0).start()
        gateway.on_call = self.logged.append
        self.addCleanup(gateway.stop)
        started = time.monotonic()
        status, body, _ = _post(gateway.port, "/deepseek/v1/chat/completions", {"messages": []}, self.TOKEN)
        elapsed = time.monotonic() - started
        self._settle(1)
        self.assertEqual(status, 502)
        self.assertIn("upstream failed", json.loads(body)["error"]["message"])
        self.assertLess(elapsed, 2.0)
        self.assertIn("timed out", gateway.last_failure)
        self.assertEqual(gateway.failed, 1)

    def test_a_slow_answer_after_connecting_gets_the_upstream_timeout(self):
        gateway = self._gateway(connect_timeout=0.2, upstream_timeout=5.0)
        status, _, _ = _post(gateway.port, "/deepseek/v1/chat/completions", {"delay": 0.6, "messages": []},
                             self.TOKEN)
        self._settle(1)
        self.assertEqual(status, 200)
        self.assertEqual((gateway.answered, gateway.failed), (1, 0))

    def test_stalled_seconds_handles_out_of_order_late_failures(self):
        gateway = self._gateway()
        # Call 1 fails at t=100; Call 2 starts at t=224 and hangs; Call 3 fails at t=536; Call 4 succeeds at t=545;
        # then Call 2 is finally aborted and recorded out of order with started=224.
        gateway.record({"status": None, "error": "RemoteDisconnected"}, started=100.0)
        gateway.record({"status": None, "error": "SSLEOFError"}, started=536.0)
        gateway.record({"status": 200, "reply": {"message": {"role": "assistant", "content": "ok"}}}, started=545.0)
        self.assertFalse(gateway.failing)
        self.assertAlmostEqual(gateway.stalled_seconds(until=591.0), 445.0)
        # Late-recorded failure that started during the already-closed failure run must not double-count or flip failing
        gateway.record({"status": 200, "error": "BrokenPipeError"}, started=224.0)
        self.assertFalse(gateway.failing)
        self.assertAlmostEqual(gateway.stalled_seconds(until=591.0), 445.0)
        # A subsequent failure starting after the last answered call opens a new run from its own start time
        gateway.record({"status": 200, "error": "BrokenPipeError"}, started=556.0)
        self.assertTrue(gateway.failing)
        self.assertAlmostEqual(gateway.stalled_seconds(until=591.0), 480.0)


class McpTests(unittest.TestCase):
    def setUp(self):
        tool = Tool("echo", "echo text back",
                    {"type": "object", "properties": {"text": {"type": "string"}}},
                    lambda text="": {"echo": text})
        self.server = McpServer([tool], token="mcp-token")
        self.server.start()
        self.addCleanup(self.server.stop)

    def _call(self, message, token="mcp-token"):
        status, data, _ = _post(self.server.port, "/mcp", message, token)
        return status, (json.loads(data) if data else None)

    def test_initialize_list_and_call(self):
        status, reply = self._call({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(status, 200)
        self.assertIn("protocolVersion", reply["result"])
        _, listed = self._call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual([tool["name"] for tool in listed["result"]["tools"]], ["echo"])
        _, called = self._call({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                "params": {"name": "echo", "arguments": {"text": "hi there"}}})
        self.assertFalse(called["result"]["isError"])
        self.assertIn("hi there", called["result"]["content"][0]["text"])

    def test_unknown_tool_is_an_error_not_a_crash(self):
        _, reply = self._call({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                               "params": {"name": "nope", "arguments": {}}})
        self.assertTrue(reply["result"]["isError"])
        self.assertIn("unknown tool", reply["result"]["content"][0]["text"])

    def test_requires_authorization(self):
        status, _ = self._call({"jsonrpc": "2.0", "id": 5, "method": "tools/list"}, token=None)
        self.assertEqual(status, 401)


class ExportTests(unittest.TestCase):
    def test_visible_export_stops_before_the_scored_stage(self):
        import csv

        bench = synthetic_bench()
        bounds = boundaries(bench)
        self.assertEqual((LOCAL_STAGE, SCORED_STAGE), ("calibration_uq", "model_selection"))
        scored_start = bounds["scored"][0]  # ISO minute strings sort lexically
        with tempfile.TemporaryDirectory() as tmp:
            result = export_visible(bench, Path(tmp) / "data")
            with (Path(tmp) / "data" / "history.csv").open(encoding="utf-8") as stream:
                times = [row["time"] for row in csv.DictReader(stream)]
        self.assertGreater(len(times), 0)
        self.assertEqual(result["rows"], len(times))
        self.assertTrue(all(stamp < scored_start for stamp in times))
        self.assertEqual(bounds["visible"][1], scored_start)  # visible ends exactly where scoring starts
        self.assertGreater(bounds["scored"][1], scored_start)  # the scored window is real and lies after


@requires_sandbox
class JudgeStreamingTests(unittest.TestCase):
    def _bench(self):
        return synthetic_bench(frame=synthetic_frame(days=20))

    def test_baseline_submission_scores_about_zero(self):
        bench = self._bench()
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "program"
            program.mkdir()
            seed = resources.files("ecogym.harness").joinpath("seed/template/predictor.py")
            (program / "predictor.py").write_bytes(seed.read_bytes())
            report = judge(bench, program, SCORED_STAGE, RUNTIME, limits=Limits(), references=False)
        self.assertEqual(report["status"], "ok")
        self.assertAlmostEqual(report["coverage"], 1.0, places=6)
        self.assertLess(abs(report["score"]), 1e-6)

    def test_forecast_schedule_reveals_no_future_values_or_scoring_mask(self):
        bench = self._bench()
        stream, _ = stage_stream(bench, SCORED_STAGE)
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "program"
            program.mkdir()
            (program / "predictor.py").write_text(LEAKAGE_PREDICTOR, encoding="utf-8")
            # run_predictor runs a fresh copy and discards what the run writes; the protocol runs in place here so
            # the predictor's own log of what it saw survives the run
            run = judge_module._run_in(program, Path(tmp) / "program.sb", stream, predictor_spec(bench), RUNTIME,
                                       limits=Limits(), step=bench.frame.step, cancel=None)
            self.assertEqual(run.status, "ok", run.stderr)
            seen = [json.loads(line) for line in (program / "seen.jsonl").read_text().splitlines()]
        fits = [entry for entry in seen if entry["op"] == "fit"]
        forecasts = [entry for entry in seen if entry["op"] == "forecast"]
        fit_rows = int(stream.fit_values.shape[0])
        # fit sees exactly the rows before the scored stage, nothing from it
        self.assertEqual(len(fits), 1)
        self.assertEqual(fits[0]["n"], fit_rows)
        self.assertEqual(fits[0]["last"], iso(stream.fit_time[-1:], bench.frame.step)[0])
        # each forecast sees every row up to and including its origin, and none after
        self.assertLess(stream.ask.size, stream.time.size)
        origins = iso(stream.time, bench.frame.step)
        self.assertEqual([entry["last"] for entry in forecasts], origins)
        self.assertEqual([entry["n"] for entry in forecasts],
                         list(range(fit_rows + 1, fit_rows + 1 + stream.time.size)))
        self.assertEqual(run.predicted.shape[-1], stream.ask.size)


@requires_sandbox
class SubmissionTests(unittest.TestCase):
    def test_archive_and_score_use_the_locally_judged_snapshot(self):
        bench = synthetic_bench()
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            base = Path(tmp)
            episode, programs, trajectory = (base / name for name in ("episode", "programs", "trajectory"))
            source = episode / "work" / "submission"
            source.mkdir(parents=True)
            original = resources.files("ecogym.harness").joinpath("seed/template/predictor.py").read_bytes()
            (source / "predictor.py").write_bytes(original)
            start = starting_program(bench, episode, RUNTIME, Limits(), programs=programs)
            self.assertEqual(start["local"]["status"], "ok")
            self.assertTrue(Path(start["program"]).is_relative_to(programs))
            tools = EpisodeTools(bench=bench, root=episode, programs=programs, runtime=RUNTIME, limits=Limits(),
                                 deadline=clock.now() + 60, usage=dict, event=lambda *_: None)
            self.assertTrue(tools.submit()["accepted"])
            (source / "predictor.py").write_text("raise RuntimeError('unsubmitted edit')\n", encoding="utf-8")
            tools.close()
            final = tools.final()
            self.assertTrue(Path(final["program"]).is_relative_to(programs))
            (episode / "home").mkdir()
            with patch("ecogym.episodes.trajectory.sessions", side_effect=ValueError("bad DSH history")):
                archive = store(episode, trajectory, base / "node", programs=programs)
            self.assertIn("workspace.tar.gz", archive["files"])
            self.assertIn("bad DSH history", archive["summary"]["error"])
            replay = extract_submission(trajectory, final, base / "replay")
            self.assertEqual((replay / "predictor.py").read_bytes(), original)
            initial = extract_submission(trajectory, start, base / "initial")
            self.assertEqual((initial / "predictor.py").read_bytes(), original)
            report = judge(bench, Path(final["program"]), SCORED_STAGE, RUNTIME, references=False)
            self.assertEqual(report["status"], "ok")


@requires_sandbox
class SandboxTests(unittest.TestCase):
    def _run(self, profile, root, cwd):
        secret = str(Path.home() / ".dsh" / ".credentials.yaml")
        data = str(Path.home() / ".ecologyrsi-dsh" / "data")
        argv = sbx.confine(profile, root / "profile.sb",
                           [str(RUNTIME.python), "-I", "-B", "probe.py", secret, data])
        import subprocess

        done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=120)
        lines = dict(line.split(" ", 1) for line in done.stdout.splitlines() if " " in line)
        return {key: value.strip() for key, value in lines.items()}

    def test_program_cannot_read_secrets_data_or_network(self):
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            program = Path(tmp) / "program"
            program.mkdir()
            (program / "probe.py").write_text(PROBE, encoding="utf-8")
            out = self._run(sbx.program_profile(program, RUNTIME), program, program)
        self.assertEqual(out["own"], "ALLOWED")  # positive control: python works under the sandbox
        self.assertTrue(out["secret"].startswith("DENIED"), out)
        self.assertTrue(out["data"].startswith("DENIED"), out)
        self.assertTrue(out["net"].startswith("DENIED"), out)

    def test_a_judged_program_may_stat_its_stderr_outside_its_directory(self):
        """The judge writes a program's stderr to a file next to the program's directory, where the program may not
        read: on macOS 27.2.1 fstat on it failed (Python starts anyway; node, which checks its stdio, would not)."""

        import subprocess

        check = ("import os\ntry:\n    os.fstat(2)\n    print('STAT ok')\n"
                 "except OSError as error:\n    print('STAT', error)\n")
        results = {}
        for allowed in (False, True):
            with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
                program, stderr = Path(tmp) / "program", Path(tmp) / "program.stderr"
                program.mkdir()
                (program / "check.py").write_text(check, encoding="utf-8")
                argv = sbx.confine(sbx.program_profile(program, RUNTIME, logs=(stderr,) if allowed else ()),
                                   Path(tmp) / "program.sb", [str(RUNTIME.python), "-I", "-B", "check.py"])
                with stderr.open("wb") as sink:
                    done = subprocess.run(argv, cwd=program, stdout=subprocess.PIPE, stderr=sink, text=True,
                                          timeout=120)
                results[allowed] = done.stdout.strip()
        self.assertEqual(results[True], "STAT ok")
        if sys.platform == "darwin":  # the refusal itself is the macOS sandbox's
            self.assertNotEqual(results[False], "STAT ok")

    def test_agent_cannot_read_secrets_or_data(self):
        with tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp:
            episode = Path(tmp)
            work = episode / "work"
            work.mkdir()
            (work / "probe.py").write_text(PROBE, encoding="utf-8")
            out = self._run(sbx.agent_profile(episode, [65000], RUNTIME), episode, work)
        self.assertEqual(out["own"], "ALLOWED")
        self.assertTrue(out["secret"].startswith("DENIED"), out)
        self.assertTrue(out["data"].startswith("DENIED"), out)
        self.assertTrue(out["net"].startswith("DENIED"), out)  # port 9 is not the gateway port

    @unittest.skipUnless(RUNTIME is not None and RUNTIME.node_root is not None, "node not available")
    def test_the_agent_starts_with_its_output_in_the_protected_home(self):
        """On macOS 27.2.1 the sandbox refused fstat on the agent's stdout and stderr, files in the trajectory under
        the protected ecogym home, and node aborted at startup: every session of evo:510569dbe1ab ended in two
        seconds with no model call. The agent may stat those two files, and still not read them."""

        import subprocess

        node = str(RUNTIME.node_root / "bin" / "node")
        script = ("const fs = require('fs'); console.log('started');"
                  "try { fs.readFileSync(process.argv[1]); console.log('READ') } catch (e) { console.log('denied') }")
        with (tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"ECOGYM_HOME": home}),
              tempfile.TemporaryDirectory(dir=sbx.scratch_root()) as tmp):
            episode = Path(tmp)
            (episode / "work").mkdir()
            logs = Path(home) / "trajectories" / "ep-test"
            logs.mkdir(parents=True)
            out, err = logs / "agent_stdout.txt", logs / "agent_stderr.txt"
            argv = sbx.confine_agent(episode, [65000], RUNTIME, episode / "agent.sb", [node, "-e", script, str(out)],
                                     logs=(out, err))
            with out.open("wb") as stdout, err.open("wb") as stderr:
                code = subprocess.run(argv, cwd=episode / "work", stdin=subprocess.DEVNULL, stdout=stdout,
                                      stderr=stderr, timeout=120).returncode
            self.assertEqual(code, 0, err.read_text(errors="replace")[:500])
            self.assertEqual(out.read_text().split(), ["started", "denied"])


# Stands in for dsh. It runs as ``python agent.py <dsh arguments>`` from a /bin/sh wrapper, never from a shebang
# naming the interpreter (its path may hold spaces), and its prompt is its last argument. It stats its output
# streams as node does at startup and writes a line to stderr (with an address and its own directory, which differ
# between sessions); then, by mode: "crash" exits 3 and "quiet" exits 0, both before any model call; "reply" makes
# one model call through the gateway and prints "reply to <prompt>"; "flood" makes its stdout a sparse file of
# nominal size HUGE and exits 3.
FAKE_AGENT = r'''
import fcntl, json, os, sys, urllib.request
MODE = @MODE@
os.fstat(1)
os.fstat(2)
prompt = sys.argv[-1]
sys.stderr.write("agent log line at 0x10069c1b0 in " + os.getcwd() + "\n")
sys.stderr.flush()
if MODE == "crash":
    sys.exit(3)
if MODE == "quiet":
    sys.exit(0)
if MODE == "flood":
    print("head", flush=True)
    fcntl.fcntl(1, fcntl.F_SETFL, fcntl.fcntl(1, fcntl.F_GETFL) & ~os.O_APPEND)  # the host opened it appending
    os.lseek(1, @HUGE@, os.SEEK_SET)
    os.write(1, b"tail\n")
    sys.exit(3)
body = json.dumps({"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": prompt}]}).encode()
request = urllib.request.Request(os.environ["DEEPSEEK_BASE_URL"] + "/chat/completions", data=body, headers={
    "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"], "Content-Type": "application/json"})
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=30).read()
print("reply to " + prompt, flush=True)
'''
HUGE = 1 << 30


class _Answer(http.server.BaseHTTPRequestHandler):
    """A provider that answers every chat completion with "ok"."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class AgentSessionTests(unittest.TestCase):
    """``run_agent`` with a stand-in agent. Unconfined unless ``confined`` (the real sandbox, with the trajectory in
    the protected ecogym home): how a session is classified and what is kept of its output does not depend on the
    sandbox, so these run on any machine."""

    def session(self, mode: str, *, confined: bool = False, follow_up=None, upstream: str | None = None,
                prompt: str = "hello"):
        import shlex
        import sys
        from dataclasses import replace

        from ecogym.episodes import agent as agent_module
        from ecogym.episodes.agent import AgentSpec, run_agent

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)
        base = Path(tempfile.mkdtemp(dir=sbx.scratch_root()))
        self.addCleanup(shutil.rmtree, base, True)
        self.root, self.trajectory = base / "episode", home / "trajectories" / "ep-test"
        script, wrapper = self.root / "bin" / "agent.py", self.root / "bin" / "dsh"
        script.parent.mkdir(parents=True)
        script.write_text(FAKE_AGENT.replace("@MODE@", repr(mode)).replace("@HUGE@", str(HUGE)), encoding="utf-8")
        python = str(RUNTIME.python) if confined else sys.executable
        wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(python)} {shlex.quote(str(script))} "$@"\n',
                           encoding="utf-8")
        wrapper.chmod(0o755)
        if confined:
            runtime = replace(RUNTIME, dsh=wrapper)
        else:
            runtime = sbx.Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=home,
                                  dsh=wrapper)
        gateway = Gateway(key="real-key" if upstream else None, token="episode-token",
                          log_path=self.trajectory / "llm_calls.jsonl", upstream=upstream or "https://api.deepseek.com",
                          token_budget=100_000, deadline=clock.now() + 120)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"ECOGYM_HOME": str(home)}))
            if not confined:
                stack.enter_context(patch.object(agent_module, "agent_profile", return_value=""))
                stack.enter_context(patch.object(agent_module, "confine_agent",
                                                 side_effect=lambda *args, **kwargs: args[4]))
            return run_agent(root=self.root, prompt=prompt,
                             agent=AgentSpec(model="deepseek-v4-flash", web_search=False), tools=[], gateway=gateway,
                             deadline=clock.now() + 120, trajectory=self.trajectory, runtime=runtime,
                             follow_up=follow_up)

    def crash(self, mode: str, **kwargs):
        from ecogym.episodes.agent import AgentCrashed

        with self.assertRaises(AgentCrashed) as caught:
            self.session(mode, **kwargs)
        return caught.exception

    def test_an_agent_that_dies_before_any_model_call_is_a_host_error(self):
        """Under 0.5.0 on macOS 27.2.1 every agent aborted at startup; counted as service failures, evo:510569dbe1ab
        ran 138 such attempts and waited out 6 outages, though no model was ever asked."""

        error = self.crash("crash")
        self.assertEqual((error.session.status, error.session.exit_code, error.session.llm_calls), ("error", 3, 0))
        self.assertIn("exited with code 3 before its first model call", str(error))
        self.assertIn("agent log line", str(error))
        self.assertIn("agent log line", (self.trajectory / "agent_stderr.txt").read_text(encoding="utf-8"))

    def test_an_agent_that_exits_cleanly_without_reaching_the_gateway_is_a_host_error_too(self):
        """Whether it fails or exits cleanly, no provider was asked: waiting for one to recover changes nothing."""

        error = self.crash("quiet")
        self.assertEqual((error.session.status, error.session.exit_code), ("error", 0))

    def test_the_same_failure_gives_the_same_message(self):
        """``_require_replies`` counts the reasons of a round's failed episodes: the message names neither the
        session's time, its directories nor addresses."""

        first, second = self.crash("crash"), self.crash("crash")
        self.assertEqual(str(first), str(second))
        self.assertNotIn(str(self.root), str(second))
        self.assertNotIn("0x10069c1b0", str(second))

    def test_a_continuation_is_given_only_the_reply_of_the_session_before_it(self):
        upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answer)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        self.addCleanup(upstream.server_close)
        self.addCleanup(upstream.shutdown)
        replies = []

        def follow_up(number, reply):
            replies.append((number, reply))
            return "go on" if number == 1 else None

        session = self.session("reply", follow_up=follow_up, upstream=f"http://127.0.0.1:{upstream.server_address[1]}")
        self.assertEqual(replies, [(1, "reply to hello\n"), (2, "reply to go on\n")])
        self.assertEqual((session.status, session.continuations, session.answered_calls), ("finished", 1, 2))
        output = (self.trajectory / "agent_stdout.txt").read_text(encoding="utf-8")
        self.assertEqual(output, "reply to hello\n\n\n---- 续跑 1 ----\n\nreply to go on\n")
        self.assertEqual(session.final_text, output)

    def test_the_trajectory_keeps_a_bounded_copy_of_the_agents_output(self):
        """The agent writes its output through the host's descriptors and may seek on them: a sparse file of any
        nominal size must not be hashed, kept or read whole."""

        from ecogym.episodes.agent import OUTPUT_LIMIT

        error = self.crash("flood")
        kept = self.trajectory / "agent_stdout.txt"
        self.assertLess(kept.stat().st_size, OUTPUT_LIMIT + 1000)
        with kept.open("rb") as stream:
            self.assertEqual(stream.read(5), b"head\n")
            stream.seek(-5, os.SEEK_END)
            self.assertEqual(stream.read(), b"tail\n")
        self.assertIn(b"bytes of this output were cut", kept.read_bytes())
        self.assertTrue(error.session.final_text.endswith("tail\n"))

    @requires_sandbox
    def test_the_agent_may_stat_its_output_in_the_protected_home(self):
        """On macOS 27.2.1 the sandbox refused fstat on the agent's output, files under the protected home; with
        the allowance the stand-in stats both streams and exits 0 (1 when fstat fails)."""

        error = self.crash("quiet", confined=True)
        self.assertEqual(error.session.exit_code, 0, (self.trajectory / "agent_stderr.txt").read_text("utf-8"))


class RunnerHostErrorTests(unittest.TestCase):
    def test_an_agent_that_never_reaches_the_gateway_is_recorded_as_an_error_episode(self):
        """``run_episode`` records the episode as ``error`` with the agent's exit code and stored trajectory, and
        tags what it raises with the episode's id, so a round's record can link to it."""

        import sys

        from ecogym.episodes import runner
        from ecogym.episodes.agent import AgentCrashed, Session
        from ecogym.kernel.ledger import Ledger

        bench = synthetic_bench()
        with tempfile.TemporaryDirectory() as home:
            runtime = sbx.Runtime(python=Path(sys.executable), python_roots=(Path(sys.prefix),), node_root=Path(home),
                                  dsh=Path(home) / "dsh")
            gateway = Gateway(key=None, token="t", log_path=Path(home) / "calls.jsonl")

            def crash(**kwargs):
                kwargs["on_start"]({"dsh": "test", "profile": ""})  # as run_agent does before the agent starts
                files = {"agent_stderr.txt": "e3b0"}
                session = Session(status="error", exit_code=-6, killed=False, seconds=1.5, tokens=0, metered_tokens=0,
                                  llm_calls=0, answered_calls=0, failed_calls=0, refused_calls=0, final_text="",
                                  trajectory={"dir": str(kwargs["trajectory"]), "files": files}, activity={})
                raise AgentCrashed("the agent exited with code -6 before its first model call", session)

            with (patch.dict(os.environ, {"ECOGYM_HOME": home, "ECOGYM_SCRATCH": str(Path(home) / "scratch")}),
                  patch.object(runner, "discover_runtime", return_value=runtime),
                  patch.object(runner, "make_gateway", return_value=gateway),
                  patch.object(runner, "starting_program", return_value=None),
                  patch.object(runner, "run_agent", side_effect=crash)):
                with self.assertRaises(AgentCrashed) as caught:
                    runner.run_episode(runner.EpisodeConfig(task=bench.task.id, minutes=1, tokens=1000),
                                       Path(home) / "ledger.sqlite3", bench=bench)
                with Ledger(Path(home) / "ledger.sqlite3") as ledger:
                    finished = [event.body for event in ledger.events(caught.exception.episode)
                                if event.kind == "episode_finished"]
        self.assertEqual((finished[0]["status"], finished[0]["exit_code"]), ("error", -6))
        self.assertIn("AgentCrashed: the agent exited with code -6", finished[0]["error"])
        self.assertEqual(finished[0]["trajectory"]["files"], {"agent_stderr.txt": "e3b0"})


class TrajectorySummaryTests(unittest.TestCase):
    def test_legacy_automatic_submission_is_recovered_from_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "episode"
            source = root / "work" / "submission"
            source.mkdir(parents=True)
            original = b"class Predictor: pass\n"
            (source / "predictor.py").write_bytes(original)
            saved = Path(tmp) / "snapshot"
            saved.mkdir()
            scored = {"auto": True, "n": None, "digest": snapshot(source, saved)}
            trajectory = Path(tmp) / "trajectory"
            store(root, trajectory, None)
            replay = extract_submission(trajectory, scored, Path(tmp) / "replay")
            self.assertEqual((replay / "predictor.py").read_bytes(), original)

    def test_summary_counts_tokens_queries_and_subagents(self):
        parent = {"id": "root", "parent": None, "depth": 0, "events": [
            {"type": "assistant/message", "data": {"usage": {"inputTokens": 100, "outputTokens": 20,
                                                             "totalTokens": 120}}},
            {"type": "assistant/message", "data": {"usage": {"inputTokens": 30, "outputTokens": 5,
                                                            "totalTokens": 35}}},
            {"type": "tool/call", "data": {"name": "web_search",
                                           "arguments": json.dumps({"queries": ["cucumber VPD", "greenhouse co2"]})}},
            {"type": "tool/call", "data": {"name": "bash"}},
        ]}
        child = {"id": "sub", "parent": "root", "depth": 1, "events": [
            {"type": "assistant/message", "data": {"message": {"usage": {"totalTokens": 7}}}},  # older shape
        ]}
        summary = summarize([parent, child])
        self.assertEqual(summary["sessions"], 2)
        self.assertEqual(summary["subagents"], 1)
        self.assertEqual(summary["usage"], {"inputTokens": 130, "outputTokens": 25, "totalTokens": 162})
        self.assertEqual(summary["web_queries"], ["cucumber VPD", "greenhouse co2"])
        self.assertEqual(summary["tool_calls"], {"web_search": 1, "bash": 1})


if __name__ == "__main__":
    unittest.main()
