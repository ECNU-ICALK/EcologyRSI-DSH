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

import http.client
import json
import os
import shutil
import tempfile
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


# Stands in for dsh: stats its output streams as node does at startup, writes to stderr, then exits with code 3
# ("crash") or 0 ("quiet"), in both cases without a model call.
FAKE_AGENT = """#!{python}
import os, sys
os.fstat(1)
os.fstat(2)
sys.stderr.write("agent log line\\n")
sys.stderr.flush()
sys.exit(3 if {mode!r} == "crash" else 0)
"""


@requires_sandbox
class AgentSessionTests(unittest.TestCase):
    """``run_agent`` with a stand-in agent under the real sandbox, its trajectory in the protected ecogym home."""

    def session(self, mode: str):
        from dataclasses import replace

        from ecogym.episodes.agent import AgentSpec, run_agent

        home = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, home, True)
        base = Path(tempfile.mkdtemp(dir=sbx.scratch_root()))
        self.addCleanup(shutil.rmtree, base, True)
        root, self.trajectory = base / "episode", home / "trajectories" / "ep-test"
        fake = root / "bin" / "dsh"
        fake.parent.mkdir(parents=True)
        fake.write_text(FAKE_AGENT.format(python=RUNTIME.python, mode=mode), encoding="utf-8")
        fake.chmod(0o755)
        gateway = Gateway(key=None, token="episode-token", log_path=self.trajectory / "llm_calls.jsonl",
                          token_budget=1000, deadline=clock.now() + 120)
        with patch.dict(os.environ, {"ECOGYM_HOME": str(home)}):
            return run_agent(root=root, prompt="hello", agent=AgentSpec(model="deepseek-v4-flash", web_search=False),
                             tools=[], gateway=gateway, deadline=clock.now() + 120, trajectory=self.trajectory,
                             runtime=replace(RUNTIME, dsh=fake))

    def test_an_agent_that_dies_before_any_model_call_is_a_host_error(self):
        """Under 0.5.0 on macOS 27.2.1 every agent aborted at startup; counted as service failures, evo:510569dbe1ab
        ran 138 such attempts and waited out 6 outages, though no model was ever asked."""

        from ecogym.episodes.agent import AgentCrashed

        with self.assertRaises(AgentCrashed) as caught:
            self.session("crash")
        session = caught.exception.session
        self.assertEqual((session.status, session.exit_code, session.llm_calls), ("error", 3, 0))
        self.assertIn("code 3", str(caught.exception))
        self.assertIn("agent log line", str(caught.exception))
        self.assertIn("agent log line", (self.trajectory / "agent_stderr.txt").read_text(encoding="utf-8"))

    def test_an_agent_that_ends_cleanly_without_a_reply_is_still_a_service_failure(self):
        session = self.session("quiet")  # it could also stat its output in the protected home
        self.assertEqual((session.status, session.exit_code), ("infra_failed", 0))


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
