"""One sandboxed DSH agent session: gateway, tool server, process and trajectory.

The caller lays out ``root/work`` (the agent's working directory) and
``root/harness/skills``, creates the ``Gateway`` (``make_gateway``) so its tools
can report usage, and passes the MCP tools. ``run_agent`` starts the gateway
and the tool server on loopback, writes a DSH patch that routes models and web
search through the gateway and mounts the tool server, launches ``dsh
--profile headless`` in the agent sandbox with a per-session DSH home, waits
until the agent finishes or the deadline passes, and stops everything, also
when interrupted. The trajectory (DSH sessions, every model call, every tool
call, the workspace) is stored in every case.

The DSH kernel is never modified: a harness only chooses the options in
``AgentSpec``; credentials, sandbox, disabled tools and the tool server are
fixed by this module. The model may be any runnable route of the user's DSH
(``ecogym.episodes.providers``): the session's DSH then knows that one route,
pointed at the gateway, and the real endpoint and key stay on the host. Web
search uses DeepSeek's API and is switched off when no DeepSeek key exists.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..harness import AgentOptions
from ..kernel import clock
from ..kernel.secrets import has_secret, resolve_secret
from . import providers
from .gateway import PREFIX, ROUTE_PREFIX, Gateway
from .mcp import McpServer, Tool
from .sandbox import Runtime, agent_profile, confine_agent, thread_limits
from .trajectory import store

ROUTE_KEY = "ECOGYM_ROUTE_API_KEY"  # the session's token for a provider route (never a real key)


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """The DSH options of one session (a harness's [agent] table, optionally with a pinned model)."""

    model: str  # <provider>/<model> of the DSH settings, or a DeepSeek model id (ecogym.episodes.providers)
    reasoning_effort: str = "high"
    web_search: bool = True
    subagent_depth: int = 1
    parallel_tool_calls: int = 10

    @classmethod
    def of(cls, options: AgentOptions, model: str | None = None) -> AgentSpec:
        return cls(model or options.model, options.reasoning_effort, options.web_search, options.subagent_depth,
                   options.parallel_tool_calls)


@dataclass(slots=True)
class Session:
    # finished | timeout | infra_failed (no model call was answered; episodes add a stall rule) | interrupted
    # (``Cancelled``) | error (the agent exited abnormally before any model call: ``AgentCrashed``)
    status: str
    exit_code: int | None
    killed: bool
    seconds: float
    tokens: int  # every token the provider reported
    metered_tokens: int  # cost-weighted (cached prompt tokens at CACHE_WEIGHT), what the budget counts
    llm_calls: int
    answered_calls: int
    failed_calls: int
    refused_calls: int
    final_text: str
    trajectory: dict[str, Any]
    activity: dict[str, Any]
    upstream_error: str = ""  # the provider's answer to the latest failed model call (why infra_failed)
    continuations: int = 0  # follow-up sessions after the agent ended early (see run_agent's follow_up)
    asleep_seconds: float = 0.0  # of ``seconds`` (wall time), how long the machine slept; budgets skip it
    # awake seconds failed model calls kept the agent from working (Gateway.stalled_seconds), up to the deadline
    # when the session ended in the middle of a run of failed calls
    stalled_seconds: float = 0.0
    # tool and model calls still running when the session was sealed: they record nothing more, so its numbers
    # may miss what they did (0 normally; see run_agent)
    unsettled: int = 0
    degenerate_aborts: int = 0  # SSE streams terminated due to degenerate model repetition loops

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_gateway(trajectory: Path, *, tokens: int, deadline: float, model: str) -> Gateway:
    """The session's gateway for ``model`` (``<provider>/<model>`` or a DeepSeek id); fails if it cannot run.

    The DeepSeek route also serves web search, so it is kept, when a key exists, for other providers too; the
    gateway then forwards only chat completions on the session's own route and web search (``Gateway.chat``).
    """

    route, _ = providers.resolve(model)
    extra = {}
    if route.provider != providers.DEEPSEEK:
        extra[route.provider] = (route.base_url, resolve_secret(route.key_env), route.headers)
    needs_deepseek = route.provider == providers.DEEPSEEK or has_secret(providers.DEEPSEEK_KEY)
    chat = PREFIX if route.provider == providers.DEEPSEEK else ROUTE_PREFIX + route.provider
    return Gateway(key=resolve_secret(providers.DEEPSEEK_KEY) if needs_deepseek else None,
                   token=secrets.token_urlsafe(24), log_path=trajectory / "llm_calls.jsonl", token_budget=tokens,
                   deadline=deadline, proxy=os.environ.get("ECOGYM_UPSTREAM_PROXY") or None, routes=extra, chat=chat)


# DSH's default retries a failed model call 5 times over about 15 s, which gives up inside a provider's error
# burst: on 2026-11-01 pjlab answered 503 to many calls for about a minute, and three of six holdout sessions
# exited after 21 to 59 s of their 8 minutes, scored on the template alone. This waits about three minutes
# (1, 2, 4 … 30 s between tries); the session deadline still bounds it, and the gateway's own refusals (deadline,
# budget) are worded so DSH does not retry them.
RETRY_POLICY = {"mode": "normal", "maxRetries": 10, "backoff": {"initialDelayMs": 1000, "maxDelayMs": 30000}}


def _model_rows(agent: AgentSpec, gateway: Gateway) -> str:
    """The session's default model and, for a provider route, that route alone, through the gateway."""

    provider, model = providers.split(agent.model)
    rows = (f"- id: agent-default-model\n  config:\n    provider: {json.dumps(provider)}\n"
            f"    model: {json.dumps(model)}\n")
    if provider != providers.DEEPSEEK:
        route, model = providers.resolve(agent.model)
        profile = {**route.session_profile(model, agent.reasoning_effort, gateway.route_url(provider), ROUTE_KEY),
                   "retryPolicy": RETRY_POLICY}
        rows += f"- id: llm-pi-ai\n  config: {json.dumps({'providers': {provider: profile}}, ensure_ascii=False)}\n"
    return rows


def dsh_patch(agent: AgentSpec, *, home: Path, skills: Path, gateway: Gateway, mcp: McpServer) -> str:
    thinking = "disabled" if agent.reasoning_effort == "off" else "enabled"
    search = agent.web_search and gateway.has_deepseek  # web search runs on DeepSeek's API
    rows = f"""- id: credentials
  config:
    path: {json.dumps(str(home / '.credentials.yaml'))}
    watch: false
{_model_rows(agent, gateway)}- id: llm-deepseek
  config:
    baseURL: {json.dumps(gateway.base_url)}
    apiKeyEnv: DEEPSEEK_API_KEY
    thinking: {thinking}
    reasoningEffort: {json.dumps(agent.reasoning_effort)}
    retryPolicy: {json.dumps(RETRY_POLICY)}
- id: llm-deepseek-account
  disabled: true
- id: web
  config:
    searchProvider: deepseek-official
- id: web-search-deepseek
  config:
    baseURL: {json.dumps(gateway.base_url + '/anthropic/v1')}
    apiKeyEnv: DEEPSEEK_API_KEY
- id: web-deepseek-api
  disabled: true
- id: tool-web
  config:
    search: {"true" if search else "false"}
    fetch: false
    searchTimeoutMs: 90000
- id: web-fetch-http
  disabled: true
- id: session-title-llm
  disabled: true
- id: session-telemetry-otel
  disabled: true
- id: tool-workflow
  disabled: true
- id: tool-agent-team
  disabled: true
- id: skill-filesystem
  config:
    includeDefaultRoots: false
    customSkillDirs:
      - {json.dumps(str(skills))}
- id: agent-loop
  config:
    agents: []
    maxParallelToolCalls: {int(agent.parallel_tool_calls)}
"""
    if agent.subagent_depth > 0:
        for row, provider in (("tool-subagent", "spawn"), ("tool-subagent-fork", "fork")):
            tool = row.removeprefix("tool-").replace("-", "_")
            rows += (f"- id: {row}\n  config:\n    provider: {provider}\n    toolName: {tool}\n"
                     f"    maxDepth: {int(agent.subagent_depth)}\n")
    else:
        for row in ("tool-subagent", "tool-subagent-fork", "tool-subagent-control"):
            rows += f"- id: {row}\n  disabled: true\n"
    rows += f"""- insert:
    - id: mcp-ecogym
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: ecogym
        transport: streamable-http
        url: {json.dumps(f'http://127.0.0.1:{mcp.port}/mcp')}
        headers:
          Authorization: {json.dumps(f'Bearer {mcp.token}')}
        failOnStartupError: true
        toolCallTimeoutMs: 1200000
"""
    return rows


def dsh_version(dsh: Path, env: dict[str, str]) -> str:
    try:
        done = subprocess.run([str(dsh), "--version"], capture_output=True, text=True, timeout=60, env=env)
        return done.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def _matches_session_root(command: str, needle: str) -> bool:
    """True when ``command`` references ``needle`` as a path/arg rather than a sibling like ``needle-discovery``."""

    start = 0
    n = len(needle)
    while True:
        idx = command.find(needle, start)
        if idx < 0:
            return False
        before_ok = idx == 0 or command[idx - 1] in (" ", "\t", "=", "'", '"')
        after_pos = idx + n
        after_ok = after_pos == len(command) or command[after_pos] in ("/", " ", "\t", "'", '"', ":")
        if before_ok and after_ok:
            return True
        start = idx + 1


def _kill_stragglers(root: Path) -> None:
    """Terminate leftover child processes spawned outside the session process group without regex over-matching."""

    needle = str(root)
    own = os.getpid()
    try:
        done = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return
    if done.returncode != 0:
        return
    pids: list[int] = []
    for line in done.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid != own and _matches_session_root(parts[1], needle):
            pids.append(pid)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            continue


def _stop(process: subprocess.Popen[bytes], root: Path) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            continue
    _kill_stragglers(root)  # agent jobs in other process groups


def session_env(root: Path, runtime: Runtime, gateway: Gateway) -> dict[str, str]:
    assert runtime.dsh is not None
    path = os.pathsep.join([str(runtime.dsh.parent), str(runtime.python.parent), "/usr/bin", "/bin", "/usr/sbin",
                            "/sbin"])
    return {"PATH": path, "HOME": str(root / "home"), "DSH_HOME": str(root / "home"), "TMPDIR": str(root / "tmp"),
            "LANG": "en_US.UTF-8", "DSH_PERMISSION_MODE": "danger-full-access", "DEEPSEEK_API_KEY": gateway.token,
            ROUTE_KEY: gateway.token,
            "DEEPSEEK_BASE_URL": gateway.base_url, "DEEPSEEK_SEARCH_BASE_URL": gateway.base_url + "/anthropic/v1",
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "PYTHONDONTWRITEBYTECODE": "1",
            **thread_limits()}


class Cancelled(RuntimeError):
    """The session was cancelled from outside (the process has been stopped).

    Raised by ``run_agent``, it carries the session's record so far (``session``, status ``interrupted``): what the
    session spent before it was stopped is not lost."""

    session: Session | None = None


class AgentCrashed(RuntimeError):
    """The agent exited abnormally before it made a single model call: this machine failed it, not the provider.

    Raised by ``run_agent`` after the trajectory is stored, with the session's record (``session``, status
    ``error``). Counted as service failures, such sessions were run again and again and waited on as an outage
    although no model was ever asked: under 0.5.0 on macOS 27.2.1, evo:510569dbe1ab made 138 attempts that each
    ended within 1.5 s (node aborted at startup, exit -6) and waited out 6 outages."""

    def __init__(self, message: str, session: Session) -> None:
        super().__init__(message)
        self.session = session


def _crash_message(exit_code: int | None, seconds: float, stderr: Path) -> str:
    try:
        head = " ".join(stderr.read_text(encoding="utf-8", errors="replace").split())[:300]
    except OSError:
        head = ""
    return (f"the agent exited with code {exit_code} after {seconds:.1f} s without making a model call, so the "
            f"provider was never asked{f'; its stderr: {head}' if head else ''} ({stderr})")


def run_agent(*, root: Path, prompt: str, agent: AgentSpec, tools: list[Tool], gateway: Gateway, deadline: float,
              trajectory: Path, runtime: Runtime, on_start: Callable[[dict[str, Any]], None] | None = None,
              cancel: threading.Event | None = None,
              follow_up: Callable[[int, str], str | None] | None = None,
              on_close: Callable[[], None] | None = None, programs: Path | None = None) -> Session:
    """Run one session to completion or the deadline; ``on_start`` gets the DSH version and sandbox profile.

    ``deadline`` is on the awake clock (``ecogym.kernel.clock.now()``), like the gateway's and the tools'.

    Setting ``cancel`` stops the agent within seconds and raises ``Cancelled`` (after the trajectory is stored).
    An agent that exits with an error before its first model call raises ``AgentCrashed``, also after the
    trajectory is stored. When the agent ends on its own, ``follow_up(n, last_reply)`` may return the prompt of
    continuation ``n`` (a new DSH session in the same workspace, with the same gateway, tools and deadline), or
    None to stop.

    When the session ends, however it ends, it is sealed in this order: ``on_close`` (the tools stop their work:
    running local checks are cancelled and nothing more is recorded), the tool server waits for the calls still
    running, the gateway cuts and records the model calls still waiting on the provider, and only then are the
    logs closed, the trajectory archived and the session's numbers read. Nothing changes them afterwards; calls
    that would not end in time are counted in ``unsettled``.
    """

    if runtime.dsh is None or runtime.node_root is None:
        raise FileNotFoundError("dsh not found; install DeepSeek Harness or set ECOGYM_DSH_BIN")
    for path in (root / "work", root / "home", root / "tmp", root / "harness" / "skills", trajectory):
        path.mkdir(parents=True, exist_ok=True)
    started, awake_started = time.time(), clock.now()
    mcp_log = (trajectory / "mcp_calls.jsonl").open("a", encoding="utf-8")
    log_lock = threading.Lock()
    log_closed = [False]

    def log_call(entry: dict[str, Any]) -> None:
        with log_lock:
            if log_closed[0]:  # a tool call that outlived the session: its record is final
                return
            mcp_log.write(json.dumps({"at": time.time(), **entry}, ensure_ascii=False) + "\n")
            mcp_log.flush()

    gateway.search_enabled = agent.web_search
    gateway.start()
    mcp = McpServer(tools, token=secrets.token_urlsafe(24), log=log_call).start()
    exit_code, killed, continuations = None, False, 0
    cancelled: Cancelled | None = None
    unsettled = 0
    stdout_path, stderr_path = trajectory / "agent_stdout.txt", trajectory / "agent_stderr.txt"
    try:
        patch = root / "session.patch.yml"
        patch.write_text(dsh_patch(agent, home=root / "home", skills=root / "harness" / "skills", gateway=gateway,
                                   mcp=mcp), encoding="utf-8")
        env = session_env(root, runtime, gateway)
        profile = agent_profile(root, [gateway.port, mcp.port], runtime, (stdout_path, stderr_path))
        if on_start is not None:
            on_start({"dsh": dsh_version(runtime.dsh, env), "profile": profile})
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr, clock.awake():
            text: str | None = prompt
            while text is not None:
                offset = stdout_path.stat().st_size  # this session's reply starts here
                argv = confine_agent(root, [gateway.port, mcp.port], runtime, root / "agent.sb",
                                     [str(runtime.dsh), "--profile", "headless", "--patch", str(patch), text],
                                     logs=(stdout_path, stderr_path))
                process = subprocess.Popen(argv, cwd=root / "work", env=env, stdin=subprocess.DEVNULL,
                                           stdout=stdout, stderr=stderr, start_new_session=True)
                exit_code = None
                try:
                    while exit_code is None:
                        if cancel is not None and cancel.is_set():
                            raise Cancelled("the session was cancelled")
                        if clock.now() > deadline + 30:  # awake time, like the gateway's and the tools'
                            killed = True
                            break
                        try:
                            exit_code = process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    _stop(process, root)
                    exit_code = process.returncode if exit_code is None else exit_code
                text = None
                if follow_up is not None and not killed and exit_code == 0 and gateway.answered:
                    stdout.flush()
                    reply = stdout_path.read_bytes()[offset:].decode("utf-8", "replace")
                    text = follow_up(continuations + 1, reply[-3000:])
                if text is not None:
                    continuations += 1
                    stdout.write(f"\n\n---- 续跑 {continuations} ----\n\n".encode())
                    stdout.flush()
    except Cancelled as error:
        cancelled = error
    finally:
        ended = clock.now()
        if on_close is not None:
            try:
                on_close()
            except Exception:  # sealing goes on whatever the tools say
                traceback.print_exc()
        unsettled += mcp.stop()  # no new tool call; the running ones end (their judging was just cancelled)
        unsettled += gateway.close()  # no new model call; those still waiting on the provider are cut and recorded
        with log_lock:
            log_closed[0] = True
            mcp_log.close()
        try:
            stored = store(root, trajectory, runtime.node_root / "bin" / "node", programs=programs)
        except Exception as error:  # a broken trajectory must not hide the session's own outcome
            stored = {"files": {}, "summary": {"error": f"{type(error).__name__}: {error}"}}
    timed_out = killed or (gateway.refused > 0 and ended >= deadline)
    # the agent ended on its own, abnormally, and never reached the gateway: no provider was involved
    crashed = (cancelled is None and not killed and exit_code not in (None, 0) and gateway.calls == 0
               and gateway.refused == 0)
    status = ("interrupted" if cancelled is not None else "error" if crashed
              else "infra_failed" if gateway.answered == 0 else "timeout" if timed_out else "finished")
    final_text = stdout_path.read_text(encoding="utf-8", errors="replace")[-8000:] if stdout_path.exists() else ""
    session = Session(status=status, exit_code=exit_code, killed=killed, seconds=round(time.time() - started, 1),
                      tokens=gateway.tokens, metered_tokens=gateway.metered, llm_calls=gateway.calls,
                      answered_calls=gateway.answered,
                      failed_calls=gateway.failed, refused_calls=gateway.refused, final_text=final_text,
                      trajectory={"dir": str(trajectory), "files": stored["files"]}, activity=stored["summary"],
                      upstream_error=gateway.last_failure, continuations=continuations,
                      asleep_seconds=round(clock.asleep_since(started, awake_started), 1),
                      # a session that ended while its calls kept failing (DSH gives up after a few minutes of
                      # errors) could not use the rest of its time either
                      stalled_seconds=round(gateway.stalled_seconds(max(ended, deadline) if gateway.failing
                                                                    else ended), 1),
                      unsettled=unsettled,
                      degenerate_aborts=gateway.degenerate_aborts)
    if cancelled is not None:
        cancelled.session = session
        raise cancelled
    if crashed:
        raise AgentCrashed(_crash_message(exit_code, session.seconds, stderr_path), session)
    return session


__all__ = ["AgentCrashed", "AgentSpec", "Cancelled", "Session", "dsh_patch", "dsh_version", "make_gateway",
           "run_agent", "session_env"]
