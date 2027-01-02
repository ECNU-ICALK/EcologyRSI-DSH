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
search runs through the host gateway (hybrid DeepSeek + free multi-source by
default) and can be disabled via ``ECOGYM_DISABLE_WEB_SEARCH=1``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..harness import AgentOptions
from ..kernel import clock
from ..kernel.secrets import has_secret, resolve_secret
from . import providers
from .gateway import PREFIX, ROUTE_PREFIX, Gateway, GatewayTimeouts
from .mcp import McpServer, Tool
from .sandbox import Runtime, agent_profile, confine_agent, thread_limits
from .search import DISABLE_WEB_SEARCH_ENV, SEARCH_MODE_ENV, resolve_search_mode, web_search_disabled
from .trajectory import store

ROUTE_KEY = "ECOGYM_ROUTE_API_KEY"  # the session's token for a provider route (never a real key)
# bytes of each of the agent's output streams kept in the trajectory (the first and the last half). The agent writes
# them through descriptors the host opened, and may make them as large as it likes; the host hashes, reads and keeps
# them afterwards
OUTPUT_LIMIT = 8 << 20
TAIL_BYTES = 64 << 10  # bytes read back from the end of the agent's stdout for its last reply
STDERR_TAIL_LIMIT = 1024  # bounded scrubbed stderr tail captured onto Session on crash/error/timeout
MAX_MALFORMED_RESPONSE_RECOVERIES = 2  # bounded in-place continuations for transient dsh MALFORMED_RESPONSE
MALFORMED_RESPONSE_MIN_SECONDS_LEFT = 60.0  # minimum remaining awake seconds required to recover from malformed JSON


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """The DSH options of one session (a harness's [agent] table, optionally with a pinned model)."""

    model: str  # <provider>/<model> of the DSH settings, or a DeepSeek model id (ecogym.episodes.providers)
    reasoning_effort: str = "high"
    web_search: bool = True
    subagent_depth: int = 1
    parallel_tool_calls: int = 10

    @classmethod
    def of(
        cls,
        options: AgentOptions,
        model: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AgentSpec:
        effort = reasoning_effort if reasoning_effort is not None else options.reasoning_effort
        web_search = False if web_search_disabled() else options.web_search
        return cls(model or options.model, effort, web_search, options.subagent_depth,
                   options.parallel_tool_calls)


@dataclass(slots=True)
class Session:
    # finished | timeout | infra_failed (no model call was answered; episodes add a stall rule) | interrupted
    # (``Cancelled``) | error (not one call reached the gateway: ``AgentCrashed``)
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
    # awake seconds calls spent waiting behind the local upstream concurrency limiter (Gateway.queued_seconds)
    queued_seconds: float = 0.0
    # awake seconds lost to provider failures, cut-off waits, and local limiter queueing (Gateway.lost_seconds)
    lost_seconds: float = 0.0
    # bounded awake seconds added to the deadline to compensate for recovered provider stalls and limiter queueing
    extended_seconds: float = 0.0
    # split of extended_seconds: hard transport/5xx/queue compensation vs tightly-capped TTFB/stream-pause compensation
    hard_stall_compensated_seconds: float = 0.0
    slow_wait_compensated_seconds: float = 0.0
    ttfb_excess_seconds: float = 0.0  # pre-first-byte excess (> SLOW_TTFB_THRESHOLD_SECONDS) across answered calls
    stream_pause_seconds: float = 0.0  # intra-stream silent pauses (> STREAM_PAUSE_THRESHOLD_SECONDS) across SSE calls
    throttle_excess_seconds: float = 0.0  # active SSE throttle delay when call_tps < 0.75 * ref_tps
    throttle_compensated_seconds: float = 0.0  # bounded deadline extension from sibling throttle channel
    baseline_stream_tps: float | None = None  # run-lifetime calibrated nominal tok/s for (pool_key, model)
    throttle_cap_saturated: bool = False  # True when throttle compensation reached >= 90% of cap
    # tool and model calls still running when the session was sealed: they record nothing more, so its numbers
    # may miss what they did (0 normally; see run_agent)
    unsettled: int = 0
    degenerate_aborts: int = 0  # SSE streams or tool-call loops terminated due to degenerate model repetition
    sse_degenerate_aborts: int = 0  # provider SSE token-repetition aborts only (disjoint from tool-loop aborts)
    main_sse_degenerate_aborts: int = 0  # SSE repetition aborts on main/default conversation thread
    sse_degenerate_retries: int = 0  # bounded turn-level SSE recovery hints injected on retry
    sse_degenerate_graceful_stops: int = 0  # consecutive SSE repetition hits ended via finish_reason="length"
    last_chat_was_sse_degenerate: bool = False  # True iff latest main/default chat call hit SSE repetition loop
    token_budget_refused: bool = False  # True when gateway refused calls due to session token budget exhaustion
    tool_loop_aborted: bool = False  # True when cross-turn repetitive/no-op tool-call breaker tripped
    tool_loop_reason: str = ""  # Exact rule/cause reported by gateway tool-loop breaker when tripped
    mcp_tools_missing: bool = False  # True when turn-1 gateway preflight saw zero required mcp__ecogym__* tools
    termination_reason: str = ""  # finished|wall_timeout|token_budget_exhausted|tool_loop_aborted|mcp_tools_missing|...
    budget_hints_emitted: int = 0  # budget-pacing tool hints injected by gateway
    zero_eval_checkpoints_emitted: int = 0  # mid-episode zero-eval checkpoint hints injected by gateway
    token_budget_hints_emitted: int = 0  # metered token-budget warning hints injected by gateway
    pacing_hints_emitted: int = 0  # early LLM-wait pacing hints injected by gateway
    noop_hints_emitted: int = 0  # repetitive/no-op loop warning hints injected by gateway
    noop_hard_errors_emitted: int = 0  # Turn-2 synthetic hard tool-refusal errors injected by gateway
    slow_call_count: int = 0  # upstream LLM HTTP calls exceeding slow-call or TTFB thresholds
    excess_slow_wait_seconds: float = 0.0  # excess LLM HTTP wait seconds above baseline across slow calls
    llm_wait_seconds: float = 0.0  # total active upstream LLM HTTP wait seconds
    active_stream_seconds: float = 0.0  # qualifying active SSE streaming seconds (excluding TTFB & pauses)
    qualifying_output_tokens: int = 0  # completion tokens from qualifying streaming calls
    quota_exhausted: bool = False  # True once upstream billing/quota 429/402 was observed on this gateway
    quota_exhausted_error: str = ""  # diagnostic detail of permanent billing/quota exhaustion when observed
    stderr_tail: str = ""  # bounded scrubbed tail of agent stderr on crash/error/non-zero exit
    malformed_response_recoveries: int = 0  # bounded in-place continuations launched after dsh MALFORMED_RESPONSE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SESSION_TELEMETRY_KEYS: tuple[str, ...] = (
    "status",
    "termination_reason",
    "seconds",
    "tokens",
    "metered_tokens",
    "llm_calls",
    "answered_calls",
    "failed_calls",
    "refused_calls",
    "trajectory",
    "activity",
    "upstream_error",
    "continuations",
    "stalled_seconds",
    "queued_seconds",
    "lost_seconds",
    "extended_seconds",
    "hard_stall_compensated_seconds",
    "slow_wait_compensated_seconds",
    "ttfb_excess_seconds",
    "stream_pause_seconds",
    "throttle_excess_seconds",
    "throttle_compensated_seconds",
    "baseline_stream_tps",
    "throttle_cap_saturated",
    "degenerate_aborts",
    "sse_degenerate_aborts",
    "main_sse_degenerate_aborts",
    "sse_degenerate_retries",
    "sse_degenerate_graceful_stops",
    "last_chat_was_sse_degenerate",
    "token_budget_refused",
    "tool_loop_aborted",
    "tool_loop_reason",
    "mcp_tools_missing",
    "budget_hints_emitted",
    "zero_eval_checkpoints_emitted",
    "token_budget_hints_emitted",
    "pacing_hints_emitted",
    "noop_hints_emitted",
    "noop_hard_errors_emitted",
    "slow_call_count",
    "excess_slow_wait_seconds",
    "llm_wait_seconds",
    "active_stream_seconds",
    "qualifying_output_tokens",
)

_SESSION_TELEMETRY_DEFAULTS: dict[str, Any] = {
    "status": "",
    "termination_reason": "",
    "seconds": 0.0,
    "tokens": 0,
    "metered_tokens": 0,
    "llm_calls": 0,
    "answered_calls": 0,
    "failed_calls": 0,
    "refused_calls": 0,
    "trajectory": {},
    "activity": {},
    "upstream_error": "",
    "continuations": 0,
    "stalled_seconds": 0.0,
    "queued_seconds": 0.0,
    "lost_seconds": 0.0,
    "extended_seconds": 0.0,
    "hard_stall_compensated_seconds": 0.0,
    "slow_wait_compensated_seconds": 0.0,
    "ttfb_excess_seconds": 0.0,
    "stream_pause_seconds": 0.0,
    "throttle_excess_seconds": 0.0,
    "throttle_compensated_seconds": 0.0,
    "baseline_stream_tps": None,
    "throttle_cap_saturated": False,
    "degenerate_aborts": 0,
    "sse_degenerate_aborts": 0,
    "main_sse_degenerate_aborts": 0,
    "sse_degenerate_retries": 0,
    "sse_degenerate_graceful_stops": 0,
    "last_chat_was_sse_degenerate": False,
    "token_budget_refused": False,
    "tool_loop_aborted": False,
    "tool_loop_reason": "",
    "mcp_tools_missing": False,
    "budget_hints_emitted": 0,
    "zero_eval_checkpoints_emitted": 0,
    "token_budget_hints_emitted": 0,
    "pacing_hints_emitted": 0,
    "noop_hints_emitted": 0,
    "noop_hard_errors_emitted": 0,
    "slow_call_count": 0,
    "excess_slow_wait_seconds": 0.0,
    "llm_wait_seconds": 0.0,
    "active_stream_seconds": 0.0,
    "qualifying_output_tokens": 0,
}


def session_telemetry_dict(session: Session | Mapping[str, Any] | Any) -> dict[str, Any]:
    """Losslessly export canonical ``SESSION_TELEMETRY_KEYS`` from a ``Session`` or mapping/namespace."""

    if isinstance(session, Session):
        raw = session.to_dict()
        return {key: raw[key] for key in SESSION_TELEMETRY_KEYS}
    if isinstance(session, Mapping):
        out: dict[str, Any] = {}
        for key in SESSION_TELEMETRY_KEYS:
            if key in session:
                out[key] = session[key]
            else:
                default = _SESSION_TELEMETRY_DEFAULTS[key]
                out[key] = dict(default) if isinstance(default, dict) else default
        return out
    out = {}
    for key in SESSION_TELEMETRY_KEYS:
        if hasattr(session, key):
            out[key] = getattr(session, key)
        else:
            default = _SESSION_TELEMETRY_DEFAULTS[key]
            out[key] = dict(default) if isinstance(default, dict) else default
    return out


def make_gateway(trajectory: Path, *, tokens: int, deadline: float, model: str,
                 stall_compensation_cap: float = 0.0, grace_seconds: float = 0.0,
                 timeouts: GatewayTimeouts | None = None,
                 service_gate: Any | None = None) -> Gateway:
    """The session's gateway for ``model`` (``<provider>/<model>`` or a DeepSeek id); fails if it cannot run.

    The DeepSeek route also serves web search, so it is kept, when a key exists, for other providers too; the
    gateway then forwards only chat completions on the session's own route and web search (``Gateway.chat``).
    """

    route, _ = providers.resolve(model)
    try:
        model_ref = providers.canonical(model)
    except ValueError:
        model_ref = model
    extra = {}
    if route.provider != providers.DEEPSEEK:
        extra[route.provider] = (route.base_url, resolve_secret(route.key_env), route.headers)
    search_mode = resolve_search_mode()
    search_disabled = search_mode == "off"
    needs_deepseek = route.provider == providers.DEEPSEEK or (
        search_mode in ("hybrid", "deepseek") and has_secret(providers.DEEPSEEK_KEY)
    )
    chat = PREFIX if route.provider == providers.DEEPSEEK else ROUTE_PREFIX + route.provider
    to = timeouts or GatewayTimeouts()
    gateway = Gateway(key=resolve_secret(providers.DEEPSEEK_KEY) if needs_deepseek else None,
                      token=secrets.token_urlsafe(24), log_path=trajectory / "llm_calls.jsonl", token_budget=tokens,
                      deadline=deadline, proxy=os.environ.get("ECOGYM_UPSTREAM_PROXY") or None, routes=extra, chat=chat,
                      connect_timeout=to.connect_timeout, upstream_timeout=to.upstream_timeout,
                      stream_timeout=to.stream_timeout, call_timeout=to.call_timeout,
                      stream_call_timeout=to.stream_call_timeout,
                      stall_compensation_cap=stall_compensation_cap, grace_seconds=grace_seconds,
                      service_gate=service_gate, model_ref=model_ref,
                      search_mode=search_mode)
    if search_disabled:
        gateway.search_enabled = False
    return gateway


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


def dsh_patch(agent: AgentSpec, *, home: Path, skills: Path, gateway: Gateway, mcp: McpServer,
              tool_call_timeout_ms: int = 2_400_000, search_timeout_ms: int = 180_000) -> str:
    thinking = "disabled" if agent.reasoning_effort == "off" else "enabled"
    # Web search runs through the host gateway (hybrid DeepSeek + free multi-source by default)
    # and can be disabled via ECOGYM_DISABLE_WEB_SEARCH or ECOGYM_SEARCH_MODE=off.
    has_search = bool(getattr(gateway, "has_search", gateway.has_deepseek))
    search = agent.web_search and has_search and not web_search_disabled()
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
    searchTimeoutMs: {max(30_000, int(search_timeout_ms))}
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
        toolCallTimeoutMs: {max(600_000, int(tool_call_timeout_ms))}
"""
    return rows


_DSH_VERSION_LOCK = threading.Lock()
_DSH_VERSION_CACHE: dict[tuple[str, int, int], str] = {}


def dsh_version(dsh: Path, env: dict[str, str]) -> str:
    cache_key: tuple[str, int, int] | None = None
    try:
        st = dsh.stat()
        cache_key = (str(dsh), st.st_mtime_ns, st.st_size)
        with _DSH_VERSION_LOCK:
            cached = _DSH_VERSION_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except OSError:
        pass
    try:
        done = subprocess.run([str(dsh), "--version"], capture_output=True, text=True, timeout=60, env=env)
        version = done.stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if cache_key is not None and version != "unknown":
        with _DSH_VERSION_LOCK:
            _DSH_VERSION_CACHE[cache_key] = version
    return version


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
    if not pids:
        return
    # Wait briefly for graceful exit, then SIGKILL any stragglers that ignored SIGTERM.
    end = time.monotonic() + 1.5
    alive = list(pids)
    while alive and time.monotonic() < end:
        still = []
        for pid in alive:
            try:
                os.kill(pid, 0)
                still.append(pid)
            except OSError:
                continue
        alive = still
        if alive:
            time.sleep(0.1)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            continue


def _stop(process: subprocess.Popen[bytes], root: Path) -> None:
    pid = process.pid
    leader_alive = process.poll() is None
    pgrp_exists = True
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pgrp_exists = False
    if leader_alive:
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=15)
    elif pgrp_exists:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError):
                pgrp_exists = False
                break
            time.sleep(0.05)
    if pgrp_exists:
        if leader_alive and process.poll() is not None:
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                try:
                    os.killpg(pid, 0)
                except (ProcessLookupError, PermissionError):
                    pgrp_exists = False
                    break
                time.sleep(0.05)
        if pgrp_exists:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
    if process.poll() is None:
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=15)
    _kill_stragglers(root)  # agent jobs in other process groups


_SHIM_TIMEOUT = """import os, signal, subprocess, sys

def _parse_duration(raw: str) -> float:
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
    if raw and raw[-1].lower() in mult:
        return float(raw[:-1]) * mult[raw[-1].lower()]
    return float(raw)

def _parse_signal(raw: str) -> int:
    name = raw.upper()
    if name.isdigit():
        return int(name)
    if not name.startswith("SIG"):
        name = "SIG" + name
    return int(getattr(signal, name, signal.SIGTERM))

args = sys.argv[1:]
sig = signal.SIGTERM
kill_after = None
preserve = False
idx = 0
while idx < len(args):
    item = args[idx]
    if item == "--":
        idx += 1
        break
    if item in ("-s", "--signal") and idx + 1 < len(args):
        sig = _parse_signal(args[idx + 1])
        idx += 2
    elif item.startswith("--signal="):
        sig = _parse_signal(item.split("=", 1)[1])
        idx += 1
    elif item in ("-k", "--kill-after") and idx + 1 < len(args):
        kill_after = _parse_duration(args[idx + 1])
        idx += 2
    elif item.startswith("--kill-after="):
        kill_after = _parse_duration(item.split("=", 1)[1])
        idx += 1
    elif item in ("--preserve-status", "--foreground", "-v", "--verbose"):
        preserve = preserve or item == "--preserve-status"
        idx += 1
    elif item.startswith("-"):
        idx += 1
    else:
        break
if idx + 1 >= len(args):
    sys.stderr.write("timeout: missing duration or command\\n")
    sys.exit(125)
try:
    duration = _parse_duration(args[idx])
except ValueError:
    sys.stderr.write(f"timeout: invalid time interval '{args[idx]}'\\n")
    sys.exit(125)
cmd = args[idx + 1 :]
try:
    proc = subprocess.Popen(cmd, start_new_session=True)
except FileNotFoundError:
    sys.stderr.write(f"timeout: failed to run command '{cmd[0]}': No such file or directory\\n")
    sys.exit(127)
except PermissionError:
    sys.stderr.write(f"timeout: failed to run command '{cmd[0]}': Permission denied\\n")
    sys.exit(126)

def _forward_signal(signum, _frame):
    try:
        os.killpg(proc.pid, signum)
    except OSError:
        pass
    sys.exit(128 + signum)

signal.signal(signal.SIGTERM, _forward_signal)
signal.signal(signal.SIGINT, _forward_signal)
try:
    rc = proc.wait(timeout=duration if duration > 0 else None)
    sys.exit(rc if rc >= 0 else 128 - rc)
except subprocess.TimeoutExpired:
    try:
        os.killpg(proc.pid, sig)
    except OSError:
        pass
    grace = kill_after if kill_after is not None else 5.0
    try:
        rc = proc.wait(timeout=max(0.1, grace))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        rc = proc.wait()
    if preserve:
        sys.exit(rc if rc >= 0 else 128 - rc)
    sys.exit(124)
"""

_SHIM_MD5SUM = """import hashlib, sys

def _digest(stream) -> str:
    h = hashlib.md5()
    for chunk in iter(lambda: stream.read(1 << 16), b""):
        h.update(chunk)
    return h.hexdigest()

args = [a for a in sys.argv[1:] if a != "--"]
check = False
files = []
for a in args:
    if a in ("-c", "--check"):
        check = True
    elif a in ("-b", "--binary", "-t", "--text", "--quiet", "--status"):
        continue
    else:
        files.append(a)
if check:
    rc = 0
    for manifest in files or ["-"]:
        lines = sys.stdin if manifest == "-" else open(manifest, encoding="utf-8", errors="replace")
        for line in lines:
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            expected, name = parts[0], parts[1].lstrip("*")
            try:
                with open(name, "rb") as fh:
                    ok = _digest(fh) == expected.lower()
            except OSError:
                ok = False
            print(f"{name}: {'OK' if ok else 'FAILED'}")
            if not ok:
                rc = 1
    sys.exit(rc)
if not files:
    print(f"{_digest(sys.stdin.buffer)}  -")
    sys.exit(0)
rc = 0
for name in files:
    if name == "-":
        print(f"{_digest(sys.stdin.buffer)}  -")
        continue
    try:
        with open(name, "rb") as fh:
            print(f"{_digest(fh)}  {name}")
    except OSError as err:
        sys.stderr.write(f"md5sum: {name}: {err.strerror}\\n")
        rc = 1
sys.exit(rc)
"""

_SHIM_NPROC = """import os
print(os.cpu_count() or 1)
"""

_SHIMS = {"timeout": _SHIM_TIMEOUT, "md5sum": _SHIM_MD5SUM, "nproc": _SHIM_NPROC}


def install_shims(root: Path, runtime: Runtime, system_path: str) -> Path | None:
    """Install tiny POSIX shims under ``root/shims`` for commands absent from ``system_path`` (e.g. ``nproc`` on
    macOS, and ``timeout``/``md5sum`` on older macOS). Native binaries always win because ``shims`` is appended at
    the end of ``PATH``."""

    missing = [name for name in _SHIMS if shutil.which(name, path=system_path) is None]
    if not missing:
        return None
    shims_dir = root / "shims"
    shims_dir.mkdir(parents=True, exist_ok=True)
    py_quoted = shlex.quote(str(runtime.python))
    for name in missing:
        script = shims_dir / f"_{name}.py"
        script.write_text(_SHIMS[name], encoding="utf-8")
        target = shims_dir / name
        # Use #!/bin/sh wrapper so spaces in runtime.python or root never break kernel shebang parsing.
        target.write_text(f"#!/bin/sh\nexec {py_quoted} {shlex.quote(str(script))} \"$@\"\n", encoding="utf-8")
        target.chmod(0o755)
    return shims_dir


def session_env(root: Path, runtime: Runtime, gateway: Gateway, *,
                model_context: Any | None = None) -> dict[str, str]:
    assert runtime.dsh is not None
    parts = [str(runtime.dsh.parent), str(runtime.python.parent), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    shims = root / "shims"
    if shims.is_dir():
        parts.append(str(shims))
    env = {"PATH": os.pathsep.join(parts), "HOME": str(root / "home"), "DSH_HOME": str(root / "home"),
           "TMPDIR": str(root / "tmp"), "LANG": "en_US.UTF-8", "DSH_PERMISSION_MODE": "danger-full-access",
           "DEEPSEEK_API_KEY": gateway.token, ROUTE_KEY: gateway.token,
           "DEEPSEEK_BASE_URL": gateway.base_url,
           "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "PYTHONDONTWRITEBYTECODE": "1",
           **thread_limits()}
    if not web_search_disabled():
        env["DEEPSEEK_SEARCH_BASE_URL"] = gateway.base_url + "/anthropic/v1"
    # Let episode probe/backtest scripts import ``predictor`` and ``ecotk`` from any cwd inside ``work/``
    # (Python searches cwd/script dir before PYTHONPATH, and the judge uses -P -s -B with its own clean env).
    # In Mode B, ``root/pyshims`` (hosting ``ecogym_models.py``) is prepended before ``work/submission``.
    py_paths: list[str] = []
    pyshims = root / "pyshims"
    if pyshims.is_dir():
        py_paths.append(str(pyshims))
    submission = root / "work" / "submission"
    if submission.is_dir():
        py_paths.append(str(submission))
    if py_paths:
        env["PYTHONPATH"] = os.pathsep.join(py_paths)
    if model_context is not None and getattr(model_context, "enabled", False):
        from .models import BROKER_AUTH_FILE_ENV, BROKER_URL_ENV, write_broker_auth_file

        broker_url = getattr(model_context, "broker_url", None)
        broker_token = getattr(model_context, "broker_token", None)
        if broker_url:
            env[BROKER_URL_ENV] = str(broker_url)
        if broker_token:
            # Write session-private 0600 auth file outside work/ so DSH subprocess env scrubbing
            # (which strips *KEY|PASSWORD|SECRET|TOKEN*) never breaks ecogym_models in bash.
            auth_path = write_broker_auth_file(root, url=str(broker_url or ""), token=str(broker_token))
            env[BROKER_AUTH_FILE_ENV] = str(auth_path)
    return env


class Cancelled(RuntimeError):
    """The session was cancelled from outside (the process has been stopped).

    Raised by ``run_agent``, it carries the session's record so far (``session``, status ``interrupted``): what the
    session spent before it was stopped is not lost."""

    session: Session | None = None


class AgentCrashed(RuntimeError):
    """The session ended without a single call reaching the gateway: this machine failed it, not the provider.

    Raised by ``run_agent`` after the trajectory is stored, with the session's record (``session``, status
    ``error``), however the agent ended (an error, a clean exit, the deadline): no provider was asked. Counted as
    service failures, such sessions were run again and again and waited on as an outage: under 0.5.0 on macOS
    27.2.1, evo:510569dbe1ab made 138 attempts that each ended within 1.5 s (node aborted at startup, exit -6) and
    waited out 6 outages. The message is the same for the same failure (no times, paths or addresses), so that
    callers can count repeats of one cause."""

    def __init__(self, message: str, session: Session) -> None:
        super().__init__(message)
        self.session = session


_ADDRESS = re.compile(r"0x[0-9a-fA-F]+")
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_BEARER_SECRET = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_PREFIX_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{12,}|AIza[A-Za-z0-9_-]{12,})")
_KV_SECRET = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:api[_-]?key|auth[_-]?token|access[_-]?token|secret|password|passwd)[A-Za-z0-9_.-]*)"
    r"(\s*[:=]\s*)(['\"]?)([^\s'\",;}{]{6,})\3"
)
_MALFORMED_RESPONSE_RE = re.compile(
    r"(?:^|[\s:\[\(\"'])(?:dsh\s*:\s*)?MALFORMED_RESPONSE\b",
    re.MULTILINE,
)


def _is_malformed_response_stderr(text: str) -> bool:
    """True when attempt stderr reports a transient DSH ``MALFORMED_RESPONSE`` tool-call JSON truncation."""

    return bool(text and _MALFORMED_RESPONSE_RE.search(text))


def _malformed_response_summary(
    text: str,
    *,
    root: Path | None = None,
    trajectory: Path | None = None,
    redact_tokens: Sequence[str] = (),
) -> str:
    """Extract and scrub the concise ``MALFORMED_RESPONSE`` diagnostic line from attempt stderr."""

    for line in reversed(str(text or "").splitlines()):
        if _MALFORMED_RESPONSE_RE.search(line):
            return _scrub_stderr(
                line,
                root=root,
                trajectory=trajectory,
                redact_tokens=redact_tokens,
                limit=200,
                collapse_whitespace=True,
            )
    return ""


def _malformed_response_recovery_prompt(
    *,
    recovery_index: int,
    max_recoveries: int,
    left_seconds: float,
    error_summary: str,
) -> str:
    """Concise, session- and domain-agnostic recovery prompt after a transient DSH ``MALFORMED_RESPONSE`` exit."""

    err_clause = f"（错误摘要：{error_summary}）" if error_summary else ""
    return (
        f"上一段会话因模型输出的工具调用 JSON 截断或格式异常而意外中断{err_clause}"
        f"（自动恢复 {recovery_index}/{max_recoveries}，当前约剩 {max(0.0, left_seconds) / 60.0:.1f} 分钟）。\n"
        "工作区文件、历史评估与已提交记录均完整保留，无需从头重做。\n"
        "请严格遵守以下恢复要求：\n"
        "1. 每次工具调用请保持 JSON 参数简短、合法且完整转义，避免单次输出超长文本导致截断；\n"
        "2. 先快速核对当前工作区与剩余预算，重新完成刚才中断的步骤或尽快验证、锁定最佳成果并简明收尾。"
    )


def _scrub_stderr(
    text: str,
    *,
    root: Path | None = None,
    trajectory: Path | None = None,
    redact_tokens: Sequence[str] = (),
    limit: int = STDERR_TAIL_LIMIT,
    collapse_whitespace: bool = False,
) -> str:
    """Scrub episode/host paths, UUIDs, pointer addresses, and credentials from stderr text."""

    cleaned = str(text or "")
    if not cleaned:
        return ""
    for tok in redact_tokens:
        secret = str(tok or "").strip()
        if len(secret) >= 6:
            cleaned = cleaned.replace(secret, "<redacted>")
    replacements: list[tuple[str, str]] = []
    if root is not None:
        for place in {str(root), str(root.resolve())}:
            if place:
                replacements.append((place, "<episode>"))
    if trajectory is not None:
        for place in {str(trajectory), str(trajectory.resolve())}:
            if place:
                replacements.append((place, "<trajectory>"))
    with contextlib.suppress(OSError, RuntimeError):
        home = str(Path.home())
        if home and len(home) > 1:
            replacements.append((home, "<home>"))
    # Longest path first so nested episode/trajectory paths replace before parent home paths.
    for src, dst in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        cleaned = cleaned.replace(src, dst)
    cleaned = _BEARER_SECRET.sub(r"\1<redacted>", cleaned)
    cleaned = _PREFIX_SECRET.sub("<redacted>", cleaned)
    cleaned = _KV_SECRET.sub(r"\1\2\3<redacted>\3", cleaned)
    cleaned = _UUID.sub("<id>", _ADDRESS.sub("0x…", cleaned))
    if collapse_whitespace:
        return " ".join(cleaned.split())[: max(0, int(limit))]
    lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    joined = "\n".join(lines).strip()
    if limit > 0 and len(joined) > limit:
        return joined[-limit:].lstrip()
    return joined


def _read_stderr_tail(
    stderr: Path,
    *,
    root: Path | None = None,
    trajectory: Path | None = None,
    redact_tokens: Sequence[str] = (),
    max_bytes: int = 8192,
    limit: int = STDERR_TAIL_LIMIT,
) -> str:
    """Read and scrub the bounded tail of ``stderr`` for crash diagnostics."""

    raw = _tail(stderr, start=0, limit=max_bytes)
    if not raw:
        return ""
    return _scrub_stderr(
        raw,
        root=root,
        trajectory=trajectory,
        redact_tokens=redact_tokens,
        limit=limit,
        collapse_whitespace=False,
    )


def _crash_message(exit_code: int | None, killed: bool, stderr: Path, root: Path) -> str:
    """Why a session never reached the gateway, the same text for the same cause: the exit and the start of the
    agent's stderr, without addresses, ids, secrets or the episode's own paths."""

    try:
        with stderr.open("rb") as stream:
            head = stream.read(4096).decode("utf-8", "replace")
    except OSError:
        head = ""
    head = _scrub_stderr(head, root=root, limit=300, collapse_whitespace=True)
    how = "ran until its deadline" if killed else f"exited with code {exit_code}"
    return (f"the agent {how} before its first model call, so no provider was asked"
            + (f"; its stderr began: {head}" if head else ""))


def _bound(path: Path, limit: int = OUTPUT_LIMIT) -> None:
    """Cut an output file longer than ``limit`` to its first and last ``limit // 2`` bytes around a note (read by
    seeking: a sparse file of any nominal size costs nothing to cut)."""

    try:
        size = path.stat().st_size
    except OSError:
        return
    if size <= limit:
        return
    half = limit // 2
    with path.open("rb") as stream:
        head = stream.read(half)
        stream.seek(size - half)
        tail = stream.read(half)
    note = f"\n\n---- ecogym: {size - 2 * half} bytes of this output were cut ----\n\n".encode()
    pending = path.with_name(path.name + ".tmp")
    pending.write_bytes(head + note + tail)
    pending.replace(path)


def _tail(path: Path, start: int = 0, limit: int = TAIL_BYTES) -> str:
    """The text of ``path`` from byte ``start`` on, at most its last ``limit`` bytes."""

    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(start, size - limit))
            return stream.read(limit).decode("utf-8", "replace")
    except OSError:
        return ""


def run_agent(*, root: Path, prompt: str, agent: AgentSpec, tools: list[Tool], gateway: Gateway, deadline: float,
              trajectory: Path, runtime: Runtime, on_start: Callable[[dict[str, Any]], None] | None = None,
              cancel: threading.Event | None = None,
              follow_up: Callable[[int, str], str | None] | None = None,
              on_close: Callable[[], None] | None = None, programs: Path | None = None,
              tool_call_timeout_ms: int | None = None,
              model_context: Any | None = None) -> Session:
    """Run one session to completion or the deadline; ``on_start`` gets the DSH version and sandbox profile.

    ``deadline`` is on the awake clock (``ecogym.kernel.clock.now()``), like the gateway's and the tools'.

    Setting ``cancel`` stops the agent within seconds and raises ``Cancelled`` (after the trajectory is stored).
    A session in which no call ever reached the gateway raises ``AgentCrashed``, also after the trajectory is
    stored. When the agent ends on its own, ``follow_up(n, last_reply)`` may return the prompt of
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

    gateway.search_enabled = agent.web_search and not web_search_disabled()
    if (
        tools
        and hasattr(gateway, "require_mcp_tools")
        and getattr(gateway, "_require_mcp_tools_explicit", None) is not False
    ):
        gateway.require_mcp_tools = True
    gateway.start()
    mcp = McpServer(tools, token=secrets.token_urlsafe(24), log=log_call).start()
    exit_code, killed, continuations, malformed_recoveries = None, False, 0, 0
    cancelled: Cancelled | None = None
    unsettled = 0
    stdout_path, stderr_path = trajectory / "agent_stdout.txt", trajectory / "agent_stderr.txt"
    def _effective_deadline(at: float | None = None) -> float:
        eff_fn = getattr(gateway, "effective_deadline", None)
        if callable(eff_fn):
            eff = eff_fn(at)
            if eff is not None:
                return float(eff)
        gw_dl = getattr(gateway, "deadline", None)
        return float(gw_dl) if gw_dl is not None else deadline

    try:
        patch = root / "session.patch.yml"
        gw_tool_ms = getattr(gateway, "tool_call_timeout_ms", None)
        effective_tool_ms = (
            max(600_000, int(tool_call_timeout_ms))
            if tool_call_timeout_ms is not None
            else max(600_000, int(gw_tool_ms))
            if isinstance(gw_tool_ms, (int, float)) and gw_tool_ms > 0
            else max(2_400_000, int(float(getattr(gateway, "stream_call_timeout", 1200.0) or 1200.0) * 1500))
        )
        patch.write_text(dsh_patch(agent, home=root / "home", skills=root / "harness" / "skills", gateway=gateway,
                                   mcp=mcp, tool_call_timeout_ms=effective_tool_ms), encoding="utf-8")
        install_shims(
            root, runtime,
            os.pathsep.join([str(runtime.dsh.parent), str(runtime.python.parent), "/usr/bin", "/bin", "/usr/sbin",
                             "/sbin"]),
        )
        env = (session_env(root, runtime, gateway, model_context=model_context)
               if model_context is not None else session_env(root, runtime, gateway))
        ports = [gateway.port, mcp.port]
        if model_context is not None and getattr(model_context, "enabled", False):
            broker_port = getattr(model_context, "broker_port", None)
            if isinstance(broker_port, int) and broker_port > 0 and broker_port not in ports:
                ports.append(broker_port)
        profile = agent_profile(root, ports, runtime, (stdout_path, stderr_path))
        if on_start is not None:
            on_start({"dsh": dsh_version(runtime.dsh, env), "profile": profile})
        for path in (stdout_path, stderr_path):
            path.unlink(missing_ok=True)
        # appending only: every write the agent makes lands at the end, wherever it seeks
        with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr, clock.awake():
            text: str | None = prompt
            while text is not None:
                gateway.mark_stopping(False)
                offset = stdout_path.stat().st_size  # this session's reply starts here
                stderr_offset = stderr_path.stat().st_size  # this attempt's stderr starts here
                argv = confine_agent(root, ports, runtime, root / "agent.sb",
                                     [str(runtime.dsh), "--profile", "headless", "--patch", str(patch), text],
                                     logs=(stdout_path, stderr_path))
                process = subprocess.Popen(argv, cwd=root / "work", env=env, stdin=subprocess.DEVNULL,
                                           stdout=stdout, stderr=stderr, start_new_session=True)
                exit_code = None
                try:
                    while exit_code is None:
                        if cancel is not None and cancel.is_set():
                            raise Cancelled("the session was cancelled")
                        grace = max(0.0, float(getattr(gateway, "grace_seconds", 0.0) or 0.0))
                        if clock.now() > _effective_deadline() + grace + 30:  # awake time, like gateway and tools
                            killed = True
                            break
                        try:
                            exit_code = process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    gateway.mark_stopping(True)
                    _stop(process, root)
                    exit_code = process.returncode if exit_code is None else exit_code
                text = None
                if (follow_up is not None and not killed and exit_code == 0 and gateway.answered
                        and not getattr(gateway, "deadline_refused", False)
                        and not getattr(gateway, "token_budget_refused", False)
                        and not getattr(gateway, "tool_loop_aborted", False)
                        and not getattr(gateway, "mcp_tools_missing", False)):
                    stdout.flush()
                    reply = _tail(stdout_path, offset)  # this session's reply, at most its last TAIL_BYTES
                    text = follow_up(continuations + 1, reply[-3000:])
                elif (
                    not killed
                    and exit_code is not None
                    and 0 < exit_code < 128
                    and gateway.answered
                    and not getattr(gateway, "deadline_refused", False)
                    and not getattr(gateway, "token_budget_refused", False)
                    and not getattr(gateway, "tool_loop_aborted", False)
                    and not getattr(gateway, "mcp_tools_missing", False)
                    and not getattr(gateway, "quota_exhausted", False)
                    and not getattr(gateway, "failing", False)
                    and malformed_recoveries < MAX_MALFORMED_RESPONSE_RECOVERIES
                ):
                    left_awake = _effective_deadline() - clock.now()
                    if left_awake >= MALFORMED_RESPONSE_MIN_SECONDS_LEFT:
                        stderr.flush()
                        attempt_stderr = _tail(stderr_path, stderr_offset, limit=8192)
                        if _is_malformed_response_stderr(attempt_stderr):
                            malformed_recoveries += 1
                            err_summary = _malformed_response_summary(
                                attempt_stderr,
                                root=root,
                                trajectory=trajectory,
                                redact_tokens=(gateway.token,),
                            )
                            text = _malformed_response_recovery_prompt(
                                recovery_index=malformed_recoveries,
                                max_recoveries=MAX_MALFORMED_RESPONSE_RECOVERIES,
                                left_seconds=left_awake,
                                error_summary=err_summary,
                            )
                if text is not None:
                    continuations += 1
                    reset_breakers = getattr(gateway, "reset_tool_loop_breakers", None)
                    if callable(reset_breakers):
                        reset_breakers()
                    else:
                        breaker = getattr(gateway, "_tool_loop_breaker", None)
                        reset_fn = getattr(breaker, "reset", None) if breaker is not None else None
                        if callable(reset_fn):
                            reset_fn()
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
        for path in (stdout_path, stderr_path):
            try:
                _bound(path)
            except OSError:
                traceback.print_exc()
        with contextlib.suppress(OSError):
            (root / ".ecogym_broker_auth").unlink(missing_ok=True)
        try:
            stored = store(root, trajectory, runtime.node_root / "bin" / "node", programs=programs)
        except Exception as error:  # a broken trajectory must not hide the session's own outcome
            stored = {"files": {}, "summary": {"error": f"{type(error).__name__}: {error}"}}
    final_deadline = _effective_deadline(ended)
    base_deadline = float(gateway.deadline) if getattr(gateway, "deadline", None) is not None else deadline
    comp_fn = getattr(gateway, "compensated_seconds", None)
    extended_seconds = round(float(comp_fn(ended, include_ongoing=False)), 1) if callable(comp_fn) else 0.0
    hard_comp_fn = getattr(gateway, "hard_stall_compensated_seconds", None)
    hard_stall_compensated_seconds = (
        round(float(hard_comp_fn(ended, include_ongoing=False)), 1)
        if callable(hard_comp_fn)
        else extended_seconds
    )
    slow_comp_fn = getattr(gateway, "slow_wait_compensated_seconds", None)
    slow_wait_compensated_seconds = (
        round(float(slow_comp_fn(ended, include_ongoing=False)), 1)
        if callable(slow_comp_fn)
        else 0.0
    )
    throttle_comp_fn = getattr(gateway, "throttle_compensated_seconds", None)
    throttle_compensated_seconds = (
        round(float(throttle_comp_fn(ended, include_ongoing=False)), 1)
        if callable(throttle_comp_fn)
        else 0.0
    )
    throttle_sat_fn = getattr(gateway, "throttle_cap_saturated", None)
    throttle_cap_saturated = (
        bool(throttle_sat_fn(ended, include_ongoing=False))
        if callable(throttle_sat_fn)
        else False
    )
    raw_ref_tps = getattr(gateway, "baseline_stream_tps", None)
    baseline_stream_tps = (
        round(float(raw_ref_tps), 2)
        if isinstance(raw_ref_tps, (int, float)) and not isinstance(raw_ref_tps, bool)
        else None
    )
    outage_pause_fn = getattr(gateway, "outage_pause_seconds", None)
    outage_paused = float(outage_pause_fn(ended, include_ongoing=False)) if callable(outage_pause_fn) else 0.0
    budget_refused = bool(getattr(gateway, "token_budget_refused", False))
    tool_loop_aborted = bool(getattr(gateway, "tool_loop_aborted", False))
    tool_loop_reason = str(getattr(gateway, "tool_loop_reason", "") or "")
    mcp_tools_missing = bool(getattr(gateway, "mcp_tools_missing", False))
    wall_timed_out = (
        killed
        or bool(getattr(gateway, "deadline_refused", False))
        or (gateway.refused > 0 and ended >= final_deadline)
    )
    ended_by_timeout_or_guard = wall_timed_out or budget_refused or tool_loop_aborted
    # not one call entered the gateway (``calls_started`` counts those still unrecorded when it closed), and none
    # was refused: whether the agent failed, exited cleanly or ran out its time, no provider was involved
    crashed = cancelled is None and gateway.calls_started == 0 and gateway.refused == 0
    mid_session_crashed = (
        cancelled is None
        and not crashed
        and not mcp_tools_missing
        and gateway.answered > 0
        and not ended_by_timeout_or_guard
        and exit_code is not None
        and exit_code != 0
    )
    # Extrapolate an unfinished failure run to ``base_deadline`` only when the session aborted/failed
    # before deadline (never when DSH exited cleanly with code 0 after answered calls).
    clean_finish_with_replies = (
        cancelled is None
        and not crashed
        and not mid_session_crashed
        and not ended_by_timeout_or_guard
        and not mcp_tools_missing
        and gateway.answered > 0
        and exit_code == 0
    )
    stalled_until = max(ended, base_deadline) if (gateway.failing and not clean_finish_with_replies) else ended
    stalled_seconds = round(gateway.stalled_seconds(stalled_until), 1)
    queued_fn = getattr(gateway, "queued_seconds", None)
    queued_seconds = round(float(queued_fn(ended)), 1) if callable(queued_fn) else 0.0
    lost_fn = getattr(gateway, "lost_seconds", None)
    lost_seconds = round(float(lost_fn(stalled_until)), 1) if callable(lost_fn) else stalled_seconds
    status = (
        "interrupted" if cancelled is not None
        else "error" if crashed
        else "infra_failed" if (mcp_tools_missing or gateway.answered == 0)
        else "tool_loop_aborted" if tool_loop_aborted
        else "timeout" if (wall_timed_out or budget_refused)
        else "crashed" if mid_session_crashed
        else "finished"
    )
    termination_reason = (
        "interrupted" if cancelled is not None
        else "agent_crashed" if crashed
        else "mcp_tools_missing" if mcp_tools_missing
        else "no_model_reply" if gateway.answered == 0
        else "tool_loop_aborted" if tool_loop_aborted
        else "token_budget_exhausted" if budget_refused
        else "wall_timeout" if wall_timed_out
        else "crashed" if mid_session_crashed
        else "finished"
    )
    final_text = _tail(stdout_path)[-8000:]
    capture_stderr = bool(
        mid_session_crashed
        or crashed
        or (status in ("crashed", "error", "timeout", "infra_failed") and exit_code not in (0, None))
        or (status != "interrupted" and exit_code not in (0, None))
    )
    stderr_tail = (
        _read_stderr_tail(
            stderr_path,
            root=root,
            trajectory=trajectory,
            redact_tokens=(gateway.token,),
        )
        if capture_stderr
        else ""
    )
    session = Session(status=status, exit_code=exit_code, killed=killed, seconds=round(time.time() - started, 1),
                      tokens=gateway.tokens, metered_tokens=gateway.metered, llm_calls=gateway.calls,
                      answered_calls=gateway.answered,
                      failed_calls=gateway.failed, refused_calls=gateway.refused, final_text=final_text,
                      trajectory={"dir": str(trajectory), "files": stored["files"]}, activity=stored["summary"],
                      upstream_error=gateway.last_failure or str(getattr(gateway, "quota_exhausted_error", "") or ""),
                      continuations=continuations,
                      asleep_seconds=round(clock.asleep_since(started, awake_started) + outage_paused, 1),
                      # a session that ended while its calls kept failing (DSH gives up after a few minutes of
                      # errors) could not use the rest of its time either
                      stalled_seconds=stalled_seconds,
                      queued_seconds=queued_seconds,
                      lost_seconds=lost_seconds,
                      extended_seconds=extended_seconds,
                      hard_stall_compensated_seconds=hard_stall_compensated_seconds,
                      slow_wait_compensated_seconds=slow_wait_compensated_seconds,
                      ttfb_excess_seconds=round(float(getattr(gateway, "ttfb_excess_seconds", 0.0) or 0.0), 1),
                      stream_pause_seconds=round(float(getattr(gateway, "stream_pause_seconds", 0.0) or 0.0), 1),
                      throttle_excess_seconds=round(float(getattr(gateway, "throttle_excess_seconds", 0.0) or 0.0), 1),
                      throttle_compensated_seconds=throttle_compensated_seconds,
                      baseline_stream_tps=baseline_stream_tps,
                      throttle_cap_saturated=throttle_cap_saturated,
                      unsettled=unsettled,
                      degenerate_aborts=gateway.degenerate_aborts,
                      sse_degenerate_aborts=int(getattr(gateway, "sse_degenerate_aborts", 0) or 0),
                      main_sse_degenerate_aborts=int(getattr(gateway, "main_sse_degenerate_aborts", 0) or 0),
                      sse_degenerate_retries=int(getattr(gateway, "sse_degenerate_retries", 0) or 0),
                      sse_degenerate_graceful_stops=int(getattr(gateway, "sse_degenerate_graceful_stops", 0) or 0),
                      last_chat_was_sse_degenerate=bool(getattr(gateway, "last_chat_was_sse_degenerate", False)),
                      token_budget_refused=budget_refused,
                      tool_loop_aborted=tool_loop_aborted,
                      tool_loop_reason=tool_loop_reason,
                      mcp_tools_missing=mcp_tools_missing,
                      termination_reason=termination_reason,
                      budget_hints_emitted=int(getattr(gateway, "budget_hints_emitted", 0) or 0),
                      zero_eval_checkpoints_emitted=int(getattr(gateway, "zero_eval_checkpoints_emitted", 0) or 0),
                      token_budget_hints_emitted=int(getattr(gateway, "token_budget_hints_emitted", 0) or 0),
                      pacing_hints_emitted=int(getattr(gateway, "pacing_hints_emitted", 0) or 0),
                      noop_hints_emitted=int(getattr(gateway, "noop_hints_emitted", 0) or 0),
                      noop_hard_errors_emitted=int(getattr(gateway, "noop_hard_errors_emitted", 0) or 0),
                      slow_call_count=int(getattr(gateway, "slow_call_count", 0) or 0),
                      excess_slow_wait_seconds=round(
                          float(getattr(gateway, "excess_slow_wait_seconds", 0.0) or 0.0), 1
                      ),
                      llm_wait_seconds=round(float(getattr(gateway, "llm_wait_seconds", 0.0) or 0.0), 1),
                      active_stream_seconds=round(
                          float(getattr(gateway, "active_stream_seconds", 0.0) or 0.0), 1
                      ),
                      qualifying_output_tokens=int(getattr(gateway, "qualifying_output_tokens", 0) or 0),
                      quota_exhausted=bool(getattr(gateway, "quota_exhausted", False)),
                      quota_exhausted_error=str(getattr(gateway, "quota_exhausted_error", "") or ""),
                      stderr_tail=stderr_tail,
                      malformed_response_recoveries=malformed_recoveries)
    if cancelled is not None:
        cancelled.session = session
        raise cancelled
    if crashed:
        raise AgentCrashed(_crash_message(exit_code, killed, stderr_path, root), session)
    return session


__all__ = ["DISABLE_WEB_SEARCH_ENV", "MALFORMED_RESPONSE_MIN_SECONDS_LEFT", "MAX_MALFORMED_RESPONSE_RECOVERIES",
           "SEARCH_MODE_ENV", "SESSION_TELEMETRY_KEYS", "STDERR_TAIL_LIMIT",
           "AgentCrashed", "AgentSpec",
           "Cancelled", "Session", "_is_malformed_response_stderr", "_read_stderr_tail", "_scrub_stderr",
           "dsh_patch", "dsh_version", "install_shims", "make_gateway",
           "resolve_search_mode", "run_agent", "session_env", "session_telemetry_dict", "web_search_disabled"]
