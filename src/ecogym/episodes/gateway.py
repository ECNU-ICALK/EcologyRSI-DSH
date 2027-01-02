"""Loopback LLM gateway: the agent never holds a real API key.

DSH inside the sandbox talks to ``http://127.0.0.1:<port>/deepseek/...`` (the
DeepSeek API) or ``.../route/<provider>/...`` (another provider route, see
``ecogym.episodes.providers``) with a per-session token; the gateway checks
it, swaps in that route's real key (and adds the route's own headers) and
forwards to the route's upstream, streaming responses back unchanged. It also

* meters tokens from each response's usage and refuses calls once the
  session's token budget or deadline is spent. The budget counts
  cost-weighted tokens: prompt tokens served from the provider's cache count
  ``CACHE_WEIGHT`` each (DeepSeek bills them at about a tenth), so a long
  session that re-reads its own history is not cut off long before its time;
* counts answered and failed upstream calls, so a session that never got a
  model reply is told apart from one whose method failed, and measures how
  long failed calls held the session up (``stalled_seconds``). A stream the
  provider cuts after its headers ends the client's connection at once, so
  the agent's client retries instead of waiting for the rest;
* appends every call to a JSON lines file outside the sandbox: the request
  body and, for chat completions, the assembled reply (content, reasoning,
  tool calls, finish reason). That is the exact model-level trajectory, ready
  to be turned into training data. Other responses (web search) are stored as
  raw text, truncated.

``close`` ends a session's calls before its record is sealed: no new call is
taken, calls still waiting on the provider are cut off and recorded, and only
then does the session read the counters and archive the log (a call answered
after that would be counted nowhere and would write a log beside the archive;
2026-11: 44 such calls in 31 trajectories, each a stream that had stalled).

Keys never appear in the log: only bodies are recorded, never headers.
"""

from __future__ import annotations

import collections
import contextlib
import email.utils
import hashlib
import http.client
import json
import math
import os
import posixpath
import random
import re
import select
import selectors
import socket
import ssl
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..kernel import clock
from .providers import is_quota_exhausted_error
from .search import execute_hybrid_search

PREFIX = "/deepseek"
ROUTE_PREFIX = "/route/"
SEARCH_PATH = "/anthropic/v1/"  # DeepSeek's web search, under PREFIX (DSH's web-search-deepseek)
MCP_TOOL_PREFIX = "mcp__ecogym__"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding",
       "upgrade", "content-length", "content-encoding", "host", "authorization", "x-api-key", "accept-encoding"}
REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")  # stored as reasoning_content
CAPTURE_LIMIT = 16_000_000  # bytes of one response kept for assembly
_ERROR_BODY_PEEK_BYTES = 65_536  # bounded body peek on HTTP 402/429 to distinguish billing/quota from rate limits
RAW_LOG_LIMIT = 200_000  # characters of a response that cannot be assembled
MAX_REQUEST_BYTES = 64_000_000  # bytes of one incoming request body accepted from a session
CACHE_WEIGHT = 0.1  # budget weight of a prompt token served from the provider's cache
DRAIN_SECONDS = 10.0  # how long ``close`` waits for cut-off calls to finish and be recorded
# TCP connect, proxy tunnel and TLS handshake. A healthy handshake takes a second or two; in evo:27d3aaf8aee2 98 of
# 2,130 calls (2026-11-24/25) hung in the handshake until the 75 s limit below, 7,352 s spent waiting on nothing
CONNECT_TIMEOUT = 30.0
UPSTREAM_TIMEOUT = 180.0  # response headers, and the first byte (TTFB) from the provider, once connected
STREAM_TIMEOUT = 180.0  # idle silence between chunks once the upstream response has started (< LOCAL_QUEUE_MAX_WAIT)
# hard wall-time cap for non-streaming calls or before active SSE token flow begins;
# active SSE streams with healthy byte throughput may run up to ``STREAM_CALL_TIMEOUT``
CALL_TIMEOUT = 300.0
STREAM_CALL_TIMEOUT = 1200.0
MIN_STREAM_BYTES_PER_SEC = 16.0
MIN_TRICKLE_SEMANTIC_EVENTS = 6  # semantic delta frames in trickle window proving live slow token flow
MIN_TRICKLE_SEMANTIC_CHARS = 16  # semantic payload chars in trickle window proving live slow token flow
SLOW_CALL_THRESHOLD_SECONDS = 90.0  # answered non-search LLM HTTP call wait classified as slow
SLOW_TTFB_THRESHOLD_SECONDS = 60.0  # first-byte wait classified as slow even if body finishes quickly
SLOW_CALL_BASELINE_SECONDS = 60.0  # normal reasoning call baseline subtracted for excess slow-wait accounting
STREAM_PAUSE_THRESHOLD_SECONDS = 30.0  # silent gap between consecutive SSE chunks compensated as intra-stream pause
SLOW_WAIT_COMPENSATION_WEIGHT = 0.75  # bounded share of TTFB excess + stream pauses returned to deadline
SLOW_WAIT_COMPENSATION_SHARE = 0.20  # tight independent cap share of base budget for non-error slow-wait compensation
SLOW_WAIT_COMPENSATION_MAX_SECONDS = 240.0  # hard cap (4 min) on non-error slow-wait extension (TTFB + stream pauses)
BASELINE_STREAM_TPS_ENV = "ECOGYM_BASELINE_STREAM_TPS"  # optional explicit nominal stream tok/s override
THROUGHPUT_RECENT_WINDOW = 60  # recent sliding window for per-(pool_key, model) streaming tok/s tracking
THROUGHPUT_RESERVOIR_MAX = 2000  # run-lifetime reservoir size so multi-hour slowdowns never flush nominal speed
THROUGHPUT_MIN_SAMPLES = 8  # minimum qualifying streaming calls before calibrated ref_tps activates
THROUGHPUT_MIN_OUTPUT_TOKENS = 64  # minimum output tokens per call to qualify for throughput calibration
THROUGHPUT_MIN_ACTIVE_SECONDS = 2.0  # minimum active streaming seconds per call to qualify for calibration
THROUGHPUT_REF_MIN_TPS = 10.0  # legacy lower clamp on tracker-calibrated nominal reference tok/s
THROUGHPUT_NOMINAL_FLOOR_TPS = 16.0  # nominal floor (0.75 * 16 = 12 tok/s) for globally degraded endpoints
THROUGHPUT_REF_MAX_TPS = 120.0  # upper clamp on tracker-calibrated nominal reference tok/s
THROUGHPUT_TIER_LOW = "low"  # active upstream concurrency <= 2 (solo/beam evolvers, discovery)
THROUGHPUT_TIER_MED = "med"  # active upstream concurrency 3..6 (moderate parallel waves)
THROUGHPUT_TIER_HIGH = "high"  # active upstream concurrency >= 7 (high-concurrency episode waves)
THROUGHPUT_TIER_LOW_MAX = 2
THROUGHPUT_TIER_MED_MAX = 6
_THROUGHPUT_TIERS = (THROUGHPUT_TIER_LOW, THROUGHPUT_TIER_MED, THROUGHPUT_TIER_HIGH)
THROTTLE_TRIGGER_RATIO = 0.75  # call_tps < 0.75 * ref_tps activates active-stream throttle compensation
THROTTLE_TARGET_RATIO = 0.85  # nominal speed fraction used to compute excess throttle delay per call
THROTTLE_COMPENSATION_SHARE = 0.50  # sibling throttle cap share of base budget (bounded by stall_compensation_cap)
THROTTLE_COMPENSATION_MAX_SECONDS = 900.0  # hard cap (15 min) on active SSE throttle compensation
THROTTLE_SATURATED_RATIO = 0.90  # >=90% of throttle cap consumed flags throttle_cap_saturated
STALL_COMPENSATION_SHARE = 0.5  # compensate up to 50% of base budget lost to provider stalls / queueing (up to cap)
STALL_COMPENSATION_MAX_SECONDS = 900.0  # hard cap on stall compensation (15 min) so runs never hang indefinitely
HARD_STALL_COMPENSATION_MAX_SECONDS = 600.0  # decoupled hard-429/queue stall budget (10 min)
COMBINED_COMPENSATION_MAX_SECONDS = 1200.0  # combined ceiling (20 min) when hard-429 stall and SSE throttle co-occur
MAX_CONSECUTIVE_STREAM_IDLE_TIMEOUTS = 3  # fast-abort dying session after 3 back-to-back 180s stream idle timeouts
STALL_ABORT_UNCOMPENSATED_SHARE = 0.40  # abort actively-failing session once uncompensated hard stall hits 40% budget
UPSTREAM_SLOW_WAIT_WINDOW_SECONDS = 300.0  # sliding window for sustained slow-stream dispatch pacing
UPSTREAM_SLOW_WAIT_DISPATCH_THRESHOLD_SECONDS = 180.0  # sustained excess slow wait scaling outer dispatch concurrency
UPSTREAM_TRANSIENT_RETRY_STATUSES = (429, 502, 503)  # pre-header transient upstream statuses retried inside gateway
UPSTREAM_TRANSIENT_RETRY_MAX_ATTEMPTS = 4  # bounded pre-header retry attempts for session gateways
UPSTREAM_TRANSIENT_RETRY_BASE_DELAY = 1.0  # initial exponential backoff delay (seconds) when Retry-After is absent
UPSTREAM_TRANSIENT_RETRY_MAX_DELAY = 30.0  # per-retry backoff ceiling (seconds)
OUTAGE_TRIP_CONSECUTIVE_FAILURES = 3  # consecutive hard transport/5xx chat failures before probing attached outage gate
OUTAGE_ROLLING_WINDOW_SECONDS = 300.0  # rolling window for non-consecutive hard failure outage detection
OUTAGE_TRIP_ROLLING_FAILURES = 4  # hard transport/5xx failures within rolling window before probing outage gate
OUTAGE_REPORT_COOLDOWN_SECONDS = 15.0  # debounce per-gateway outage failure reports to shared ModelHealth/ServiceGate
EARLY_PACING_LLM_WAIT_SHARE = 0.85  # emit early pacing hint once llm_wait / elapsed exceeds 85%
EARLY_PACING_MAX_REMAINING_SHARE = 0.45  # require <45% of session budget remaining (genuine deadline pressure)
EARLY_PACING_MIN_CALLS = 3  # minimum answered LLM calls before emitting early pacing hint
MAX_SSE_DEGENERATE_RECOVERY_RETRIES = 2  # bounded turn-level SSE repetition retry recovery nudges per session
_SSE_DEGENERATE_RECOVERY_HINT = (
    "[ecogym stream-recovery] Your previous response stream entered a token repetition loop and was cut "
    "by the gateway. Do NOT repeat phrases or restate prior reasoning; emit a concise next action or "
    "direct tool call immediately."
)
WRAP_UP_GRACE = 180.0  # grace seconds for already-streaming responses and final submit/note past deadline
SSE_KEEPALIVE_INTERVAL = 30.0  # emit SSE comment keepalive during long upstream pauses to prevent client idle drops
# > STREAM_TIMEOUT (180s) & < CALL_TIMEOUT (300s) so stalled upstream slots free before local queue timeout
LOCAL_QUEUE_MAX_WAIT = 210.0
# bounded upper ceiling when active calls on the upstream are sustained slow streams (e.g. 60-120s/call)
LOCAL_QUEUE_SLOW_CALL_MAX_WAIT = 420.0
DNS_RETRY_SLEEP = 0.25
IDLE_CONNECTION_TTL = 55.0  # reuse keep-alive sockets safely below common 60 s upstream idle timeouts
MAX_IDLE_PER_UPSTREAM = 8
UPSTREAM_MAX_INFLIGHT = max(2, int(os.environ.get("ECOGYM_UPSTREAM_MAX_INFLIGHT", "16") or "16"))
UPSTREAM_MIN_INFLIGHT = 4
UPSTREAM_RATE_LIMIT_MIN_INFLIGHT = 1  # legacy floor constant (preserved for unit-test compatibility)
UPSTREAM_AIMD_MIN_CONCURRENCY = 2  # default host limiter AIMD floor when max_inflight >= 2 (avoids 1-slot deadlock)
UPSTREAM_AIMD_LOW_FLOOR_CLEAN_WINDOW = 3  # fast additive recovery when effective concurrency < 4
UPSTREAM_RATE_LIMIT_COOLDOWN_SECONDS = 20.0  # one LLM-RTT AIMD epoch between multiplicative decreases on 429 waves
UPSTREAM_429_RATE_THRESHOLD = 0.10  # sliding-window 429 fraction (>10%) triggering AIMD multiplicative decrease
UPSTREAM_AIMD_DECREASE_FACTOR = 0.7  # smooth multiplicative concurrency scale factor on 429 pressure
UPSTREAM_AIMD_CLEAN_WINDOW = 10  # consecutive clean 2xx outcomes (zero 429s) before +1 additive recovery
UPSTREAM_AIMD_MIN_SAMPLES = 5  # minimum sliding-window samples before rate-based 429 AIMD decrease triggers
UPSTREAM_AIMD_BURST_THRESHOLD = 2  # consecutive 429 burst length triggering immediate AIMD decrease
UPSTREAM_AIMD_DECREASE_COOLDOWN_SECONDS = 5.0  # debounce window between AIMD multiplicative decreases
UPSTREAM_AIMD_INCREASE_COOLDOWN_SECONDS = 10.0  # debounce window between AIMD additive increases


@dataclass(frozen=True, slots=True)
class GatewayTimeouts:
    """User-configurable LLM gateway and session-tail timeouts (all in seconds)."""

    connect_timeout: float = CONNECT_TIMEOUT
    upstream_timeout: float = UPSTREAM_TIMEOUT
    stream_timeout: float = STREAM_TIMEOUT
    call_timeout: float = CALL_TIMEOUT
    stream_call_timeout: float = STREAM_CALL_TIMEOUT
    wrap_up_grace: float = WRAP_UP_GRACE
    stall_compensation_seconds: float = STALL_COMPENSATION_MAX_SECONDS

    def __post_init__(self) -> None:
        positive = (
            ("connect_timeout", self.connect_timeout),
            ("upstream_timeout", self.upstream_timeout),
            ("stream_timeout", self.stream_timeout),
            ("call_timeout", self.call_timeout),
            ("stream_call_timeout", self.stream_call_timeout),
        )
        for name, val in positive:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a positive finite number of seconds")
        for name, val in (
            ("wrap_up_grace", self.wrap_up_grace),
            ("stall_compensation_seconds", self.stall_compensation_seconds),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be a non-negative finite number of seconds")

    def apply(self, gateway: Any, *, base_budget: float | None = None,
              share: float = STALL_COMPENSATION_SHARE) -> None:
        """Apply these timeouts to a ``Gateway`` (or mock gateway in tests)."""

        gateway.upstream_timeout = float(self.upstream_timeout)
        gateway.stream_timeout = float(self.stream_timeout)
        gateway.connect_timeout = min(float(self.connect_timeout), float(self.upstream_timeout))
        gateway.call_timeout = float(self.call_timeout)
        gateway.stream_call_timeout = float(self.stream_call_timeout)
        gateway.grace_seconds = float(self.wrap_up_grace)
        if base_budget is not None:
            gateway.stall_compensation_cap = min(
                float(self.stall_compensation_seconds),
                max(0.0, float(share) * float(base_budget)),
            )
            gateway.hard_stall_compensation_cap = min(
                HARD_STALL_COMPENSATION_MAX_SECONDS,
                gateway.stall_compensation_cap,
            )
            gateway.slow_wait_compensation_cap = min(
                SLOW_WAIT_COMPENSATION_MAX_SECONDS,
                max(0.0, SLOW_WAIT_COMPENSATION_SHARE * float(base_budget)),
                gateway.stall_compensation_cap,
            )
            gateway.throttle_compensation_cap = min(
                THROTTLE_COMPENSATION_MAX_SECONDS,
                max(0.0, THROTTLE_COMPENSATION_SHARE * float(base_budget)),
                gateway.stall_compensation_cap,
            )
            if gateway.stall_compensation_cap <= 0.0:
                gateway.combined_compensation_cap = 0.0
            else:
                gateway.combined_compensation_cap = min(
                    COMBINED_COMPENSATION_MAX_SECONDS,
                    max(
                        gateway.stall_compensation_cap,
                        min(COMBINED_COMPENSATION_MAX_SECONDS, float(base_budget) * (2.0 / 3.0)),
                    ),
                )
            if (
                float(base_budget) > 0.0
                and getattr(gateway, "max_uncompensated_stall_seconds", None) is None
            ):
                gateway.max_uncompensated_stall_seconds = max(
                    HARD_STALL_COMPENSATION_MAX_SECONDS,
                    STALL_ABORT_UNCOMPENSATED_SHARE * float(base_budget),
                )
        else:
            gateway.stall_compensation_cap = float(self.stall_compensation_seconds)
            gateway.hard_stall_compensation_cap = min(
                HARD_STALL_COMPENSATION_MAX_SECONDS,
                gateway.stall_compensation_cap,
            )
            gateway.slow_wait_compensation_cap = min(
                SLOW_WAIT_COMPENSATION_MAX_SECONDS,
                gateway.stall_compensation_cap,
            )
            gateway.throttle_compensation_cap = min(
                THROTTLE_COMPENSATION_MAX_SECONDS,
                gateway.stall_compensation_cap,
            )
            gateway.combined_compensation_cap = (
                0.0
                if gateway.stall_compensation_cap <= 0.0
                else max(
                    gateway.stall_compensation_cap,
                    min(COMBINED_COMPENSATION_MAX_SECONDS, gateway.stall_compensation_cap * (4.0 / 3.0)),
                )
            )
OVERLOAD_STATUSES = (429, 500, 502, 503, 504)  # replies that lower the upstream limit (``_UpstreamLimiter``)
_STALE_CONN_ERRORS = (http.client.RemoteDisconnected, http.client.BadStatusLine, BrokenPipeError,
                      ConnectionResetError, ConnectionAbortedError, ssl.SSLEOFError)
_SSL_LOCK = threading.Lock()
_SSL_CONTEXT: ssl.SSLContext | None = None
_HEALTH_REGISTRY_LOCK = threading.Lock()
_HEALTH_REGISTRY: dict[str, Any] = {}


def register_model_health(key: str, health: Any) -> None:
    """Register a process-wide shared outage health hook (e.g. ``ModelHealth``) for canonical model ``key``."""

    clean = str(key or "").strip()
    if not clean or health is None:
        return
    with _HEALTH_REGISTRY_LOCK:
        _HEALTH_REGISTRY[clean] = health


def unregister_model_health(key: str, health: Any | None = None) -> None:
    """Remove a registered outage health hook for ``key`` (optionally only if it matches ``health``)."""

    clean = str(key or "").strip()
    if not clean:
        return
    with _HEALTH_REGISTRY_LOCK:
        if health is None or _HEALTH_REGISTRY.get(clean) is health:
            _HEALTH_REGISTRY.pop(clean, None)


def get_model_health(ref: str | None) -> Any | None:
    """Look up a registered shared outage health hook by exact or canonical model key."""

    raw = str(ref or "").strip()
    if not raw:
        return None
    with _HEALTH_REGISTRY_LOCK:
        direct = _HEALTH_REGISTRY.get(raw)
        if direct is not None:
            return direct
    try:
        from . import providers

        canon = providers.canonical(raw)
    except Exception:
        return None
    with _HEALTH_REGISTRY_LOCK:
        return _HEALTH_REGISTRY.get(canon)


def _health_is_down(hook: Any) -> bool:
    """Non-blocking check whether a ``ServiceGate`` or ``ModelHealth`` hook is currently open (outage)."""

    if hook is None:
        return False
    if hasattr(hook, "is_down"):
        with contextlib.suppress(Exception):
            return bool(hook.is_down)
    if hasattr(hook, "is_up"):
        with contextlib.suppress(Exception):
            return not bool(hook.is_up)
    return False


def _is_hard_outage_entry(entry: Mapping[str, Any]) -> bool:
    """True when a failed chat call reflects a hard upstream/transport/5xx failure rather than client/429 errors."""

    if (
        entry.get("aborted_by_close")
        or entry.get("aborted_in_queue")
        or entry.get("queue_timeout")
        or entry.get("mcp_tools_missing")
        or entry.get("subagent_tool_loop_aborted")
        or entry.get("degenerate_loop")
    ):
        return False
    status = entry.get("status")
    if isinstance(status, int) and status in (500, 502, 503, 504, 520, 522, 524):
        return True
    if status is None and entry.get("error"):
        return True
    err = str(entry.get("error") or "").lower()
    return bool(
        err
        and any(
            tok in err
            for tok in (
                "ssl",
                "timeout",
                "timed out",
                "connectionreset",
                "connectionaborted",
                "connectionrefused",
                "remotedisconnected",
                "badstatusline",
                "incompleteread",
                "brokenpipe",
                "gaierror",
                "eof occurred",
                "upstream stream idle timeout",
            )
        )
    )


class _GatewayWaitCancel:
    """Cancel adapter waking immediately on gateway close or client disconnect during an outage pause."""

    __slots__ = ("_close_event", "_sock")

    def __init__(self, close_event: threading.Event, sock: Any) -> None:
        self._close_event = close_event
        self._sock = sock

    def is_set(self) -> bool:
        return self._close_event.is_set() or _client_disconnected(self._sock)

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        if timeout is None:
            while not self.is_set():
                if self._close_event.wait(0.2):
                    return True
            return True
        end = time.monotonic() + max(0.0, float(timeout))
        while True:
            if self.is_set():
                return True
            left = end - time.monotonic()
            if left <= 0.0:
                return False
            if self._close_event.wait(min(0.2, left)):
                return True


def _parse_retry_after(value: str | None, *, now_unix: float | None = None) -> float | None:
    """Parse HTTP ``Retry-After`` header (delta seconds or HTTP-date) into non-negative seconds."""

    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        secs = float(raw)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if dt is None:
            return None
        ref = time.time() if now_unix is None else float(now_unix)
        secs = dt.timestamp() - ref
        return max(0.0, secs) if math.isfinite(secs) else None
    return max(0.0, secs) if math.isfinite(secs) else None


class _WaitTicket:
    """One age-ordered queue entry inside ``_UpstreamLimiter``."""

    __slots__ = ("event", "priority_ts")

    def __init__(self, priority_ts: float = 0.0) -> None:
        self.event = threading.Event()
        self.priority_ts = float(priority_ts)


class AimdConcurrencyController:
    """Thread-safe sliding-window AIMD concurrency controller for upstream HTTP 429 backpressure.

    - Tracks a sliding window of upstream request outcomes (``429`` / rate-limited vs clean ``2xx``).
    - Zero overhead and full configured concurrency when the 429 rate is 0%.
    - When the sliding-window 429 rate exceeds ``rate_limit_threshold`` (default 10%) or a
      consecutive 429 burst occurs (``>= burst_threshold``), multiplicatively decreases effective
      concurrency to ``max(min_concurrency, int(cur * decrease_factor))`` (default factor ``0.7``).
    - After a sustained clean ``2xx`` window with zero 429s, additively restores concurrency ``+1``
      up to ``max_concurrency``.
    """

    def __init__(
        self,
        *,
        max_concurrency: int = UPSTREAM_MAX_INFLIGHT,
        min_concurrency: int = UPSTREAM_RATE_LIMIT_MIN_INFLIGHT,
        window_size: int = 20,
        rate_limit_threshold: float = UPSTREAM_429_RATE_THRESHOLD,
        decrease_factor: float = UPSTREAM_AIMD_DECREASE_FACTOR,
        clean_window_for_increase: int = UPSTREAM_AIMD_CLEAN_WINDOW,
        low_floor_clean_window: int | None = None,
        min_samples: int = UPSTREAM_AIMD_MIN_SAMPLES,
        burst_threshold: int = UPSTREAM_AIMD_BURST_THRESHOLD,
        decrease_cooldown: float = UPSTREAM_AIMD_DECREASE_COOLDOWN_SECONDS,
        increase_cooldown: float = UPSTREAM_AIMD_INCREASE_COOLDOWN_SECONDS,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self.min_concurrency = max(1, min(int(min_concurrency), self.max_concurrency))
        self.window_size = max(4, int(window_size))
        self.rate_limit_threshold = max(0.0, min(1.0, float(rate_limit_threshold)))
        self.decrease_factor = max(0.1, min(0.95, float(decrease_factor)))
        self.clean_window_for_increase = max(1, int(clean_window_for_increase))
        self.low_floor_clean_window = (
            max(1, min(int(low_floor_clean_window), self.clean_window_for_increase))
            if low_floor_clean_window is not None
            else None
        )
        self.min_samples = max(1, min(int(min_samples), self.window_size))
        self.burst_threshold = max(1, int(burst_threshold))
        self.decrease_cooldown = max(0.0, float(decrease_cooldown))
        self.increase_cooldown = max(0.0, float(increase_cooldown))
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._current = self.max_concurrency
        # True = clean 2xx success, False = 429 / rate-limited outcome
        self._window: collections.deque[bool] = collections.deque(maxlen=self.window_size)
        self._consecutive_429 = 0
        self._clean_2xx_streak = 0
        self._total_429 = 0
        self._total_2xx = 0
        self._decreases = 0
        self._increases = 0
        self._last_decrease_at: float | None = None
        self._last_adjust_at: float = 0.0

    @property
    def effective_concurrency(self) -> int:
        with self._lock:
            return int(self._current)

    @property
    def rate_429(self) -> float:
        with self._lock:
            n = len(self._window)
            if n == 0:
                return 0.0
            n_429 = sum(1 for clean in self._window if not clean)
            return float(n_429) / float(n)

    @property
    def consecutive_429(self) -> int:
        with self._lock:
            return int(self._consecutive_429)

    @property
    def total_429(self) -> int:
        with self._lock:
            return int(self._total_429)

    @property
    def total_2xx(self) -> int:
        with self._lock:
            return int(self._total_2xx)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._window)
            n_429 = sum(1 for clean in self._window if not clean)
            return {
                "current": int(self._current),
                "max_concurrency": int(self.max_concurrency),
                "min_concurrency": int(self.min_concurrency),
                "rate_429": round(float(n_429) / float(n), 4) if n else 0.0,
                "window_samples": int(n),
                "window_429s": int(n_429),
                "consecutive_429": int(self._consecutive_429),
                "clean_2xx_streak": int(self._clean_2xx_streak),
                "total_429": int(self._total_429),
                "total_2xx": int(self._total_2xx),
                "decreases": int(self._decreases),
                "increases": int(self._increases),
            }

    def record_outcome(
        self,
        *,
        status_code: int | None = None,
        ok: bool | None = None,
        rate_limited: bool = False,
        now: float | None = None,
    ) -> int:
        """Record one upstream outcome and return the updated effective concurrency ceiling."""

        is_429 = bool(rate_limited or status_code == 429)
        is_clean_2xx = bool(
            not is_429
            and ((isinstance(status_code, int) and 200 <= status_code < 300) or (status_code is None and ok is True))
        )
        if not is_429 and not is_clean_2xx:
            with self._lock:
                return int(self._current)
        ts = self._clock() if now is None else float(now)
        with self._lock:
            if is_clean_2xx:
                self._window.append(True)
                self._total_2xx += 1
                self._consecutive_429 = 0
                self._clean_2xx_streak += 1
                # Zero-overhead fast path when 429 rate is 0% and already at full configured ceiling.
                if self._current >= self.max_concurrency:
                    return int(self._current)
                eff_clean_window = (
                    self.low_floor_clean_window
                    if (self.low_floor_clean_window is not None and self._current < 4)
                    else self.clean_window_for_increase
                )
                can_increase = (
                    self._clean_2xx_streak >= eff_clean_window
                    and (ts - self._last_adjust_at) >= self.increase_cooldown
                )
                if can_increase:
                    # Require zero 429s across the recent recovery span before additive +1 restore.
                    recent_span = min(len(self._window), eff_clean_window)
                    recent_items = list(self._window)[-recent_span:]
                    if recent_items and all(recent_items):
                        self._current = min(self.max_concurrency, self._current + 1)
                        self._last_adjust_at = ts
                        self._clean_2xx_streak = 0
                        self._increases += 1
                return int(self._current)

            # 429 / rate-limited outcome
            self._window.append(False)
            self._total_429 += 1
            self._consecutive_429 += 1
            self._clean_2xx_streak = 0
            n = len(self._window)
            n_429 = sum(1 for clean in self._window if not clean)
            rate = float(n_429) / float(n) if n else 0.0
            pressure_hit = (
                self._consecutive_429 >= self.burst_threshold
                or (n >= self.min_samples and rate > self.rate_limit_threshold)
            )
            cooldown_ok = (
                self._last_decrease_at is None
                or (ts - self._last_decrease_at) >= self.decrease_cooldown
            )
            if pressure_hit and cooldown_ok and self._current > self.min_concurrency:
                scaled = int(self._current * self.decrease_factor)
                if scaled >= self._current:
                    scaled = self._current - 1
                new_cur = max(self.min_concurrency, scaled)
                if new_cur < self._current:
                    self._current = new_cur
                    self._last_decrease_at = ts
                    self._last_adjust_at = ts
                    self._decreases += 1
            return int(self._current)


class _UpstreamLimiter:
    """Process-wide FIFO AIMD concurrency governor per upstream host with shared 429 RPM pacing.

    Only replies that say the provider is overloaded (``OVERLOAD_STATUSES``) lower the limit, and answered calls
    raise it again. A failed connection (TLS cut, handshake or read timeout, a reply cut short) or a stream the
    gateway itself ended is no signal either way (``release(ok=None)``). On token-plan such failures do not
    follow the load: 16-26 % of calls with 3 concurrent sessions (2026-11-24 to 26), 3-8 % with 16 or 32
    (11-28 to 30). Counted as overload, they kept the limit low, and 32 sessions queued for minutes behind it
    (evo:173a8ea6a062 generation 0)."""

    def __init__(self, *, max_inflight: int = UPSTREAM_MAX_INFLIGHT, min_inflight: int = UPSTREAM_MIN_INFLIGHT,
                 window: int = 20, backoff_rate: float = 0.15, backoff_cooldown: float = 10.0,
                 recover_cooldown: float = 15.0,
                 rate_limit_min_inflight: int = UPSTREAM_RATE_LIMIT_MIN_INFLIGHT,
                 rate_limit_cooldown: float | None = None,
                 clock_fn: Callable[[], float] | None = None) -> None:
        self.max_inflight = max(1, int(max_inflight))
        self.min_inflight = max(1, min(int(min_inflight), self.max_inflight))
        self.rate_limit_min_inflight = max(1, min(int(rate_limit_min_inflight), self.max_inflight))
        self._limit = self.max_inflight
        self._non429_limit = self.max_inflight
        self.inflight = 0
        self.next_dispatch_at = 0.0
        self._window: collections.deque[bool] = collections.deque(maxlen=max(4, int(window)))
        self._consecutive_ok = 0
        self._consecutive_429 = 0
        self.rate_limit_429_count = 0
        self._pace_step = 0.0
        self._backoff_rate = backoff_rate
        self._backoff_cooldown = backoff_cooldown
        self._rate_limit_cooldown = (
            max(0.0, float(rate_limit_cooldown))
            if rate_limit_cooldown is not None
            else (
                0.0
                if float(backoff_cooldown) <= 0.0
                else max(float(backoff_cooldown), UPSTREAM_RATE_LIMIT_COOLDOWN_SECONDS)
            )
        )
        self._recover_cooldown = recover_cooldown
        self._last_adjust = 0.0
        self._last_429_adjust: float | None = None
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._cond = self._lock  # lightweight compat alias for white-box tests acquiring limiter._cond
        self._waiters: collections.deque[_WaitTicket] = collections.deque()
        self._slow_wait_events: collections.deque[tuple[float, float]] = collections.deque()
        self._slow_wait_window_seconds = UPSTREAM_SLOW_WAIT_WINDOW_SECONDS
        self._fast_call_streak = 0
        self._recent_call_durations: collections.deque[float] = collections.deque(maxlen=24)
        self._inflight_history: collections.deque[tuple[float, int]] = collections.deque(maxlen=512)
        self._aimd_429 = AimdConcurrencyController(
            max_concurrency=self.max_inflight,
            min_concurrency=self.rate_limit_min_inflight,
            window_size=max(4, int(window)),
            rate_limit_threshold=UPSTREAM_429_RATE_THRESHOLD,
            decrease_factor=UPSTREAM_AIMD_DECREASE_FACTOR,
            clean_window_for_increase=UPSTREAM_AIMD_CLEAN_WINDOW,
            low_floor_clean_window=UPSTREAM_AIMD_LOW_FLOOR_CLEAN_WINDOW,
            decrease_cooldown=(
                0.0
                if float(backoff_cooldown) <= 0.0
                else min(UPSTREAM_AIMD_DECREASE_COOLDOWN_SECONDS, self._rate_limit_cooldown)
            ),
            increase_cooldown=(
                0.0
                if float(recover_cooldown) <= 0.0
                else min(UPSTREAM_AIMD_INCREASE_COOLDOWN_SECONDS, float(recover_cooldown))
            ),
            clock_fn=self._clock,
        )

    @property
    def limit(self) -> int:
        return self._limit

    @limit.setter
    def limit(self, value: int) -> None:
        v = max(1, int(value))
        self._limit = v
        self._non429_limit = v

    @property
    def aimd_controller(self) -> AimdConcurrencyController:
        return self._aimd_429

    @property
    def rate_429(self) -> float:
        return self._aimd_429.rate_429

    def _effective_limit_locked(self) -> int:
        # Single unified AIMD authority for 429 backpressure (avoids dual-stacking 429 halving
        # with _aimd_429), bounded above by non-429 5xx overload backoff when active.
        return min(self._non429_limit, self._aimd_429.effective_concurrency)

    @property
    def effective_limit(self) -> int:
        with self._lock:
            return self._effective_limit_locked()

    @property
    def consecutive_429(self) -> int:
        with self._lock:
            return int(self._consecutive_429)

    def _prune_slow_wait_locked(self, ts: float) -> None:
        cutoff = ts - self._slow_wait_window_seconds
        while self._slow_wait_events and self._slow_wait_events[0][0] < cutoff:
            self._slow_wait_events.popleft()

    def record_slow_wait(self, excess_seconds: float, *, now: float | None = None) -> None:
        """Record answered-call excess slow wait in the sliding window for dispatch pacing."""

        val = float(excess_seconds)
        if not math.isfinite(val) or val <= 0.0:
            return
        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._fast_call_streak = 0
            self._slow_wait_events.append((ts, val))
            self._prune_slow_wait_locked(ts)

    def record_fast_call(self, *, now: float | None = None) -> None:
        """Record a non-slow answered call; sustained fast calls decay stale slow-stream pressure."""

        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._prune_slow_wait_locked(ts)
            self._fast_call_streak += 1
            if self._fast_call_streak >= 8 and self._slow_wait_events:
                self._slow_wait_events.clear()

    def recent_excess_slow_wait_seconds(self, *, now: float | None = None) -> float:
        """Total excess slow-wait seconds accumulated on this upstream within the recent sliding window."""

        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._prune_slow_wait_locked(ts)
            return float(sum(val for _t, val in self._slow_wait_events))

    def record_call_duration(self, duration_seconds: float) -> None:
        """Record observed active upstream duration of an answered call for queue-wait sizing."""

        val = float(duration_seconds)
        if not math.isfinite(val) or val <= 0.0:
            return
        with self._lock:
            self._recent_call_durations.append(val)

    def recent_call_duration_p75(self) -> float | None:
        """P75 active call duration once >=4 answered calls have been observed on this upstream."""

        with self._lock:
            if len(self._recent_call_durations) < 4:
                return None
            vals = list(self._recent_call_durations)
        return _percentile(vals, 0.75)

    def queued_waiters_count(self) -> int:
        with self._lock:
            return len(self._waiters)

    def active_inflight(self) -> int:
        with self._lock:
            return int(self.inflight)

    def _record_inflight_locked(self, ts: float) -> None:
        self._inflight_history.append((float(ts), int(self.inflight)))

    def mean_inflight_during(self, start_ts: float, end_ts: float) -> float:
        """Time-weighted mean active ``inflight`` count observed across ``[start_ts, end_ts]``."""

        s = float(start_ts)
        e = float(end_ts)
        with self._lock:
            cur = int(self.inflight)
            if e <= s or not self._inflight_history:
                return float(max(1, cur))
            hist = list(self._inflight_history)
        level = cur
        idx = 0
        for i, (ts, val) in enumerate(hist):
            if ts <= s:
                level = val
                idx = i + 1
            else:
                if i == 0:
                    level = val
                break
        cursor = s
        weighted = 0.0
        for ts, val in hist[idx:]:
            if ts >= e:
                break
            if ts > cursor:
                weighted += float(level) * (ts - cursor)
                cursor = ts
            level = val
        if e > cursor:
            weighted += float(level) * (e - cursor)
        return max(1.0, weighted / (e - s))

    def _wake_head(self) -> None:
        if self._waiters:
            self._waiters[0].event.set()

    def _enqueue_ticket_locked(self, ticket: _WaitTicket) -> None:
        if not self._waiters or ticket.priority_ts >= self._waiters[-1].priority_ts:
            self._waiters.append(ticket)
            return
        # Age-preserving insertion so requests retrying after a local queue timeout keep their earliest priority.
        ordered = list(self._waiters)
        ins_at = len(ordered)
        for idx, existing in enumerate(ordered):
            if ticket.priority_ts < existing.priority_ts:
                ins_at = idx
                break
        ordered.insert(ins_at, ticket)
        self._waiters = collections.deque(ordered)

    def acquire_status(
        self,
        aborted: Callable[[], bool],
        *,
        max_wait: float | None = None,
        priority_ts: float | None = None,
    ) -> str:
        """Acquire a slot in age-preserving FIFO order; returns ``'acquired'``, ``'aborted'``, or ``'timeout'``."""

        if aborted():
            return "aborted"
        started = self._clock()
        eff_priority = started if priority_ts is None else min(started, float(priority_ts))
        deadline_mono = (started + float(max_wait)) if (max_wait is not None and max_wait >= 0.0) else None
        ticket = _WaitTicket(eff_priority)
        with self._lock:
            now_ts = self._clock()
            eff_lim = self._effective_limit_locked()
            if not self._waiters and self.inflight < eff_lim and now_ts >= self.next_dispatch_at:
                self.inflight += 1
                self._record_inflight_locked(now_ts)
                if self._pace_step > 0.0:
                    self.next_dispatch_at = max(self.next_dispatch_at, now_ts + self._pace_step)
                return "acquired"
            self._enqueue_ticket_locked(ticket)
            if self._waiters and self._waiters[0] is ticket and self.inflight < eff_lim:
                self._wake_head()
        in_queue = True
        try:
            while True:
                if aborted():
                    return "aborted"
                wait_s = 0.25
                acquired = False
                with self._lock:
                    now_ts = self._clock()
                    if deadline_mono is not None and now_ts >= deadline_mono:
                        return "timeout"
                    eff_lim = self._effective_limit_locked()
                    if self._waiters and self._waiters[0] is ticket and self.inflight < eff_lim:
                        pace_wait = self.next_dispatch_at - now_ts
                        if pace_wait <= 0.0:
                            self._waiters.popleft()
                            in_queue = False
                            self.inflight += 1
                            self._record_inflight_locked(now_ts)
                            if self._pace_step > 0.0 and self._waiters:
                                self.next_dispatch_at = max(self.next_dispatch_at, now_ts + self._pace_step)
                            if self.inflight < eff_lim:
                                self._wake_head()
                            acquired = True
                        else:
                            wait_s = min(0.25, pace_wait)
                    if not acquired:
                        if deadline_mono is not None:
                            wait_s = min(wait_s, max(0.0, deadline_mono - now_ts))
                        ticket.event.clear()
                if acquired:
                    if aborted():
                        with self._lock:
                            self.inflight = max(0, self.inflight - 1)
                            self._record_inflight_locked(self._clock())
                            if self.inflight < self._effective_limit_locked():
                                self._wake_head()
                        return "aborted"
                    return "acquired"
                ticket.event.wait(timeout=max(0.0, wait_s))
        finally:
            if in_queue:
                with self._lock:
                    with contextlib.suppress(ValueError):
                        self._waiters.remove(ticket)
                    if self.inflight < self._effective_limit_locked():
                        self._wake_head()

    def acquire(self, aborted: Callable[[], bool], *, max_wait: float | None = None) -> bool:
        return self.acquire_status(aborted, max_wait=max_wait) == "acquired"

    def release(
        self,
        *,
        ok: bool | None,
        now: float | None = None,
        retry_after: float | None = None,
        status_code: int | None = None,
        rate_limited: bool = False,
    ) -> None:
        """Free a slot; ``ok`` is the call's signal about the provider's load (``None``: none)."""

        ts = self._clock() if now is None else float(now)
        is_429 = bool(rate_limited or status_code == 429 or (ok is False and retry_after is not None))
        with self._lock:
            self.inflight = max(0, self.inflight - 1)
            self._record_inflight_locked(ts)
            self._aimd_429.record_outcome(
                status_code=status_code,
                ok=ok,
                rate_limited=is_429,
                now=ts,
            )
            if is_429:
                self._consecutive_429 += 1
                self.rate_limit_429_count += 1
            if retry_after is not None and math.isfinite(retry_after) and retry_after > 0.0:
                clamped = min(30.0, float(retry_after))
                self.next_dispatch_at = max(self.next_dispatch_at, ts + clamped)
                # First 429 starts gentle drip pacing (<=0.15s); sustained 429s escalate multiplicatively up to
                # min(2.0s, clamped) so high-concurrency waves converge to sustainable RPM without stalling
                # sub-second hints.
                max_step = min(2.0, clamped)
                if self._pace_step <= 0.0:
                    self._pace_step = min(0.15, max_step)
                else:
                    self._pace_step = min(max_step, round(self._pace_step * 1.5, 4))
            elif is_429:
                # 429 without explicit Retry-After: apply bounded exponential dispatch pacing
                fallback_wait = min(15.0, 1.0 * (1.5 ** min(max(0, self._consecutive_429 - 1), 6)))
                self.next_dispatch_at = max(self.next_dispatch_at, ts + fallback_wait)
                max_step = min(2.0, fallback_wait)
                if self._pace_step <= 0.0:
                    self._pace_step = min(0.15, max_step)
                else:
                    self._pace_step = min(max_step, round(self._pace_step * 1.5, 4))
            if ok is None:
                if self.inflight < self._effective_limit_locked():
                    self._wake_head()
                return
            self._window.append(bool(ok))
            if ok:
                self._consecutive_ok += 1
                self._consecutive_429 = 0
                if self._pace_step > 0.0 and self._consecutive_ok >= 4:
                    self._pace_step = 0.0 if self._pace_step <= 0.16 else round(self._pace_step * 0.75, 4)
            else:
                self._consecutive_ok = 0
            n = len(self._window)
            fails = sum(1 for v in self._window if not v)
            rate = fails / n if n else 0.0
            recover_min = min(12, self._window.maxlen or 12)
            below_min = self._limit < self.min_inflight
            recover_needed = 2 if below_min else 6
            eff_recover_cooldown = min(self._recover_cooldown, 10.0) if below_min else self._recover_cooldown
            if not ok and is_429:
                # Legacy self._limit tracking on HTTP 429 (without touching _non429_limit, so effective_limit
                # is governed strictly by _aimd_429 with zero dual-stacked halving).
                can_429_decrease = (
                    self._last_429_adjust is None
                    or (ts - self._last_429_adjust) >= self._rate_limit_cooldown
                )
                if can_429_decrease:
                    floor = max(1, self.rate_limit_min_inflight)
                    new_limit = max(floor, self._limit // 2)
                    if new_limit < self._limit:
                        self._limit = new_limit
                        self._last_adjust = ts
                        self._last_429_adjust = ts
            elif not ok and n >= 8 and rate > self._backoff_rate and (ts - self._last_adjust) >= self._backoff_cooldown:
                new_limit = max(self.min_inflight, self._limit // 2)
                if new_limit < self._limit:
                    self._limit = new_limit
                    self._last_adjust = ts
                new_non429 = max(self.min_inflight, self._non429_limit // 2)
                if new_non429 < self._non429_limit:
                    self._non429_limit = new_non429
            elif (
                ok
                and (self._limit < self.max_inflight or self._non429_limit < self.max_inflight)
                and (ts - self._last_adjust) >= eff_recover_cooldown
                and (
                    self._consecutive_ok >= recover_needed
                    or (
                        n >= recover_min
                        and rate <= 0.10
                        and self._aimd_429.rate_429 <= UPSTREAM_429_RATE_THRESHOLD
                    )
                )
            ):
                if self._limit < self.max_inflight:
                    self._limit += 1
                if self._non429_limit < self.max_inflight:
                    self._non429_limit += 1
                self._last_adjust = ts
                self._consecutive_ok = 0
            if self.inflight < self._effective_limit_locked():
                self._wake_head()


_LIMITERS_LOCK = threading.Lock()
_UPSTREAM_LIMITERS: dict[tuple[str, str, int, str], _UpstreamLimiter] = {}


def _effective_queue_wait_timeout(
    gateway: Gateway,
    *,
    limiter: _UpstreamLimiter | None = None,
) -> float:
    """Resolve local limiter queue wait timeout so stalled upstream slots free before local queue timeout.

    Never clamps against ``gateway.call_timeout`` (the queue wait does not count against ``call_timeout``).
    On sustained slow-streaming endpoints where active calls take >=45s, scales wait cleanly with
    observed active call duration up to ``LOCAL_QUEUE_SLOW_CALL_MAX_WAIT`` to prevent synthetic local
    queue 429 storms while keeping fast endpoints and small test timeouts unchanged.
    """

    if gateway.queue_wait_timeout is not None:
        return float(gateway.queue_wait_timeout)
    base_timeout = max(float(gateway.upstream_timeout), float(gateway.stream_timeout))
    margin = min(30.0, 0.2 * base_timeout)
    base_wait = min(LOCAL_QUEUE_MAX_WAIT, base_timeout + margin)
    if limiter is not None and base_timeout >= 30.0:
        p75_dur = limiter.recent_call_duration_p75()
        if p75_dur is not None and p75_dur >= 45.0:
            eff_lim = max(1, limiter.effective_limit)
            queue_depth = limiter.queued_waiters_count() + 1
            waves = max(1, math.ceil(queue_depth / eff_lim))
            scaled = p75_dur * min(waves + 0.5, 4.0)
            stream_cap = float(getattr(gateway, "stream_call_timeout", STREAM_CALL_TIMEOUT) or STREAM_CALL_TIMEOUT)
            cap = min(LOCAL_QUEUE_SLOW_CALL_MAX_WAIT, max(base_wait, 0.5 * stream_cap))
            return max(base_wait, min(cap, scaled))
    return base_wait


def _limiter_for(pool_key: tuple[str, str, int, str]) -> _UpstreamLimiter:
    with _LIMITERS_LOCK:
        lim = _UPSTREAM_LIMITERS.get(pool_key)
        if lim is None:
            eff_floor = min(UPSTREAM_AIMD_MIN_CONCURRENCY, UPSTREAM_MAX_INFLIGHT)
            lim = _UPSTREAM_LIMITERS[pool_key] = _UpstreamLimiter(rate_limit_min_inflight=eff_floor)
        return lim


def effective_dispatch_concurrency(
    configured: int,
    *,
    excess_slow_wait_seconds: float | None = None,
    slow_wait_threshold: float = UPSTREAM_SLOW_WAIT_DISPATCH_THRESHOLD_SECONDS,
) -> int:
    """Return AIMD- and slow-stream-aware wave dispatch concurrency (equals ``configured`` when healthy).

    Scales down smoothly under either 429 AIMD pressure or sustained ``excess_slow_wait_seconds`` while
    strictly preserving the V39 P0-2 ``floor >= 2`` invariant (when ``configured >= 2``).
    """

    base = max(1, int(configured))
    if base <= 2:
        return base
    floor = min(UPSTREAM_AIMD_MIN_CONCURRENCY, base)
    with _LIMITERS_LOCK:
        limiters = list(_UPSTREAM_LIMITERS.values())

    aimd_limit = base
    throttled_limits = [
        lim.effective_limit
        for lim in limiters
        if (lim.rate_429 > UPSTREAM_429_RATE_THRESHOLD or lim.effective_limit < lim.max_inflight)
        and lim.effective_limit < base
    ]
    if throttled_limits:
        aimd_limit = max(floor, min(base, min(throttled_limits) + 1))

    observed_slow = max(
        (lim.recent_excess_slow_wait_seconds() for lim in limiters),
        default=0.0,
    )
    if (
        excess_slow_wait_seconds is not None
        and not isinstance(excess_slow_wait_seconds, bool)
        and math.isfinite(float(excess_slow_wait_seconds))
    ):
        observed_slow = max(observed_slow, float(excess_slow_wait_seconds))

    slow_limit = base
    thr = max(1.0, float(slow_wait_threshold))
    if observed_slow >= thr:
        ratio = observed_slow / thr
        scale = max(0.25, 1.0 / (1.0 + 0.5 * ratio))
        slow_limit = max(floor, min(base, math.floor(base * scale)))

    return max(floor, min(aimd_limit, slow_limit))


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, float(q))) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _env_baseline_stream_tps() -> float | None:
    raw = os.environ.get(BASELINE_STREAM_TPS_ENV, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if (math.isfinite(val) and val > 0.0) else None


def _concurrency_tier(concurrency: float | int | str | None) -> str:
    """Map live active upstream concurrency to a calibration tier (``low`` <=2, ``med`` 3..6, ``high`` >=7)."""

    if isinstance(concurrency, str):
        norm = concurrency.strip().lower()
        if norm in _THROUGHPUT_TIERS:
            return norm
        try:
            concurrency = float(norm)
        except ValueError:
            return THROUGHPUT_TIER_LOW
    if concurrency is None or isinstance(concurrency, bool):
        return THROUGHPUT_TIER_LOW
    try:
        val = float(concurrency)
    except (TypeError, ValueError):
        return THROUGHPUT_TIER_LOW
    if not math.isfinite(val) or val <= 0.0:
        return THROUGHPUT_TIER_LOW
    eff = max(1, math.floor(val + 0.5))
    if eff <= THROUGHPUT_TIER_LOW_MAX:
        return THROUGHPUT_TIER_LOW
    if eff <= THROUGHPUT_TIER_MED_MAX:
        return THROUGHPUT_TIER_MED
    return THROUGHPUT_TIER_HIGH


def _resolve_active_concurrency(
    explicit: float | int | str | None,
    entry_val: Any,
    pool_key: tuple[str, str, int, str],
) -> float | int | str:
    """Resolve active upstream concurrency for throughput tiering from explicit arg, entry, or live limiter."""

    for cand in (explicit, entry_val):
        if isinstance(cand, str) and cand.strip().lower() in _THROUGHPUT_TIERS:
            return cand.strip().lower()
        if (
            isinstance(cand, (int, float))
            and not isinstance(cand, bool)
            and math.isfinite(float(cand))
            and float(cand) > 0.0
        ):
            return float(cand)
    with _LIMITERS_LOCK:
        lim = _UPSTREAM_LIMITERS.get(pool_key)
    if lim is not None:
        live = lim.active_inflight()
        if live > 0:
            return live
    return THROUGHPUT_TIER_LOW


class _ThroughputTracker:
    """Process-global run-lifetime streaming throughput calibrator keyed by ``(pool_key, model, tier)``.

    Maintains a recent sliding window (maxlen=60), a run-lifetime reservoir (maxlen=2,000,
    deterministic Algorithm-R retention once full), and a steady-state confirmed median high-water
    anchor (``_high_water_tps``) floored at ``THROUGHPUT_NOMINAL_FLOOR_TPS`` so multi-hour or
    globally degraded provider slowdowns never drag ``ref_tps`` down and zero out active
    slow-stream throttle compensation, while lucky single-call outliers or brief bursts within
    a tier never permanently ratchet ``ref_tps`` above sustained tier speed.
    """

    def __init__(
        self,
        *,
        recent_maxlen: int = THROUGHPUT_RECENT_WINDOW,
        reservoir_maxlen: int = THROUGHPUT_RESERVOIR_MAX,
        min_samples: int = THROUGHPUT_MIN_SAMPLES,
    ) -> None:
        self._recent: collections.deque[float] = collections.deque(maxlen=max(1, int(recent_maxlen)))
        self._reservoir: list[float] = []
        self._reservoir_max = max(1, int(reservoir_maxlen))
        self._min_samples = max(1, int(min_samples))
        self._seen = 0
        self._high_water_tps: float | None = None
        self._ewma_tps: float | None = None
        self._rng = random.Random(0x5EED_795)
        self._lock = threading.Lock()

    def observe(self, tps: float) -> None:
        val = float(tps)
        if not math.isfinite(val) or val <= 0.0:
            return
        with self._lock:
            self._seen += 1
            self._recent.append(val)
            self._ewma_tps = val if self._ewma_tps is None else (0.10 * val + 0.90 * self._ewma_tps)
            if len(self._reservoir) < self._reservoir_max:
                self._reservoir.append(val)
            else:
                slot = self._rng.randrange(self._seen)
                if slot < self._reservoir_max:
                    self._reservoir[slot] = val
            # Require a steady-state confirmation window (>=12 samples) where BOTH the full recent
            # median and the trailing 12-sample core (P50 and 1.20*P25) confirm elevated speed so
            # neither startup bursts nor brief lucky outlier pockets latch high_water_tps forever.
            confirm_min = min(self._recent.maxlen or 12, max(self._min_samples, 12))
            if len(self._recent) >= confirm_min:
                recent_vals = list(self._recent)
                tail_vals = recent_vals[-confirm_min:]
                p50_recent = _percentile(recent_vals, 0.50)
                p50_tail = _percentile(tail_vals, 0.50)
                p25_tail = _percentile(tail_vals, 0.25)
                if p50_recent is not None and p50_tail is not None and p25_tail is not None:
                    confirmed = min(float(p50_recent), float(p50_tail), float(p25_tail) * 1.20)
                    if self._high_water_tps is None or confirmed > self._high_water_tps:
                        self._high_water_tps = confirmed

    @property
    def count(self) -> int:
        with self._lock:
            return int(self._seen)

    @property
    def high_water_tps(self) -> float | None:
        with self._lock:
            return self._high_water_tps

    @property
    def ewma_tps(self) -> float | None:
        with self._lock:
            return self._ewma_tps

    def recent_tps(self, quantile: float = 0.50) -> float | None:
        """Recency-aware streaming tok/s over the sliding window (default median)."""

        with self._lock:
            if len(self._recent) < self._min_samples:
                return None
            vals = list(self._recent)
        return _percentile(vals, quantile)

    def reference_tps(self) -> float | None:
        override = _env_baseline_stream_tps()
        if override is not None:
            return override
        with self._lock:
            if self._seen < self._min_samples:
                return None
            recent_vals = list(self._recent)
            reservoir_vals = list(self._reservoir)
            high_water = self._high_water_tps
        p50_recent = _percentile(recent_vals, 0.50)
        p50_reservoir = _percentile(reservoir_vals, 0.50)
        candidates = [v for v in (p50_recent, p50_reservoir, high_water) if v is not None]
        if not candidates:
            return None
        floor_tps = max(THROUGHPUT_REF_MIN_TPS, THROUGHPUT_NOMINAL_FLOOR_TPS)
        ref = max(candidates)
        return max(floor_tps, min(THROUGHPUT_REF_MAX_TPS, float(ref)))


_THROUGHPUT_LOCK = threading.Lock()
_THROUGHPUT_TRACKERS: dict[tuple[Any, ...], _ThroughputTracker] = {}


def _canonical_throughput_model(model: Any) -> str:
    """Canonicalize ``provider/model`` and bare ``model`` strings to a consistent tracker key."""

    raw = str(model or "").strip().lower()
    if not raw:
        return ""
    if "/" in raw:
        tail = raw.rsplit("/", 1)[-1].strip()
        if tail:
            return tail
    return raw


def _throughput_tracker_for(
    pool_key: tuple[str, str, int, str],
    model: str,
    concurrency: float | int | str | None = None,
) -> _ThroughputTracker:
    tier = _concurrency_tier(concurrency)
    key = (pool_key, _canonical_throughput_model(model), tier)
    with _THROUGHPUT_LOCK:
        tracker = _THROUGHPUT_TRACKERS.get(key)
        if tracker is None:
            tracker = _THROUGHPUT_TRACKERS[key] = _ThroughputTracker()
        return tracker


class _StreamAbortedError(OSError):
    """Raised when the gateway cuts a degenerate or runaway upstream stream early."""


class _SseProgressTracker:
    """Distinguishes substantive SSE payload bytes from keepalive comments and empty delta pings.

    Prevents hung upstream proxies that emit ``: keepalive`` comments or empty ``delta: {}`` heartbeats
    from resetting ``stream_timeout`` and hanging a session until ``STREAM_CALL_TIMEOUT`` (1200s).
    """

    def __init__(self) -> None:
        self._buf = ""
        self._pending_data_counted = 0
        self.semantic_events = 0
        self.semantic_chars = 0
        self.last_chunk_semantic_events = 0
        self.last_chunk_semantic_chars = 0

    @staticmethod
    def _semantic_delta_of(payload: str) -> tuple[int, int]:
        """Return ``(events, chars)`` of real semantic streaming deltas in an SSE ``data:`` payload.

        Counts non-empty ``content``, ``reasoning_content``/``reasoning``/``reasoning_text``,
        ``tool_calls``, ``function_call``, and Anthropic text/thinking/tool deltas; returns ``(0, 0)``
        for keepalive pings, empty ``delta: {}``, role-only deltas, ``usage``-only frames, and ``[DONE]``.
        """

        if not payload or payload == "[DONE]":
            return 0, 0
        try:
            event = json.loads(payload)
        except ValueError:
            return 0, 0
        if not isinstance(event, dict) or event.get("type") in ("ping", "keepalive"):
            return 0, 0
        chars = 0
        choices = event.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    for key in ("content", *REASONING_FIELDS):
                        val = delta.get(key)
                        if isinstance(val, str) and val:
                            chars += len(val)
                    tcalls = delta.get("tool_calls")
                    if isinstance(tcalls, list):
                        for tc in tcalls:
                            if not isinstance(tc, dict):
                                continue
                            fn = tc.get("function")
                            if isinstance(fn, dict):
                                for fkey in ("name", "arguments"):
                                    fval = fn.get(fkey)
                                    if isinstance(fval, str) and fval:
                                        chars += len(fval)
                            elif tc:
                                chars += 1
                    fnc = delta.get("function_call")
                    if isinstance(fnc, dict):
                        for fkey in ("name", "arguments"):
                            fval = fnc.get(fkey)
                            if isinstance(fval, str) and fval:
                                chars += len(fval)
                msg = choice.get("message")
                if isinstance(msg, dict):
                    for key in ("content", *REASONING_FIELDS):
                        val = msg.get(key)
                        if isinstance(val, str) and val:
                            chars += len(val)
                    if msg.get("tool_calls"):
                        chars += max(1, len(msg["tool_calls"]) if isinstance(msg["tool_calls"], list) else 1)
            return (1, chars) if chars > 0 else (0, 0)
        # Anthropic / OpenAI Responses structured deltas
        anth_delta = event.get("delta")
        if isinstance(anth_delta, dict):
            for key in ("text", "thinking", "partial_json", "content"):
                val = anth_delta.get(key)
                if isinstance(val, str) and val:
                    chars += len(val)
        elif isinstance(anth_delta, str) and anth_delta:
            ev_type = str(event.get("type") or "")
            if ev_type.startswith("response.") and ev_type.endswith(".delta"):
                chars += len(anth_delta)
        cblock = event.get("content_block")
        if isinstance(cblock, dict):
            if cblock.get("type") in ("tool_use", "server_tool_use"):
                chars += max(1, len(str(cblock.get("name") or "")))
            for key in ("text", "thinking"):
                val = cblock.get(key)
                if isinstance(val, str) and val:
                    chars += len(val)
        return (1, chars) if chars > 0 else (0, 0)

    @staticmethod
    def _data_line_is_substantive(payload: str) -> bool:
        if not payload:
            return False
        if payload == "[DONE]":
            return True
        try:
            event = json.loads(payload)
        except ValueError:
            return True  # non-JSON data payload (e.g. plain SSE text) counts as progress
        if not isinstance(event, dict):
            return True
        if event.get("error"):
            return True
        if event.get("type") == "ping":
            return False
        choices = event.get("choices")
        if isinstance(choices, list):
            if event.get("usage"):
                return True
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason"):
                    return True
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    for key in ("content", *REASONING_FIELDS):
                        val = delta.get(key)
                        if isinstance(val, str) and val:
                            return True
                    if delta.get("tool_calls") or delta.get("function_call"):
                        return True
                msg = choice.get("message")
                if isinstance(msg, dict) and (msg.get("content") or msg.get("tool_calls")):
                    return True
            return False
        # Anthropic / Responses / other structured SSE events
        for key in ("delta", "content_block", "message", "response", "item", "output", "usage"):
            val = event.get(key)
            if val:
                return True
        return bool(event.get("type") not in (None, "", "ping", "keepalive"))

    def feed(self, chunk: bytes) -> int:
        """Return count of substantive payload bytes added by ``chunk`` (0 for pure keepalive/empty pings)."""

        text = chunk.decode("utf-8", "replace")
        self._buf += text
        added = 0
        chunk_sem_events = 0
        chunk_sem_chars = 0
        if "\n" in self._buf:
            lines = self._buf.split("\n")
            self._buf = lines.pop()
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if not stripped or stripped.startswith(":"):
                    if idx == 0:
                        self._pending_data_counted = 0
                    continue
                if stripped.startswith("data:"):
                    payload = stripped[5:].strip()
                    if self._data_line_is_substantive(payload):
                        line_len = len(line.encode("utf-8", "replace")) + 1
                        if idx == 0 and self._pending_data_counted:
                            added += max(0, line_len - self._pending_data_counted)
                        else:
                            added += line_len
                        sev, sch = self._semantic_delta_of(payload)
                        chunk_sem_events += sev
                        chunk_sem_chars += sch
                elif not stripped.startswith(("event:", "id:", "retry:")):
                    added += len(line.encode("utf-8", "replace")) + 1
                if idx == 0:
                    self._pending_data_counted = 0
        # Large multi-packet `data:` line in progress (>256B cannot be a keepalive ping)
        rem_stripped = self._buf.lstrip()
        if rem_stripped.startswith("data:") and len(self._buf) >= 256:
            rem_bytes = len(self._buf.encode("utf-8", "replace"))
            if rem_bytes > self._pending_data_counted:
                added += rem_bytes - self._pending_data_counted
                self._pending_data_counted = rem_bytes
        self.last_chunk_semantic_events = chunk_sem_events
        self.last_chunk_semantic_chars = chunk_sem_chars
        self.semantic_events += chunk_sem_events
        self.semantic_chars += chunk_sem_chars
        return added


class _RepetitionBreaker:
    """Detects degenerate repeating token loops (e.g. ``carecarecare...``) on SSE streams in O(1) memory."""

    def __init__(self, *, max_period: int = 24, min_chars: int = 120, min_repeats: int = 12) -> None:
        self.max_period = max_period
        self.min_chars = min_chars
        self.min_repeats = min_repeats
        self._line_buf = ""
        self._tail = ""
        self._since_check = 0

    def feed(self, chunk: bytes) -> str | None:
        """Feed one raw SSE byte chunk; return a diagnostic message if a repeating loop is detected."""

        self._line_buf += chunk.decode("utf-8", "replace")
        if "\n" not in self._line_buf:
            return None
        lines = self._line_buf.split("\n")
        self._line_buf = lines.pop()
        added = []
        for line in lines:
            text = line.strip()
            if not text.startswith("data:"):
                continue
            payload = text[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            for choice in event.get("choices") or ():
                delta = (choice or {}).get("delta") or {}
                for key in ("content", *REASONING_FIELDS):
                    piece = delta.get(key)
                    if isinstance(piece, str) and piece:
                        added.append(piece)
        if not added:
            return None
        joined = "".join(added)
        self._tail = (self._tail + joined)[-512:]
        self._since_check += len(joined)
        if self._since_check < 48 or len(self._tail) < self.min_chars:
            return None
        self._since_check = 0
        return self._detect(self._tail)

    def _detect(self, tail: str) -> str | None:
        n = len(tail)
        for period in range(1, min(self.max_period, n // self.min_repeats) + 1):
            unit = tail[-period:]
            if not any(ch.isalnum() for ch in unit):
                continue  # ignore whitespace / markdown rule / indentation runs
            need = max(self.min_repeats, (self.min_chars + period - 1) // period)
            span = period * need
            if span > n:
                continue
            window = tail[-span:]
            if window == unit * need:
                return f"degenerate repetition loop ({unit!r} repeated {need}+ times)"
        return None


_NOOP_BASH_RE = re.compile(
    r"^\s*(?:(?:echo|printf|true|pwd|date|whoami|id|sleep)\b|:)(?:\s+[^|&;<>`$\n]{0,80})?\s*$",
    re.IGNORECASE,
)
_SLEEP_CMD_RE = re.compile(
    r"\bsleep\s+\d+(?:\.\d+)?[smhd]?\b",
    re.IGNORECASE,
)
_POLL_BASH_RE = re.compile(
    r"^\s*sleep\s+\d+(?:\.\d+)?[smhd]?"
    r"(?:\s*(?:&&|\|\||[;&|])\s*"
    r"(?:echo|printf|true|false|:|pwd|date|whoami|id|ls|ll|ps|pgrep|jobs|"
    r"cat|tail|head|wc|grep|egrep|fgrep|rg|stat|du|df|test|\[|awk|sed|cut|sort|tr|uniq|kill\s+-0)"
    r"\b[^\n]{0,160})*"
    r"\s*$",
    re.IGNORECASE,
)
_POLL_SEGMENT_CMD_RE = re.compile(
    r"^(?:sleep|echo|printf|true|false|:|pwd|date|whoami|id|ls|ll|ps|pgrep|jobs|"
    r"cat|tail|head|wc|grep|egrep|fgrep|rg|stat|du|df|test|\[|awk|sed|cut|sort|tr|uniq|kill\s+-0)\b",
    re.IGNORECASE,
)
_SAFE_REDIR_RE = re.compile(r"(?:(?:\b[12]|&)\s*)?>>?\s*/dev/null|\b2\s*>\s*&1\b")
_SHELL_SEG_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||[;|&])\s*")
_DIGIT_RUN_RE = re.compile(r"\d+")
_HEX_ADDR_RE = re.compile(r"0x[0-9a-f]+", re.IGNORECASE)
_WS_RUN_RE = re.compile(r"\s+")
_SHELL_TOOL_NAMES = frozenset({"bash", "shell", "sh", "exec", "run_command", "run_shell"})
_READ_ONLY_TOOL_NAMES = frozenset({"read", "read_file", "view_file", "cat", "list_dir", "ls", "glob", "grep"})
_EDIT_TOOLS = frozenset({
    "write", "edit", "write_file", "edit_file", "create_file", "patch", "apply_patch",
})
_EVAL_MILESTONE_TOOLS = frozenset({
    "evaluate_local",
    "submit",
    "keep_start",
    "check_candidate",
    "screen_templates",
    "train_standalone_model",
    "probe_pretrained_model",
    "dry_run_custom_trainer",
})
_MCP_PROGRESS_TOOLS = _EVAL_MILESTONE_TOOLS | frozenset({
    "scaffold_module",
    "reset_candidate",
    "install_model_package",
    "download_model_weights",
    "probe_method",
    "record_method",
    "run_module",
})
_EVOLVER_SESSION_TOOL_MARKERS = frozenset({
    "check_candidate",
    "screen_templates",
    "scaffold_module",
    "reset_candidate",
    "train_standalone_model",
    "probe_pretrained_model",
    "dry_run_custom_trainer",
})
_WRITE_OR_PROGRESS_TOOLS = _EDIT_TOOLS | _MCP_PROGRESS_TOOLS | frozenset({"note", "ask_expert"})
ZERO_PROGRESS_SHELL_WARN_TURNS = 30
ZERO_PROGRESS_SHELL_HARD_WARN_TURNS = 45
ZERO_PROGRESS_SHELL_ABORT_TURNS = 60
POST_EVAL_SHELL_ABORT_TURNS = 120
_SCRATCH_PATH_SUFFIXES = (".log", ".tmp", ".out", ".err", ".bak")
_EPISODE_CODE_PATH_MARKERS = (
    "predictor.py",
    "submission/",
    "modules/",
    "template/",
    "ecotk/",
    "hooks/",
)
_EVOLVER_CODE_PATH_MARKERS = (
    *_EPISODE_CODE_PATH_MARKERS,
    "candidates/",
    "proposals/",
    "memory/",
    "agents.md",
    "harness.toml",
)


def _extract_edit_path(raw_args: str) -> str:
    if not raw_args:
        return ""
    try:
        parsed = json.loads(raw_args)
    except ValueError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    for key in ("path", "file_path", "filePath", "filename", "file", "target_file", "TargetFile", "Path"):
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _is_scratch_path(norm_path: str) -> bool:
    if not norm_path:
        return False
    stripped = norm_path.lstrip("./")
    return bool(
        norm_path.startswith("/tmp/")
        or stripped.startswith("tmp/")
        or "/tmp/" in norm_path
        or norm_path.endswith(_SCRATCH_PATH_SUFFIXES)
    )


def _is_code_progress_edit(short_name: str, raw_args: str, *, is_evolver: bool = False) -> bool:
    """Return True when an edit/write tool call modifies real workspace code rather than throwaway scratch."""

    if short_name not in _EDIT_TOOLS:
        return False
    raw_path = _extract_edit_path(raw_args)
    markers = _EVOLVER_CODE_PATH_MARKERS if is_evolver else _EPISODE_CODE_PATH_MARKERS
    if raw_path:
        norm = raw_path.replace("\\", "/").strip().lower()
        if _is_scratch_path(norm):
            return False
        if any(m in norm for m in markers):
            return True
        return bool(is_evolver and (norm.endswith(".py") or norm.endswith(".toml")))
    if short_name in ("patch", "apply_patch") and raw_args:
        low = raw_args.replace("\\", "/").lower()
        return any(m in low for m in markers)
    return False
_TOOL_ERROR_PREFIX_RE = re.compile(
    r"^\s*(?:tool\s+result\s*\([^)]*\)\s*:?\s*)?"
    r"(?:\[?\s*error\s*\]?\s*:|toolerror\s*:|tool\s+error\s*:|failed\s*:|"
    r"command\s+failed\b|execution\s+failed\b|traceback\s+\(most\s+recent\s+call\s+last\)\s*:|"
    r"permission\s+denied\b|file\s+not\s+found\b|no\s+such\s+file\b|old_string\s+not\s+found\b|"
    r"invalid\s+arguments?\b|❌)",
    re.IGNORECASE,
)
_NONZERO_EXIT_RE = re.compile(
    r"\b(?:exit\s*(?:code|status)|exited\s+with\s+(?:code|status)|return\s*code)\s*[:=]?\s*(-?[1-9]\d*)\b",
    re.IGNORECASE,
)
_EXCEPTION_LINE_RE = re.compile(
    r"^\s*(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))\s*:\s*.+$"
)
_SHELL_ERROR_PHRASE_RE = re.compile(
    r"\b(?:no\s+such\s+file\s+or\s+directory|command\s+not\s+found|permission\s+denied|"
    r"read-only\s+file\s+system|operation\s+not\s+permitted|old_string\s+not\s+found|"
    r"not\s+found\s+in\s+file|syntax\s+error\s+near)\b",
    re.IGNORECASE,
)


def _is_polling_bash(cmd: str) -> bool:
    """Return True for single-line ``sleep`` or compound ``sleep`` + passive inspection polling commands."""

    stripped = cmd.strip()
    if not stripped or "\n" in stripped or len(stripped) > 320:
        return False
    cleaned = _SAFE_REDIR_RE.sub("", stripped)
    if ">" in cleaned or "`" in cleaned or "$(" in cleaned:
        return False
    if _POLL_BASH_RE.match(cleaned):
        return True
    if not _SLEEP_CMD_RE.search(cleaned):
        return False
    segments = [seg.strip() for seg in _SHELL_SEG_SPLIT_RE.split(cleaned) if seg.strip()]
    return bool(segments) and all(bool(_POLL_SEGMENT_CMD_RE.match(seg)) for seg in segments)


def _is_noop_bash(cmd: str) -> bool:
    """Return True for pure no-op shell commands (``true``, ``echo ok``, ``:``, bare ``sleep``)
    including chained pure no-ops (``true && echo .``), while strictly excluding file writes,
    subshells, compound inspection polls (``sleep 30 && ps``), and all substantive commands."""

    stripped = cmd.strip()
    if not stripped or "\n" in stripped or len(stripped) > 320:
        return False
    cleaned = _SAFE_REDIR_RE.sub("", stripped)
    if ">" in cleaned or "`" in cleaned or "$(" in cleaned:
        return False
    if _NOOP_BASH_RE.match(cleaned):
        return True
    if not _SHELL_SEG_SPLIT_RE.search(cleaned):
        return False
    segments = [seg.strip() for seg in _SHELL_SEG_SPLIT_RE.split(cleaned) if seg.strip()]
    return bool(segments) and all(bool(_NOOP_BASH_RE.match(seg)) for seg in segments)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, sort_keys=True, ensure_ascii=False)
    return "" if content is None else str(content)


def _classify_tool_error(short_name: str, text: str, *, explicit_error: bool = False) -> tuple[bool, str]:
    """Detect whether a tool result represents a failing error and return a normalized error signature."""

    stripped = text.strip()
    is_err = bool(explicit_error)
    if not is_err and stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                if (
                    parsed.get("error")
                    or parsed.get("is_error") is True
                    or parsed.get("ok") is False
                    or str(parsed.get("status") or "").strip().lower() in ("error", "failed", "failure")
                ):
                    is_err = True
                else:
                    ec = parsed.get("exit_code")
                    if isinstance(ec, int) and not isinstance(ec, bool) and ec != 0:
                        is_err = True
        except ValueError:
            pass
    if not is_err and stripped:
        if _TOOL_ERROR_PREFIX_RE.search(stripped):
            is_err = True
        elif short_name not in _READ_ONLY_TOOL_NAMES:
            if _NONZERO_EXIT_RE.search(stripped) or "Traceback (most recent call last):" in stripped:
                is_err = True
            else:
                lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
                tail_line = lines[-1] if lines else ""
                if _EXCEPTION_LINE_RE.match(tail_line) or (
                    len(stripped) <= 600 and _SHELL_ERROR_PHRASE_RE.search(stripped)
                ):
                    is_err = True
    if not is_err:
        return False, ""
    norm = _WS_RUN_RE.sub(" ", _DIGIT_RUN_RE.sub("#", _HEX_ADDR_RE.sub("0x#", stripped.lower()))).strip()
    err_hash = hashlib.sha256(norm.encode("utf-8", "replace")).hexdigest()[:12]
    return True, f"{norm[:120]}#{err_hash}"


def _extract_trailing_tool_outcomes(request: Any) -> list[tuple[str, str, bool, str]]:
    """Extract the most recent assistant tool call -> tool result outcomes from a chat request payload.

    Returns a list of ``(tool_name, raw_args, is_error, error_sig)`` for the trailing tool turn only,
    supporting both OpenAI (``role='tool'``) and Anthropic (``tool_result`` blocks) message formats.
    """

    if not isinstance(request, dict):
        return []
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return []

    # Locate the last assistant message that issued tool calls.
    asst_idx: int | None = None
    call_map: dict[str, tuple[str, str]] = {}
    ordered_calls: list[tuple[str, str, str]] = []
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or tc.get("name") or "").strip()
                if not name:
                    continue
                args = fn.get("arguments")
                arg_str = args if isinstance(args, str) else json.dumps(args, sort_keys=True, ensure_ascii=False)
                cid = str(tc.get("id") or "")
                ordered_calls.append((cid, name, arg_str or ""))
                if cid:
                    call_map[cid] = (name, arg_str or "")
        content = msg.get("content")
        if not ordered_calls and isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") in ("tool_use", "server_tool_use"):
                    name = str(item.get("name") or "").strip()
                    if not name:
                        continue
                    inp = item.get("input")
                    arg_str = inp if isinstance(inp, str) else json.dumps(inp, sort_keys=True, ensure_ascii=False)
                    cid = str(item.get("id") or "")
                    ordered_calls.append((cid, name, arg_str or ""))
                    if cid:
                        call_map[cid] = (name, arg_str or "")
        if ordered_calls:
            asst_idx = idx
            break
    if asst_idx is None:
        return []

    outcomes: list[tuple[str, str, bool, str]] = []
    fallback_pos = 0
    for msg in messages[asst_idx + 1 :]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            pair = call_map.get(cid)
            if pair is None and fallback_pos < len(ordered_calls):
                _, name_f, args_f = ordered_calls[fallback_pos]
                pair = (name_f, args_f)
            fallback_pos += 1
            if pair is None:
                continue
            name, arg_str = pair
            short = name.lower().split("__")[-1].split(":")[-1]
            txt = _content_to_text(msg.get("content"))
            is_err, err_sig = _classify_tool_error(short, txt, explicit_error=bool(msg.get("is_error")))
            outcomes.append((name, arg_str, is_err, err_sig))
        elif role == "user" and isinstance(msg.get("content"), list):
            for item in msg["content"]:
                if not isinstance(item, dict) or item.get("type") != "tool_result":
                    continue
                cid = str(item.get("tool_use_id") or "")
                pair = call_map.get(cid)
                if pair is None and fallback_pos < len(ordered_calls):
                    _, name_f, args_f = ordered_calls[fallback_pos]
                    pair = (name_f, args_f)
                fallback_pos += 1
                if pair is None:
                    continue
                name, arg_str = pair
                short = name.lower().split("__")[-1].split(":")[-1]
                txt = _content_to_text(item.get("content"))
                is_err, err_sig = _classify_tool_error(short, txt, explicit_error=bool(item.get("is_error")))
                outcomes.append((name, arg_str, is_err, err_sig))
    return outcomes


def _extract_trailing_tool_output_hash(request: Any) -> str | None:
    """Return a normalized content hash of the trailing tool result(s) in ``request``, or None if absent."""

    if not isinstance(request, dict):
        return None
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    pieces: list[str] = []
    idx = len(messages) - 1
    while idx >= 0 and isinstance(messages[idx], dict):
        msg = messages[idx]
        role = msg.get("role")
        if role == "tool":
            pieces.append(_content_to_text(msg.get("content")))
            idx -= 1
            continue
        if role == "user" and isinstance(msg.get("content"), list):
            found_tr = False
            for item in msg["content"]:
                if isinstance(item, dict) and item.get("type") == "tool_result":
                    found_tr = True
                    pieces.append(_content_to_text(item.get("content")))
            if found_tr:
                idx -= 1
                continue
        break
    if not pieces:
        return None
    pieces.reverse()
    joined = _WS_RUN_RE.sub(" ", "\n".join(pieces)).strip()
    return hashlib.sha256(joined.encode("utf-8", "replace")).hexdigest()[:16]


def _extract_request_tool_names(request: Any) -> list[str]:
    """Extract declared tool names from an OpenAI or Anthropic/Responses chat request payload."""

    if not isinstance(request, dict):
        return []
    raw_tools = request.get("tools")
    if not isinstance(raw_tools, list):
        return []
    names: list[str] = []
    for item in raw_tools:
        if not isinstance(item, dict):
            continue
        name = ""
        fn = item.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            name = fn["name"].strip()
        elif isinstance(item.get("name"), str):
            name = item["name"].strip()
        if name:
            names.append(name)
    return names


def _inject_tool_hint(request: Any, hint: str) -> dict[str, Any] | None:
    """Return a shallow-copied chat request with ``hint`` appended to the trailing tool result (or user message)."""

    if not isinstance(request, dict) or not hint:
        return None
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict):
        return None
    role = last.get("role")
    new_last: dict[str, Any] | None = None
    if role == "tool":
        content = last.get("content")
        if isinstance(content, str):
            new_last = {**last, "content": f"{content}\n\n{hint}" if content else hint}
        elif isinstance(content, list):
            new_last = {**last, "content": [*content, {"type": "text", "text": f"\n\n{hint}"}]}
        elif content is None:
            new_last = {**last, "content": hint}
    elif role == "user":
        content = last.get("content")
        if isinstance(content, list):
            new_blocks = list(content)
            injected = False
            for idx in range(len(new_blocks) - 1, -1, -1):
                blk = new_blocks[idx]
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    blk_content = blk.get("content")
                    if isinstance(blk_content, str):
                        new_blocks[idx] = {**blk, "content": f"{blk_content}\n\n{hint}" if blk_content else hint}
                    elif isinstance(blk_content, list):
                        new_blocks[idx] = {**blk, "content": [*blk_content, {"type": "text", "text": f"\n\n{hint}"}]}
                    elif blk_content is None:
                        new_blocks[idx] = {**blk, "content": hint}
                    else:
                        continue
                    injected = True
                    break
            if injected:
                new_last = {**last, "content": new_blocks}
            else:
                new_last = {**last, "content": [*new_blocks, {"type": "text", "text": f"\n\n{hint}"}]}
        elif isinstance(content, str):
            new_last = {**last, "content": f"{content}\n\n{hint}" if content else hint}
    if new_last is None:
        return None
    new_messages = [*messages[:-1], new_last]
    return {**request, "messages": new_messages}


def _inject_hard_tool_error(request: Any, error_text: str) -> dict[str, Any] | None:
    """Replace the trailing tool result with a hard synthetic tool-call execution refusal error.

    Unlike passive ``_inject_tool_hint`` (which appends a soft notice onto fake-success stdout),
    this discards any benign no-op output, marks Anthropic ``tool_result`` blocks ``is_error=True``,
    and delivers an unmistakable hard error payload to break consecutive no-op bash loops.
    """

    if not isinstance(request, dict) or not error_text:
        return None
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict):
        return None
    role = last.get("role")
    new_last: dict[str, Any] | None = None
    if role == "tool":
        content = last.get("content")
        if isinstance(content, list):
            new_last = {**last, "content": [{"type": "text", "text": error_text}]}
        else:
            new_last = {**last, "content": error_text}
    elif role == "user":
        content = last.get("content")
        if isinstance(content, list):
            new_blocks = list(content)
            replaced = False
            for idx in range(len(new_blocks) - 1, -1, -1):
                blk = new_blocks[idx]
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    blk_content = blk.get("content")
                    if isinstance(blk_content, list):
                        new_blocks[idx] = {
                            **blk,
                            "is_error": True,
                            "content": [{"type": "text", "text": error_text}],
                        }
                    else:
                        new_blocks[idx] = {**blk, "is_error": True, "content": error_text}
                    replaced = True
                    break
            if replaced:
                new_last = {**last, "content": new_blocks}
            else:
                new_last = {**last, "content": [*new_blocks, {"type": "text", "text": f"\n\n{error_text}"}]}
        elif isinstance(content, str):
            new_last = {**last, "content": f"{content}\n\n{error_text}" if content else error_text}
    if new_last is None:
        return None
    new_messages = [*messages[:-1], new_last]
    return {**request, "messages": new_messages}


def _trailing_non_mcp_tool_turn(request: Any, *, mcp_prefix: str = MCP_TOOL_PREFIX) -> bool:
    """Return True when ``request`` ends with one or more non-MCP tool results (e.g. ``bash`` loops)."""

    if not isinstance(request, dict):
        return False
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    last = messages[-1]
    if not isinstance(last, dict):
        return False
    prefix_low = str(mcp_prefix or MCP_TOOL_PREFIX).lower()
    role = last.get("role")
    if role == "tool":
        trailing_tools: list[dict[str, Any]] = []
        idx = len(messages) - 1
        while idx >= 0 and isinstance(messages[idx], dict) and messages[idx].get("role") == "tool":
            trailing_tools.append(messages[idx])
            idx -= 1
        id_to_name: dict[str, str] = {}
        if idx >= 0 and isinstance(messages[idx], dict) and messages[idx].get("role") == "assistant":
            for tc in messages[idx].get("tool_calls") or ():
                if not isinstance(tc, dict):
                    continue
                tc_id = tc.get("id")
                fn = tc.get("function") or {}
                tc_name = str(
                    (fn.get("name") if isinstance(fn, dict) else None) or tc.get("name") or ""
                ).strip()
                if isinstance(tc_id, str) and tc_id and tc_name:
                    id_to_name[tc_id] = tc_name
        for msg in trailing_tools:
            name = str(msg.get("name") or "").strip()
            if not name:
                tc_id = msg.get("tool_call_id")
                if isinstance(tc_id, str):
                    name = id_to_name.get(tc_id, "")
            if name and name.lower().startswith(prefix_low):
                return False
        return True
    if role == "user" and isinstance(last.get("content"), list):
        tool_use_ids: list[str] = []
        has_tool_result = False
        for blk in last["content"]:
            if isinstance(blk, dict) and blk.get("type") == "tool_result":
                has_tool_result = True
                tu_id = blk.get("tool_use_id")
                if isinstance(tu_id, str) and tu_id:
                    tool_use_ids.append(tu_id)
        if not has_tool_result:
            return False
        id_to_name_anth: dict[str, str] = {}
        if len(messages) >= 2 and isinstance(messages[-2], dict) and messages[-2].get("role") == "assistant":
            prev_content = messages[-2].get("content")
            if isinstance(prev_content, list):
                for item in prev_content:
                    if isinstance(item, dict) and item.get("type") in ("tool_use", "server_tool_use"):
                        item_id = item.get("id")
                        item_name = str(item.get("name") or "").strip()
                        if isinstance(item_id, str) and item_id and item_name:
                            id_to_name_anth[item_id] = item_name
        return all(not id_to_name_anth.get(tu_id, "").lower().startswith(prefix_low) for tu_id in tool_use_ids)
    return False


def _extract_reply_tool_calls(reply: Any) -> list[tuple[str, str]]:
    """Extract normalized ``(tool_name, raw_args)`` pairs from an assembled gateway reply."""

    if not isinstance(reply, dict):
        return []
    msg = reply.get("message")
    if not isinstance(msg, dict):
        choices = reply.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
    out: list[tuple[str, str]] = []
    if isinstance(msg, dict):
        for tc in msg.get("tool_calls") or ():
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            if isinstance(fn, dict):
                name = str(fn.get("name") or tc.get("name") or "").strip()
                args = fn.get("arguments")
                arg_str = args if isinstance(args, str) else json.dumps(args, sort_keys=True, ensure_ascii=False)
                if name:
                    out.append((name, arg_str or ""))
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") in ("tool_use", "server_tool_use"):
                    name = str(item.get("name") or "").strip()
                    inp = item.get("input")
                    arg_str = inp if isinstance(inp, str) else json.dumps(inp, sort_keys=True, ensure_ascii=False)
                    if name:
                        out.append((name, arg_str or ""))
    return out


def _normalize_thread_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") if isinstance(item.get("text"), str) else item.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
                else:
                    parts.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, sort_keys=True, ensure_ascii=False)
    return ""


def _conversation_system_key(request: Any) -> str | None:
    """Compaction-resilient thread identity derived from system prompt(s) + declared tool schema.

    Stable when the agent host compacts conversation history (replacing ``first_user`` while keeping
    the system prompt and tool set intact), yet cleanly distinguishes spawned subagents (different
    system prompt) and depth-limited forked subagents (different tool set lacking spawn/fork).
    """

    if not isinstance(request, dict):
        return None
    sys_parts: list[str] = []
    top_sys = request.get("system")
    if top_sys is not None:
        norm_top = _normalize_thread_content(top_sys).strip()
        if norm_top:
            sys_parts.append(norm_top)
    raw_msgs = request.get("messages")
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in ("system", "developer"):
                norm = _normalize_thread_content(msg.get("content")).strip()
                if norm:
                    sys_parts.append(norm)
    if not sys_parts:
        return None
    tool_names = sorted(set(_extract_request_tool_names(request)))
    if not tool_names:
        return None
    payload = json.dumps({"system": sys_parts, "tools": tool_names}, sort_keys=True, ensure_ascii=False)
    return "sys:" + hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:16]


def _conversation_thread_key(request: Any) -> str:
    """Stable per-conversation key derived from system prompt(s), first user message, and declared tools.

    Isolates concurrent subagent threads (including depth-1 forked subagents sharing system + first_user
    with a reduced tool schema) from the main agent's ``_ToolLoopBreaker`` state while preserving
    ``"__default__"`` for synthetic requests lacking ``messages``.
    """

    if not isinstance(request, dict):
        return "__default__"
    sys_parts: list[str] = []
    top_sys = request.get("system")
    if top_sys is not None:
        norm_top = _normalize_thread_content(top_sys).strip()
        if norm_top:
            sys_parts.append(norm_top)
    raw_msgs = request.get("messages")
    first_user = ""
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in ("system", "developer"):
                norm = _normalize_thread_content(msg.get("content")).strip()
                if norm:
                    sys_parts.append(norm)
            elif role == "user" and not first_user:
                first_user = _normalize_thread_content(msg.get("content")).strip()
                break
    if not sys_parts and not first_user:
        return "__default__"
    tool_names = sorted(set(_extract_request_tool_names(request)))
    payload_obj: dict[str, Any] = {"system": sys_parts, "first_user": first_user}
    if tool_names:
        payload_obj["tools"] = tool_names
    payload = json.dumps(payload_obj, sort_keys=True, ensure_ascii=False)
    return "thread:" + hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:16]


def _sse_turn_fingerprint(request: Any) -> str:
    """Stable fingerprint of the current turn (message count + trailing message) to distinguish
    same-turn retries after an SSE repetition abort from brand-new subsequent turns."""

    if not isinstance(request, dict):
        return ""
    raw_msgs = request.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return ""
    last = raw_msgs[-1]
    role = str(last.get("role") or "") if isinstance(last, dict) else ""
    body = _normalize_thread_content(last.get("content")) if isinstance(last, dict) else str(last)
    payload = f"{len(raw_msgs)}:{role}:{body[-512:]}"
    return hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:16]


class _ToolLoopBreaker:
    """Detects runaway repetitive / no-op / polling / action-error tool-call loops across consecutive turns.

    Catches degeneracies like repeating ``bash: echo m1``, ``echo m2``, ..., ``sleep 30 && ps`` polling
    loops (both turn count and cumulative wall-clock ``>= 180s``), and OpenHands-style repeated identical
    failing Action-Error streaks that otherwise burn through the session budget without making progress.
    """

    def __init__(
        self,
        *,
        repeat_threshold: int = 10,
        noop_threshold: int = 3,
        poll_wall_seconds: float = 180.0,
        poll_turn_threshold: int = 8,
        error_repeat_threshold: int = 3,
        edit_oscillation_cycles: int = 3,
        zero_progress_shell_warn_turns: int = ZERO_PROGRESS_SHELL_WARN_TURNS,
        zero_progress_shell_hard_warn_turns: int = ZERO_PROGRESS_SHELL_HARD_WARN_TURNS,
        zero_progress_shell_abort_turns: int = ZERO_PROGRESS_SHELL_ABORT_TURNS,
        post_eval_shell_abort_turns: int = POST_EVAL_SHELL_ABORT_TURNS,
        eval_progress_callback: Callable[[], bool] | None = None,
        session_kind: str = "auto",
    ) -> None:
        self.repeat_threshold = max(3, int(repeat_threshold))
        self.noop_threshold = max(2, int(noop_threshold))
        self.poll_wall_seconds = max(1.0, float(poll_wall_seconds))
        self.poll_turn_threshold = max(3, int(poll_turn_threshold))
        self.error_repeat_threshold = max(2, int(error_repeat_threshold))
        self.edit_oscillation_cycles = max(2, int(edit_oscillation_cycles))
        self.zero_progress_shell_abort_turns = max(3, int(zero_progress_shell_abort_turns))
        self.post_eval_shell_abort_turns = max(
            self.zero_progress_shell_abort_turns, int(post_eval_shell_abort_turns)
        )
        self.zero_progress_shell_warn_turns = max(
            1, min(int(zero_progress_shell_warn_turns), self.zero_progress_shell_abort_turns - 1)
        )
        self.zero_progress_shell_hard_warn_turns = max(
            self.zero_progress_shell_warn_turns,
            min(int(zero_progress_shell_hard_warn_turns), self.zero_progress_shell_abort_turns - 1),
        )
        self._eval_progress_callback: Callable[[], bool] | None = eval_progress_callback
        self._session_kind: str = str(session_kind or "auto").strip().lower()
        self._is_evolver_session: bool = self._session_kind == "evolver"
        self._has_eval_progress: bool = False
        self._turns_since_progress: int = 0
        self._shell_warn_level: int = 0
        self._history: collections.deque[tuple[str, bool, bool]] = collections.deque(
            maxlen=max(self.repeat_threshold, self.poll_turn_threshold, 16)
        )
        self._edit_history: collections.deque[str] = collections.deque(
            maxlen=max(2 * self.edit_oscillation_cycles + 4, 16)
        )
        self._poll_streak_start: float | None = None
        self._poll_streak_count: int = 0
        self._last_poll_output_hash: str | None = None
        self._error_streak_sig: tuple[str, str] | None = None
        self._error_streak_count: int = 0
        self._error_hint_emitted_for_sig: tuple[str, str] | None = None
        self._edit_osc_hint_emitted: bool = False
        self._pending_hint: str | None = None
        self._pending_hint_kind: str = ""
        self._hint_emitted_for_streak: bool = False

    def reset(self) -> None:
        self._history.clear()
        self._edit_history.clear()
        self._reset_poll()
        self._reset_error()
        self._reset_noop_hint()
        self._reset_shell_progress_streak()
        self._edit_osc_hint_emitted = False

    def _reset_shell_progress_streak(self) -> None:
        self._turns_since_progress = 0
        self._shell_warn_level = 0
        if self._pending_hint_kind in ("zero_progress_shell_warn", "zero_progress_shell_hard_warn"):
            self._pending_hint = None
            self._pending_hint_kind = ""

    @property
    def turns_since_progress(self) -> int:
        return self._turns_since_progress

    def set_eval_progress_callback(
        self,
        callback: Callable[[], bool] | None,
        *,
        session_kind: str | None = None,
    ) -> None:
        self._eval_progress_callback = callback
        if session_kind is not None:
            self._session_kind = str(session_kind or "auto").strip().lower()
            if self._session_kind == "evolver":
                self._is_evolver_session = True
            elif self._session_kind == "episode":
                self._is_evolver_session = False

    def _effective_shell_budget(self) -> tuple[int, int, int]:
        cb_has_eval = False
        cb = self._eval_progress_callback
        if callable(cb):
            with contextlib.suppress(Exception):
                cb_has_eval = bool(cb())
        elevated = bool(self._is_evolver_session or self._has_eval_progress or cb_has_eval)
        if elevated:
            abort_n = self.post_eval_shell_abort_turns
            if abort_n <= self.zero_progress_shell_abort_turns:
                return (
                    self.zero_progress_shell_warn_turns,
                    self.zero_progress_shell_hard_warn_turns,
                    abort_n,
                )
            warn_n = max(self.zero_progress_shell_warn_turns, min(abort_n - 2, round(abort_n * 0.5)))
            hard_n = max(warn_n + 1, min(abort_n - 1, round(abort_n * 0.75)))
            return warn_n, hard_n, abort_n
        return (
            self.zero_progress_shell_warn_turns,
            self.zero_progress_shell_hard_warn_turns,
            self.zero_progress_shell_abort_turns,
        )

    def _maybe_schedule_shell_budget_hint(self, warn_n: int, hard_n: int, abort_n: int) -> None:
        # Never overwrite a higher-priority hard error / error / poll / repeat / edit_osc notice.
        if self._pending_hint_kind in ("noop_hard_error", "error", "poll", "repeat", "edit_osc"):
            return
        n = self._turns_since_progress
        remaining = max(1, abort_n - n)
        action_guide = (
            "edit candidate/module code and run mcp__ecogym__check_candidate or mcp__ecogym__screen_templates"
            if self._is_evolver_session
            else "apply your best change to submission/predictor.py and run mcp__ecogym__evaluate_local "
            "(or mcp__ecogym__submit / mcp__ecogym__keep_start)"
        )
        if n >= hard_n and self._shell_warn_level < 2:
            self._shell_warn_level = 2
            self._pending_hint = (
                f"WARNING [zero_progress_shell_loop] [ecogym notice]: You have executed {n} consecutive "
                f"shell-only turns without any evaluation, submission, or code-edit progress "
                f"(abort limit: {abort_n}; {remaining} shell turns left). "
                f"STOP pure bash iteration immediately — {action_guide}, or this session will be aborted."
            )
            self._pending_hint_kind = "zero_progress_shell_hard_warn"
        elif n >= warn_n and self._shell_warn_level < 1:
            self._shell_warn_level = 1
            self._pending_hint = (
                f"[ecogym notice] You have executed {n} consecutive shell-only turns without any "
                f"evaluation, submission, or code-edit progress (abort limit: {abort_n}). "
                f"Wrap up shell inspection soon and {action_guide}."
            )
            self._pending_hint_kind = "zero_progress_shell_warn"

    @property
    def pending_hint(self) -> str | None:
        return self._pending_hint

    @property
    def pending_hint_kind(self) -> str:
        return self._pending_hint_kind

    def consume_hint(self) -> str | None:
        hint = self._pending_hint
        self._pending_hint = None
        self._pending_hint_kind = ""
        return hint

    def consume_intervention(self) -> tuple[str | None, str]:
        hint = self._pending_hint
        kind = self._pending_hint_kind
        self._pending_hint = None
        self._pending_hint_kind = ""
        return hint, kind

    @staticmethod
    def _extract_cmd_text(raw_args: str) -> str:
        cmd_text = raw_args
        if raw_args:
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    for key in ("command", "cmd", "CommandLine", "script"):
                        val = parsed.get(key)
                        if isinstance(val, str):
                            return val
            except ValueError:
                pass
        return cmd_text

    @staticmethod
    def _extract_workdir(raw_args: str) -> str:
        if raw_args:
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    for key in ("workdir", "cwd", "Cwd", "working_directory", "dir"):
                        val = parsed.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
            except ValueError:
                pass
        return ""

    @classmethod
    def _exact_action_sig(cls, name: str, raw_args: str) -> str:
        short_name = name.lower().split("__")[-1].split(":")[-1]
        body = cls._extract_cmd_text(raw_args).strip()
        if raw_args:
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    has_cmd = any(isinstance(parsed.get(k), str) for k in ("command", "cmd", "CommandLine", "script"))
                    if has_cmd:
                        wd = cls._extract_workdir(raw_args)
                        if wd:
                            body = f"[wd={wd}] {body}"
                    else:
                        body = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
            except ValueError:
                pass
        norm_full = _WS_RUN_RE.sub(" ", body)
        body_hash = hashlib.sha256(norm_full.encode("utf-8", "replace")).hexdigest()[:12]
        return f"{short_name}:{norm_full[:120]}#{body_hash}"

    @classmethod
    def _normalize_call(cls, name: str, raw_args: str) -> tuple[str, bool, bool, bool]:
        lname = name.lower()
        short_name = lname.split("__")[-1].split(":")[-1]
        is_progress = short_name in _WRITE_OR_PROGRESS_TOOLS or "submit" in short_name or "evaluate" in short_name
        stripped = cls._extract_cmd_text(raw_args).strip()
        wd = cls._extract_workdir(raw_args)
        is_shell = short_name in _SHELL_TOOL_NAMES
        is_poll = is_shell and _is_polling_bash(stripped)
        # Pure no-ops (echo/printf/true/pwd/date/whoami/id/: and bare ``sleep N`` with no inspection
        # pipeline) stay decoupled from compound polling commands (``sleep N && tail/ps/ls/...``).
        is_noop = is_shell and _is_noop_bash(stripped)
        if not is_noop and not is_poll:
            # Preserve exact normalized arguments (including digits!) for all non-noop/non-poll calls
            # so numbered scripts (exp1.py..exp10.py), paginated reads, and sed line ranges stay distinct.
            scoped = f"[wd={wd}] {stripped}" if (is_shell and wd) else stripped
            norm_full = _WS_RUN_RE.sub(" ", scoped)
            body_hash = hashlib.sha256(norm_full.encode("utf-8", "replace")).hexdigest()[:12]
            return f"{short_name}:{norm_full[:120]}#{body_hash}", False, False, is_progress
        skeleton_src = f"[wd={wd}] {stripped}" if (is_shell and wd and not is_noop and not is_poll) else stripped
        skeleton = _WS_RUN_RE.sub(" ", _DIGIT_RUN_RE.sub("#", skeleton_src))[:160]
        return f"{short_name}:{skeleton}", is_noop, is_poll, is_progress

    def _reset_poll(self) -> None:
        self._poll_streak_start = None
        self._poll_streak_count = 0
        self._last_poll_output_hash = None

    def _detect_edit_oscillation(self) -> str | None:
        span = 2 * self.edit_oscillation_cycles
        if len(self._edit_history) < span:
            return None
        recent = list(self._edit_history)[-span:]
        a, b = recent[0], recent[1]
        if all(recent[idx] == (a if idx % 2 == 0 else b) for idx in range(span)):
            if a == b:
                return (
                    f"degenerate repeated edit oscillation loop ({a[:80]!r} repeated "
                    f"{span} consecutive edit turns)"
                )
            return (
                f"degenerate edit oscillation tool-call loop (A<->B edit cycle repeated "
                f"{self.edit_oscillation_cycles} consecutive times)"
            )
        return None

    def _maybe_schedule_edit_oscillation_hint(self) -> None:
        warn_cycles = self.edit_oscillation_cycles - 1
        if warn_cycles < 2 or self._edit_osc_hint_emitted:
            return
        span = 2 * warn_cycles
        if len(self._edit_history) < span:
            return
        recent = list(self._edit_history)[-span:]
        a, b = recent[0], recent[1]
        if all(recent[idx] == (a if idx % 2 == 0 else b) for idx in range(span)):
            self._edit_osc_hint_emitted = True
            self._pending_hint = (
                f"[ecogym notice] You repeated the same edit oscillation cycle {warn_cycles} consecutive times. "
                "Stop toggling identical edits — try a genuinely different change, run mcp__ecogym__evaluate_local, "
                "or call mcp__ecogym__keep_start if no improvement beats the baseline; "
                "another identical edit cycle will abort the session."
            )
            self._pending_hint_kind = "edit_osc"
        else:
            self._edit_osc_hint_emitted = False

    def _reset_error(self) -> None:
        self._error_streak_sig = None
        self._error_streak_count = 0
        self._error_hint_emitted_for_sig = None
        if self._pending_hint_kind == "error":
            self._pending_hint = None
            self._pending_hint_kind = ""

    def _reset_noop_hint(self) -> None:
        if self._pending_hint_kind in ("", "noop", "noop_hard_error", "poll", "repeat"):
            self._pending_hint = None
            self._pending_hint_kind = ""
        self._hint_emitted_for_streak = False

    def _observe_request_outcomes(
        self,
        request: Any,
        *,
        next_action_sig: str | None = None,
    ) -> str | None:
        outcomes = _extract_trailing_tool_outcomes(request)
        if not outcomes:
            return None
        # Only track pure-failure turns; any succeeding tool result breaks an action-error loop.
        if any(not is_err for _n, _a, is_err, _e in outcomes):
            self._reset_error()
            return None
        action_sigs = [self._exact_action_sig(name, raw_args) for name, raw_args, _e, _es in outcomes]
        err_sigs = [err_sig for _n, _a, _e, err_sig in outcomes]
        pair = ("|".join(action_sigs), "|".join(err_sigs))
        if pair == self._error_streak_sig:
            self._error_streak_count += 1
        else:
            self._error_streak_sig = pair
            self._error_streak_count = 1
        if self._error_streak_count >= self.error_repeat_threshold:
            # Do not abort when the agent's new reply already changed its next tool call away
            # from the failing action signature (e.g. adding/fixing bash workdir or arguments).
            if next_action_sig is not None and next_action_sig != pair[0]:
                self._reset_error()
                return None
            return (
                f"degenerate repeated action-error loop ({pair[0][:80]!r} failed identically "
                f"{self._error_streak_count} consecutive turns)"
            )
        if (
            self.error_repeat_threshold >= 3
            and self._error_streak_count == self.error_repeat_threshold - 1
            and (next_action_sig is None or next_action_sig == pair[0])
            and self._error_hint_emitted_for_sig != pair
        ):
            self._error_hint_emitted_for_sig = pair
            self._pending_hint = (
                f"[ecogym notice] The same tool call ({pair[0][:80]!r}) failed identically "
                f"{self._error_streak_count} consecutive times. Change the arguments, path, or approach "
                "on your next turn; repeating the exact same failing call again will abort the session."
            )
            self._pending_hint_kind = "error"
        return None

    def observe(self, reply: Any, *, request: Any = None, now: float | None = None) -> str | None:
        if self._session_kind == "auto" and not self._is_evolver_session and request is not None:
            for declared in _extract_request_tool_names(request):
                dec_short = declared.lower().split("__")[-1].split(":")[-1]
                if dec_short in _EVOLVER_SESSION_TOOL_MARKERS:
                    self._is_evolver_session = True
                    break

        calls = _extract_reply_tool_calls(reply)
        if not calls:
            self._history.clear()
            self._edit_history.clear()
            self._reset_poll()
            self._reset_error()
            self._reset_noop_hint()
            return None

        # Rule 0 (OpenHands-style): >= error_repeat_threshold consecutive identical failing Action-Error turns
        # (applies even to progress/write tools such as repeated failing edits or failing bash scripts),
        # unless the new reply already changed its next tool call away from the failing action.
        next_action_sig = "|".join(self._exact_action_sig(name, raw_args) for name, raw_args in calls)
        err_hit = self._observe_request_outcomes(request, next_action_sig=next_action_sig)
        if err_hit is not None:
            return err_hit

        edit_sigs: list[str] = []
        has_milestone = False
        any_eval_milestone = False
        any_shell_progress = False
        has_shell = False
        sigs: list[str] = []
        all_noop = True
        all_poll = True
        any_progress = False
        for name, raw_args in calls:
            short_name = name.lower().split("__")[-1].split(":")[-1]
            if short_name in _EDIT_TOOLS:
                edit_sigs.append(self._exact_action_sig(name, raw_args))
            if "submit" in short_name or short_name == "keep_start":
                has_milestone = True
            if short_name in _EVAL_MILESTONE_TOOLS or "submit" in short_name or "evaluate" in short_name:
                any_eval_milestone = True
                any_shell_progress = True
            elif short_name in _MCP_PROGRESS_TOOLS or _is_code_progress_edit(
                short_name, raw_args, is_evolver=self._is_evolver_session
            ):
                any_shell_progress = True
            if short_name in _SHELL_TOOL_NAMES:
                has_shell = True
            sig, is_noop, is_poll, is_progress = self._normalize_call(name, raw_args)
            sigs.append(sig)
            all_noop = all_noop and is_noop
            all_poll = all_poll and is_poll
            any_progress = any_progress or is_progress

        if any_eval_milestone:
            self._has_eval_progress = True

        shell_budget_hit: str | None = None
        shell_budget_tuple: tuple[int, int, int] | None = None
        if any_shell_progress:
            self._reset_shell_progress_streak()
        elif has_shell:
            self._turns_since_progress += 1
            warn_n, hard_n, abort_n = self._effective_shell_budget()
            shell_budget_tuple = (warn_n, hard_n, abort_n)
            if self._turns_since_progress >= abort_n:
                shell_budget_hit = (
                    f"zero_progress_shell_loop ({self._turns_since_progress} consecutive shell-only turns "
                    f"without evaluation/submission/code progress; cap={abort_n})"
                )

        if has_milestone:
            self._edit_history.clear()
            self._edit_osc_hint_emitted = False
            if self._pending_hint_kind == "edit_osc":
                self._pending_hint = None
                self._pending_hint_kind = ""
        elif edit_sigs:
            self._edit_history.append("|".join(edit_sigs))
            osc_hit = self._detect_edit_oscillation()
            if osc_hit is not None:
                return osc_hit
            self._maybe_schedule_edit_oscillation_hint()

        if any_progress:
            self._history.clear()
            self._reset_poll()
            self._reset_noop_hint()
            if shell_budget_hit is not None:
                return shell_budget_hit
            if shell_budget_tuple is not None:
                self._maybe_schedule_shell_budget_hint(*shell_budget_tuple)
            return None

        # Rule 0b: cumulative consecutive polling bash wall-clock (>= poll_wall_seconds, default 180s)
        # + independent poll_turn_threshold (default 8), resetting whenever trailing poll output changes!
        elapsed_poll = 0.0
        if all_poll:
            ts = clock.now() if now is None else float(now)
            out_hash = _extract_trailing_tool_output_hash(request)
            if self._poll_streak_start is None:
                # Turn 1 of a poll streak: ``request`` carries the preceding NON-poll turn's output,
                # never this poll's output (which has not executed yet). Leave ``_last_poll_output_hash``
                # unset so Turn 2 records Poll 1's real output without a spurious reset.
                self._poll_streak_start = ts
                self._poll_streak_count = 1
                self._last_poll_output_hash = None
            else:
                output_changed = bool(
                    out_hash is not None
                    and self._last_poll_output_hash is not None
                    and out_hash != self._last_poll_output_hash
                )
                if output_changed:
                    self._history.clear()
                    self._reset_noop_hint()
                    self._poll_streak_start = ts
                    self._poll_streak_count = 1
                    self._last_poll_output_hash = out_hash
                else:
                    self._poll_streak_count += 1
                    if out_hash is not None:
                        self._last_poll_output_hash = out_hash
                    elapsed_poll = ts - self._poll_streak_start
                    if elapsed_poll >= self.poll_wall_seconds:
                        return (
                            f"degenerate polling tool-call loop ({elapsed_poll:.0f}s >= "
                            f"{self.poll_wall_seconds:.0f}s across {self._poll_streak_count} consecutive polling turns)"
                        )
                    if self._poll_streak_count >= self.poll_turn_threshold:
                        return (
                            f"degenerate polling tool-call loop ({self._poll_streak_count} consecutive stagnant "
                            f"polling turns >= {self.poll_turn_threshold})"
                        )
        else:
            self._reset_poll()

        turn_sig = "|".join(sigs)
        self._history.append((turn_sig, all_noop, all_poll))

        # Rule 1: consecutive identical structural tool-call turns (stricter for pure no-ops; independent for polls).
        streak = 0
        for sig, _noop, _poll in reversed(self._history):
            if sig == turn_sig:
                streak += 1
            else:
                break
        limit = (
            self.noop_threshold
            if all_noop
            else (self.poll_turn_threshold if all_poll else self.repeat_threshold)
        )
        if streak >= limit:
            kind = (
                "polling tool-call loop"
                if all_poll
                else ("no-op tool-call loop" if all_noop else "repetitive tool-call loop")
            )
            return f"degenerate {kind} ({turn_sig[:80]!r} repeated {streak} consecutive turns)"

        # Rule 2: pure no-op streak even if commands vary (e.g. echo/pwd/true/:; decoupled from compound polls).
        noop_streak = 0
        for _sig, is_noop_turn, _is_poll_turn in reversed(self._history):
            if is_noop_turn:
                noop_streak += 1
            else:
                break
        if noop_streak >= self.noop_threshold:
            kind = "polling tool-call loop" if all_poll else "no-op tool-call loop"
            return f"degenerate {kind} ({noop_streak} consecutive no-op shell turns)"

        if all_noop:
            if self.noop_threshold >= 3 and noop_streak >= 2 and noop_streak < self.noop_threshold:
                self._hint_emitted_for_streak = True
                if all_poll:
                    self._pending_hint = (
                        f"ERROR [ecogym_noop_refused] [ecogym notice]: Tool execution refused — "
                        f"{noop_streak} consecutive bare sleep/no-op calls detected. "
                        "Repeated bare sleep calls are blocked. Do NOT issue another no-op or bare sleep; "
                        "inspect or edit workspace code, run mcp__ecogym__evaluate_local, or finish with "
                        "mcp__ecogym__submit / mcp__ecogym__keep_start. "
                        "Another consecutive no-op turn will abort the session."
                    )
                else:
                    self._pending_hint = (
                        f"ERROR [ecogym_noop_refused] [ecogym notice]: Tool execution refused — "
                        f"{noop_streak} consecutive no-op shell commands detected (e.g. bash:true / echo / :). "
                        "Repeated no-op bash calls are blocked. Do NOT repeat no-op shell commands; "
                        "inspect or edit workspace code, run mcp__ecogym__evaluate_local, or finish with "
                        "mcp__ecogym__submit / mcp__ecogym__keep_start. "
                        "Another consecutive no-op turn will abort the session."
                    )
                self._pending_hint_kind = "noop_hard_error"
        elif all_poll:
            near_poll_cap = (
                self._poll_streak_count >= self.poll_turn_threshold - 1
                or (self._poll_streak_count >= 3 and elapsed_poll >= 0.5 * self.poll_wall_seconds)
            )
            if near_poll_cap and not self._hint_emitted_for_streak:
                self._hint_emitted_for_streak = True
                self._pending_hint = (
                    f"[ecogym notice] You issued {self._poll_streak_count} consecutive stagnant polling calls "
                    f"({elapsed_poll:.0f}s without output change). Wait foreground or run substantive work "
                    "directly; continued stagnant polling will abort the session."
                )
                self._pending_hint_kind = "poll"
        elif self.repeat_threshold >= 4 and streak == self.repeat_threshold - 1 and not self._hint_emitted_for_streak:
            self._hint_emitted_for_streak = True
            self._pending_hint = (
                f"[ecogym notice] You repeated the exact same tool call ({turn_sig[:80]!r}) "
                f"{streak} consecutive times. Run mcp__ecogym__evaluate_local, edit code, or switch to a "
                "different command on your next turn; one more identical call will abort the session."
            )
            self._pending_hint_kind = "repeat"
        else:
            self._reset_noop_hint()

        # Rule 3: tight 2-command cycle without progress across >= max(repeat_threshold + 2, 12) turns.
        cycle_win = max(self.repeat_threshold + 2, 12)
        if len(self._history) >= cycle_win:
            recent = [sig for sig, _n, _p in list(self._history)[-cycle_win:]]
            distinct = set(recent)
            if len(distinct) <= 2:
                return f"degenerate cyclic tool-call loop ({len(distinct)} repeating signatures over {cycle_win} turns)"

        # Rule 4: exogenous zero-progress non-MCP shell-turn budget (catches slightly varying bash loops).
        if shell_budget_hit is not None:
            return shell_budget_hit
        if shell_budget_tuple is not None:
            self._maybe_schedule_shell_budget_hint(*shell_budget_tuple)
        return None


def _ssl_context() -> ssl.SSLContext:
    """Shared default SSL context so every upstream call does not reload system CA certificates."""

    global _SSL_CONTEXT
    with _SSL_LOCK:
        if _SSL_CONTEXT is None:
            _SSL_CONTEXT = ssl.create_default_context()
        return _SSL_CONTEXT


class _BodyTooLargeError(ValueError):
    """Incoming request body exceeds the gateway's safety cap."""


def _read_request_body(rfile: Any, headers: Any, limit: int) -> bytes:
    """Read an HTTP request body (Content-Length or chunked) within ``limit`` bytes."""

    transfer = (headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in transfer:
        out = bytearray()
        while True:
            line = rfile.readline(65536)
            if not line:
                raise ValueError("unexpected EOF in chunked request body")
            size_hex = line.split(b";", 1)[0].strip()
            size = int(size_hex, 16)
            if size < 0:
                raise ValueError("negative chunk size in request body")
            if len(out) + size > limit:
                raise _BodyTooLargeError(f"request body exceeds {limit} bytes")
            if size == 0:
                while True:
                    trailer = rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                return bytes(out)
            chunk = rfile.read(size)
            if len(chunk) != size:
                raise ValueError("truncated chunk in request body")
            out.extend(chunk)
            crlf = rfile.readline(65536)
            if crlf not in (b"\r\n", b"\n"):
                raise ValueError("malformed chunk terminator")
    raw_len = headers.get("Content-Length")
    if raw_len is None or raw_len == "":
        return b""
    try:
        length = int(raw_len)
    except ValueError:
        raise ValueError("invalid Content-Length") from None
    if length < 0:
        raise ValueError("negative Content-Length")
    if length > limit:
        raise _BodyTooLargeError(f"request body exceeds {limit} bytes")
    if not length:
        return b""
    data = rfile.read(length)
    if len(data) != length:
        raise ValueError("truncated request body")
    return data


class _ConnPool:
    """Thread-safe keep-alive HTTP(S) connection pool keyed by upstream endpoint."""

    def __init__(self, *, max_idle: int = MAX_IDLE_PER_UPSTREAM, ttl: float = IDLE_CONNECTION_TTL) -> None:
        self._max_idle = max_idle
        self._ttl = ttl
        self._lock = threading.Lock()
        self._idle: dict[tuple[str, str, int, str], list[tuple[float, http.client.HTTPConnection]]] = {}
        self._closed = False

    def acquire(
        self,
        key: tuple[str, str, int, str],
        factory: Callable[[], http.client.HTTPConnection],
    ) -> tuple[http.client.HTTPConnection, bool]:
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        picked: http.client.HTTPConnection | None = None
        with self._lock:
            if not self._closed:
                bucket = self._idle.get(key)
                while bucket:
                    stored_at, conn = bucket.pop()
                    if now - stored_at <= self._ttl and conn.sock is not None:
                        picked = conn
                        break
                    stale.append(conn)
        for conn in stale:
            with contextlib.suppress(Exception):
                conn.close()
        if picked is not None:
            return picked, True
        return factory(), False

    def release(self, key: tuple[str, str, int, str], conn: http.client.HTTPConnection) -> None:
        drop = False
        with self._lock:
            if self._closed or conn.sock is None:
                drop = True
            else:
                bucket = self._idle.setdefault(key, [])
                if len(bucket) >= self._max_idle:
                    drop = True
                else:
                    bucket.append((time.monotonic(), conn))
        if drop:
            with contextlib.suppress(Exception):
                conn.close()

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            conns = [conn for bucket in self._idle.values() for _, conn in bucket]
            self._idle.clear()
        for conn in conns:
            with contextlib.suppress(Exception):
                conn.close()


def _response_sock(connection: Any, response: Any = None) -> Any:
    """Live underlying socket for an HTTPConnection/HTTPResponse (even when ``will_close`` cleared ``conn.sock``)."""

    sock = getattr(connection, "sock", None)
    if sock is not None:
        return sock
    fp = getattr(response, "fp", None) if response is not None else None
    raw = getattr(fp, "raw", None) if fp is not None else None
    return getattr(raw, "_sock", None)


def _abort(connection: Any) -> None:
    """Cut an upstream connection/socket a handler is reading from: its read fails at once, and it is recorded."""

    sock = connection if hasattr(connection, "shutdown") else getattr(connection, "sock", None)
    if sock is not None:
        with contextlib.suppress(OSError, ValueError):
            sock.shutdown(socket.SHUT_RDWR)


def _peek_nonblocking(fp: Any, sock: Any) -> tuple[bytes, bool]:
    """Non-blocking peek on ``response.fp`` returning ``(data, would_block)`` without poisoning ``SocketIO``."""

    prev_to = sock.gettimeout()
    try:
        sock.settimeout(0.0)
        try:
            buf = fp.peek(1)
        except (BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            return b"", True
        if buf:
            return buf, False
        # For SSLSocket, SSLWantReadError was raised above, so b"" here is true EOF (close_notify / peer close).
        # For plain sockets, SocketIO.readinto() turns BlockingIOError into None -> BufferedReader.peek() returns b"",
        # so distinguish EAGAIN from EOF via MSG_PEEK.
        if isinstance(sock, ssl.SSLSocket):
            return b"", False
        try:
            probe = sock.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return b"", True
        return (b"", False) if probe == b"" else (probe, False)
    finally:
        with contextlib.suppress(OSError, ValueError):
            sock.settimeout(prev_to)


def _wait_response_readable(response: http.client.HTTPResponse, sock: Any, timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for readable upstream payload bytes without poisoning ``SocketIO``.

    Handles trailing chunk ``\\r\\n`` split across packets, TLS 1.3 non-application records (e.g.
    ``NewSessionTicket``) that wake ``select`` without yielding app bytes, and clean EOF.
    """

    if response.isclosed():
        return True
    if not response.chunked and response.length == 0:
        return True
    fp = getattr(response, "fp", None)
    if fp is None or sock is None:
        return True

    end = time.monotonic() + max(0.0, float(timeout))
    while True:
        try:
            buf, would_block = _peek_nonblocking(fp, sock)
        except (OSError, ValueError):
            return True
        if not would_block:
            if not buf:
                return True  # true EOF: let response.read1() finish cleanly
            if response.chunked and response.chunk_left == 0:
                if len(buf) >= 2 and buf.startswith(b"\r\n"):
                    # Exact _get_chunk_left() transition: discard completed chunk's CRLF now in memory buffer.
                    fp.read(2)
                    response.chunk_left = None
                    if len(buf) > 2:
                        return True
                    continue
                if buf != b"\r":
                    return True
                # Rare 1-byte '\r' split across segments: wait until '\n' (or timeout) arrives.
            else:
                return True

        holding_cr = response.chunked and response.chunk_left == 0 and buf == b"\r"
        if isinstance(sock, ssl.SSLSocket):
            with contextlib.suppress(OSError, ValueError):
                if sock.pending() > 0:
                    if holding_cr:
                        return True
                    continue

        remaining = end - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(sock, selectors.EVENT_READ)
                ready = bool(sel.select(timeout=remaining))
        except (OSError, ValueError):
            return True
        if not ready:
            return False
        if holding_cr:
            if isinstance(sock, ssl.SSLSocket):
                return True
            try:
                probe = sock.recv(1, socket.MSG_PEEK)
            except BlockingIOError:
                continue
            except (OSError, ValueError):
                return True
            if probe == b"\n":
                fp.read(2)
                response.chunk_left = None
                continue
            return True


def _client_disconnected(sock: Any) -> bool:
    """Non-blocking check for whether the downstream HTTP client (DSH) already closed its socket."""

    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK) == b""
    except (OSError, ValueError):
        return False


class _QuietServer(ThreadingHTTPServer):
    """Dropped connections are normal when a session is torn down; don't dump their tracebacks."""

    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, client_address)


def tokens_of(usage: dict[str, Any] | None) -> int:
    if not usage:
        return 0
    if isinstance(usage.get("total_tokens"), int):
        return int(usage["total_tokens"])
    pairs = (("prompt_tokens", "completion_tokens"), ("input_tokens", "output_tokens"))
    return max(sum(int(usage.get(key) or 0) for key in pair) for pair in pairs)


def output_tokens_of(usage: dict[str, Any] | None) -> int:
    """Return output/completion token count from a provider ``usage`` mapping."""

    if not isinstance(usage, Mapping):
        return 0
    for key in ("completion_tokens", "output_tokens"):
        val = usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    return 0


def metered_tokens(usage: dict[str, Any] | None) -> int:
    """Cost-weighted tokens: cached prompt tokens count ``CACHE_WEIGHT`` each."""

    if not usage:
        return 0
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = next((value for value in (usage.get("prompt_cache_hit_tokens"), details.get("cached_tokens"),
                                       usage.get("cache_read_input_tokens"), usage.get("cached_tokens"))
                   if isinstance(value, int)), 0)  # DeepSeek, OpenAI, Anthropic, Kimi spellings
    total = tokens_of(usage)
    return max(0, round(total - cached + CACHE_WEIGHT * cached))


def _events(text: str) -> list[Any]:
    found = []
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            found.append(json.loads(payload))
        except json.JSONDecodeError:
            continue
    return found


def usage_of(text: str, content_type: str) -> dict[str, Any] | None:
    """Usage from a JSON body or the events of a server-sent stream (last value per key wins)."""

    if "event-stream" not in content_type:
        try:
            body = json.loads(text)
        except json.JSONDecodeError:
            return None
        return body.get("usage") if isinstance(body, dict) else None
    usage: dict[str, Any] = {}
    for event in _events(text):
        if isinstance(event, dict):
            msg_obj = event.get("message")
            msg_usage = msg_obj.get("usage") if isinstance(msg_obj, dict) else None
            for found in (event.get("usage"), msg_usage):
                if isinstance(found, dict):
                    usage.update({key: value for key, value in found.items() if value is not None})
    return usage or None


def _extract_delta_text(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list):
        out: list[str] = []
        for block in raw:
            if isinstance(block, str):
                if block:
                    out.append(block)
            elif isinstance(block, dict):
                txt = block.get("text") if isinstance(block.get("text"), str) else block.get("content")
                if isinstance(txt, str) and txt:
                    out.append(txt)
        return out
    if isinstance(raw, dict):
        txt = raw.get("text") if isinstance(raw.get("text"), str) else raw.get("content")
        if isinstance(txt, str) and txt:
            return [txt]
    return []


def assemble(text: str, content_type: str) -> dict[str, Any] | None:
    """The assistant message of a chat-completions response (streamed or not); None for other formats."""

    if "event-stream" not in content_type:
        try:
            body = json.loads(text)
            choice = body["choices"][0]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            return None
        if not isinstance(choice, dict):
            return None
        raw_message = choice.get("message")
        message = ({key: value for key, value in raw_message.items() if value is not None}
                   if isinstance(raw_message, dict) else {})
        alias = next((key for key in REASONING_FIELDS[1:] if isinstance(message.get(key), str) and message[key]), None)
        if alias and not message.get("reasoning_content"):
            message["reasoning_content"] = message.pop(alias)
        return {"message": {"role": "assistant", **message}, "finish_reason": choice.get("finish_reason")}
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finish = None
    events = _events(text)
    if not events or not any(isinstance(event, dict) and "choices" in event for event in events):
        return None
    for event in events:
        if not isinstance(event, dict):
            continue
        choices = event.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            raw_content = delta.get("content")
            if raw_content:
                content.extend(_extract_delta_text(raw_content))
            for key in REASONING_FIELDS:  # the first field a provider uses, as pi-ai reads it
                if isinstance(delta.get(key), str) and delta[key]:
                    reasoning.append(delta[key])
                    break
            raw_calls = delta.get("tool_calls")
            for call in raw_calls if isinstance(raw_calls, list) else ():
                if not isinstance(call, dict):
                    continue
                raw_idx = call.get("index")
                if raw_idx is None or isinstance(raw_idx, bool):
                    if not calls:
                        idx = 0
                    else:
                        last_idx = max(calls)
                        call_id = call.get("id")
                        last_id = calls[last_idx].get("id")
                        if isinstance(call_id, str) and call_id and last_id and call_id != last_id:
                            idx = last_idx + 1
                        else:
                            idx = last_idx
                else:
                    try:
                        idx = int(raw_idx)
                    except (TypeError, ValueError):
                        idx = max(calls) if calls else 0
                slot = calls.setdefault(idx,
                                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                raw_id = call.get("id")
                if isinstance(raw_id, str) and raw_id:
                    slot["id"] = raw_id
                function = call.get("function") or {}
                if isinstance(function, dict):
                    fn_name = function.get("name")
                    if isinstance(fn_name, str) and fn_name:
                        slot["function"]["name"] += fn_name
                    fn_args = function.get("arguments")
                    if isinstance(fn_args, str) and fn_args:
                        slot["function"]["arguments"] += fn_args
                    elif isinstance(fn_args, (dict, list)):
                        slot["function"]["arguments"] += json.dumps(fn_args, ensure_ascii=False)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    return {"message": message, "finish_reason": finish}


def _has_nonempty_content_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return True
            if isinstance(item, dict):
                if item.get("type") in ("tool_use", "server_tool_use", "function_call", "tool_call"):
                    return True
                for key in ("text", "thinking", "content", "input_json", "partial_json", "arguments"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        return True
                if item.get("tool_use") or item.get("function"):
                    return True
    return False


def _has_nonempty_tool_calls(tool_calls: Any) -> bool:
    if not isinstance(tool_calls, list) or not tool_calls:
        return False
    for call in tool_calls:
        if not isinstance(call, dict) or not call:
            continue
        if call.get("id") or call.get("name"):
            return True
        fn = call.get("function")
        if isinstance(fn, dict) and (fn.get("name") or fn.get("arguments")):
            return True
    return False


def _message_has_reply_payload(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    if _has_nonempty_content_value(message.get("content")):
        return True
    for key in REASONING_FIELDS:
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            return True
        if isinstance(val, (list, dict)) and val:
            return True
    if _has_nonempty_tool_calls(message.get("tool_calls")):
        return True
    fn_call = message.get("function_call")
    return isinstance(fn_call, dict) and bool(fn_call.get("name") or fn_call.get("arguments"))


def _json_body_has_reply_payload(body: dict[str, Any]) -> bool:
    if not body or body.get("error") or body.get("type") == "error":
        return False
    if "choices" in body:
        choices = body.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                if _message_has_reply_payload(choice.get("message")) or _message_has_reply_payload(choice.get("delta")):
                    return True
                if isinstance(choice.get("text"), str) and choice["text"].strip():
                    return True
    if _has_nonempty_content_value(body.get("content")):
        return True
    output = body.get("output")
    if isinstance(output, str) and output.strip():
        return True
    if isinstance(output, list) and len(output) > 0:
        return True
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return True
    if _has_nonempty_tool_calls(body.get("tool_calls")) or bool(body.get("tool_use")):
        return True
    if isinstance(body.get("candidates"), list) and len(body["candidates"]) > 0:
        return True
    if _message_has_reply_payload(body.get("message")):
        return True
    if isinstance(body.get("text"), str) and body["text"].strip():
        return True
    # Minimal valid API response stub carrying an explicit response id and metered token usage
    # (only when standard payload envelopes like choices/content/output are not explicitly empty).
    return bool(
        body.get("id")
        and tokens_of(body.get("usage")) > 0
        and not any(key in body for key in ("choices", "content", "output", "candidates"))
    )


def _sse_event_has_reply_payload(event: Any) -> bool:
    if not isinstance(event, dict) or event.get("error") or event.get("type") == "error":
        return False
    if "choices" in event:
        choices = event.get("choices")
        if not isinstance(choices, list):
            return False
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if _message_has_reply_payload(choice.get("delta")) or _message_has_reply_payload(choice.get("message")):
                return True
            if isinstance(choice.get("text"), str) and choice["text"].strip():
                return True
        return False
    etype = event.get("type")
    if etype == "content_block_delta":
        delta = event.get("delta")
        if isinstance(delta, dict):
            for key in ("text", "thinking", "partial_json"):
                val = delta.get(key)
                if isinstance(val, str) and val.strip():
                    return True
        return False
    if etype == "content_block_start":
        block = event.get("content_block")
        if isinstance(block, dict):
            if block.get("type") in ("tool_use", "server_tool_use"):
                return True
            for key in ("text", "thinking"):
                val = block.get(key)
                if isinstance(val, str) and val.strip():
                    return True
        return False
    if etype == "message_delta":
        usage = event.get("usage")
        if isinstance(usage, dict) and int(usage.get("output_tokens") or 0) > 0:
            return True
    if etype in (
        "response.output_text.delta",
        "response.output_text.done",
        "response.reasoning_summary_text.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
    ):
        for key in ("delta", "text", "arguments"):
            val = event.get(key)
            if isinstance(val, str) and val.strip():
                return True
        return False
    if etype == "response.completed":
        resp = event.get("response")
        return isinstance(resp, dict) and _json_body_has_reply_payload(resp)
    if _has_nonempty_content_value(event.get("content")) or _has_nonempty_tool_calls(event.get("tool_calls")):
        return True
    return bool(
        event.get("tool_use")
        or event.get("output")
        or (isinstance(event.get("output_text"), str) and event["output_text"].strip())
    )


def _is_valid_model_reply(entry: dict[str, Any], *, content_type: str = "") -> bool:
    """Whether an HTTP 200 non-search model call carries an actual model reply (not keepalive/whitespace/HTML/empty)."""

    if entry.get("status") != 200 or "error" in entry:
        return False
    if "reply" in entry:
        reply = entry.get("reply")
        return isinstance(reply, dict) and _message_has_reply_payload(reply.get("message"))
    if "response" not in entry:
        return False
    raw = entry.get("response")
    if isinstance(raw, dict):
        return _json_body_has_reply_payload(raw)
    if not isinstance(raw, str):
        return False
    text = raw.strip()
    if not text:
        return False
    ctype = content_type.lower()
    low = text.lower()
    if "text/html" in ctype or low.startswith(("<!doctype", "<html", "<!--", "<head", "<body", "<title")):
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    looks_like_sse = "event-stream" in ctype or (
        bool(lines) and all(line.startswith((":", "data:", "event:", "id:", "retry:")) for line in lines)
    )
    if looks_like_sse:
        events = _events(text)
        return any(_sse_event_has_reply_payload(event) for event in events)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict) and _json_body_has_reply_payload(parsed)


def _merge_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    """Total union length of [start, stop] intervals without double-counting overlaps."""

    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, stop in ordered[1:]:
        if start <= cur_end:
            if stop > cur_end:
                cur_end = stop
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, stop
    total += cur_end - cur_start
    return total


class Gateway:
    """``key`` serves ``/deepseek`` (None: no DeepSeek route); ``routes``: provider -> (base URL, key, headers).

    ``chat`` names the one route prefix (``/deepseek`` or ``/route/<provider>``) whose chat completions the
    session may call; with it set, nothing else is forwarded but DeepSeek's web search (``/deepseek/anthropic/
    v1/…``), so an agent holding the session token cannot reach other endpoints the real key opens, nor another
    route's models. None forwards any GET or POST under a known prefix (tests and tools).
    """

    def __init__(self, *, key: str | None, token: str, log_path: Path, upstream: str = "https://api.deepseek.com",
                 token_budget: int = 3_000_000, deadline: float | None = None, proxy: str | None = None,
                 routes: dict[str, tuple[str, str, dict[str, str]]] | None = None, chat: str | None = None,
                 upstream_timeout: float = UPSTREAM_TIMEOUT, stream_timeout: float = STREAM_TIMEOUT,
                 connect_timeout: float = CONNECT_TIMEOUT, call_timeout: float = CALL_TIMEOUT,
                 stream_call_timeout: float = STREAM_CALL_TIMEOUT,
                 stall_compensation_cap: float = 0.0, grace_seconds: float = 0.0,
                 hard_stall_compensation_cap: float | None = None,
                 slow_wait_compensation_cap: float | None = None,
                 throttle_compensation_cap: float | None = None,
                 combined_compensation_cap: float | None = None,
                 max_consecutive_stream_idle_timeouts: int = MAX_CONSECUTIVE_STREAM_IDLE_TIMEOUTS,
                 max_uncompensated_stall_seconds: float | None = None,
                 upstream_retry_max_attempts: int | None = None,
                 upstream_retry_base_delay: float = UPSTREAM_TRANSIENT_RETRY_BASE_DELAY,
                 upstream_retry_max_delay: float = UPSTREAM_TRANSIENT_RETRY_MAX_DELAY,
                 service_gate: Any | None = None,
                 model_ref: str | None = None,
                 tool_loop_threshold: int = 10, noop_loop_threshold: int = 3,
                 poll_loop_wall_seconds: float = 180.0, poll_loop_turn_threshold: int = 8,
                 error_loop_threshold: int = 3,
                 zero_progress_shell_warn_turns: int = ZERO_PROGRESS_SHELL_WARN_TURNS,
                 zero_progress_shell_hard_warn_turns: int = ZERO_PROGRESS_SHELL_HARD_WARN_TURNS,
                 zero_progress_shell_abort_turns: int = ZERO_PROGRESS_SHELL_ABORT_TURNS,
                 post_eval_shell_abort_turns: int = POST_EVAL_SHELL_ABORT_TURNS,
                 eval_progress_callback: Callable[[], bool] | None = None,
                 session_kind: str = "auto",
                 search_mode: str | None = None,
                 free_search_backends: dict[str, Any] | None = None,
                 require_mcp_tools: bool | None = None,
                 required_mcp_tool_prefix: str = MCP_TOOL_PREFIX,
                 budget_hint_callback: Callable[[], str | None] | None = None) -> None:
        self.token = token
        self.chat = chat
        self.search_mode = search_mode
        self.search_enabled = search_mode != "off"
        self._free_search_backends = free_search_backends
        self.log_path = log_path
        self._upstreams: dict[str, tuple[Any, str, dict[str, str]]] = {}
        if key:
            self._upstreams[PREFIX] = (urlparse(upstream), key, {})
        for name, (url, route_key, headers) in (routes or {}).items():
            self._upstreams[ROUTE_PREFIX + name] = (urlparse(url), route_key, dict(headers))
        self.token_budget = token_budget
        self.deadline = deadline
        self.proxy = urlparse(proxy) if proxy else None
        self.upstream_timeout = float(upstream_timeout)
        self.stream_timeout = float(stream_timeout)
        self.connect_timeout = min(float(connect_timeout), self.upstream_timeout)
        self.call_timeout = float(call_timeout)
        self.stream_call_timeout = float(stream_call_timeout)
        self.stall_compensation_cap = max(0.0, float(stall_compensation_cap))
        self._hard_stall_compensation_cap: float | None = (
            None if hard_stall_compensation_cap is None else max(0.0, float(hard_stall_compensation_cap))
        )
        self._slow_wait_compensation_cap: float | None = (
            None if slow_wait_compensation_cap is None else max(0.0, float(slow_wait_compensation_cap))
        )
        self._throttle_compensation_cap: float | None = (
            None if throttle_compensation_cap is None else max(0.0, float(throttle_compensation_cap))
        )
        self._combined_compensation_cap: float | None = (
            None if combined_compensation_cap is None else max(0.0, float(combined_compensation_cap))
        )
        self.max_consecutive_stream_idle_timeouts: int = max(0, int(max_consecutive_stream_idle_timeouts))
        self.max_uncompensated_stall_seconds: float | None = (
            None if max_uncompensated_stall_seconds is None else max(0.0, float(max_uncompensated_stall_seconds))
        )
        self._consecutive_stream_idle_timeouts: int = 0
        self.stall_aborted: bool = False
        self.stall_abort_reason: str = ""
        self.upstream_retry_max_attempts: int = (
            max(0, int(upstream_retry_max_attempts))
            if upstream_retry_max_attempts is not None
            else (UPSTREAM_TRANSIENT_RETRY_MAX_ATTEMPTS if (deadline is not None or chat is not None) else 0)
        )
        self.upstream_retry_base_delay: float = max(0.0, float(upstream_retry_base_delay))
        self.upstream_retry_max_delay: float = max(0.05, float(upstream_retry_max_delay))
        self.service_gate: Any | None = service_gate
        self.model_ref: str | None = str(model_ref).strip() if model_ref else None
        self.grace_seconds = max(0.0, float(grace_seconds))
        self.sse_keepalive_interval = SSE_KEEPALIVE_INTERVAL
        self.queue_wait_timeout: float | None = None
        self._retry_queue_since: float | None = None
        self.tokens = 0  # every token the provider reported
        self.output_tokens = 0  # completion/output tokens from answered chat calls
        self.active_stream_seconds = 0.0  # active SSE streaming seconds across qualifying answered calls
        self.qualifying_output_tokens = 0  # completion tokens across qualifying answered calls
        self.metered = 0  # cost-weighted tokens, what the budget counts
        self.calls = 0
        self.answered = 0  # upstream replied 200 with a body
        self.failed = 0  # upstream error status, no response, or an empty 200 (a provider in trouble)
        self.local_queue_timeouts = 0  # local upstream limiter queue timeouts (segregated from upstream failures)
        self.last_local_queue_error = ""
        self.quota_exhausted = False  # True once an upstream billing/quota 429/402 was observed
        self.quota_exhausted_calls = 0
        self.quota_exhausted_error = ""
        self.refused = 0
        self.deadline_refused = False  # True once any call was refused/aborted due to session deadline
        self.token_budget_refused = False  # True once any call was refused due to token budget exhaustion
        self.tool_loop_aborted = False  # True once the cross-turn tool-call loop circuit breaker tripped
        self.tool_loop_reason = ""
        self._require_mcp_tools_explicit: bool | None = require_mcp_tools
        self.require_mcp_tools = bool(require_mcp_tools)
        self.required_mcp_tool_prefix = str(required_mcp_tool_prefix or MCP_TOOL_PREFIX)
        self.mcp_tools_missing = False  # True when turn-1 preflight detected zero required MCP tools
        self.mcp_tools_missing_reason = ""
        self._mcp_preflight_checked = False
        self.noop_hints_emitted = 0
        self.noop_hard_errors_emitted = 0
        self.budget_hint_callback: Callable[[], str | None] | None = budget_hint_callback
        self.budget_hints_emitted = 0
        self.zero_eval_checkpoints_emitted = 0
        self.token_budget_hints_emitted = 0
        self.pacing_hints_emitted = 0
        self._early_pacing_hint_emitted = False
        self._started_at: float = clock.now()
        self.slow_call_count = 0
        self.excess_slow_wait_seconds = 0.0
        self.ttfb_excess_seconds = 0.0
        self.stream_pause_seconds = 0.0
        self.throttle_excess_seconds = 0.0
        # Compensable slow-wait accumulated ONLY from pre-first-byte TTFB excess (> SLOW_TTFB_THRESHOLD_SECONDS)
        # and intra-stream silent pauses (> STREAM_PAUSE_THRESHOLD_SECONDS) on completed valid_reply calls —
        # NEVER active SSE token generation time, and strictly isolated from aborted_by_close / _queued_spans.
        self._compensated_slow_wait_seconds = 0.0
        self._compensated_slow_wait_events: list[tuple[float, float]] = []  # (completed_at, net_excess_seconds)
        # Sibling active-stream throttle excess events (call_tps < 0.75 * ref_tps), never choking slow_wait cap.
        self._throttle_events: list[tuple[float, float]] = []  # (completed_at, throttle_delta_seconds)
        self._last_throughput_key: tuple[tuple[str, str, int, str], str, str] | None = None
        self._throughput_tier_seconds: dict[tuple[tuple[str, str, int, str], str, str], float] = {}
        self.llm_wait_seconds = 0.0
        self._outage_pause_spans: list[tuple[float, float]] = []
        self._active_outage_pauses: dict[int, float] = {}
        self._consecutive_hard_failures = 0
        self._hard_failure_timestamps: collections.deque[float] = collections.deque()
        self._last_outage_report_at = 0.0
        self._tool_loop_breaker_kwargs = {
            "repeat_threshold": tool_loop_threshold,
            "noop_threshold": noop_loop_threshold,
            "poll_wall_seconds": poll_loop_wall_seconds,
            "poll_turn_threshold": poll_loop_turn_threshold,
            "error_repeat_threshold": error_loop_threshold,
            "zero_progress_shell_warn_turns": zero_progress_shell_warn_turns,
            "zero_progress_shell_hard_warn_turns": zero_progress_shell_hard_warn_turns,
            "zero_progress_shell_abort_turns": zero_progress_shell_abort_turns,
            "post_eval_shell_abort_turns": post_eval_shell_abort_turns,
            "eval_progress_callback": eval_progress_callback,
            "session_kind": session_kind,
        }
        self._tool_loop_breaker = _ToolLoopBreaker(**self._tool_loop_breaker_kwargs)
        self._main_thread_key: str | None = None
        self._main_system_key: str | None = None
        self._thread_loop_breakers: dict[str, _ToolLoopBreaker] = {}
        self._aborted_thread_reasons: dict[str, str] = {}
        self.last_failure = ""  # status and provider message of the latest failed call, for the session record
        self._outcomes: list[tuple[float, bool]] = []  # (awake start, answered) for legacy/diagnostic inspection
        self._outcome_events: list[tuple[float, float, bool]] = []  # (awake start, awake end, answered)
        # bounded awake intervals [start, end] spent stalled (recoverable/compensable)
        self._stalled_spans: list[tuple[float, float]] = []
        # bounded awake intervals [start, end] cut off at session teardown/deadline (counted as lost, never compensated)
        self._cutoff_stalled_spans: list[tuple[float, float]] = []
        # bounded awake intervals [start, end] spent waiting behind the local upstream concurrency limiter
        self._queued_spans: list[tuple[float, float]] = []
        # bounded awake intervals [start, end] attributable specifically to local queue_timeout contention
        self._local_queue_timeout_spans: list[tuple[float, float]] = []
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._log_stream: Any = None
        self._server: ThreadingHTTPServer | None = None
        self.on_call: Callable[[dict[str, Any]], None] | None = None
        self._closed = False  # set by close: no new call is taken
        self._close_event = threading.Event()  # wakes in-flight host-side hybrid search immediately on close
        self._stopping = False  # set while agent subprocesses are torn down (prevents false failing flips)
        self._sealed = False  # set once close returns: nothing more is written to the log
        self._active: dict[int, Any] = {}  # calls in progress -> their upstream connection (None before it opens)
        self._pool = _ConnPool()
        self._calls_started = 0
        self.unsettled = 0  # calls still running when close gave up waiting (the session's numbers may miss them)
        self.late = 0  # calls recorded after the session was sealed: counted here only, never logged
        self.degenerate_aborts = 0  # SSE streams or tool-call loops terminated due to degenerate repetition
        self.sse_degenerate_aborts = 0  # provider SSE token-repetition aborts only (disjoint from tool-loop aborts)
        self.main_sse_degenerate_aborts = 0  # SSE repetition aborts on main/default conversation thread
        self.sse_degenerate_retries = 0  # bounded turn-level SSE recovery hints injected on retry
        self.sse_degenerate_graceful_stops = 0  # consecutive SSE repetition hits ended via finish_reason="length"
        self.last_chat_was_sse_degenerate = False  # True iff latest main/default chat call hit SSE repetition loop
        self._degenerate_streak = 0  # consecutive main-thread calls hitting degenerate loops (2nd+ graceful-stops)
        self._thread_degenerate_streaks: dict[str, int] = {}
        self._thread_sse_degenerate_retries: dict[str, int] = {}
        self._thread_pending_sse_recovery: dict[str, str] = {}
        self._thread_sse_turn_fp: dict[str, str] = {}
        self._thread_sse_last_graceful: dict[str, bool] = {}
        self._search_http_200 = 0  # answered HTTP 200 calls on SEARCH_PATH in this session
        self._search_auth_failed = 0  # HTTP 401/403 auth failures on SEARCH_PATH in this session
        self._pool_keys_lock = threading.Lock()
        self._touched_pool_keys: set[tuple[str, str, int, str]] = set()

    @property
    def port(self) -> int:
        assert self._server is not None
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}{PREFIX}"

    @property
    def has_deepseek(self) -> bool:
        return PREFIX in self._upstreams

    @property
    def has_free_search(self) -> bool:
        return bool(self.search_enabled and self.search_mode in ("hybrid", "free"))

    @property
    def has_search(self) -> bool:
        if not self.search_enabled or self.search_mode == "off":
            return False
        if self.search_mode in ("hybrid", "free"):
            return True
        return self.has_deepseek

    def route_url(self, provider: str) -> str:
        return f"http://127.0.0.1:{self.port}{ROUTE_PREFIX}{provider}"

    def upstream_for(self, path: str) -> tuple[str, tuple[Any, str, dict[str, str]]] | None:
        """The (prefix, upstream) serving a request path, or None."""

        for prefix in sorted(self._upstreams, key=len, reverse=True):
            if path.startswith(prefix + "/"):
                return prefix, self._upstreams[prefix]
        return None

    def mark_stopping(self, stopping: bool = True) -> None:
        """Mark whether the host is actively tearing down the session's agent processes."""

        with self._lock:
            self._stopping = bool(stopping)

    def permits(self, method: str, prefix: str, rest: str) -> bool:
        """Whether a request for ``rest`` (the path after ``prefix``, without the query) may go upstream."""

        decoded = unquote(rest)
        if not decoded.startswith("/") or "\\" in decoded or "\x00" in decoded:
            return False
        if any(segment in (".", "..") for segment in decoded.split("/")):
            return False
        normalized = posixpath.normpath(decoded)
        if not self.search_enabled and (normalized == SEARCH_PATH.rstrip("/") or normalized.startswith(SEARCH_PATH)):
            return False
        if self.chat is None:
            return True
        if method != "POST":
            return False
        if normalized == "/chat/completions":
            return prefix == self.chat
        return prefix == PREFIX and normalized.startswith(SEARCH_PATH)

    def start(self) -> Gateway:
        self._server = _QuietServer(("127.0.0.1", 0), _handler(self))
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def _enter(self) -> int | None:
        """Register a call; None once the gateway is closed (the call is refused)."""

        with self._lock:
            if self._closed:
                self.refused += 1
                return None
            self._calls_started += 1
            self._active[self._calls_started] = None
            return self._calls_started

    def _attach(self, ident: int, connection: Any) -> bool:
        """Name a call's upstream connection, so that ``close`` can cut it; False when closing began already."""

        with self._lock:
            self._active[ident] = connection
            return not self._closed

    def _leave(self, ident: int) -> None:
        with self._lock:
            self._active.pop(ident, None)

    def close(self, timeout: float = DRAIN_SECONDS) -> int:
        """Take no new call, cut every call waiting on the provider, and wait (up to ``timeout``) until each has
        been recorded; then stop serving. Returns the calls still running at the end (``unsettled``)."""

        with self._lock:
            self._closed = True
        self._close_event.set()
        self._pool.close_all()
        end = time.monotonic() + timeout
        while True:
            with self._lock:
                connections = [item for item in self._active.values() if item is not None]
                running = len(self._active)
            if not running or time.monotonic() >= end:
                break
            for connection in connections:  # again on every pass: a call may have connected since
                _abort(connection)
            time.sleep(0.05)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        with self._lock:
            self.unsettled = len(self._active)
            self._sealed = True
        with self._pool_keys_lock:
            touched_keys = tuple(self._touched_pool_keys)
        if touched_keys:
            with _LIMITERS_LOCK:
                for pk in touched_keys:
                    if pk[1] not in ("127.0.0.1", "::1", "localhost"):
                        continue
                    lim = _UPSTREAM_LIMITERS.get(pk)
                    if lim is None:
                        continue
                    with lim._lock:
                        if lim.inflight == 0 and not lim._waiters:
                            _UPSTREAM_LIMITERS.pop(pk, None)
        with self._write_lock:
            if self._log_stream is not None:
                with contextlib.suppress(OSError):
                    self._log_stream.flush()
                    self._log_stream.close()
                self._log_stream = None
        return self.unsettled

    def stop(self) -> None:
        self.close()

    def usage(self) -> dict[str, Any]:
        return {"tokens_used": self.metered, "tokens_left": max(0, self.token_budget - self.metered),
                "tokens_total": self.tokens, "llm_calls": self.calls}

    @property
    def hard_stall_compensation_cap(self) -> float:
        raw = getattr(self, "_hard_stall_compensation_cap", None)
        if raw is not None:
            return min(max(0.0, float(raw)), float(getattr(self, "stall_compensation_cap", 0.0)))
        return min(HARD_STALL_COMPENSATION_MAX_SECONDS, float(getattr(self, "stall_compensation_cap", 0.0)))

    @hard_stall_compensation_cap.setter
    def hard_stall_compensation_cap(self, value: float | None) -> None:
        self._hard_stall_compensation_cap = None if value is None else max(0.0, float(value))

    @property
    def combined_compensation_cap(self) -> float:
        cap = max(0.0, float(getattr(self, "stall_compensation_cap", 0.0)))
        if cap <= 0.0:
            return 0.0
        raw = getattr(self, "_combined_compensation_cap", None)
        if raw is not None:
            return max(0.0, float(raw))
        scaled = cap * (COMBINED_COMPENSATION_MAX_SECONDS / STALL_COMPENSATION_MAX_SECONDS)
        return max(cap, min(COMBINED_COMPENSATION_MAX_SECONDS, scaled))

    @combined_compensation_cap.setter
    def combined_compensation_cap(self, value: float | None) -> None:
        self._combined_compensation_cap = None if value is None else max(0.0, float(value))

    @property
    def slow_wait_compensation_cap(self) -> float:
        raw = getattr(self, "_slow_wait_compensation_cap", None)
        if raw is not None:
            return max(0.0, float(raw))
        return min(SLOW_WAIT_COMPENSATION_MAX_SECONDS, float(getattr(self, "stall_compensation_cap", 0.0)))

    @slow_wait_compensation_cap.setter
    def slow_wait_compensation_cap(self, value: float | None) -> None:
        self._slow_wait_compensation_cap = None if value is None else max(0.0, float(value))

    @property
    def throttle_compensation_cap(self) -> float:
        raw = getattr(self, "_throttle_compensation_cap", None)
        if raw is not None:
            return max(0.0, float(raw))
        return min(THROTTLE_COMPENSATION_MAX_SECONDS, float(getattr(self, "stall_compensation_cap", 0.0)))

    @throttle_compensation_cap.setter
    def throttle_compensation_cap(self, value: float | None) -> None:
        self._throttle_compensation_cap = None if value is None else max(0.0, float(value))

    def _default_pool_key(self) -> tuple[str, str, int, str]:
        if self.chat and self.chat in self._upstreams:
            return self.pool_key(self._upstreams[self.chat][0])
        if self._upstreams:
            first_up = next(iter(self._upstreams.values()))[0]
            return self.pool_key(first_up)
        return ("local", "", 0, "")

    def _lookup_throughput_tracker(self) -> tuple[_ThroughputTracker | None, str | None]:
        """Resolve the dominant concurrency-tiered throughput tracker for this session."""

        with self._lock:
            tier_secs = dict(self._throughput_tier_seconds)
            last_key = self._last_throughput_key
        key: tuple[Any, ...] | None = None
        if tier_secs:
            key = max(
                tier_secs.keys(),
                key=lambda k: (tier_secs[k], 1 if k == last_key else 0),
            )
        elif last_key is not None:
            key = last_key

        candidates: list[tuple[tuple[Any, ...], str | None]] = []
        if key is not None:
            if len(key) >= 3:
                k_pool, k_model, k_tier = key[0], str(key[1]), str(key[2])
                candidates.append(((k_pool, k_model, k_tier), k_tier))
                canon_k = _canonical_throughput_model(k_model)
                if canon_k and canon_k != k_model:
                    candidates.append(((k_pool, canon_k, k_tier), k_tier))
            else:
                k_pool, k_model = key[0], str(key[1])
                canon_k = _canonical_throughput_model(k_model)
                candidates.append(((k_pool, canon_k or k_model, THROUGHPUT_TIER_LOW), THROUGHPUT_TIER_LOW))
                candidates.append(((k_pool, k_model), THROUGHPUT_TIER_LOW))
                if canon_k and canon_k != k_model:
                    candidates.append(((k_pool, canon_k), THROUGHPUT_TIER_LOW))
        else:
            raw_hint = str(self.model_ref or "").strip().lower()
            canon_hint = _canonical_throughput_model(raw_hint)
            pool = self._default_pool_key()
            cur_tier = _concurrency_tier(_resolve_active_concurrency(None, None, pool))
            if canon_hint:
                candidates.append(((pool, canon_hint, cur_tier), cur_tier))
            if raw_hint and raw_hint != canon_hint:
                candidates.append(((pool, raw_hint, cur_tier), cur_tier))
            # Legacy 2-tuple compatibility for direct test injections into _THROUGHPUT_TRACKERS
            if cur_tier == THROUGHPUT_TIER_LOW:
                if canon_hint:
                    candidates.append(((pool, canon_hint), THROUGHPUT_TIER_LOW))
                if raw_hint and raw_hint != canon_hint:
                    candidates.append(((pool, raw_hint), THROUGHPUT_TIER_LOW))

        with _THROUGHPUT_LOCK:
            for cand_key, cand_tier in candidates:
                tracker = _THROUGHPUT_TRACKERS.get(cand_key)
                if tracker is not None:
                    return tracker, cand_tier
        return None, (candidates[0][1] if (key is not None and candidates) else None)

    @property
    def throughput_concurrency_tier(self) -> str | None:
        """Dominant active concurrency tier (``low``/``med``/``high``) observed for this session."""

        _tracker, tier = self._lookup_throughput_tracker()
        return tier

    @property
    def baseline_stream_tps(self) -> float | None:
        override = _env_baseline_stream_tps()
        if override is not None:
            return round(override, 2)
        tracker, _tier = self._lookup_throughput_tracker()
        if tracker is None:
            return None
        ref = tracker.reference_tps()
        return round(ref, 2) if ref is not None else None

    @property
    def recent_stream_tps(self) -> float | None:
        """Recency-aware median streaming tok/s on the active ``(pool_key, model, tier)`` tracker."""

        tracker, _tier = self._lookup_throughput_tracker()
        if tracker is None:
            return None
        recent = tracker.recent_tps()
        return round(recent, 2) if recent is not None else None

    def _resolve_health_hook(self) -> Any | None:
        gate = getattr(self, "service_gate", None)
        if gate is not None:
            return gate
        ref = getattr(self, "model_ref", None)
        return get_model_health(ref) if ref else None

    def _prune_rolling_hard_failures_locked(self, ref_ts: float | None = None) -> int:
        if not self._hard_failure_timestamps:
            return 0
        anchor = (
            self._hard_failure_timestamps[-1]
            if ref_ts is None
            else max(float(ref_ts), self._hard_failure_timestamps[-1])
        )
        cutoff = anchor - OUTAGE_ROLLING_WINDOW_SECONDS
        while self._hard_failure_timestamps and self._hard_failure_timestamps[0] < cutoff:
            self._hard_failure_timestamps.popleft()
        return len(self._hard_failure_timestamps)

    def _should_report_outage_failure(self) -> bool:
        now = time.monotonic()
        with self._lock:
            consec_tripped = self._consecutive_hard_failures >= OUTAGE_TRIP_CONSECUTIVE_FAILURES
            rolling_count = self._prune_rolling_hard_failures_locked(clock.now())
            rolling_tripped = rolling_count >= OUTAGE_TRIP_ROLLING_FAILURES
            if not (consec_tripped or rolling_tripped):
                return False
            if (now - self._last_outage_report_at) < OUTAGE_REPORT_COOLDOWN_SECONDS:
                return False
            self._last_outage_report_at = now
            return True

    def _build_early_pacing_hint(
        self,
        now: float | None = None,
        *,
        base_budget: float | None = None,
        started_at: float | None = None,
        commit: bool = False,
    ) -> str | None:
        now_awake = clock.now() if now is None else float(now)
        eff_dl = self.effective_deadline(now_awake)
        if eff_dl is not None and now_awake >= eff_dl:
            return None
        with self._lock:
            if self._early_pacing_hint_emitted:
                return None
            if self.answered < EARLY_PACING_MIN_CALLS:
                return None
            origin = self._started_at if started_at is None else float(started_at)
            elapsed = max(0.0, now_awake - origin)
            if base_budget is not None and float(base_budget) > 0.0:
                budget_s = float(base_budget)
            elif self.deadline is not None and self.deadline > origin:
                budget_s = float(self.deadline - origin)
            else:
                budget_s = 0.0
            if budget_s <= 0.0:
                return None
            remaining = (eff_dl - now_awake) if eff_dl is not None else max(0.0, budget_s - elapsed)
            if remaining >= EARLY_PACING_MAX_REMAINING_SHARE * budget_s:
                return None
            wait_s = float(self.llm_wait_seconds)
            ratio = wait_s / elapsed if elapsed > 0.0 else 0.0
            if ratio <= EARLY_PACING_LLM_WAIT_SHARE:
                return None
            if commit:
                self._early_pacing_hint_emitted = True
                self.pacing_hints_emitted += 1
        rem_txt = f"（当前还剩 {(eff_dl - now_awake) / 60.0:.1f} 分钟）" if eff_dl is not None else ""
        return (
            f"[ecogym 节奏提示 · LLM 等待占比 {ratio:.0%}{rem_txt}] "
            "当前模型思考/流式返回耗时已占已用时间的 85% 以上，极易在中途超时。"
            "请立即缩短冗长思考输出、合并单次代码改动与本地检验步数，尽早确认并通过 submit 或 keep_start 收尾。"
        )

    def peek_early_pacing_hint(
        self,
        now: float | None = None,
        *,
        base_budget: float | None = None,
        started_at: float | None = None,
    ) -> str | None:
        """Side-effect-free check for the one-shot early pacing hint (commit only after injection succeeds)."""

        return self._build_early_pacing_hint(now=now, base_budget=base_budget, started_at=started_at, commit=False)

    def mark_early_pacing_hint_emitted(self) -> None:
        """Commit the one-shot early pacing hint after message injection succeeds."""

        with self._lock:
            if not self._early_pacing_hint_emitted:
                self._early_pacing_hint_emitted = True
                self.pacing_hints_emitted += 1

    def rollback_early_pacing_hint(self) -> None:
        """Undo an uncommitted one-shot pacing hint when outbound message injection fails."""

        with self._lock:
            if self._early_pacing_hint_emitted:
                self._early_pacing_hint_emitted = False
                self.pacing_hints_emitted = max(0, self.pacing_hints_emitted - 1)

    def consume_early_pacing_hint(
        self,
        now: float | None = None,
        *,
        base_budget: float | None = None,
        started_at: float | None = None,
    ) -> str | None:
        """One-shot pacing hint when ``llm_wait_seconds / elapsed > 0.85`` so slow thinking streams wrap up early."""

        return self._build_early_pacing_hint(now=now, base_budget=base_budget, started_at=started_at, commit=True)

    def _report_outage_failure(self, error: str, *, quota_exhausted: bool = False) -> None:
        hook = self._resolve_health_hook()
        if hook is None:
            return
        if _health_is_down(hook):
            if quota_exhausted:
                mark_q = getattr(hook, "mark_quota_exhausted", None)
                if callable(mark_q):
                    with contextlib.suppress(Exception):
                        mark_q(error)
            return
        report_fn = getattr(hook, "report_failure", None)
        if callable(report_fn):
            with contextlib.suppress(Exception):
                try:
                    report_fn(error, quota_exhausted=quota_exhausted)
                except TypeError:
                    report_fn(error)
            return
        confirm_fn = getattr(hook, "confirm", None)
        if callable(confirm_fn):
            with contextlib.suppress(Exception):
                try:
                    confirm_fn(error, quota_exhausted=quota_exhausted)
                except TypeError:
                    confirm_fn(error)

    def _report_outage_success(self) -> None:
        hook = self._resolve_health_hook()
        if hook is None:
            return
        rec_fn = getattr(hook, "record_success", None)
        if callable(rec_fn):
            with contextlib.suppress(Exception):
                rec_fn()

    def local_queue_timeout_seconds(self, until: float | None = None) -> float:
        """Merged awake seconds attributable strictly to local limiter ``queue_timeout`` contention."""

        with self._lock:
            spans = list(getattr(self, "_local_queue_timeout_spans", ()))
        if not spans:
            return 0.0
        end = clock.now() if until is None else until
        intervals: list[tuple[float, float]] = []
        for start, stop in spans:
            clamped = min(stop, end) if until is not None else stop
            if clamped > start:
                intervals.append((start, clamped))
        return _merge_interval_seconds(intervals) if intervals else 0.0

    def outage_pause_seconds(self, until: float | None = None, *, include_ongoing: bool = True) -> float:
        """Merged awake seconds this gateway spent cleanly paused while an outage gate was open."""

        with self._lock:
            spans = list(getattr(self, "_outage_pause_spans", ()))
            active = list(getattr(self, "_active_outage_pauses", {}).values()) if include_ongoing else []
        end = clock.now() if until is None else until
        intervals: list[tuple[float, float]] = []
        for start, stop in spans:
            clamped = min(stop, end) if until is not None else stop
            if clamped > start:
                intervals.append((start, clamped))
        for start in active:
            if end > start:
                intervals.append((start, end))
        return _merge_interval_seconds(intervals) if intervals else 0.0

    def uncompensated_excess_slow_wait_seconds(
        self, until: float | None = None, *, include_ongoing: bool = True
    ) -> float:
        """Excess slow-wait seconds not already compensated via bounded slow-wait/throttle extensions."""

        slow_comp = self.slow_wait_compensated_seconds(until, include_ongoing=include_ongoing)
        throttle_comp = self.throttle_compensated_seconds(until, include_ongoing=include_ongoing)
        with self._lock:
            excess_slow = max(0.0, float(self.excess_slow_wait_seconds))
        return max(0.0, excess_slow - slow_comp - throttle_comp)

    def to_dict(self) -> dict[str, Any]:
        """Export gateway call, hint, compensation split, and LLM HTTP latency telemetry."""

        now = clock.now()
        hard_comp = self.hard_stall_compensated_seconds(now, include_ongoing=False)
        slow_comp = self.slow_wait_compensated_seconds(now, include_ongoing=False)
        throttle_comp = self.throttle_compensated_seconds(now, include_ongoing=False)
        throttle_saturated = self.throttle_cap_saturated(now, include_ongoing=False)
        outage_paused = self.outage_pause_seconds(now, include_ongoing=False)
        local_q_timeout_s = self.local_queue_timeout_seconds()
        ref_tps = self.baseline_stream_tps
        recent_tps = self.recent_stream_tps
        tps_tier = self.throughput_concurrency_tier
        with self._lock:
            rolling_fails = self._prune_rolling_hard_failures_locked(now)
            excess_slow = max(0.0, float(self.excess_slow_wait_seconds))
            throttle_excess = max(0.0, float(self.throttle_excess_seconds))
            uncomp_excess_slow = max(0.0, excess_slow - float(slow_comp) - float(throttle_comp))
            return {
                "tokens": int(self.tokens),
                "output_tokens": int(self.output_tokens),
                "metered_tokens": int(self.metered),
                "llm_calls": int(self.calls),
                "answered_calls": int(self.answered),
                "failed_calls": int(self.failed),
                "local_queue_timeouts": int(self.local_queue_timeouts),
                "local_queue_timeout_seconds": round(float(local_q_timeout_s), 1),
                "quota_exhausted": bool(self.quota_exhausted),
                "quota_exhausted_calls": int(self.quota_exhausted_calls),
                "quota_exhausted_error": str(self.quota_exhausted_error or ""),
                "rolling_hard_failures": int(rolling_fails),
                "refused_calls": int(self.refused),
                "degenerate_aborts": int(self.degenerate_aborts),
                "sse_degenerate_aborts": int(self.sse_degenerate_aborts),
                "main_sse_degenerate_aborts": int(self.main_sse_degenerate_aborts),
                "sse_degenerate_retries": int(self.sse_degenerate_retries),
                "sse_degenerate_graceful_stops": int(self.sse_degenerate_graceful_stops),
                "last_chat_was_sse_degenerate": bool(self.last_chat_was_sse_degenerate),
                "tool_loop_aborted": bool(self.tool_loop_aborted),
                "tool_loop_reason": str(self.tool_loop_reason or ""),
                "stall_aborted": bool(self.stall_aborted),
                "stall_abort_reason": str(self.stall_abort_reason or ""),
                "consecutive_stream_idle_timeouts": int(self._consecutive_stream_idle_timeouts),
                "budget_hints_emitted": int(self.budget_hints_emitted),
                "zero_eval_checkpoints_emitted": int(self.zero_eval_checkpoints_emitted),
                "token_budget_hints_emitted": int(self.token_budget_hints_emitted),
                "pacing_hints_emitted": int(self.pacing_hints_emitted),
                "noop_hints_emitted": int(self.noop_hints_emitted),
                "noop_hard_errors_emitted": int(self.noop_hard_errors_emitted),
                "slow_call_count": int(self.slow_call_count),
                "excess_slow_wait_seconds": round(excess_slow, 1),
                "uncompensated_excess_slow_wait_seconds": round(uncomp_excess_slow, 1),
                "llm_wait_seconds": round(float(self.llm_wait_seconds), 1),
                "active_stream_seconds": round(float(self.active_stream_seconds), 1),
                "qualifying_output_tokens": int(self.qualifying_output_tokens),
                "hard_stall_compensated_seconds": round(float(hard_comp), 1),
                "slow_wait_compensated_seconds": round(float(slow_comp), 1),
                "ttfb_excess_seconds": round(float(self.ttfb_excess_seconds), 1),
                "stream_pause_seconds": round(float(self.stream_pause_seconds), 1),
                "baseline_stream_tps": ref_tps,
                **({"recent_stream_tps": recent_tps} if recent_tps is not None else {}),
                **({"throughput_concurrency_tier": tps_tier} if tps_tier is not None else {}),
                "throttle_excess_seconds": round(throttle_excess, 1),
                "throttle_compensated_seconds": round(float(throttle_comp), 1),
                "throttle_cap_saturated": bool(throttle_saturated),
                "outage_pause_seconds": round(float(outage_paused), 1),
            }

    @property
    def calls_started(self) -> int:
        """Calls that entered the gateway on their way to the provider, recorded or not (``calls`` counts the
        recorded ones only: a call still running when the gateway closed may never be)."""

        with self._lock:
            return self._calls_started

    @property
    def failing(self) -> bool:
        """Whether the latest completed model call failed (completion-ordered so overlapping subagent failures
        that finished before an answered main-agent call never trigger phantom failure extrapolation)."""

        with self._lock:
            outcome_events = getattr(self, "_outcome_events", ())
            if len(outcome_events) == len(self._outcomes) and outcome_events:
                latest = max(outcome_events, key=lambda item: (item[1], item[0], 1 if item[2] else 0))
                return not latest[2]
            return bool(self._outcomes) and not max(self._outcomes)[1]

    def _wait_seconds(
        self,
        until: float | None,
        *,
        include_outcomes: bool = False,
        include_stalled: bool = False,
        include_cutoff: bool = False,
        include_queued: bool = False,
        include_ongoing: bool = True,
        require_answered: bool = False,
    ) -> float:
        """Merged awake seconds across requested failing-streak, stalled-span, cutoff-span, and queue intervals."""

        with self._lock:
            outcome_events = getattr(self, "_outcome_events", ())
            use_events = len(outcome_events) == len(self._outcomes) and bool(outcome_events)
            events = list(outcome_events) if (include_outcomes and use_events) else []
            ordered = sorted(self._outcomes) if (include_outcomes and not use_events) else []
            spans = list(self._stalled_spans) if include_stalled else []
            cutoff_spans = list(getattr(self, "_cutoff_stalled_spans", ())) if include_cutoff else []
            queued = list(self._queued_spans) if include_queued else []
            answered = self.answered
        end = clock.now() if until is None else until
        intervals: list[tuple[float, float]] = []
        if include_outcomes:
            if events:
                # Completion-ordered accounting: an overlapping subagent call that starts after a main call
                # begins and fails before the main call answers only counts its bounded [began, finished] span
                # and never opens a phantom ongoing failure streak past the answered call.
                ordered_ev = sorted(events, key=lambda item: (item[1], item[0], 1 if item[2] else 0))
                failing_since: float | None = None
                pending_fail_spans: list[tuple[float, float]] = []
                for began, finished, ok in ordered_ev:
                    if until is not None and began >= end:
                        if ok and failing_since is not None:
                            stop_at = min(max(began, failing_since), end)
                            if stop_at > failing_since:
                                intervals.append((failing_since, stop_at))
                            intervals.extend(pending_fail_spans)
                            failing_since = None
                            pending_fail_spans.clear()
                        continue
                    if ok:
                        if failing_since is not None:
                            stop_at = max(began, failing_since)
                            if until is not None:
                                stop_at = min(stop_at, end)
                            if stop_at > failing_since:
                                intervals.append((failing_since, stop_at))
                            intervals.extend(pending_fail_spans)
                            failing_since = None
                            pending_fail_spans.clear()
                    else:
                        if finished > began:
                            clamped = min(finished, end) if until is not None else finished
                            if clamped > began:
                                pending_fail_spans.append((began, clamped))
                        if failing_since is None:
                            failing_since = began
                if (
                    include_ongoing
                    and (not require_answered or answered > 0)
                    and failing_since is not None
                ):
                    intervals.extend(pending_fail_spans)
                    if end > failing_since:
                        intervals.append((failing_since, end))
            else:
                failing_since_legacy: float | None = None
                for began, ok in ordered:
                    if until is not None and began >= end:
                        if ok and failing_since_legacy is not None:
                            stop_at = min(began, end)
                            if stop_at > failing_since_legacy:
                                intervals.append((failing_since_legacy, stop_at))
                            failing_since_legacy = None
                        continue
                    if ok:
                        if failing_since_legacy is not None:
                            stop_at = min(began, end) if until is not None else began
                            if stop_at > failing_since_legacy:
                                intervals.append((failing_since_legacy, stop_at))
                            failing_since_legacy = None
                    elif failing_since_legacy is None:
                        failing_since_legacy = began
                if (
                    include_ongoing
                    and (not require_answered or answered > 0)
                    and failing_since_legacy is not None
                    and end > failing_since_legacy
                ):
                    intervals.append((failing_since_legacy, end))
        for start, stop in (*spans, *cutoff_spans, *queued):
            clamped = min(stop, end) if until is not None else stop
            if clamped > start:
                intervals.append((start, clamped))
        return _merge_interval_seconds(intervals) if intervals else 0.0

    def stalled_seconds(self, until: float | None = None) -> float:
        """Awake seconds the session waited on failed model calls: union of runs of consecutive failed calls (from
        the first to the start of the next answered one, or to ``until`` if the run has not ended) and bounded
        waits of calls cut off while queued or still waiting for a reply when the session closed."""

        return self._wait_seconds(until, include_outcomes=True, include_stalled=True, include_cutoff=True)

    def queued_seconds(self, until: float | None = None) -> float:
        """Awake seconds calls spent waiting behind the local upstream concurrency limiter."""

        return self._wait_seconds(until, include_queued=True)

    def lost_seconds(self, until: float | None = None) -> float:
        """Awake seconds lost to provider failures, cut-off waits, and local limiter queueing."""

        return self._wait_seconds(
            until,
            include_outcomes=True,
            include_stalled=True,
            include_cutoff=True,
            include_queued=True,
        )

    def _compensated_slow_wait(self, until: float | None) -> float:
        with self._lock:
            if self.answered <= 0:
                return 0.0
            recorded_total = float(getattr(self, "_compensated_slow_wait_seconds", 0.0) or 0.0)
            events = list(getattr(self, "_compensated_slow_wait_events", ()))
        if until is not None and events:
            return max(0.0, sum(excess for completed_at, excess in events if completed_at <= until))
        return max(0.0, recorded_total)

    def hard_stall_compensated_seconds(self, until: float | None = None, *, include_ongoing: bool = True) -> float:
        """Bounded awake seconds returned to the session deadline strictly for hard upstream stalls/429/5xx/SSL
        failures and local limiter queueing (decoupled from SSE throttle up to ``hard_stall_compensation_cap``)."""

        hard_cap = self.hard_stall_compensation_cap
        if hard_cap <= 0.0:
            return 0.0
        eff_ongoing = bool(include_ongoing) and not bool(getattr(self, "stall_aborted", False))
        hard_total = self._wait_seconds(
            until,
            include_outcomes=True,
            include_stalled=True,
            include_cutoff=False,
            include_queued=True,
            include_ongoing=eff_ongoing,
            require_answered=True,
        )
        return min(hard_cap, hard_total)

    def _check_uncompensated_stall_abort(self, now: float | None = None) -> bool:
        """Trip ``stall_aborted`` when an actively failing session exceeds ``max_uncompensated_stall_seconds``."""

        if self.stall_aborted:
            return True
        max_uncomp = getattr(self, "max_uncompensated_stall_seconds", None)
        if max_uncomp is None or float(max_uncomp) <= 0.0:
            return False
        if not self.failing:
            return False
        hard_raw = self._wait_seconds(
            now,
            include_outcomes=True,
            include_stalled=True,
            include_cutoff=False,
            include_queued=True,
            include_ongoing=True,
            require_answered=True,
        )
        hard_comp = min(self.hard_stall_compensation_cap, hard_raw)
        uncomp = max(0.0, hard_raw - hard_comp)
        if uncomp >= float(max_uncomp):
            with self._lock:
                if not self.stall_aborted:
                    self.stall_aborted = True
                    self.stall_abort_reason = (
                        f"uncompensated upstream stall ({uncomp:.0f}s >= {float(max_uncomp):.0f}s)"
                    )
            return True
        return False

    def _sse_remaining_cap(self, hard_comp: float) -> float:
        """Remaining compensation envelope for slow-wait + active-SSE throttle after decoupled hard-stall."""

        return min(
            self.stall_compensation_cap,
            max(0.0, self.combined_compensation_cap - max(0.0, float(hard_comp))),
        )

    def slow_wait_compensated_seconds(self, until: float | None = None, *, include_ongoing: bool = True) -> float:
        """Tightly capped awake seconds returned ONLY for pre-first-byte TTFB excess (>60s) and intra-stream
        silent pauses (>30s) on answered HTTP-200 calls — NEVER active SSE token generation time."""

        if self.stall_compensation_cap <= 0.0 or self.slow_wait_compensation_cap <= 0.0:
            return 0.0
        answered_slow = self._compensated_slow_wait(until)
        if answered_slow <= 0.0:
            return 0.0
        hard_comp = self.hard_stall_compensated_seconds(until, include_ongoing=include_ongoing)
        remaining_sse = self._sse_remaining_cap(hard_comp)
        slow_cap = min(self.slow_wait_compensation_cap, remaining_sse)
        return min(slow_cap, SLOW_WAIT_COMPENSATION_WEIGHT * answered_slow)

    def _throttle_excess_until(self, until: float | None = None) -> float:
        with self._lock:
            recorded_total = float(getattr(self, "throttle_excess_seconds", 0.0) or 0.0)
            events = list(getattr(self, "_throttle_events", ()))
        if until is not None and events:
            return max(0.0, sum(delta for completed_at, delta in events if completed_at <= until))
        return max(0.0, recorded_total)

    def throttle_compensated_seconds(self, until: float | None = None, *, include_ongoing: bool = True) -> float:
        """Bounded awake seconds returned for active SSE throttling (``call_tps < 0.75 * eff_ref_tps``).

        Decoupled from hard-429 stall compensation via ``combined_compensation_cap`` (1200s ceiling) so a
        600s 429 storm preserves up to 600s of active-SSE throttle compensation, while zero-hard-stall runs
        remain bounded by ``stall_compensation_cap`` (900s). Never rewards verbosity at nominal speed or
        natively slow healthy models.
        """

        if self.stall_compensation_cap <= 0.0 or self.throttle_compensation_cap <= 0.0:
            return 0.0
        throttle_excess = self._throttle_excess_until(until)
        if throttle_excess <= 0.0:
            return 0.0
        hard_comp = self.hard_stall_compensated_seconds(until, include_ongoing=include_ongoing)
        slow_comp = self.slow_wait_compensated_seconds(until, include_ongoing=include_ongoing)
        remaining_sse = self._sse_remaining_cap(hard_comp)
        eff_cap = min(self.throttle_compensation_cap, max(0.0, remaining_sse - slow_comp))
        return min(eff_cap, throttle_excess)

    def throttle_cap_saturated(self, until: float | None = None, *, include_ongoing: bool = True) -> bool:
        """True when active SSE throttle compensation reached >= 90% of ``throttle_compensation_cap`` monotonically."""

        throttle_excess = self._throttle_excess_until(until)
        if throttle_excess <= 0.0 or self.stall_compensation_cap <= 0.0 or self.throttle_compensation_cap <= 0.0:
            return False
        hard_comp = self.hard_stall_compensated_seconds(until, include_ongoing=include_ongoing)
        slow_comp = self.slow_wait_compensated_seconds(until, include_ongoing=include_ongoing)
        throttle_comp = self.throttle_compensated_seconds(until, include_ongoing=include_ongoing)
        throttle_cap = self.throttle_compensation_cap
        remaining_sse = self._sse_remaining_cap(hard_comp)
        eff_cap = min(throttle_cap, max(0.0, remaining_sse - slow_comp))
        sat_threshold = THROTTLE_SATURATED_RATIO * throttle_cap
        if throttle_comp >= sat_threshold - 1e-9:
            return True
        return bool(throttle_excess >= sat_threshold - 1e-9 and throttle_excess > eff_cap)

    def compensated_seconds(self, until: float | None = None, *, include_ongoing: bool = True) -> float:
        """Total bounded awake seconds returned to the session deadline: decoupled hard-stall/queue
        compensation (<= 600s), tightly-capped TTFB-excess / intra-stream-pause compensation (<= 240s),
        and active-stream throttle compensation, bounded under ``combined_compensation_cap`` (<= 1200s).
        Teardown-cutoff waits are never compensated."""

        hard_comp = self.hard_stall_compensated_seconds(until, include_ongoing=include_ongoing)
        slow_comp = self.slow_wait_compensated_seconds(until, include_ongoing=include_ongoing)
        throttle_comp = self.throttle_compensated_seconds(until, include_ongoing=include_ongoing)
        return min(self.combined_compensation_cap, hard_comp + slow_comp + throttle_comp)

    def effective_deadline(self, now: float | None = None) -> float | None:
        """Awake-clock deadline including bounded stall/pause compensation and clean outage sleep pauses."""

        if self.deadline is None:
            return None
        return (
            self.deadline
            + self.compensated_seconds(now, include_ongoing=True)
            + self.outage_pause_seconds(now, include_ongoing=True)
        )

    def stream_deadline(self, now: float | None = None) -> float | None:
        """Awake-clock limit for an already-streaming SSE call (``effective_deadline + grace_seconds``)."""

        eff = self.effective_deadline(now)
        return None if eff is None else eff + self.grace_seconds

    def search_auth_broken(self) -> bool:
        """Whether web search (``SEARCH_PATH``) has already failed auth repeatedly with 0 HTTP 200 in this session."""

        with self._lock:
            return self._search_http_200 == 0 and self._search_auth_failed >= 2

    def _thread_breaker_for_locked(
        self, request: Any, *, register_main: bool = True
    ) -> tuple[str, _ToolLoopBreaker, bool]:
        """Resolve ``(thread_key, breaker, is_main_thread)`` under ``self._lock``.

        Resilient to context compaction: once the main thread registers a non-empty system/tool key
        (``_main_system_key``), subsequent requests carrying the identical system prompt and tool schema
        resolve to the main thread even after context compaction replaces ``first_user``.
        """

        thread_key = _conversation_thread_key(request)
        if thread_key == "__default__":
            return thread_key, self._tool_loop_breaker, True
        sys_key = _conversation_system_key(request)
        if self._main_thread_key is None and register_main:
            self._main_thread_key = thread_key
            self._main_system_key = sys_key
            self._thread_loop_breakers[thread_key] = self._tool_loop_breaker
            return thread_key, self._tool_loop_breaker, True
        if self._main_system_key is not None and sys_key is not None:
            is_main = sys_key == self._main_system_key
        else:
            is_main = thread_key == self._main_thread_key
        if is_main:
            canonical_main = self._main_thread_key or thread_key
            return canonical_main, self._tool_loop_breaker, True
        breaker = self._thread_loop_breakers.get(thread_key)
        if breaker is None:
            breaker = self._thread_loop_breakers[thread_key] = _ToolLoopBreaker(
                **self._tool_loop_breaker_kwargs
            )
        return thread_key, breaker, False

    def set_eval_progress_callback(
        self,
        callback: Callable[[], bool] | None,
        *,
        session_kind: str | None = None,
    ) -> None:
        """Bind an exogenous evaluation-progress callback (e.g. ``tools.evaluations > 0``) to loop breakers."""

        with self._lock:
            self._tool_loop_breaker_kwargs["eval_progress_callback"] = callback
            if session_kind is not None:
                self._tool_loop_breaker_kwargs["session_kind"] = str(session_kind or "auto").strip().lower()
            self._tool_loop_breaker.set_eval_progress_callback(callback, session_kind=session_kind)
            for br in self._thread_loop_breakers.values():
                br.set_eval_progress_callback(callback, session_kind=session_kind)

    def reset_tool_loop_breakers(self) -> None:
        """Reset all per-thread loop-breaker and SSE repetition-streak state (called between fresh continuations)."""

        with self._lock:
            self._tool_loop_breaker.reset()
            for br in self._thread_loop_breakers.values():
                br.reset()
            self._thread_loop_breakers.clear()
            self._aborted_thread_reasons.clear()
            self._main_thread_key = None
            self._main_system_key = None
            self._degenerate_streak = 0
            self.last_chat_was_sse_degenerate = False
            self._thread_degenerate_streaks.clear()
            self._thread_sse_degenerate_retries.clear()
            self._thread_pending_sse_recovery.clear()
            self._thread_sse_turn_fp.clear()
            self._thread_sse_last_graceful.clear()

    def reset_sse_degenerate_state(self) -> None:
        """Reset per-thread SSE repetition streaks/hints (e.g. before a clean continuation recovery session)."""

        with self._lock:
            self._degenerate_streak = 0
            self.last_chat_was_sse_degenerate = False
            self._thread_degenerate_streaks.clear()
            self._thread_sse_degenerate_retries.clear()
            self._thread_pending_sse_recovery.clear()
            self._thread_sse_turn_fp.clear()
            self._thread_sse_last_graceful.clear()

    def consume_pending_sse_recovery_hint(self, request: Any = None) -> str | None:
        """Consume any pending one-shot turn-level SSE repetition recovery hint for ``request``'s thread."""

        with self._lock:
            t_key, _breaker, _is_main = self._thread_breaker_for_locked(request, register_main=True)
            return self._thread_pending_sse_recovery.pop(t_key, None)

    def subagent_loop_refusal(self, request: Any) -> str | None:
        """Return abort reason iff ``request`` belongs to an isolated subagent thread that tripped its loop breaker."""

        with self._lock:
            t_key, _breaker, is_main = self._thread_breaker_for_locked(request, register_main=False)
            if is_main:
                return None
            return self._aborted_thread_reasons.get(t_key)

    def consume_pending_tool_loop_hint(self, request: Any = None) -> str | None:
        """Consume any pending single-turn corrective no-op hint scheduled for ``request``'s conversation thread."""

        with self._lock:
            _key, breaker, _is_main = self._thread_breaker_for_locked(request, register_main=True)
            return breaker.consume_hint()

    def consume_pending_tool_loop_intervention(self, request: Any = None) -> tuple[str | None, str]:
        """Consume any pending tool-loop intervention ``(message, kind)`` for ``request``'s thread."""

        with self._lock:
            _key, breaker, _is_main = self._thread_breaker_for_locked(request, register_main=True)
            return breaker.consume_intervention()

    def refusal(self) -> str | None:
        if self.mcp_tools_missing:
            return self.mcp_tools_missing_reason or f"missing required MCP tools ({self.required_mcp_tool_prefix}*)"
        if self.tool_loop_aborted:
            return self.tool_loop_reason or "degenerate tool-call loop detected"
        now_awake = clock.now()
        if self.stall_aborted or self._check_uncompensated_stall_abort(now_awake):
            return f"repeated upstream stalls aborted session ({self.stall_abort_reason or 'stall cap reached'})"
        eff = self.effective_deadline(now_awake)
        if eff is not None and now_awake > eff:  # awake time: a sleep or bounded provider stall spends no budget
            return "the session deadline has passed"
        if self.metered >= self.token_budget:
            return f"the session token budget ({self.token_budget} cost-weighted tokens) is spent"
        return None

    def pool_key(self, upstream: Any) -> tuple[str, str, int, str]:
        host = upstream.hostname or ""
        port = upstream.port or (443 if upstream.scheme == "https" else 80)
        proxy_id = self.proxy.geturl() if self.proxy is not None else ""
        key = (upstream.scheme or "https", host, port, proxy_id)
        with self._pool_keys_lock:
            self._touched_pool_keys.add(key)
        return key

    def connection(self, upstream: Any) -> http.client.HTTPConnection:
        """A connection whose timeout covers connecting only (``connect_timeout``): ``_relay`` connects it, then
        allows ``upstream_timeout`` for the response."""

        host = upstream.hostname or ""
        port = upstream.port or (443 if upstream.scheme == "https" else 80)
        if upstream.scheme == "http":
            return http.client.HTTPConnection(host, port, timeout=self.connect_timeout)
        context = _ssl_context()
        if self.proxy is not None:
            connection = http.client.HTTPSConnection(self.proxy.hostname or "", self.proxy.port or 80,
                                                     timeout=self.connect_timeout, context=context)
            connection.set_tunnel(host, port)
            return connection
        return http.client.HTTPSConnection(host, port, timeout=self.connect_timeout, context=context)

    def record(
        self,
        entry: dict[str, Any],
        *,
        started: float | None = None,
        ended: float | None = None,
        search_auth_counted: bool = False,
        content_type: str = "",
        pool_key: tuple[str, str, int, str] | None = None,
        retry_stalled_spans: Sequence[tuple[float, float]] = (),
        active_concurrency: float | int | str | None = None,
    ) -> None:
        """Count and log one call; ``started`` and ``ended`` are on the awake clock (default: now)."""

        began = clock.now() if started is None else started
        slow_wait_for_limiter: tuple[tuple[str, str, int, str], float] | None = None
        fast_call_for_limiter: tuple[str, str, int, str] | None = None
        duration_for_limiter: tuple[tuple[str, str, int, str], float] | None = None
        report_health_success = False
        with self._lock:
            if self._sealed:  # the session's record and log are final: a straggler changes neither
                self.late += 1
                return
            self.calls += 1
            self.tokens += tokens_of(entry.get("usage"))
            self.metered += metered_tokens(entry.get("usage"))
            is_search_call = SEARCH_PATH in str(entry.get("path") or "")
            if is_search_call:
                # Web search calls must never pollute main-model health/stall accounting
                # (answered, failed, _outcomes, _stalled_spans, _queued_spans, last_failure).
                if entry.get("status") == 200 and "error" not in entry and ("reply" in entry or "response" in entry):
                    self._search_http_200 += 1
                elif not search_auth_counted and entry.get("status") in (401, 403):
                    self._search_auth_failed += 1
            else:
                valid_reply = _is_valid_model_reply(entry, content_type=content_type)
                sse_t_key, _sse_breaker, sse_is_main = self._thread_breaker_for_locked(
                    entry.get("request"), register_main=True
                )
                if entry.get("degenerate_loop"):
                    self.degenerate_aborts += 1
                    self.sse_degenerate_aborts += 1
                    is_graceful = bool(entry.get("degenerate_graceful_stop"))
                    if is_graceful:
                        self.sse_degenerate_graceful_stops += 1
                    new_streak = self._thread_degenerate_streaks.get(sse_t_key, 0) + 1
                    self._thread_degenerate_streaks[sse_t_key] = new_streak
                    self._thread_sse_turn_fp[sse_t_key] = _sse_turn_fingerprint(entry.get("request"))
                    self._thread_sse_last_graceful[sse_t_key] = is_graceful
                    t_retries = self._thread_sse_degenerate_retries.get(sse_t_key, 0)
                    if not is_graceful and t_retries < MAX_SSE_DEGENERATE_RECOVERY_RETRIES:
                        self._thread_pending_sse_recovery[sse_t_key] = _SSE_DEGENERATE_RECOVERY_HINT
                    else:
                        self._thread_pending_sse_recovery.pop(sse_t_key, None)
                    if sse_is_main:
                        self.main_sse_degenerate_aborts += 1
                        self._degenerate_streak = new_streak
                        self.last_chat_was_sse_degenerate = True
                elif valid_reply:
                    self._thread_degenerate_streaks[sse_t_key] = 0
                    self._thread_sse_last_graceful[sse_t_key] = False
                    self._thread_pending_sse_recovery.pop(sse_t_key, None)
                    if sse_is_main:
                        self._degenerate_streak = 0
                        self.last_chat_was_sse_degenerate = False
                # an empty/invalid 200 is no answer: a provider coming back from an outage sent those, and sessions
                # whose only "answers" were empty/keepalive/HTML/garbage would otherwise count as having run
                raw_up = entry.get("upstream_seconds")
                raw_sec = entry.get("seconds")
                queued_raw = max(0.0, float(entry.get("queued_seconds") or 0.0))
                has_up = (
                    isinstance(raw_up, (int, float))
                    and not isinstance(raw_up, bool)
                    and math.isfinite(float(raw_up))
                )
                has_sec = (
                    isinstance(raw_sec, (int, float))
                    and not isinstance(raw_sec, bool)
                    and math.isfinite(float(raw_sec))
                )
                if has_up and has_sec:
                    # Guard against double-counting queued_seconds even if a caller passes raw wall time in raw_up.
                    call_wait = min(max(0.0, float(raw_up)), max(0.0, float(raw_sec) - queued_raw))
                elif has_up:
                    call_wait = max(0.0, float(raw_up))
                elif has_sec:
                    call_wait = max(0.0, float(raw_sec) - queued_raw)
                elif ended is not None and ended > began:
                    call_wait = max(0.0, float(ended - began) - queued_raw)
                else:
                    call_wait = 0.0
                raw_ttfb = entry.get("first_byte_seconds")
                ttfb = (
                    max(0.0, float(raw_ttfb))
                    if isinstance(raw_ttfb, (int, float))
                    and not isinstance(raw_ttfb, bool)
                    and math.isfinite(float(raw_ttfb))
                    else None
                )
                raw_pause = entry.get("stream_pause_seconds")
                stream_pause = (
                    max(0.0, float(raw_pause))
                    if isinstance(raw_pause, (int, float))
                    and not isinstance(raw_pause, bool)
                    and math.isfinite(float(raw_pause))
                    else 0.0
                )
                if valid_reply:
                    self.answered += 1
                    report_health_success = True
                    if call_wait > 0.0:
                        duration_for_limiter = (
                            pool_key if pool_key is not None else self._default_pool_key(),
                            call_wait,
                        )
                    call_out_tokens = output_tokens_of(entry.get("usage"))
                    self.output_tokens += call_out_tokens
                    self._consecutive_hard_failures = 0
                    self._consecutive_stream_idle_timeouts = 0
                    finished_at = ended if (ended is not None and ended >= began) else (began + call_wait)
                    self._outcomes.append((began, True))
                    self._outcome_events.append((began, finished_at, True))
                    self.llm_wait_seconds += call_wait
                    net_ttfb = (
                        min(ttfb, call_wait)
                        if (ttfb is not None and queued_raw > 0.0 and call_wait > 0.0)
                        else ttfb
                    )
                    ttfb_excess = (
                        max(0.0, net_ttfb - SLOW_TTFB_THRESHOLD_SECONDS)
                        if net_ttfb is not None
                        else 0.0
                    )
                    if call_wait > 0.0:
                        max_pause = max(0.0, call_wait - (net_ttfb or 0.0))
                        net_pause = min(stream_pause, max_pause)
                    else:
                        net_pause = stream_pause
                    if ttfb_excess > 0.0:
                        self.ttfb_excess_seconds += ttfb_excess
                    if net_pause > 0.0:
                        self.stream_pause_seconds += net_pause
                    comp_slow_delta = ttfb_excess + net_pause
                    if comp_slow_delta > 0.0:
                        self._compensated_slow_wait_seconds += comp_slow_delta
                        self._compensated_slow_wait_events.append((finished_at, comp_slow_delta))
                    active_stream_s = max(0.0, call_wait - (net_ttfb or 0.0) - net_pause)
                    is_slow_call = call_wait >= SLOW_CALL_THRESHOLD_SECONDS
                    qualifying_stream = (
                        call_out_tokens >= THROUGHPUT_MIN_OUTPUT_TOKENS
                        and active_stream_s >= THROUGHPUT_MIN_ACTIVE_SECONDS
                    )
                    short_slow_stream = (
                        not qualifying_stream
                        and is_slow_call
                        and call_out_tokens > 0
                        and active_stream_s >= THROUGHPUT_MIN_ACTIVE_SECONDS
                    )
                    if qualifying_stream or short_slow_stream:
                        eff_pool_key = pool_key if pool_key is not None else self._default_pool_key()
                        req_obj = entry.get("request")
                        rep_obj = entry.get("reply")
                        raw_model = (
                            entry.get("model")
                            or (req_obj.get("model") if isinstance(req_obj, dict) else None)
                            or (rep_obj.get("model") if isinstance(rep_obj, dict) else None)
                            or self.model_ref
                            or ""
                        )
                        eff_model = _canonical_throughput_model(raw_model)
                        eff_concurrency = _resolve_active_concurrency(
                            active_concurrency,
                            entry.get("active_concurrency"),
                            eff_pool_key,
                        )
                        eff_tier = _concurrency_tier(eff_concurrency)
                        entry["throughput_concurrency_tier"] = eff_tier
                        call_tps = float(call_out_tokens) / active_stream_s
                        tracker = _throughput_tracker_for(eff_pool_key, eff_model, eff_tier)
                        if qualifying_stream:
                            self.active_stream_seconds += active_stream_s
                            self.qualifying_output_tokens += call_out_tokens
                            tkey = (eff_pool_key, eff_model, eff_tier)
                            self._last_throughput_key = tkey
                            self._throughput_tier_seconds[tkey] = (
                                self._throughput_tier_seconds.get(tkey, 0.0) + active_stream_s
                            )
                            tracker.observe(call_tps)
                        ref_tps = tracker.reference_tps()
                        if ref_tps is not None and ref_tps > 0.0:
                            eff_ref_tps: float | None = ref_tps
                        elif is_slow_call:
                            eff_ref_tps = max(THROUGHPUT_REF_MIN_TPS, THROUGHPUT_NOMINAL_FLOOR_TPS)
                        else:
                            eff_ref_tps = None
                        if (
                            eff_ref_tps is not None
                            and eff_ref_tps > 0.0
                            and call_tps < THROTTLE_TRIGGER_RATIO * eff_ref_tps
                        ):
                            expected_active = float(call_out_tokens) / (THROTTLE_TARGET_RATIO * eff_ref_tps)
                            if short_slow_stream:
                                # Short-output slow turns (<64 tokens) subtract the normal reasoning baseline so
                                # only genuine excess slow-stream wait beyond baseline + TTFB is credited.
                                baseline_active = max(0.0, SLOW_CALL_BASELINE_SECONDS - (net_ttfb or 0.0))
                                expected_active = max(expected_active, baseline_active)
                            throttle_delta = max(0.0, active_stream_s - expected_active)
                            if throttle_delta > 0.0:
                                self.throttle_excess_seconds += throttle_delta
                                self._throttle_events.append((finished_at, throttle_delta))
                                entry["throttle_excess_seconds"] = round(throttle_delta, 3)
                    if (
                        is_slow_call
                        or (net_ttfb is not None and net_ttfb >= SLOW_TTFB_THRESHOLD_SECONDS)
                        or net_pause > 0.0
                    ):
                        self.slow_call_count += 1
                        excess_delta = max(
                            comp_slow_delta,
                            max(0.0, max(call_wait, net_ttfb or 0.0) - SLOW_CALL_BASELINE_SECONDS),
                        )
                        self.excess_slow_wait_seconds += excess_delta
                        entry["slow_call"] = True
                        if excess_delta > 0.0:
                            slow_wait_for_limiter = (
                                pool_key if pool_key is not None else self._default_pool_key(),
                                excess_delta,
                            )
                    else:
                        fast_call_for_limiter = pool_key if pool_key is not None else self._default_pool_key()
                    for r_start, r_stop in retry_stalled_spans:
                        if r_stop > r_start:
                            self._stalled_spans.append((float(r_start), float(r_stop)))
                    if not entry.get("degenerate_graceful_stop"):
                        t_key, t_breaker, is_main_thread = self._thread_breaker_for_locked(
                            entry.get("request"), register_main=True
                        )
                        loop_hit = t_breaker.observe(
                            entry.get("reply"),
                            request=entry.get("request"),
                            now=ended if ended is not None else began,
                        )
                        if loop_hit is not None:
                            if is_main_thread:
                                if not self.tool_loop_aborted:
                                    self.tool_loop_aborted = True
                                    self.tool_loop_reason = loop_hit
                                    self.degenerate_aborts += 1
                                    entry["tool_loop_aborted"] = loop_hit
                            else:
                                self._aborted_thread_reasons[t_key] = loop_hit
                                entry["subagent_tool_loop_aborted"] = loop_hit
                        elif t_breaker.pending_hint is not None:
                            entry["noop_hint_scheduled"] = True
                            if t_breaker.pending_hint_kind == "noop_hard_error":
                                entry["noop_hard_error_scheduled"] = True
                    queued = float(entry.get("queued_seconds") or 0.0)
                    if queued >= 0.5:
                        q_stop = (min(ended, began + queued) if (ended is not None and ended > began)
                                  else (began + queued))
                        if q_stop > began:
                            self._queued_spans.append((began, q_stop))
                elif entry.get("mcp_tools_missing"):
                    # Turn-1 MCP preflight refusal: local harness/DSH startup defect, never an upstream provider outage.
                    detail = entry.get("error") or self.mcp_tools_missing_reason or "missing required MCP tools"
                    self.last_failure = f"429: {str(detail).strip()[:400]}"
                elif entry.get("subagent_tool_loop_aborted"):
                    # Isolated subagent loop refusal: never pollutes main-agent failure/stall telemetry.
                    pass
                elif entry.get("degenerate_loop") and not sse_is_main:
                    # Isolated subagent SSE repetition abort: never pollutes main-agent failed/failing/stalled_seconds.
                    pass
                elif entry.get("queue_timeout"):
                    # Local limiter queue contention hit max_wait before deadline: retryable synthetic 429.
                    # Strictly segregated from upstream failed_calls / last_failure / outage counters while
                    # still tracking queued_spans (for deadline relief) and _local_queue_timeout_spans.
                    self.local_queue_timeouts += 1
                    waited = float(entry.get("queued_seconds") or entry.get("seconds") or 0.0)
                    stop = ended if ended is not None else (began + waited)
                    if stop > began:
                        self._queued_spans.append((began, stop))
                        self._local_queue_timeout_spans.append((began, stop))
                    detail = entry.get("error") or "local upstream queue busy"
                    self.last_local_queue_error = f"429: {str(detail).strip()[:400]}"
                elif entry.get("aborted_in_queue"):
                    # Session ended while this call waited behind the upstream concurrency limiter: count the exact
                    # bounded wait it actually spent as a teardown cutoff (lost, never compensated).
                    self.failed += 1
                    waited = float(entry.get("queued_seconds") or entry.get("seconds") or 0.0)
                    stop = ended if ended is not None else (began + waited)
                    if stop > began:
                        self._cutoff_stalled_spans.append((began, stop))
                elif entry.get("aborted_by_close"):
                    # Interrupted because the session itself closed/timed out: does not flip ``failing`` or extrapolate
                    # past session end, and never retroactively inflates compensated_seconds, while time already spent
                    # queued, waiting without a first byte, or stalled silent before close still counts as lost stall.
                    self.failed += 1
                    queued = float(entry.get("queued_seconds") or 0.0)
                    elapsed = float(entry.get("seconds") or 0.0)
                    stop = ended if ended is not None else (began + elapsed)
                    if "first_byte_seconds" not in entry and stop > began:
                        self._cutoff_stalled_spans.append((began, stop))
                    else:
                        if queued > 0.0:
                            q_end = min(stop, began + queued) if stop > began else began + queued
                            self._cutoff_stalled_spans.append((began, q_end))
                        idle = float(entry.get("stream_idle_seconds") or 0.0)
                        if idle >= 15.0 and stop > began:
                            self._cutoff_stalled_spans.append((max(began, stop - idle), stop))
                        active_wait = max(0.0, call_wait - (idle if idle >= 15.0 else 0.0))
                        self.llm_wait_seconds += active_wait
                        if (
                            active_wait >= SLOW_CALL_THRESHOLD_SECONDS
                            or (ttfb is not None and ttfb >= SLOW_TTFB_THRESHOLD_SECONDS)
                        ):
                            self.slow_call_count += 1
                            cutoff_excess = max(
                                0.0, max(active_wait, ttfb or 0.0) - SLOW_CALL_BASELINE_SECONDS
                            )
                            self.excess_slow_wait_seconds += cutoff_excess
                            entry["slow_call"] = True
                else:
                    self.failed += 1
                    failed_at = ended if (ended is not None and ended >= began) else (began + call_wait)
                    err_low = str(entry.get("error") or "").lower()
                    if "upstream stream idle timeout" in err_low:
                        self._consecutive_stream_idle_timeouts += 1
                        max_idle_to = int(getattr(self, "max_consecutive_stream_idle_timeouts", 0) or 0)
                        if (
                            max_idle_to > 0
                            and self._consecutive_stream_idle_timeouts >= max_idle_to
                            and not self.stall_aborted
                        ):
                            self.stall_aborted = True
                            self.stall_abort_reason = (
                                f"consecutive upstream stream idle timeouts "
                                f"({self._consecutive_stream_idle_timeouts})"
                            )
                            entry["stall_aborted"] = self.stall_abort_reason
                    else:
                        self._consecutive_stream_idle_timeouts = 0
                    if _is_hard_outage_entry(entry):
                        self._consecutive_hard_failures += 1
                        self._hard_failure_timestamps.append(failed_at)
                        self._prune_rolling_hard_failures_locked(failed_at)
                    else:
                        self._consecutive_hard_failures = 0
                    self._outcomes.append((began, False))
                    self._outcome_events.append((began, failed_at, False))
                    if entry.get("status") == 200 and "error" not in entry:
                        snippet = str(entry.get("response") or "").strip()[:200]
                        detail = f"empty/invalid 200 reply ({snippet})" if snippet else "empty/invalid 200 reply"
                    else:
                        detail = entry.get("error") or entry.get("response") or ""
                    self.last_failure = f"{entry.get('status') or 'no response'}: {str(detail).strip()[:400]}"
                    if entry.get("quota_exhausted") or is_quota_exhausted_error(
                        entry.get("status") if isinstance(entry.get("status"), int) else None,
                        str(detail),
                    ):
                        entry["quota_exhausted"] = True
                        self.quota_exhausted = True
                        self.quota_exhausted_calls += 1
                        self.quota_exhausted_error = self.last_failure[:400]
            entry["seq"] = self.calls
            entry["tokens_total"] = self.tokens
            entry["metered_total"] = self.metered
        if not self.stall_aborted and self.failing:
            self._check_uncompensated_stall_abort(ended if ended is not None else clock.now())
        if report_health_success:
            self._report_outage_success()
        if duration_for_limiter is not None:
            with _LIMITERS_LOCK:
                dur_lim = _UPSTREAM_LIMITERS.get(duration_for_limiter[0])
            if dur_lim is not None:
                dur_lim.record_call_duration(duration_for_limiter[1])
        if slow_wait_for_limiter is not None:
            with _LIMITERS_LOCK:
                existing_lim = _UPSTREAM_LIMITERS.get(slow_wait_for_limiter[0])
            if existing_lim is not None:
                existing_lim.record_slow_wait(slow_wait_for_limiter[1])
        elif fast_call_for_limiter is not None:
            with _LIMITERS_LOCK:
                existing_lim = _UPSTREAM_LIMITERS.get(fast_call_for_limiter)
            if existing_lim is not None:
                existing_lim.record_fast_call()
        # Serialize outside _lock so large payloads do not stall concurrent call accounting.
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._write_lock:
            if not self._sealed:
                if self._log_stream is None:
                    self._log_stream = self.log_path.open("a", encoding="utf-8")
                self._log_stream.write(line)
                self._log_stream.flush()
        if self.on_call is not None:
            with contextlib.suppress(Exception):
                self.on_call({key: entry.get(key) for key in ("seq", "path", "status", "usage", "seconds", "model")})


def _handler(gateway: Gateway) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # quiet
            return None

        def _json(self, status: int, message: str, *, headers: dict[str, str] | None = None) -> None:
            data = json.dumps({"error": {"message": f"ecogym gateway: {message}", "type": "ecogym_gateway"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for hkey, hval in (headers or {}).items():
                self.send_header(hkey, hval)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _token(self) -> str:
            bearer = self.headers.get("Authorization", "")
            return bearer[7:].strip() if bearer.startswith("Bearer ") else self.headers.get("x-api-key", "").strip()

        def do_GET(self) -> None:
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

        def _enter_admitted(self) -> int | None:
            reason = gateway.refusal()
            if reason:
                with gateway._lock:
                    gateway.refused += 1
                    if "deadline" in reason:
                        gateway.deadline_refused = True
                    if "token budget" in reason:
                        gateway.token_budget_refused = True
                # "quota exhausted" is what DSH classifies as QUOTA, which it does not retry: waiting changes
                # nothing here, and the session's retry policy would otherwise keep it for minutes
                self._json(429, f"session quota exhausted: {reason}")
                return None
            ident = gateway._enter()
            if ident is None:
                now_awake = clock.now()
                eff = gateway.effective_deadline(now_awake)
                if eff is not None and now_awake >= eff:
                    with gateway._lock:
                        gateway.deadline_refused = True
                self._json(429, "session quota exhausted: the session has ended")
                return None
            return ident

        def _forward(self, method: str) -> None:
            try:
                body = _read_request_body(self.rfile, self.headers, MAX_REQUEST_BYTES) if method == "POST" else b""
            except _BodyTooLargeError as error:
                self.close_connection = True
                return self._json(413, str(error))
            except ValueError as error:
                self.close_connection = True
                return self._json(400, f"malformed request body: {error}")
            if self._token() != gateway.token:
                return self._json(401, "unauthorized")
            raw_prefix_sub = self.path[len(PREFIX):].split("?", 1)[0] if self.path.startswith(PREFIX + "/") else ""
            norm_prefix_sub = posixpath.normpath(unquote(raw_prefix_sub)) if raw_prefix_sub.startswith("/") else ""
            use_hybrid_search = bool(
                gateway.search_mode in ("hybrid", "free")
                and (norm_prefix_sub == SEARCH_PATH.rstrip("/") or norm_prefix_sub.startswith(SEARCH_PATH))
            )
            if use_hybrid_search:
                if not gateway.permits(method, PREFIX, raw_prefix_sub):
                    with gateway._lock:
                        gateway.refused += 1
                    return self._json(403, f"{method} {self.path} is not open in this session: only chat completions "
                                           "on the session's own route, and web search")
                ident = self._enter_admitted()
                if ident is None:
                    return
                try:
                    self._handle_hybrid_search(method, body, norm_prefix_sub)
                finally:
                    gateway._leave(ident)
                return
            found = gateway.upstream_for(self.path)
            if found is None:
                return self._json(404, f"unknown route {self.path}")
            subpath = self.path[len(found[0]):].split("?", 1)[0]
            if not gateway.permits(method, found[0], subpath):
                with gateway._lock:
                    gateway.refused += 1
                return self._json(403, f"{method} {self.path} is not open in this session: only chat completions "
                                       "on the session's own route, and web search")
            if found[0] == PREFIX and subpath.startswith(SEARCH_PATH) and gateway.search_auth_broken():
                with gateway._lock:
                    gateway.refused += 1
                return self._json(
                    403,
                    "web search authentication already failed repeatedly in this session; "
                    "skipping further upstream search calls",
                )
            ident = self._enter_admitted()
            if ident is None:
                return
            try:
                self._relay(method, body, found, ident)
            finally:
                gateway._leave(ident)

        def _handle_hybrid_search(self, method: str, body: bytes, subpath: str) -> None:
            started, awake = time.monotonic(), clock.now()
            req_obj: Any = None
            try:
                req_obj = json.loads(body) if body else {}
            except json.JSONDecodeError:
                req_obj = {}
            entry: dict[str, Any] = {
                "at": time.time(),
                "path": subpath,
                "method": method,
                "route": "deepseek",
                "request": req_obj,
            }
            if isinstance(req_obj, dict):
                entry["model"] = req_obj.get("model")
            ds_up = gateway._upstreams.get(PREFIX)
            ds_url = ds_up[0].geturl() if ds_up is not None else None
            ds_key = ds_up[1] if ds_up is not None else None
            eff_dl = gateway.effective_deadline(awake)
            remaining = (eff_dl - awake) if eff_dl is not None else float(gateway.upstream_timeout)
            search_timeout = max(3.0, min(15.0, float(remaining)))
            outcome = execute_hybrid_search(
                request_body=req_obj if isinstance(req_obj, dict) else {},
                request_bytes=body,
                subpath=subpath,
                mode=gateway.search_mode or "hybrid",
                deepseek_upstream=ds_url,
                deepseek_key=ds_key,
                deepseek_headers={k: v for k, v in self.headers.items()},
                proxy=gateway.proxy.geturl() if gateway.proxy is not None else None,
                timeout=search_timeout,
                free_backends=gateway._free_search_backends,
                cancel=gateway._close_event,
            )
            entry["status"] = outcome.status
            entry["seconds"] = round(time.monotonic() - started, 3)
            entry["reply"] = outcome.body
            entry["search_mode"] = outcome.mode
            entry["search_backends"] = outcome.backends_succeeded
            entry["search_backend_counts"] = outcome.backend_counts
            if outcome.backends_failed:
                entry["search_backends_failed"] = outcome.backends_failed
            if outcome.cached:
                entry["search_cached"] = True
            if outcome.deepseek_status is not None:
                entry["deepseek_search_status"] = outcome.deepseek_status
            if outcome.deepseek_auth_failed:
                entry["deepseek_search_auth_failed"] = True
            if outcome.deepseek_skipped_cooldown:
                entry["deepseek_search_skipped_cooldown"] = True
            if outcome.usage:
                entry["usage"] = outcome.usage
            if outcome.status != 200:
                entry["error"] = f"hybrid search returned HTTP {outcome.status}"
            gateway.record(entry, started=awake, ended=clock.now(), content_type="application/json")
            data = json.dumps(outcome.body, ensure_ascii=False).encode("utf-8")
            with contextlib.suppress(OSError):
                self.send_response(outcome.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        def _relay(self, method: str, body: bytes, found: tuple[str, tuple[Any, str, dict[str, str]]],
                   ident: int) -> None:
            prefix, (upstream, key, extra) = found
            path = upstream.path.rstrip("/") + self.path[len(prefix):]
            headers = {name: value for name, value in self.headers.items() if name.lower() not in HOP}
            if self.headers.get("Authorization"):
                headers["Authorization"] = f"Bearer {key}"
            if self.headers.get("x-api-key"):
                headers["x-api-key"] = key
            headers.update(extra)
            headers["Accept-Encoding"] = "identity"
            started, awake = time.monotonic(), clock.now()
            entry: dict[str, Any] = {"at": time.time(), "path": path, "method": method,
                                     "route": prefix.removeprefix(ROUTE_PREFIX).lstrip("/")}
            try:
                entry["request"] = json.loads(body) if body else None
            except json.JSONDecodeError:
                entry["request"] = body.decode("utf-8", "replace")[:100000]
            if isinstance(entry["request"], dict):
                entry["model"] = entry["request"].get("model")
            is_chat_request = method == "POST" and SEARCH_PATH not in path and isinstance(entry["request"], dict)
            if is_chat_request:
                with gateway._lock:
                    should_check_mcp = gateway.require_mcp_tools and not gateway._mcp_preflight_checked
                if should_check_mcp:
                    tool_names = _extract_request_tool_names(entry["request"])
                    req_prefix = gateway.required_mcp_tool_prefix.lower()
                    has_mcp = any(name.lower().startswith(req_prefix) for name in tool_names)
                    missing_reason: str | None = None
                    with gateway._lock:
                        if not gateway._mcp_preflight_checked:
                            gateway._mcp_preflight_checked = True
                            if not has_mcp:
                                sample = ", ".join(tool_names[:8]) if tool_names else "none"
                                missing_reason = (
                                    f"missing required MCP tools ({gateway.required_mcp_tool_prefix}*) on turn 1 "
                                    f"(saw {len(tool_names)} tools: {sample})"
                                )
                                gateway.mcp_tools_missing = True
                                gateway.mcp_tools_missing_reason = missing_reason
                                gateway.refused += 1
                    if missing_reason is not None:
                        entry["status"] = 429
                        entry["mcp_tools_missing"] = True
                        entry["error"] = missing_reason
                        entry["seconds"] = round(time.monotonic() - started, 3)
                        gateway.record(entry, started=awake, ended=clock.now())
                        self._json(429, f"session quota exhausted: {missing_reason}")
                        return
            outbound_body = body
            if is_chat_request:
                sub_loop_reason = gateway.subagent_loop_refusal(entry["request"])
                if sub_loop_reason is not None:
                    entry["status"] = 429
                    entry["subagent_tool_loop_aborted"] = sub_loop_reason
                    entry["error"] = f"subagent tool-call loop aborted: {sub_loop_reason}"
                    entry["seconds"] = round(time.monotonic() - started, 3)
                    gateway.record(entry, started=awake, ended=clock.now())
                    self._json(429, f"session quota exhausted: subagent tool-call loop aborted ({sub_loop_reason})")
                    return
                patched_request = entry["request"]
                sse_recovery_hint = gateway.consume_pending_sse_recovery_hint(patched_request)
                if sse_recovery_hint is not None:
                    patched = _inject_tool_hint(patched_request, sse_recovery_hint)
                    if patched is not None:
                        patched_request = patched
                        entry["sse_degenerate_retry_injected"] = True
                        with gateway._lock:
                            rec_t_key, _rec_br, _rec_main = gateway._thread_breaker_for_locked(
                                entry["request"], register_main=True
                            )
                            gateway._thread_sse_degenerate_retries[rec_t_key] = (
                                gateway._thread_sse_degenerate_retries.get(rec_t_key, 0) + 1
                            )
                            gateway.sse_degenerate_retries += 1
                pending_hint, pending_kind = gateway.consume_pending_tool_loop_intervention(patched_request)
                if pending_hint is not None:
                    if pending_kind == "noop_hard_error":
                        patched = _inject_hard_tool_error(patched_request, pending_hint)
                    else:
                        patched = _inject_tool_hint(patched_request, pending_hint)
                    if patched is not None:
                        patched_request = patched
                        entry["noop_hint_injected"] = pending_hint
                        if pending_kind == "noop_hard_error":
                            entry["noop_hard_error_injected"] = True
                        elif pending_kind in ("zero_progress_shell_warn", "zero_progress_shell_hard_warn"):
                            entry["shell_loop_hint_injected"] = pending_hint
                        with gateway._lock:
                            gateway.noop_hints_emitted += 1
                            if pending_kind == "noop_hard_error":
                                gateway.noop_hard_errors_emitted += 1
                budget_cb = gateway.budget_hint_callback
                if callable(budget_cb) and _trailing_non_mcp_tool_turn(
                    patched_request, mcp_prefix=gateway.required_mcp_tool_prefix
                ):
                    budget_hint: str | None = None
                    with contextlib.suppress(Exception):
                        raw_hint = budget_cb()
                        if isinstance(raw_hint, str) and raw_hint.strip():
                            budget_hint = raw_hint.strip()
                    if budget_hint is not None:
                        is_early_pacing = budget_hint.startswith("[ecogym 节奏提示")
                        is_zero_eval_cp = budget_hint.startswith("[ecogym 中段检查点")
                        is_token_warn = budget_hint.startswith("[ecogym Token 预算提醒")
                        patched = _inject_tool_hint(patched_request, budget_hint)
                        if patched is not None:
                            patched_request = patched
                            if is_early_pacing:
                                entry["pacing_hint_injected"] = budget_hint
                            else:
                                entry["budget_hint_injected"] = budget_hint
                                if is_zero_eval_cp:
                                    entry["zero_eval_checkpoint_injected"] = budget_hint
                                elif is_token_warn:
                                    entry["token_budget_hint_injected"] = budget_hint
                                with gateway._lock:
                                    gateway.budget_hints_emitted += 1
                                    if is_zero_eval_cp:
                                        gateway.zero_eval_checkpoints_emitted += 1
                                    elif is_token_warn:
                                        gateway.token_budget_hints_emitted += 1
                        else:
                            if is_early_pacing:
                                gateway.rollback_early_pacing_hint()
                            else:
                                rollback_cb = getattr(budget_cb, "rollback", None)
                                if callable(rollback_cb):
                                    with contextlib.suppress(Exception):
                                        rollback_cb()
                elif not callable(budget_cb):
                    early_pacing = gateway.peek_early_pacing_hint(awake)
                    if early_pacing is not None:
                        patched = _inject_tool_hint(patched_request, early_pacing)
                        if patched is not None:
                            patched_request = patched
                            entry["pacing_hint_injected"] = early_pacing
                            gateway.mark_early_pacing_hint_emitted()
                if patched_request is not entry["request"]:
                    outbound_body = json.dumps(patched_request, ensure_ascii=False).encode("utf-8")
            if is_chat_request:
                health_hook = gateway._resolve_health_hook()
                if health_hook is not None and _health_is_down(health_hook):
                    pause_mono = time.monotonic()
                    pause_awake = clock.now()
                    cancel_wait = _GatewayWaitCancel(gateway._close_event, self.connection)
                    with gateway._lock:
                        gateway._active_outage_pauses[ident] = pause_awake
                    outage_err: BaseException | None = None
                    try:
                        wait_fn = getattr(health_hook, "wait", None)
                        wait_rec_fn = getattr(health_hook, "wait_for_recovery", None)
                        if callable(wait_fn):
                            wait_fn(cancel_wait)
                        elif callable(wait_rec_fn):
                            wait_rec_fn(cancel_wait)
                        else:
                            while _health_is_down(health_hook) and not cancel_wait.is_set():
                                cancel_wait.wait(0.1)
                    except BaseException as exc:
                        outage_err = exc
                    finally:
                        pause_end_awake = clock.now()
                        with gateway._lock:
                            gateway._active_outage_pauses.pop(ident, None)
                            if pause_end_awake > pause_awake:
                                gateway._outage_pause_spans.append((pause_awake, pause_end_awake))
                    paused_wall = max(0.0, time.monotonic() - pause_mono)
                    if outage_err is not None:
                        err_name = type(outage_err).__name__
                        if err_name == "Cancelled" or cancel_wait.is_set() or gateway._closed:
                            if not _client_disconnected(self.connection):
                                with contextlib.suppress(OSError):
                                    self._json(
                                        429,
                                        "session quota exhausted: the session ended while paused for provider outage",
                                    )
                            return
                        if err_name == "ServiceDown":
                            is_refused = getattr(outage_err, "outage", True) is False
                            status_code = 429 if is_refused else 503
                            msg = str(outage_err)
                            entry["status"] = status_code
                            entry["error"] = f"ServiceDown: {msg}"
                            entry["outage_pause_seconds"] = round(paused_wall, 3)
                            entry["seconds"] = 0.0
                            gateway.record(entry, started=clock.now(), ended=clock.now())
                            with contextlib.suppress(OSError):
                                self._json(
                                    status_code,
                                    f"session quota exhausted: {msg}" if is_refused else msg,
                                )
                            return
                        raise outage_err
                    if gateway._closed or _client_disconnected(self.connection):
                        return
                    if paused_wall > 0.0:
                        entry["outage_pause_seconds"] = round(paused_wall, 3)
                    # Reset per-call timing after clean outage sleep so pause time never pollutes
                    # queued_seconds, first_byte_seconds, or upstream_seconds.
                    started, awake = time.monotonic(), clock.now()
            captured = bytearray()
            content_type = ""
            pool_key = gateway.pool_key(upstream)
            limiter = _limiter_for(pool_key)
            aborted_by_deadline = False

            def _aborted_in_queue() -> bool:
                nonlocal aborted_by_deadline
                eff = gateway.effective_deadline()
                if eff is not None and clock.now() >= eff:
                    aborted_by_deadline = True
                    return True
                if gateway._closed:
                    return True
                return _client_disconnected(self.connection)

            queue_max_wait = _effective_queue_wait_timeout(gateway, limiter=limiter)
            max_retries = max(0, int(getattr(gateway, "upstream_retry_max_attempts", 0) or 0))
            retry_attempt = 0
            retry_statuses_seen: list[int] = []
            retry_sleep_total = 0.0
            retry_stalled_spans: list[tuple[float, float]] = []
            total_queued_seconds = 0.0
            upstream_started = started
            connection: http.client.HTTPConnection | None = None
            response: http.client.HTTPResponse | None = None
            reused = False
            first_chunk_at: float | None = None
            search_auth_counted = False
            last_chunk_at: float | None = None
            stream_pause_total = 0.0
            writing_downstream = False
            limiter_held = False
            recorded = False
            retry_after_seconds: float | None = None
            limiter_acq_ts: float | None = None
            first_chunk_limiter_ts: float | None = None
            observed_active_concurrency: float | None = None

            def _release_limiter() -> None:
                nonlocal limiter_held, observed_active_concurrency
                if not limiter_held:
                    return
                limiter_held = False
                release_ts = limiter._clock()
                if limiter_acq_ts is not None:
                    stream_start_ts = (
                        first_chunk_limiter_ts
                        if (first_chunk_limiter_ts is not None and (release_ts - first_chunk_limiter_ts) >= 0.5)
                        else limiter_acq_ts
                    )
                    observed_active_concurrency = limiter.mean_inflight_during(stream_start_ts, release_ts)
                # the limit follows the provider's load only: an overloaded reply lowers it, an answer raises it,
                # a failed connection or an aborted stream says nothing about load (``_UpstreamLimiter``)
                status_val = entry.get("status")
                if entry.get("quota_exhausted"):
                    # Permanent billing/quota exhaustion is NOT upstream load saturation: release the
                    # concurrency slot neutrally without poisoning AIMD / consecutive_429 state.
                    limiter.release(ok=None)
                elif status_val in OVERLOAD_STATUSES:
                    limiter.release(
                        ok=False,
                        retry_after=retry_after_seconds,
                        status_code=status_val if isinstance(status_val, int) else None,
                    )
                elif "error" in entry:
                    limiter.release(ok=None)
                else:
                    limiter.release(ok=True)

            def _finalize_entry() -> None:
                nonlocal recorded
                if recorded:
                    return
                recorded = True
                _release_limiter()
                text = captured.decode("utf-8", "replace")
                try:
                    entry["usage"] = usage_of(text, content_type)
                except Exception:
                    entry["usage"] = None
                reply = None
                if entry.get("status") == 200:
                    try:
                        reply = assemble(text, content_type)
                    except Exception:
                        reply = None
                if reply is not None:
                    entry["reply"] = reply
                elif text:
                    entry["response"] = text[:RAW_LOG_LIMIT]
                entry["queued_seconds"] = round(total_queued_seconds, 3)
                entry["seconds"] = round(time.monotonic() - started, 3)
                entry["upstream_seconds"] = round(max(0.0, time.monotonic() - upstream_started), 3)
                if observed_active_concurrency is not None:
                    entry["active_concurrency"] = round(float(observed_active_concurrency), 2)
                if retry_attempt > 0:
                    entry["upstream_retries"] = retry_attempt
                    entry["upstream_retry_statuses"] = list(retry_statuses_seen)
                    entry["upstream_retry_sleep_seconds"] = round(retry_sleep_total, 3)
                if stream_pause_total > 0.0:
                    entry["stream_pause_seconds"] = round(stream_pause_total, 3)
                gateway.record(
                    entry,
                    started=awake,
                    ended=clock.now(),
                    search_auth_counted=search_auth_counted,
                    content_type=content_type,
                    pool_key=pool_key,
                    retry_stalled_spans=retry_stalled_spans,
                )

            try:
                while True:
                    attempt_queue_started = time.monotonic()
                    with gateway._lock:
                        retry_prio = gateway._retry_queue_since
                    eff_prio = (
                        started
                        if retry_attempt > 0 and (retry_prio is None or started < retry_prio)
                        else retry_prio
                    )
                    acq_status = limiter.acquire_status(
                        _aborted_in_queue,
                        max_wait=queue_max_wait,
                        priority_ts=eff_prio,
                    )
                    if acq_status == "acquired":
                        limiter_held = True
                        limiter_acq_ts = limiter._clock()
                        first_chunk_limiter_ts = None
                        with gateway._lock:
                            gateway._retry_queue_since = None
                    else:
                        waited = round(time.monotonic() - started, 3)
                        total_queued_seconds += max(0.0, time.monotonic() - attempt_queue_started)
                        ended_awake = clock.now()
                        eff_end = gateway.effective_deadline(ended_awake)
                        deadline_hit = aborted_by_deadline or (eff_end is not None and ended_awake > eff_end)
                        client_left = (
                            _client_disconnected(self.connection)
                            and not gateway._closed
                            and not gateway._stopping
                            and not deadline_hit
                        )
                        entry["queued_seconds"] = round(total_queued_seconds, 3)
                        entry["seconds"] = waited
                        if retry_attempt > 0:
                            entry["upstream_retries"] = retry_attempt
                            entry["upstream_retry_statuses"] = list(retry_statuses_seen)
                            entry["upstream_retry_sleep_seconds"] = round(retry_sleep_total, 3)
                        if (
                            acq_status == "timeout"
                            and not gateway._closed
                            and not gateway._stopping
                            and not deadline_hit
                            and not client_left
                        ):
                            with gateway._lock:
                                if gateway._retry_queue_since is None or started < gateway._retry_queue_since:
                                    gateway._retry_queue_since = started
                            entry["status"] = 429
                            entry["queue_timeout"] = True
                            entry["error"] = f"local upstream queue busy after {waited:.1f}s; retryable"
                            recorded = True
                            gateway.record(
                                entry,
                                started=awake,
                                ended=ended_awake,
                                retry_stalled_spans=retry_stalled_spans,
                            )
                            with contextlib.suppress(OSError):
                                self._json(
                                    429,
                                    "upstream concurrency queue busy, please retry shortly",
                                    headers={"Retry-After": "5"},
                                )
                            return
                        entry["aborted_in_queue"] = True
                        if client_left:
                            entry["error"] = "client disconnected while waiting for an upstream slot"
                            recorded = True
                            gateway.record(
                                entry,
                                started=awake,
                                ended=ended_awake,
                                retry_stalled_spans=retry_stalled_spans,
                            )
                        else:
                            entry["status"] = 429
                            entry["error"] = "session ended while waiting for an upstream slot"
                            with gateway._lock:
                                gateway.refused += 1
                                if deadline_hit:
                                    gateway.deadline_refused = True
                            recorded = True
                            gateway.record(
                                entry,
                                started=awake,
                                ended=ended_awake,
                                retry_stalled_spans=retry_stalled_spans,
                            )
                            with contextlib.suppress(OSError):
                                self._json(
                                    429,
                                    "session quota exhausted: the session ended while waiting for an upstream slot",
                                )
                        return

                    # The wait for a slot is this host's queue, not the provider's time. Counted against
                    # ``call_timeout``, it cut off calls at their first chunk. The phase timings
                    # (``connect_seconds``, ``headers_seconds``, ``first_byte_seconds``) count from here too;
                    # ``seconds`` is the whole call, queue and retries included.
                    upstream_started = time.monotonic()
                    attempt_awake = clock.now()
                    total_queued_seconds += max(0.0, upstream_started - attempt_queue_started)
                    entry["queued_seconds"] = round(total_queued_seconds, 3)
                    connection = None
                    response = None
                    reused = False
                    retry_after_seconds = None
                    connection, reused = gateway._pool.acquire(pool_key, lambda: gateway.connection(upstream))
                    for attempt in range(2):
                        if not gateway._attach(ident, connection):  # the session ended before this call went upstream
                            raise ConnectionAbortedError("the session ended before the call went upstream")
                        request_sent = False
                        try:
                            if not reused:
                                connection.connect()  # TCP, proxy tunnel and TLS handshake, within connect_timeout
                                # each phase's time is logged, so the timeouts can be set from data
                                entry["connect_seconds"] = round(time.monotonic() - upstream_started, 3)
                            else:
                                entry["connect_seconds"] = 0.0
                            entry["reused_connection"] = reused
                            if connection.sock is not None:
                                # Use connect_timeout for writing on reused keep-alive sockets so half-open NAT/SSL
                                # connections fail fast instead of hanging 180s on write().
                                write_timeout = (
                                    min(gateway.connect_timeout, gateway.upstream_timeout)
                                    if reused
                                    else gateway.upstream_timeout
                                )
                                connection.sock.settimeout(write_timeout)
                            connection.request(method, path, body=outbound_body or None, headers=headers)
                            request_sent = True
                            if connection.sock is not None:
                                connection.sock.settimeout(gateway.upstream_timeout)
                            response = connection.getresponse()
                            break
                        except socket.gaierror:
                            # Transient resolver hiccup on macOS/SystemConfiguration: retry once on a fresh socket.
                            if not reused and attempt == 0 and not gateway._closed:
                                with contextlib.suppress(Exception):
                                    connection.close()
                                time.sleep(DNS_RETRY_SLEEP)
                                connection = gateway.connection(upstream)
                                entry["dns_retried"] = True
                                continue
                            raise
                        except (*_STALE_CONN_ERRORS, TimeoutError) as exc:
                            # Keep-alive socket closed or half-open while idle: retry transparently once on a fresh
                            # connection (for TimeoutError, ONLY when the request write itself timed out on a reused
                            # socket before the server received it; never retry a getresponse() read timeout).
                            can_retry = (
                                reused
                                and attempt == 0
                                and not gateway._closed
                                and (not isinstance(exc, TimeoutError) or not request_sent)
                            )
                            if can_retry:
                                with contextlib.suppress(Exception):
                                    connection.close()
                                connection = gateway.connection(upstream)
                                reused = False
                                continue
                            raise
                    assert response is not None
                    resp_sock = _response_sock(connection, response)
                    if resp_sock is not None and connection.sock is None and not gateway._attach(ident, resp_sock):
                        raise ConnectionAbortedError("the session ended before the call went upstream")
                    headers_at = time.monotonic()
                    resp_status = int(response.status)
                    parsed_ra = _parse_retry_after(response.getheader("Retry-After"))
                    prefetched_body: bytes | None = None
                    is_quota_429 = False
                    if resp_status in (402, 429):
                        try:
                            prefetched_body = response.read(_ERROR_BODY_PEEK_BYTES)
                        except (OSError, http.client.HTTPException):
                            prefetched_body = b""
                        is_quota_429 = is_quota_exhausted_error(
                            resp_status,
                            prefetched_body.decode("utf-8", "replace"),
                        )
                        if is_quota_429:
                            entry["quota_exhausted"] = True
                    if (
                        resp_status in UPSTREAM_TRANSIENT_RETRY_STATUSES
                        and not is_quota_429
                        and retry_attempt < max_retries
                        and not gateway._closed
                        and not gateway._stopping
                        and not _client_disconnected(self.connection)
                    ):
                        max_d = max(0.05, float(gateway.upstream_retry_max_delay))
                        base_d = max(0.0, float(gateway.upstream_retry_base_delay))
                        if parsed_ra is not None:
                            jitter_cap = min(0.5, max(0.01, base_d))
                            sleep_delay = min(max_d, max(0.0, parsed_ra) + random.uniform(0.0, jitter_cap))
                            lim_ra: float | None = max(0.01, min(30.0, parsed_ra))
                        else:
                            exp_d = min(max_d, base_d * (2.0 ** retry_attempt))
                            sleep_delay = min(max_d, exp_d * random.uniform(0.8, 1.2))
                            lim_ra = (
                                max(0.01, min(30.0, sleep_delay))
                                if base_d < 1.0
                                else None
                            )
                        now_m = time.monotonic()
                        now_a = clock.now()
                        rem_call = (
                            (gateway.call_timeout - (now_m - started))
                            if gateway.call_timeout > 0
                            else math.inf
                        )
                        eff_dl = gateway.effective_deadline(now_a)
                        rem_dl = (eff_dl - now_a) if eff_dl is not None else math.inf
                        rem_budget = min(rem_call, rem_dl)
                        if sleep_delay < rem_budget - 0.05 and rem_budget > 0.05:
                            with contextlib.suppress(Exception):
                                response.close()
                            with contextlib.suppress(Exception):
                                if connection is not None:
                                    connection.close()
                            response = None
                            connection = None
                            gateway._attach(ident, None)
                            # CRITICAL INVARIANT: release _UpstreamLimiter slot BEFORE backoff sleep!
                            limiter.release(
                                ok=False,
                                retry_after=lim_ra if resp_status == 429 else None,
                                status_code=resp_status,
                            )
                            limiter_held = False
                            retry_statuses_seen.append(resp_status)
                            retry_attempt += 1
                            sleep_start_m = time.monotonic()
                            sleep_end_m = sleep_start_m + sleep_delay
                            abort_kind: str | None = None
                            while True:
                                rem_s = sleep_end_m - time.monotonic()
                                if rem_s <= 0.0:
                                    break
                                if gateway._closed or gateway._stopping:
                                    abort_kind = "closed"
                                    break
                                if _client_disconnected(self.connection):
                                    abort_kind = "client_left"
                                    break
                                cur_a = clock.now()
                                cur_dl = gateway.effective_deadline(cur_a)
                                if cur_dl is not None and cur_a >= cur_dl:
                                    abort_kind = "deadline"
                                    break
                                if gateway.call_timeout > 0 and (time.monotonic() - started) >= gateway.call_timeout:
                                    abort_kind = "call_timeout"
                                    break
                                gateway._close_event.wait(timeout=min(0.05, rem_s))
                            retry_sleep_total += max(0.0, time.monotonic() - sleep_start_m)
                            retry_end_a = clock.now()
                            if retry_end_a > attempt_awake:
                                retry_stalled_spans.append((attempt_awake, retry_end_a))
                            if abort_kind is None:
                                continue
                            if abort_kind == "deadline":
                                entry["status"] = 429
                                entry["error"] = "session deadline passed during upstream retry backoff"
                                with gateway._lock:
                                    gateway.refused += 1
                                    gateway.deadline_refused = True
                                _finalize_entry()
                                with contextlib.suppress(OSError):
                                    self._json(429, "session quota exhausted: the session deadline has passed")
                                return
                            if abort_kind == "call_timeout":
                                entry["status"] = 502
                                entry["error"] = (
                                    f"upstream transient retry exceeded call_timeout ({gateway.call_timeout:.0f}s)"
                                )
                                _finalize_entry()
                                with contextlib.suppress(OSError):
                                    self._json(502, "upstream transient retry budget exhausted")
                                return
                            entry["aborted_by_close"] = True
                            entry["error"] = (
                                "client disconnected during upstream retry backoff"
                                if abort_kind == "client_left"
                                else "session ended during upstream retry backoff"
                            )
                            _finalize_entry()
                            return
                    break

                entry["status"] = response.status
                entry["headers_seconds"] = round(headers_at - upstream_started, 3)
                if response.status == 429 and not is_quota_429:
                    if parsed_ra is None:
                        consec_429 = limiter.consecutive_429
                        # Keep jittered backoff bounded (1.5..2.0s + 0..0.5s jitter) so single HTTP clients do
                        # not time out while AIMD concurrency throttling + shared _pace_step drain the burst.
                        base_ra = min(2.0, 1.5 + 0.1 * min(consec_429, 5))
                        retry_after_seconds = min(30.0, base_ra + random.uniform(0.0, 0.5))
                    else:
                        base_ra = max(0.5, min(parsed_ra, 30.0))
                        retry_after_seconds = min(30.0, base_ra + random.uniform(0.0, 0.5))
                content_type = response.getheader("Content-Type", "")
                if SEARCH_PATH in str(entry.get("path") or "") and response.status in (401, 403):
                    with gateway._lock:
                        if not gateway._sealed:
                            gateway._search_auth_failed += 1
                            search_auth_counted = True
                writing_downstream = True
                self.send_response(response.status)
                has_retry_after = False
                for hkey, value in response.getheaders():
                    if hkey.lower() not in HOP:
                        if hkey.lower() == "retry-after":
                            has_retry_after = True
                        self.send_header(hkey, value)
                if response.status == 429 and not has_retry_after and retry_after_seconds is not None:
                    self.send_header("Retry-After", str(max(1, math.ceil(retry_after_seconds))))
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                writing_downstream = False
                is_active_sse = response.status == 200 and "event-stream" in content_type.lower()
                breaker = _RepetitionBreaker() if "event-stream" in content_type.lower() else None
                sse_progress = _SseProgressTracker() if is_active_sse else None
                keepalive_interval = max(
                    0.01,
                    float(getattr(gateway, "sse_keepalive_interval", SSE_KEEPALIVE_INTERVAL) or SSE_KEEPALIVE_INTERVAL),
                )
                stream_bytes = 0
                recent_window: collections.deque[tuple[float, int]] = collections.deque()
                recent_bytes = 0
                recent_semantic_window: collections.deque[tuple[float, int, int]] = collections.deque()
                recent_semantic_events = 0
                recent_semantic_chars = 0
                last_semantic_at: float | None = None
                last_pause_resume_at: float | None = None
                trickle_window_seconds = 60.0
                sent_tail = b""
                skip_stream_read = False
                if prefetched_body is not None:
                    if prefetched_body:
                        now_mono = time.monotonic()
                        first_chunk_at = now_mono
                        if first_chunk_limiter_ts is None:
                            first_chunk_limiter_ts = limiter._clock()
                        last_chunk_at = now_mono
                        entry["first_byte_seconds"] = round(now_mono - upstream_started, 3)
                        stream_bytes += len(prefetched_body)
                        if len(captured) < CAPTURE_LIMIT:
                            captured.extend(prefetched_body[: CAPTURE_LIMIT - len(captured)])
                        writing_downstream = True
                        self.wfile.write(f"{len(prefetched_body):X}\r\n".encode() + prefetched_body + b"\r\n")
                        self.wfile.flush()
                        sent_tail = (sent_tail + prefetched_body)[-4:]
                        writing_downstream = False
                    if len(prefetched_body) < _ERROR_BODY_PEEK_BYTES or response.isclosed():
                        skip_stream_read = True
                while not skip_stream_read:
                    now_mono = time.monotonic()
                    now_awake = clock.now()
                    idle_origin = last_chunk_at if last_chunk_at is not None else headers_at
                    idle_budget = gateway.stream_timeout if stream_bytes > 0 else gateway.upstream_timeout
                    remaining_idle = idle_budget - (now_mono - idle_origin)
                    stream_limit = (
                        gateway.stream_deadline(now_awake)
                        if is_active_sse else gateway.effective_deadline(now_awake)
                    )
                    remaining_to_limit = (stream_limit - now_awake) if stream_limit is not None else math.inf
                    if is_active_sse:
                        remaining_to_cap = (
                            gateway.stream_call_timeout - (now_mono - upstream_started)
                            if gateway.stream_call_timeout > 0 else math.inf
                        )
                    else:
                        remaining_to_cap = (
                            gateway.call_timeout - (now_mono - upstream_started)
                            if gateway.call_timeout > 0 else math.inf
                        )
                    if remaining_to_limit <= 0.0:
                        raise _StreamAbortedError("the session deadline has passed")
                    if gateway.stall_aborted:
                        raise _StreamAbortedError(
                            f"repeated upstream stalls aborted session ({gateway.stall_abort_reason})"
                        )
                    if gateway._closed:
                        raise _StreamAbortedError("the session has ended")
                    if remaining_to_cap <= 0.0:
                        if is_active_sse:
                            raise _StreamAbortedError(
                                f"single streaming LLM call exceeded {gateway.stream_call_timeout:.0f}s"
                            )
                        raise _StreamAbortedError(f"single LLM call exceeded {gateway.call_timeout:.0f}s")
                    if remaining_idle <= 0.0:
                        raise TimeoutError(f"upstream stream idle timeout after {idle_budget:.0f}s")
                    total_remaining = min(remaining_idle, remaining_to_limit, remaining_to_cap)
                    active_sock = _response_sock(connection, response) or resp_sock
                    if is_active_sse and active_sock is not None:
                        slice_timeout = min(keepalive_interval, total_remaining)
                        if not _wait_response_readable(response, active_sock, slice_timeout):
                            after_mono = time.monotonic()
                            after_awake = clock.now()
                            after_limit = gateway.stream_deadline(after_awake)
                            if after_limit is not None and after_awake >= after_limit:
                                raise _StreamAbortedError("the session deadline has passed")
                            if gateway._closed:
                                raise _StreamAbortedError("the session has ended")
                            if (
                                gateway.stream_call_timeout > 0
                                and (after_mono - upstream_started) >= gateway.stream_call_timeout
                            ):
                                raise _StreamAbortedError(
                                    f"single streaming LLM call exceeded {gateway.stream_call_timeout:.0f}s"
                                )
                            if (after_mono - idle_origin) >= idle_budget:
                                raise TimeoutError(f"upstream stream idle timeout after {idle_budget:.0f}s")
                            if not sent_tail or sent_tail.endswith((b"\n\n", b"\r\n\r\n")):
                                keepalive = b": keepalive\n\n"
                                writing_downstream = True
                                self.wfile.write(f"{len(keepalive):X}\r\n".encode() + keepalive + b"\r\n")
                                self.wfile.flush()
                                sent_tail = (sent_tail + keepalive)[-4:]
                                writing_downstream = False
                            continue
                        if gateway._closed:
                            after_awake = clock.now()
                            after_limit = gateway.stream_deadline(after_awake)
                            if after_limit is not None and after_awake >= after_limit:
                                raise _StreamAbortedError("the session deadline has passed")
                            raise _StreamAbortedError("the session has ended")
                    if active_sock is not None and math.isfinite(total_remaining):
                        with contextlib.suppress(OSError, ValueError):
                            if active_sock.fileno() >= 0:
                                active_sock.settimeout(max(0.05, total_remaining))
                    try:
                        chunk = response.read1(65536)
                    except TimeoutError:
                        after_mono = time.monotonic()
                        after_awake = clock.now()
                        after_limit = (
                            gateway.stream_deadline(after_awake)
                            if is_active_sse else gateway.effective_deadline(after_awake)
                        )
                        if after_limit is not None and after_awake >= after_limit:
                            raise _StreamAbortedError("the session deadline has passed") from None
                        if gateway._closed:
                            raise _StreamAbortedError("the session has ended") from None
                        if (
                            is_active_sse
                            and gateway.stream_call_timeout > 0
                            and (after_mono - upstream_started) >= gateway.stream_call_timeout
                        ):
                            raise _StreamAbortedError(
                                f"single streaming LLM call exceeded {gateway.stream_call_timeout:.0f}s"
                            ) from None
                        if (
                            not is_active_sse
                            and gateway.call_timeout > 0
                            and (after_mono - upstream_started) >= gateway.call_timeout
                        ):
                            raise _StreamAbortedError(
                                f"single LLM call exceeded {gateway.call_timeout:.0f}s"
                            ) from None
                        raise
                    if not chunk:
                        if gateway._closed:
                            after_awake = clock.now()
                            after_limit = (
                                gateway.stream_deadline(after_awake)
                                if is_active_sse else gateway.effective_deadline(after_awake)
                            )
                            if after_limit is not None and after_awake >= after_limit:
                                raise _StreamAbortedError("the session deadline has passed")
                            raise _StreamAbortedError("the session has ended")
                        break
                    now_mono = time.monotonic()
                    added_bytes = sse_progress.feed(chunk) if sse_progress is not None else len(chunk)
                    if added_bytes > 0:
                        if stream_bytes == 0:
                            first_chunk_at = now_mono
                            if first_chunk_limiter_ts is None:
                                first_chunk_limiter_ts = limiter._clock()
                            entry["first_byte_seconds"] = round(now_mono - upstream_started, 3)
                            if active_sock is not None:
                                with contextlib.suppress(OSError, ValueError):
                                    if active_sock.fileno() >= 0:
                                        active_sock.settimeout(gateway.stream_timeout)
                        elif is_active_sse and last_chunk_at is not None:
                            chunk_gap = now_mono - last_chunk_at
                            if chunk_gap > STREAM_PAUSE_THRESHOLD_SECONDS:
                                stream_pause_total += chunk_gap - STREAM_PAUSE_THRESHOLD_SECONDS
                                last_pause_resume_at = now_mono
                        stream_bytes += added_bytes
                        last_chunk_at = now_mono
                        if is_active_sse:
                            recent_window.append((now_mono, added_bytes))
                            recent_bytes += added_bytes
                            if sse_progress is not None and sse_progress.last_chunk_semantic_events > 0:
                                sem_ev = sse_progress.last_chunk_semantic_events
                                sem_ch = sse_progress.last_chunk_semantic_chars
                                last_semantic_at = now_mono
                                recent_semantic_window.append((now_mono, sem_ev, sem_ch))
                                recent_semantic_events += sem_ev
                                recent_semantic_chars += sem_ch
                    if is_active_sse:
                        cutoff = now_mono - trickle_window_seconds
                        while recent_window and recent_window[0][0] < cutoff:
                            _ts, old_b = recent_window.popleft()
                            recent_bytes -= old_b
                        while recent_semantic_window and recent_semantic_window[0][0] < cutoff:
                            _sts, old_ev, old_ch = recent_semantic_window.popleft()
                            recent_semantic_events -= old_ev
                            recent_semantic_chars -= old_ch
                    if len(captured) < CAPTURE_LIMIT:
                        captured.extend(chunk[: CAPTURE_LIMIT - len(captured)])
                    if breaker is not None:
                        loop_reason = breaker.feed(chunk)
                        if loop_reason is not None:
                            entry["degenerate_loop"] = True
                            sse_turn_fp = _sse_turn_fingerprint(entry.get("request"))
                            with gateway._lock:
                                sse_t_key, _tb, sse_is_main = gateway._thread_breaker_for_locked(
                                    entry.get("request"), register_main=True
                                )
                                prev_fp = gateway._thread_sse_turn_fp.get(sse_t_key)
                                if (
                                    prev_fp is not None
                                    and prev_fp != sse_turn_fp
                                    and gateway._thread_sse_last_graceful.get(sse_t_key)
                                ):
                                    gateway._thread_degenerate_streaks[sse_t_key] = 0
                                    gateway._thread_sse_last_graceful[sse_t_key] = False
                                    if sse_is_main:
                                        gateway._degenerate_streak = 0
                                t_streak = gateway._thread_degenerate_streaks.get(sse_t_key, 0)
                                if sse_is_main:
                                    t_streak = max(t_streak, gateway._degenerate_streak)
                                repeat_hit = t_streak >= 1
                            if repeat_hit:
                                # Consecutive repetition on retry: end SSE cleanly as length-truncated so DSH
                                # advances instead of re-sending the identical prompt into another loop.
                                entry["degenerate_graceful_stop"] = True
                                stop_payload = (
                                    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n'
                                    + b"data: [DONE]\n\n"
                                )
                                sent_ended_blank = (
                                    not sent_tail
                                    or sent_tail.endswith(b"\n\n")
                                    or sent_tail.endswith(b"\r\n\r\n")
                                )
                                prefix_sep = b"" if sent_ended_blank else b"\n\n"
                                stop_evt = prefix_sep + stop_payload
                                cap_ended_blank = (
                                    not captured
                                    or captured.endswith(b"\n\n")
                                    or captured.endswith(b"\r\n\r\n")
                                )
                                cap_evt = (b"" if cap_ended_blank else b"\n\n") + stop_payload
                                if len(captured) < CAPTURE_LIMIT:
                                    captured.extend(cap_evt[: CAPTURE_LIMIT - len(captured)])
                                writing_downstream = True
                                self.wfile.write(f"{len(stop_evt):X}\r\n".encode() + stop_evt + b"\r\n")
                                self.wfile.flush()
                                sent_tail = (sent_tail + stop_evt)[-4:]
                                writing_downstream = False
                                with contextlib.suppress(Exception):
                                    response.close()
                                with contextlib.suppress(Exception):
                                    connection.close()
                                connection = None
                                break
                            raise _StreamAbortedError(loop_reason)
                    stream_limit = gateway.stream_deadline() if is_active_sse else gateway.effective_deadline()
                    if gateway._closed or (stream_limit is not None and clock.now() > stream_limit):
                        raise _StreamAbortedError("the session deadline has passed")
                    elapsed = now_mono - upstream_started
                    if is_active_sse and gateway.stream_call_timeout > 0 and elapsed > gateway.stream_call_timeout:
                        raise _StreamAbortedError(
                            f"single streaming LLM call exceeded {gateway.stream_call_timeout:.0f}s"
                        )
                    if is_active_sse:
                        idle_check_origin = last_chunk_at if last_chunk_at is not None else headers_at
                        idle_check_budget = gateway.stream_timeout if stream_bytes > 0 else gateway.upstream_timeout
                        if (now_mono - idle_check_origin) >= idle_check_budget:
                            raise TimeoutError(f"upstream stream idle timeout after {idle_check_budget:.0f}s")
                    if gateway.call_timeout > 0 and elapsed > gateway.call_timeout:
                        if not is_active_sse:
                            raise _StreamAbortedError(f"single LLM call exceeded {gateway.call_timeout:.0f}s")
                        stream_elapsed = (now_mono - first_chunk_at) if first_chunk_at is not None else elapsed
                        overall_bps = (stream_bytes / stream_elapsed) if stream_elapsed > 0.0 else 0.0
                        recent_bps = recent_bytes / trickle_window_seconds
                        live_semantic_flow = bool(
                            last_semantic_at is not None
                            and (now_mono - last_semantic_at) < 30.0
                            and recent_semantic_events >= MIN_TRICKLE_SEMANTIC_EVENTS
                            and recent_semantic_chars >= MIN_TRICKLE_SEMANTIC_CHARS
                        )
                        just_resumed_after_pause = bool(
                            last_pause_resume_at is not None
                            and (now_mono - last_pause_resume_at) < trickle_window_seconds
                            and overall_bps >= MIN_STREAM_BYTES_PER_SEC
                            and last_semantic_at is not None
                            and (now_mono - last_semantic_at) < 30.0
                        )
                        if (
                            stream_elapsed >= 10.0
                            and overall_bps < MIN_STREAM_BYTES_PER_SEC
                            and not live_semantic_flow
                        ):
                            raise _StreamAbortedError(
                                f"slow trickle stream ({stream_bytes}B in {stream_elapsed:.0f}s "
                                f"< {MIN_STREAM_BYTES_PER_SEC:g}B/s, "
                                f"semantic_events={sse_progress.semantic_events if sse_progress else 0})"
                            )
                        if (
                            stream_elapsed >= trickle_window_seconds
                            and recent_bps < MIN_STREAM_BYTES_PER_SEC
                            and not live_semantic_flow
                            and not just_resumed_after_pause
                        ):
                            raise _StreamAbortedError(
                                f"slow trickle stream ({recent_bytes}B in last {trickle_window_seconds:.0f}s "
                                f"< {MIN_STREAM_BYTES_PER_SEC:g}B/s, semantic_events={recent_semantic_events})"
                            )
                    writing_downstream = True
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                    sent_tail = (sent_tail + chunk)[-4:]
                    writing_downstream = False
                keep_alive = (
                    connection is not None
                    and not gateway._closed
                    and not response.will_close
                    and (response.getheader("Connection") or "").lower() != "close"
                    and response.isclosed()
                )
                if keep_alive and connection is not None:
                    gateway._pool.release(pool_key, connection)
                else:
                    if response is not None:
                        with contextlib.suppress(Exception):
                            response.close()
                    if connection is not None:
                        with contextlib.suppress(Exception):
                            connection.close()
                connection = None
                # Record before flushing the terminating EOF chunk so callers checking gw.answered/gw.tokens
                # immediately after resp.read() observe the completed record without racing the handler thread.
                _finalize_entry()
                if (
                    is_chat_request
                    and not gateway._closed
                    and not gateway._stopping
                    and (
                        bool(entry.get("quota_exhausted"))
                        or (_is_hard_outage_entry(entry) and gateway._should_report_outage_failure())
                    )
                ):
                    gateway._report_outage_failure(
                        str(entry.get("error") or entry.get("response") or f"HTTP {entry.get('status') or 'error'}"),
                        quota_exhausted=bool(entry.get("quota_exhausted")),
                    )
                writing_downstream = True
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    self.close_connection = True
                writing_downstream = False
            except (OSError, http.client.HTTPException) as error:
                entry["error"] = f"{type(error).__name__}: {error}"
                now_awake = clock.now()
                eff_now = gateway.effective_deadline(now_awake)
                deadline_hit = eff_now is not None and now_awake >= eff_now
                client_gone = isinstance(error, (BrokenPipeError, ConnectionResetError))
                session_cut = isinstance(error, _StreamAbortedError) and deadline_hit
                if session_cut and "deadline" in str(error):
                    with gateway._lock:
                        gateway.deadline_refused = True
                idle = round(time.monotonic() - last_chunk_at, 3) if last_chunk_at is not None else 0.0
                active_client_abort = (
                    writing_downstream
                    and client_gone
                    and "first_byte_seconds" in entry
                    and idle < 15.0
                )
                if (
                    gateway._closed
                    or gateway._stopping
                    or (client_gone and deadline_hit)
                    or session_cut
                    or active_client_abort
                ):
                    entry["aborted_by_close"] = True
                    if last_chunk_at is not None and idle >= 15.0:
                        entry["stream_idle_seconds"] = idle
                if response is not None:
                    with contextlib.suppress(Exception):
                        response.close()
                if connection is not None:
                    with contextlib.suppress(Exception):
                        connection.close()
                _finalize_entry()
                if (
                    is_chat_request
                    and not gateway._closed
                    and not gateway._stopping
                    and _is_hard_outage_entry(entry)
                    and gateway._should_report_outage_failure()
                ):
                    gateway._report_outage_failure(str(entry.get("error") or type(error).__name__))
                if "status" not in entry:
                    with contextlib.suppress(OSError):
                        self._json(502, f"upstream failed: {type(error).__name__}")
                else:
                    # the reply was cut after its headers went out: end the connection without the closing chunk,
                    # so that the client sees the failure now and retries; kept alive, it would wait for the rest
                    # until its own timeout (about 270 s for DSH, with an 8-minute episode running)
                    self.close_connection = True
            finally:
                _finalize_entry()

    return Handler


__all__ = ["BASELINE_STREAM_TPS_ENV", "CACHE_WEIGHT", "CALL_TIMEOUT", "COMBINED_COMPENSATION_MAX_SECONDS",
           "CONNECT_TIMEOUT", "DNS_RETRY_SLEEP",
           "EARLY_PACING_LLM_WAIT_SHARE", "EARLY_PACING_MAX_REMAINING_SHARE",
           "EARLY_PACING_MIN_CALLS", "HARD_STALL_COMPENSATION_MAX_SECONDS",
           "LOCAL_QUEUE_MAX_WAIT", "LOCAL_QUEUE_SLOW_CALL_MAX_WAIT", "MAX_CONSECUTIVE_STREAM_IDLE_TIMEOUTS",
           "MAX_SSE_DEGENERATE_RECOVERY_RETRIES",
           "MCP_TOOL_PREFIX", "MIN_STREAM_BYTES_PER_SEC", "MIN_TRICKLE_SEMANTIC_CHARS",
           "MIN_TRICKLE_SEMANTIC_EVENTS", "OUTAGE_REPORT_COOLDOWN_SECONDS",
           "OUTAGE_ROLLING_WINDOW_SECONDS", "OUTAGE_TRIP_CONSECUTIVE_FAILURES", "OUTAGE_TRIP_ROLLING_FAILURES",
           "OVERLOAD_STATUSES", "POST_EVAL_SHELL_ABORT_TURNS", "PREFIX", "ROUTE_PREFIX", "SEARCH_PATH",
           "SLOW_CALL_BASELINE_SECONDS", "SLOW_CALL_THRESHOLD_SECONDS", "SLOW_TTFB_THRESHOLD_SECONDS",
           "SLOW_WAIT_COMPENSATION_MAX_SECONDS", "SLOW_WAIT_COMPENSATION_SHARE", "SLOW_WAIT_COMPENSATION_WEIGHT",
           "SSE_KEEPALIVE_INTERVAL", "STALL_ABORT_UNCOMPENSATED_SHARE",
           "STALL_COMPENSATION_MAX_SECONDS", "STALL_COMPENSATION_SHARE",
           "STREAM_CALL_TIMEOUT", "STREAM_PAUSE_THRESHOLD_SECONDS", "STREAM_TIMEOUT",
           "THROTTLE_COMPENSATION_MAX_SECONDS", "THROTTLE_COMPENSATION_SHARE", "THROTTLE_SATURATED_RATIO",
           "THROTTLE_TARGET_RATIO", "THROTTLE_TRIGGER_RATIO",
           "THROUGHPUT_MIN_ACTIVE_SECONDS", "THROUGHPUT_MIN_OUTPUT_TOKENS", "THROUGHPUT_MIN_SAMPLES",
           "THROUGHPUT_NOMINAL_FLOOR_TPS",
           "THROUGHPUT_RECENT_WINDOW", "THROUGHPUT_REF_MAX_TPS", "THROUGHPUT_REF_MIN_TPS",
           "THROUGHPUT_RESERVOIR_MAX", "THROUGHPUT_TIER_HIGH", "THROUGHPUT_TIER_LOW",
           "THROUGHPUT_TIER_LOW_MAX", "THROUGHPUT_TIER_MED", "THROUGHPUT_TIER_MED_MAX",
           "UPSTREAM_429_RATE_THRESHOLD",
           "UPSTREAM_AIMD_BURST_THRESHOLD", "UPSTREAM_AIMD_CLEAN_WINDOW",
           "UPSTREAM_AIMD_DECREASE_COOLDOWN_SECONDS", "UPSTREAM_AIMD_DECREASE_FACTOR",
           "UPSTREAM_AIMD_INCREASE_COOLDOWN_SECONDS", "UPSTREAM_AIMD_LOW_FLOOR_CLEAN_WINDOW",
           "UPSTREAM_AIMD_MIN_CONCURRENCY", "UPSTREAM_AIMD_MIN_SAMPLES",
           "UPSTREAM_MAX_INFLIGHT",
           "UPSTREAM_MIN_INFLIGHT", "UPSTREAM_RATE_LIMIT_COOLDOWN_SECONDS", "UPSTREAM_RATE_LIMIT_MIN_INFLIGHT",
           "UPSTREAM_SLOW_WAIT_DISPATCH_THRESHOLD_SECONDS", "UPSTREAM_SLOW_WAIT_WINDOW_SECONDS",
           "UPSTREAM_TIMEOUT", "UPSTREAM_TRANSIENT_RETRY_BASE_DELAY", "UPSTREAM_TRANSIENT_RETRY_MAX_ATTEMPTS",
           "UPSTREAM_TRANSIENT_RETRY_MAX_DELAY", "UPSTREAM_TRANSIENT_RETRY_STATUSES",
           "WRAP_UP_GRACE", "ZERO_PROGRESS_SHELL_ABORT_TURNS", "ZERO_PROGRESS_SHELL_HARD_WARN_TURNS",
           "ZERO_PROGRESS_SHELL_WARN_TURNS", "AimdConcurrencyController", "Gateway", "GatewayTimeouts",
           "_ThroughputTracker", "_UpstreamLimiter", "_concurrency_tier", "_inject_hard_tool_error", "_is_noop_bash",
           "_is_valid_model_reply", "_parse_retry_after",
           "_throughput_tracker_for", "assemble", "effective_dispatch_concurrency", "get_model_health",
           "is_quota_exhausted_error", "metered_tokens", "output_tokens_of", "register_model_health", "tokens_of",
           "unregister_model_health", "usage_of"]
