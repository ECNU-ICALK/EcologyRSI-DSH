"""Evolution run lifecycle primitives: outage gating, process liveness, resume claiming, and early finish."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import socket
import subprocess
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..episodes import providers
from ..episodes.agent import Cancelled
from ..episodes.gateway import register_model_health
from ..harness import HarnessError, resolve
from ..kernel.ledger import Event, Ledger
from .fold import all_round_episodes, evolver_sessions, fold, spending

if TYPE_CHECKING:
    from .loop import EvolveConfig

PROBE_EVERY = 60.0  # base seconds between test requests while a model service is down
PROBE_MAX_EVERY = 180.0  # upper bound on exponential probe backoff during prolonged outages
QUOTA_PROBE_MAX_EVERY = 900.0  # upper bound (15 min) on exponential probe backoff during quota flaps
QUOTA_FLAP_WINDOW_SECONDS = 300.0  # recurring quota outage within 5 min of recovery counts as a flap
RECOVERY_REQUIRED_PROBES = 2  # consecutive successful health probes required before lifting the circuit breaker
RECOVERY_CONFIRM_DELAY = 10.0  # confirmation backoff between consecutive recovery probes (clamped to PROBE_EVERY)
OUTAGE_RERUNS = 2  # reruns of one episode after confirmed outages, on top of ``retries``
# reruns of one episode that ended ``infra_failed`` while the service answered a test request (a provider that
# fails many calls, not all), on top of ``retries``: bounded so one congested slot does not stall a whole round
SERVICE_RERUNS = 1


def _quota_probe_cap() -> float:
    """Upper bound on quota probe backoff, scaling down proportionally when tests patch ``PROBE_EVERY``."""

    return min(QUOTA_PROBE_MAX_EVERY, max(PROBE_MAX_EVERY, 15.0 * PROBE_EVERY))


class RunStopped(RuntimeError):
    """The run was asked to stop between rounds."""


def _probe_answers(ref: str, *, quota_probe: bool = False) -> tuple[str, str]:
    """Call ``providers.answers`` with realistic quota sizing during billing outages, staying mock-compatible."""

    if not quota_probe:
        return providers.answers(ref)
    try:
        return providers.answers(
            ref,
            context_chars=providers.QUOTA_RECOVERY_CONTEXT_CHARS,
            max_tokens=providers.quota_probe_max_tokens(ref),
            quota_probe=True,
        )
    except TypeError:
        return providers.answers(ref)


class ServiceDown(RuntimeError):
    """No model replies: every episode of a round, or the evolver, got none. The run fails and can be resumed.

    ``outage`` is False when the episodes failed on the host instead (every one an ``error``, or a mix): waiting
    for the model service would not help, so the run is not resumed by itself (``EvolveConfig.auto_resume``)."""

    def __init__(self, message: str, *, outage: bool = True, quota_exhausted: bool = False) -> None:
        super().__init__(message)
        self.outage = outage
        self.quota_exhausted = bool(quota_exhausted)


class HostFailure(RuntimeError):
    """This machine failed every attempt, not the model service: every episode of a round was an ``error`` (an
    agent that never reached the gateway, a broken judge), or an evolver session failed so twice in a row. The run
    fails and can be resumed by hand; it is not resumed by itself, since waiting changes nothing."""


class RunBusy(RuntimeError):
    """The ledger says the run is running, in a process that is still alive."""


def owner() -> dict[str, Any]:
    """The process that runs a round."""

    return {"pid": os.getpid(), "host": socket.gethostname()}


class ModelHealth:
    """Process-wide shared health state for one canonical model service.

    Tracks only cross-run up/down status, single-probe deduplication, and recovery/refusal broadcast.
    Per-run logging callbacks, timeout limits, and terminal give-up state live exclusively on ``ServiceGate``
    so a short-timeout run can never poison a concurrent long-timeout run or a later run.
    """

    def __init__(self, key: str, *, recovery_required_probes: int = RECOVERY_REQUIRED_PROBES) -> None:
        self.key = key
        self.recovery_required_probes = max(1, int(recovery_required_probes))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._confirm_lock = threading.Lock()
        self._up = threading.Event()
        self._up.set()
        self._probing = False
        self._status: str = "ok"  # "ok" | "down" | "recovering" | "refused"
        self._note: str = ""
        self._quota_exhausted: bool = False
        self._outage_id: int = 0
        self._probe_seq: int = 0
        self._epoch: int = 0
        self._consecutive_ok: int = 0
        self._consecutive_fail: int = 0
        self._last_probe_at: float = 0.0
        self._next_probe_at: float = 0.0
        self._quota_flap_count: int = 0
        self._last_quota_recovery_at: float = 0.0
        self._quota_outage_origin_at: float = 0.0
        self._last_outage_was_quota: bool = False
        self._real_success_since_recovery: bool = True
        self._real_success_seq: int = 0
        self._outage_outcomes: dict[int, tuple[str, str]] = {}
        self._outage_is_quota: dict[int, bool] = {}
        self._outage_gave_up: tuple[int, tuple[str, bool, bool]] | None = None
        self._gates: list[weakref.ref[ServiceGate]] = []

    def attach_gate(self, gate: ServiceGate) -> None:
        with self._lock:
            alive: list[weakref.ref[ServiceGate]] = []
            seen = False
            for ref in self._gates:
                obj = ref()
                if obj is not None:
                    alive.append(ref)
                    if obj is gate:
                        seen = True
            if not seen:
                alive.append(weakref.ref(gate))
            self._gates = alive

    def _active_gate(self) -> ServiceGate | None:
        with self._lock:
            alive: list[weakref.ref[ServiceGate]] = []
            picked: ServiceGate | None = None
            for ref in self._gates:
                obj = ref()
                if obj is not None:
                    alive.append(ref)
                    if picked is None and obj.limit > 0 and obj._gave_up is None:
                        picked = obj
            self._gates = alive
            return picked

    def _gave_up_reason(self) -> tuple[str, bool, bool] | None:
        with self._lock:
            alive: list[weakref.ref[ServiceGate]] = []
            gave_up: tuple[str, bool, bool] | None = None
            for ref in self._gates:
                obj = ref()
                if obj is not None:
                    alive.append(ref)
                    if gave_up is None and obj._gave_up is not None:
                        gave_up = obj._gave_up
            self._gates = alive
            if gave_up is not None:
                return gave_up
            if self._outage_gave_up is not None and self._outage_gave_up[0] == self._outage_id:
                return self._outage_gave_up[1]
            return None

    def note_gate_gave_up(self, outage_id: int, gave_up: tuple[str, bool, bool]) -> None:
        with self._cond:
            if outage_id == self._outage_id:
                self._outage_gave_up = (outage_id, gave_up)
            self._epoch += 1
            self._cond.notify_all()

    @property
    def quota_exhausted(self) -> bool:
        with self._lock:
            return self._quota_exhausted

    def mark_quota_exhausted(self, note: str = "") -> None:
        with self._cond:
            if not self._up.is_set():
                self._quota_exhausted = True
                if self._outage_id > 0:
                    self._outage_is_quota[self._outage_id] = True
                if note and not self._note:
                    self._note = note[:500]
                self._epoch += 1
                self._cond.notify_all()

    @property
    def consecutive_ok_probes(self) -> int:
        with self._lock:
            return self._consecutive_ok

    @property
    def is_up(self) -> bool:
        return self._up.is_set()

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def note(self) -> str:
        with self._lock:
            return self._note

    @property
    def next_probe_at(self) -> float:
        with self._lock:
            return self._next_probe_at

    @property
    def quota_flap_count(self) -> int:
        with self._lock:
            return self._quota_flap_count

    @property
    def quota_outage_origin_at(self) -> float:
        with self._lock:
            return self._quota_outage_origin_at

    @property
    def real_success_since_recovery(self) -> bool:
        with self._lock:
            return self._real_success_since_recovery

    @property
    def real_success_seq(self) -> int:
        with self._lock:
            return self._real_success_seq

    def quota_recovery_state(self) -> tuple[bool, int]:
        """Atomically return ``(real_success_since_recovery, real_success_seq)``."""

        with self._lock:
            return self._real_success_since_recovery, self._real_success_seq

    def outage_was_quota(self, outage_id: int) -> bool:
        """Return whether ``outage_id`` was recorded as a quota-exhausted outage."""

        with self._lock:
            if outage_id == self._outage_id and self._quota_exhausted:
                return True
            return bool(self._outage_is_quota.get(outage_id, False))

    def record_success(self) -> None:
        """Record a real non-probe answered call, clearing cross-outage quota flap state.

        Retains ``_last_quota_recovery_at`` / ``_last_outage_was_quota`` for ``QUOTA_FLAP_WINDOW_SECONDS``
        so a micro-balance allowing one transient reply before collapsing again within 5 minutes still
        counts as a flap, and clears them once sustained traffic exceeds the flap window.
        """

        now = time.monotonic()
        with self._cond:
            self._real_success_since_recovery = True
            self._real_success_seq += 1
            self._quota_flap_count = 0
            self._quota_outage_origin_at = 0.0
            if (
                self._last_quota_recovery_at > 0.0
                and (now - self._last_quota_recovery_at) > QUOTA_FLAP_WINDOW_SECONDS
            ):
                self._last_quota_recovery_at = 0.0
                self._last_outage_was_quota = False
            if self._up.is_set() and self._quota_exhausted:
                self._quota_exhausted = False

    def snapshot(self) -> tuple[bool, int, int, int, str, str]:
        with self._lock:
            return (
                self._up.is_set(),
                self._outage_id,
                self._probe_seq,
                self._epoch,
                self._status,
                self._note,
            )

    def outcome_for(self, outage_id: int) -> tuple[str, str] | None:
        with self._lock:
            return self._outage_outcomes.get(outage_id)

    def mark_down(self, note: str, *, quota_exhausted: bool = False) -> int:
        with self._cond:
            is_quota = bool(quota_exhausted) or providers.is_quota_exhausted_error(None, note)
            now = time.monotonic()
            if self._up.is_set():
                is_quota_flap = bool(
                    is_quota
                    and self._last_outage_was_quota
                    and self._last_quota_recovery_at > 0.0
                    and (
                        not self._real_success_since_recovery
                        or (now - self._last_quota_recovery_at) <= QUOTA_FLAP_WINDOW_SECONDS
                    )
                )
                if is_quota:
                    if is_quota_flap:
                        self._quota_flap_count += 1
                        if self._quota_outage_origin_at <= 0.0:
                            self._quota_outage_origin_at = now
                    else:
                        self._quota_flap_count = 0
                        self._quota_outage_origin_at = now
                else:
                    self._quota_flap_count = 0
                    self._quota_outage_origin_at = 0.0
                self._up.clear()
                self._outage_id += 1
                self._probe_seq = 0
                self._consecutive_ok = 0
                self._consecutive_fail = 1
                self._outage_gave_up = None
                self._status = "down"
                self._note = note
                self._quota_exhausted = is_quota
                self._outage_is_quota[self._outage_id] = is_quota
                if len(self._outage_is_quota) > 32:
                    self._outage_is_quota.pop(min(self._outage_is_quota), None)
                self._last_probe_at = now
                if is_quota:
                    quota_cap = _quota_probe_cap()
                    initial_delay = min(
                        quota_cap,
                        (2.0 * PROBE_EVERY) * (2.0 ** min(self._quota_flap_count, 4)),
                    )
                else:
                    initial_delay = PROBE_EVERY
                self._next_probe_at = now + initial_delay
                self._epoch += 1
                self._cond.notify_all()
            elif is_quota and not self._quota_exhausted:
                self._quota_exhausted = True
                if self._outage_id > 0:
                    self._outage_is_quota[self._outage_id] = True
                if self._quota_outage_origin_at <= 0.0:
                    self._quota_outage_origin_at = now
                if note:
                    self._note = note
                self._epoch += 1
                self._cond.notify_all()
            return self._outage_id

    def record_probe(self, state: str, note: str) -> None:
        with self._cond:
            now = time.monotonic()
            self._note = note
            self._last_probe_at = now
            if state == "refused":
                self._status = "refused"
                self._quota_exhausted = False
                self._last_outage_was_quota = False
                self._quota_flap_count = 0
                self._quota_outage_origin_at = 0.0
                self._consecutive_ok = 0
                self._consecutive_fail = 0
                if not self._up.is_set() and self._outage_id > 0:
                    self._outage_outcomes[self._outage_id] = ("refused", note)
                    if len(self._outage_outcomes) > 32:
                        self._outage_outcomes.pop(min(self._outage_outcomes), None)
                self._outage_gave_up = None
                self._up.set()
            elif state == "ok":
                if self._up.is_set():
                    self._status = "ok"
                    self._quota_exhausted = False
                    self._consecutive_ok = 0
                    self._consecutive_fail = 0
                else:
                    # Respect RECOVERY_REQUIRED_PROBES hysteresis even for out-of-band ok probes while down.
                    self._consecutive_ok += 1
                    self._consecutive_fail = 0
                    if self._consecutive_ok >= self.recovery_required_probes:
                        was_quota = self._quota_exhausted
                        self._status = "ok"
                        self._quota_exhausted = False
                        self._consecutive_ok = 0
                        if was_quota:
                            self._last_outage_was_quota = True
                            self._last_quota_recovery_at = now
                            self._real_success_since_recovery = False
                        else:
                            self._last_outage_was_quota = False
                        if self._outage_id > 0:
                            self._outage_outcomes[self._outage_id] = ("ok", note)
                            if len(self._outage_outcomes) > 32:
                                self._outage_outcomes.pop(min(self._outage_outcomes), None)
                        self._outage_gave_up = None
                        self._up.set()
                    else:
                        self._status = "recovering"
                        confirm_delay = min(PROBE_EVERY, RECOVERY_CONFIRM_DELAY)
                        self._next_probe_at = now + confirm_delay
            else:
                self._status = state
                if providers.is_quota_exhausted_error(None, note):
                    self._quota_exhausted = True
                    if self._outage_id > 0:
                        self._outage_is_quota[self._outage_id] = True
                self._consecutive_ok = 0
                self._consecutive_fail += 1
            self._epoch += 1
            self._cond.notify_all()

    def try_begin_probe(self, outage_id: int) -> bool:
        with self._cond:
            if self._up.is_set() or self._outage_id != outage_id or self._probing:
                return False
            self._probing = True
            return True

    def abort_probe(self) -> None:
        with self._cond:
            if self._probing:
                self._probing = False
                self._cond.notify_all()

    def finish_probe(self, outage_id: int, state: str, note: str) -> int:
        with self._cond:
            now = time.monotonic()
            self._last_probe_at = now
            self._probe_seq += 1
            seq = self._probe_seq
            self._note = note
            if state == "refused":
                self._status = "refused"
                self._quota_exhausted = False
                self._last_outage_was_quota = False
                self._quota_flap_count = 0
                self._quota_outage_origin_at = 0.0
                self._consecutive_ok = 0
                self._consecutive_fail = 0
                self._outage_outcomes[outage_id] = ("refused", note)
                if len(self._outage_outcomes) > 32:
                    self._outage_outcomes.pop(min(self._outage_outcomes), None)
                self._outage_gave_up = None
                self._up.set()
            elif state == "ok":
                self._consecutive_ok += 1
                self._consecutive_fail = 0
                if self._consecutive_ok >= self.recovery_required_probes:
                    was_quota = self._quota_exhausted
                    self._status = "ok"
                    self._quota_exhausted = False
                    self._consecutive_ok = 0
                    if was_quota:
                        self._last_outage_was_quota = True
                        self._last_quota_recovery_at = now
                        self._real_success_since_recovery = False
                    else:
                        self._last_outage_was_quota = False
                    self._outage_outcomes[outage_id] = ("ok", note)
                    if len(self._outage_outcomes) > 32:
                        self._outage_outcomes.pop(min(self._outage_outcomes), None)
                    self._outage_gave_up = None
                    self._up.set()
                else:
                    # Hysteresis: require consecutive successful probes before lifting the circuit breaker.
                    self._status = "recovering"
                    confirm_delay = min(PROBE_EVERY, RECOVERY_CONFIRM_DELAY)
                    self._next_probe_at = now + confirm_delay
            else:
                self._status = state
                if providers.is_quota_exhausted_error(None, note):
                    self._quota_exhausted = True
                    self._outage_is_quota[outage_id] = True
                self._consecutive_ok = 0
                self._consecutive_fail += 1
                if self._quota_exhausted:
                    quota_cap = _quota_probe_cap()
                    step = max(0, self._consecutive_fail - 1) + self._quota_flap_count
                    backoff_delay = min(quota_cap, (2.0 * PROBE_EVERY) * (2.0 ** min(step, 4)))
                else:
                    backoff_cap = min(PROBE_MAX_EVERY, 3.0 * PROBE_EVERY)
                    backoff_delay = min(backoff_cap, PROBE_EVERY * (1.5 ** min(self._consecutive_fail - 1, 4)))
                self._next_probe_at = now + backoff_delay
            self._probing = False
            self._epoch += 1
            self._cond.notify_all()
            return seq

    def wait_for_recovery(self, cancel: Any) -> None:
        """Pause caller cleanly while this model health circuit breaker is open.

        If an active ``ServiceGate`` is attached, delegates to ``gate.wait(cancel)`` so single-flight
        recovery probing runs even when all outer worker threads are inside episodes. If all attached
        gates have already given up (no prober remains), raises ``ServiceDown`` promptly instead of
        spinning indefinitely."""

        if self._up.is_set():
            return
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled("the session was cancelled")
            gate = self._active_gate()
            if gate is not None:
                gate.wait(cancel)
                return
            gave_up = self._gave_up_reason()
            if gave_up is not None:
                raise ServiceDown(
                    gave_up[0],
                    outage=gave_up[1],
                    quota_exhausted=bool(gave_up[2]) if len(gave_up) > 2 else False,
                )
            with self._cond:
                if self._up.is_set():
                    if self._status == "refused":
                        raise ServiceDown(
                            f"{self.key} refuses requests ({self._note}); fix the key or the model, then resume",
                            outage=False,
                        )
                    return
                self._cond.wait(timeout=0.1)

    def report_failure(self, error: str, *, quota_exhausted: bool = False) -> bool:
        """Report consecutive hard upstream transport/5xx failures or permanent quota exhaustion from a Gateway."""

        is_quota = bool(quota_exhausted) or providers.is_quota_exhausted_error(None, error)
        if not self._up.is_set():
            if is_quota:
                self.mark_quota_exhausted(error)
            return True
        gate = self._active_gate()
        if gate is None:
            return False
        return gate.confirm(error, quota_exhausted=is_quota)

    def wait_for_change(self, seen_epoch: int, timeout: float) -> None:
        with self._cond:
            if self._epoch == seen_epoch and not self._up.is_set() and self._probing:
                self._cond.wait(timeout=max(0.0, timeout))


_MODEL_HEALTH_LOCK = threading.Lock()
_MODEL_HEALTH: dict[str, ModelHealth] = {}


def model_health(ref: str) -> ModelHealth:
    """Return the process-wide shared ``ModelHealth`` instance for canonical ``model_key(ref)``."""

    key = model_key(ref) or ref
    with _MODEL_HEALTH_LOCK:
        health = _MODEL_HEALTH.get(key)
        if health is None:
            health = ModelHealth(key)
            _MODEL_HEALTH[key] = health
        register_model_health(key, health)
        return health


class ServiceGate:
    """Per-run outage gate backed by a process-wide shared ``ModelHealth`` for ``ref``.

    Each run keeps its own ``log``, timeout ``limit``, local outage clock/probe counter, and ``_gave_up``
    state while sharing outage detection and single-flight recovery probing across concurrent runs.
    """

    def __init__(
        self,
        ref: str,
        limit: float,
        log: Callable[[str, dict[str, Any]], None],
        *,
        health: ModelHealth | None = None,
    ) -> None:
        self.ref, self.limit, self.log = ref, limit, log
        self._health = health if health is not None else model_health(ref)
        self._lock = threading.Lock()
        self._since = 0.0
        self._segment_since = 0.0
        self._quota_flap_since = 0.0
        self._quota_recovery_success_seq = -1
        self._active_outage_is_quota: bool = False
        self._probes = 0
        self._last_probe_seq = 0
        self._active_outage_id: int | None = None
        self._total_outage_seconds: float = 0.0
        self._gave_up: tuple[str, bool, bool] | None = None
        if self.limit > 0:
            self._health.attach_gate(self)

    @property
    def is_down(self) -> bool:
        """Fast non-blocking check: True if this gate has given up or the shared model health is currently down."""

        if self._gave_up is not None:
            return True
        if self.limit <= 0:
            return False
        return not self._health.is_up

    @property
    def quota_exhausted(self) -> bool:
        if self._gave_up is not None:
            return bool(self._gave_up[2]) if len(self._gave_up) > 2 else False
        return self._health.quota_exhausted

    @property
    def total_outage_seconds(self) -> float:
        """Cumulative seconds this gate has waited in outage mode (including any ongoing outage)."""

        with self._lock:
            total = self._total_outage_seconds
            seg_origin = self._segment_since if self._segment_since > 0.0 else self._since
            if self._active_outage_id is not None and seg_origin > 0.0:
                total += max(0.0, time.monotonic() - seg_origin)
            return total

    def mark_quota_exhausted(self, note: str = "") -> None:
        self._health.mark_quota_exhausted(note)

    def record_success(self) -> None:
        """Record a real non-probe answered call, clearing quota flap clock preservation."""

        self._health.record_success()
        with self._lock:
            self._quota_flap_since = 0.0
            self._quota_recovery_success_seq = self._health.real_success_seq

    def _refused(self, note: str) -> ServiceDown:
        return ServiceDown(f"{self.ref} refuses requests ({note}); fix the key or the model, then resume",
                           outage=False)

    def _start_local_outage(
        self,
        outage_id: int,
        probe_seq: int,
        *,
        error: str,
        probe: str,
        quota_exhausted: bool = False,
    ) -> None:
        payload: dict[str, Any] | None = None
        is_quota = (
            bool(quota_exhausted)
            or self._health.quota_exhausted
            or self._health.outage_was_quota(outage_id)
        )
        health_success_seq = self._health.real_success_seq
        flap_count = self._health.quota_flap_count if is_quota else 0
        with self._lock:
            if self._active_outage_id != outage_id:
                now = time.monotonic()
                real_success_seen = (
                    self._quota_recovery_success_seq >= 0
                    and health_success_seq > self._quota_recovery_success_seq
                )
                if real_success_seen:
                    self._quota_flap_since = 0.0
                is_quota_flap = bool(is_quota and self._quota_flap_since > 0.0 and not real_success_seen)
                self._active_outage_id = outage_id
                self._active_outage_is_quota = bool(is_quota)
                self._segment_since = now
                if is_quota_flap:
                    # Preserve cumulative outage clock origin across quota recovery flaps so the outage
                    # limit (e.g. 180m) cannot be endlessly reset by false probe recoveries.
                    self._since = self._quota_flap_since
                else:
                    self._since = now
                    if not is_quota:
                        self._quota_flap_since = 0.0
                self._probes = 1
                self._last_probe_seq = probe_seq
                payload = {
                    "model": self.ref,
                    "error": (error or "")[:500],
                    "probe": probe,
                    "limit_minutes": round(self.limit / 60, 1),
                    **({"quota_exhausted": True} if is_quota else {}),
                    **({"flap_count": flap_count} if flap_count > 0 else {}),
                }
            elif is_quota:
                self._active_outage_is_quota = True
        if payload is not None:
            self.log("outage_started", payload)

    def _finish_local_outage(
        self,
        outage_id: int,
        *,
        recovered: bool,
        note: str,
        gave_up: tuple[str, bool, bool] | None = None,
        quota_exhausted: bool = False,
    ) -> None:
        payload: dict[str, Any] | None = None
        real_success_since_recovery, health_success_seq = self._health.quota_recovery_state()
        health_outage_quota = self._health.outage_was_quota(outage_id)
        with self._lock:
            if gave_up is not None and self._gave_up is None:
                self._gave_up = gave_up
            if self._active_outage_id == outage_id:
                is_quota = (
                    bool(quota_exhausted)
                    or self._active_outage_is_quota
                    or health_outage_quota
                    or (bool(gave_up[2]) if (gave_up is not None and len(gave_up) > 2) else False)
                )
                now = time.monotonic()
                seg_origin = self._segment_since if self._segment_since > 0.0 else self._since
                waited = max(0.0, now - seg_origin)
                self._total_outage_seconds += waited
                probes = self._probes
                self._active_outage_id = None
                self._active_outage_is_quota = False
                self._segment_since = 0.0
                if recovered and is_quota and not real_success_since_recovery:
                    self._quota_flap_since = self._since
                    self._quota_recovery_success_seq = health_success_seq
                else:
                    self._quota_flap_since = 0.0
                payload = {
                    "model": self.ref,
                    "recovered": recovered,
                    "seconds": round(waited),
                    "probes": probes,
                    **({"quota_exhausted": True} if is_quota else {}),
                    **({} if recovered else {"error": note}),
                }
        if payload is not None:
            self.log("outage_ended", payload)
        if gave_up is not None:
            self._health.note_gate_gave_up(outage_id, gave_up)

    def _sync_probes(self, outage_id: int, probe_seq: int) -> None:
        with self._lock:
            if self._active_outage_id == outage_id and probe_seq > self._last_probe_seq:
                self._probes += probe_seq - self._last_probe_seq
                self._last_probe_seq = probe_seq

    def confirm(self, error: str, *, quota_exhausted: bool | None = None) -> bool:
        if self.limit <= 0:
            return False
        if self._gave_up is not None:
            return True
        is_quota = bool(quota_exhausted) or providers.is_quota_exhausted_error(None, error)
        is_up, outage_id, probe_seq, _epoch, _status, note = self._health.snapshot()
        if not is_up:
            if is_quota:
                self._health.mark_quota_exhausted(error)
            self._start_local_outage(
                outage_id,
                probe_seq,
                error=error,
                probe=note or error,
                quota_exhausted=is_quota or self._health.quota_exhausted,
            )
            return True
        with self._health._confirm_lock:
            is_up, outage_id, probe_seq, _epoch, _status, note = self._health.snapshot()
            if not is_up:
                if is_quota:
                    self._health.mark_quota_exhausted(error)
                self._start_local_outage(
                    outage_id,
                    probe_seq,
                    error=error,
                    probe=note or error,
                    quota_exhausted=is_quota or self._health.quota_exhausted,
                )
                return True
            if is_quota:
                # Permanent billing/quota exhaustion MUST enter outage sleep directly: a tiny 16-token
                # "ping" probe can pass against residual balance and falsely clear the outage!
                probe_note = f"quota_exhausted: {(error or 'billing/quota limit reached')[:300]}"
                outage_id = self._health.mark_down(probe_note, quota_exhausted=True)
                _, _, probe_seq, _, _, _ = self._health.snapshot()
                self._start_local_outage(
                    outage_id, probe_seq, error=error, probe=probe_note, quota_exhausted=True
                )
                return True
            state, probe_note = _probe_answers(self.ref, quota_probe=False)
            if state == "refused":
                self._health.record_probe("refused", probe_note)
                raise self._refused(probe_note)
            if state == "ok":
                self._health.record_probe("ok", probe_note)
                return False
            probe_is_quota = providers.is_quota_exhausted_error(None, probe_note)
            outage_id = self._health.mark_down(probe_note, quota_exhausted=probe_is_quota)
            _, _, probe_seq, _, _, _ = self._health.snapshot()
        self._start_local_outage(
            outage_id, probe_seq, error=error, probe=probe_note, quota_exhausted=probe_is_quota
        )
        return True

    def wait(self, cancel: threading.Event) -> None:
        while True:
            with self._lock:
                gave_up = self._gave_up
                tracked_id = self._active_outage_id
            if gave_up is not None:
                raise ServiceDown(
                    gave_up[0],
                    outage=gave_up[1],
                    quota_exhausted=bool(gave_up[2]) if len(gave_up) > 2 else False,
                )
            if self.limit <= 0:
                return
            is_up, outage_id, probe_seq, epoch, status, note = self._health.snapshot()
            is_quota = self._health.quota_exhausted
            if tracked_id is not None:
                if tracked_id == outage_id:
                    self._sync_probes(tracked_id, probe_seq)
                outcome = self._health.outcome_for(tracked_id)
                if outcome is not None:
                    out_state, out_note = outcome
                    if out_state == "refused":
                        msg = str(self._refused(out_note))
                        self._finish_local_outage(
                            tracked_id, recovered=False, note=out_note, gave_up=(msg, False, False)
                        )
                        raise ServiceDown(msg, outage=False)
                    self._finish_local_outage(
                        tracked_id, recovered=True, note=out_note, quota_exhausted=is_quota
                    )
                    if is_up:
                        return
                    continue
            if is_up:
                if tracked_id is not None:
                    if status == "refused" and tracked_id == outage_id:
                        msg = str(self._refused(note))
                        self._finish_local_outage(
                            tracked_id, recovered=False, note=note, gave_up=(msg, False, False)
                        )
                        raise ServiceDown(msg, outage=False)
                    self._finish_local_outage(
                        tracked_id, recovered=True, note=note, quota_exhausted=is_quota
                    )
                return
            if cancel.is_set():
                raise Cancelled("the run was cancelled")
            self._start_local_outage(outage_id, probe_seq, error="", probe=note, quota_exhausted=is_quota)
            self._sync_probes(outage_id, probe_seq)
            with self._lock:
                waited = time.monotonic() - self._since
                probes = self._probes
            if waited >= self.limit:
                msg = (f"{self.ref} gave no reply for {waited / 60:.0f} minutes "
                       f"({probes} test requests; the last: {note})")
                self._finish_local_outage(
                    outage_id,
                    recovered=False,
                    note=note,
                    gave_up=(msg, True, is_quota),
                    quota_exhausted=is_quota,
                )
                raise ServiceDown(msg, outage=True, quota_exhausted=is_quota)
            if not self._health.try_begin_probe(outage_id):
                remaining = max(0.0, self.limit - waited)
                self._health.wait_for_change(epoch, timeout=min(0.2, remaining))
                continue
            probed = False
            try:
                quota_active = self._health.quota_exhausted
                max_delay = (
                    max(PROBE_EVERY, _quota_probe_cap())
                    if quota_active
                    else max(PROBE_EVERY, min(PROBE_MAX_EVERY, 3.0 * PROBE_EVERY))
                )
                probe_delay = min(max_delay, max(0.0, self._health.next_probe_at - time.monotonic()))
                with self._lock:
                    remaining = max(0.0, self.limit - (time.monotonic() - self._since))
                if remaining + 1e-3 < probe_delay:
                    if remaining > 0.0 and cancel.wait(remaining):
                        raise Cancelled("the run was cancelled")
                    continue
                if probe_delay > 0.0 and cancel.wait(probe_delay):
                    raise Cancelled("the run was cancelled")
                quota_probe_active = self._health.quota_exhausted
                state, probe_note = _probe_answers(self.ref, quota_probe=quota_probe_active)
                new_seq = self._health.finish_probe(outage_id, state, probe_note)
                probed = True
                self._sync_probes(outage_id, new_seq)
                with self._lock:
                    waited = time.monotonic() - self._since
                    probes = self._probes
                if state == "ok" and self._health.is_up:
                    self._finish_local_outage(
                        outage_id, recovered=True, note=probe_note, quota_exhausted=quota_probe_active
                    )
                    return
                if state == "refused":
                    msg = str(self._refused(probe_note))
                    self._finish_local_outage(
                        outage_id, recovered=False, note=probe_note, gave_up=(msg, False, False)
                    )
                    raise ServiceDown(msg, outage=False)
                if waited >= self.limit:
                    still_quota = quota_probe_active or self._health.quota_exhausted
                    msg = (f"{self.ref} gave no reply for {waited / 60:.0f} minutes "
                           f"({probes} test requests; the last: {probe_note})")
                    self._finish_local_outage(
                        outage_id,
                        recovered=False,
                        note=probe_note,
                        gave_up=(msg, True, still_quota),
                        quota_exhausted=still_quota,
                    )
                    raise ServiceDown(msg, outage=True, quota_exhausted=still_quota)
            finally:
                if not probed:
                    self._health.abort_probe()


def model_key(ref: str | None) -> str | None:
    if not ref:
        return None
    try:
        return providers.canonical(ref)
    except ValueError:
        return None


def run_models(config: EvolveConfig, seed: str) -> list[str]:
    """The models a run was started with, canonical: its inner agents' (pinned, or the starting harness's) and its
    evolver's. The loop waits out these models' outages; the service resumes a run once they answer again."""

    agents = config.model
    if not agents:
        with contextlib.suppress(HarnessError, OSError, ValueError):
            agents = resolve(seed).agent.model
    all_refs = (agents, config.evolver_model, *getattr(config, "evolver_models", ()))
    return [key for key in dict.fromkeys(model_key(ref) for ref in all_refs) if key]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@functools.cache
def _booted_at() -> float | None:
    """When this machine started (seconds since the epoch), if the system says."""

    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        if os.path.exists("/proc/stat"):
            for line in Path("/proc/stat").read_text().splitlines():
                if line.startswith("btime "):
                    return float(line.split()[1])
        text = subprocess.run(["sysctl", "-n", "kern.boottime"], capture_output=True, text=True, timeout=5,
                              check=True).stdout
        found = re.search(r"sec = (\d+)", text)
        if found:
            return float(found.group(1))
    return None


def stale(view: dict[str, Any]) -> bool:
    """Says running, but the process named in its latest round (``owner``) is gone."""

    if view["status"] != "running":
        return False
    proc_owner = view.get("owner") or {}
    owner_host = str(proc_owner.get("host") or "").strip()
    local_host = socket.gethostname()
    updated_ts = datetime.fromisoformat(view["updated_at"]).timestamp()
    if owner_host == local_host and isinstance(proc_owner.get("pid"), int):
        booted = _booted_at()
        if booted is not None and updated_ts < booted:
            return True
        return proc_owner["pid"] == os.getpid() or not _pid_alive(proc_owner["pid"])
    config = view["config"]
    quiet = (datetime.now(UTC) - datetime.fromisoformat(view["updated_at"])).total_seconds()
    # Cross-VM handoff (e.g., fresh Colab VM mounting persisted Drive ledger): when ECOGYM_VM_BORN_TS is set
    # and a different container/host wrote its last event BEFORE this VM booted, the predecessor VM is gone.
    raw_vm_born = os.environ.get("ECOGYM_VM_BORN_TS")
    if owner_host and owner_host != local_host and raw_vm_born:
        with contextlib.suppress(ValueError):
            vm_born = float(raw_vm_born.strip())
            if math.isfinite(vm_born) and vm_born > 0.0 and updated_ts < vm_born:
                return True
    raw_cross_stale = os.environ.get("ECOGYM_CROSS_HOST_STALE_SECONDS")
    if raw_cross_stale:
        with contextlib.suppress(ValueError):
            cross_limit = float(raw_cross_stale.strip())
            if math.isfinite(cross_limit) and cross_limit > 0.0:
                return quiet > cross_limit
    longest = max(float(config.get("minutes") or 0), float(config.get("evolver_minutes") or 0)) * 60.0
    if view.get("waiting"):
        # Only add outage_minutes padding when the run explicitly recorded an open outage_started wait.
        outage_wait = max(600.0, float(config.get("outage_minutes") or 0) * 60.0 + 600.0)
        return quiet > outage_wait
    # Prompt cross-VM stale detection (at most 55m when not in an active outage, instead of 5.5-6.0h).
    threshold = max(900.0, min(longest, 2700.0) + 600.0)
    return quiet > threshold


def claim_resume(
    ledger_path: Path,
    run_id: str,
    *,
    by: str,
    why: str | None = None,
    force: bool = False,
    expect: int | None = None,
    concurrency: int | None = None,
    model: str | None = None,
    evolver_model: str | None = None,
    deadline_unix: float | None = None,
    holdout_verify_reserve_seconds: float | None = None,
    auto_verify_on_finish: bool | None = None,
) -> dict[str, Any]:
    """Record that this process continues a stopped or failed run (or one whose process is gone), before it starts."""

    from ..kernel.ledger import LedgerConflict

    if concurrency is not None and (
        isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1
    ):
        raise ValueError("concurrency must be a positive integer")
    if model is not None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty model reference string")
        model = model.strip()
        providers.split(model)
    if evolver_model is not None:
        if not isinstance(evolver_model, str) or not evolver_model.strip():
            raise ValueError("evolver_model must be a non-empty model reference string")
        evolver_model = evolver_model.strip()
        providers.split(evolver_model)
    if deadline_unix is not None:
        if (
            isinstance(deadline_unix, bool)
            or not isinstance(deadline_unix, (int, float))
            or not math.isfinite(float(deadline_unix))
            or float(deadline_unix) <= 0.0
        ):
            raise ValueError("deadline_unix must be a positive finite Unix timestamp")
        deadline_unix = float(deadline_unix)
    if holdout_verify_reserve_seconds is not None:
        if (
            isinstance(holdout_verify_reserve_seconds, bool)
            or not isinstance(holdout_verify_reserve_seconds, (int, float))
            or not math.isfinite(float(holdout_verify_reserve_seconds))
            or float(holdout_verify_reserve_seconds) < 0.0
        ):
            raise ValueError("holdout_verify_reserve_seconds must be a finite number of seconds, 0 or more")
        holdout_verify_reserve_seconds = float(holdout_verify_reserve_seconds)
    if auto_verify_on_finish is not None and not isinstance(auto_verify_on_finish, bool):
        raise ValueError("auto_verify_on_finish must be a boolean")
    with Ledger(ledger_path) as ledger:
        events = ledger.events(run_id)
        if not events or events[0].kind != "evolve_started":
            raise KeyError(f"no evolution run {run_id}")
        view = fold(events)
        if expect is not None and events[-1].seq != expect:
            raise LedgerConflict(f"{run_id} changed meanwhile")
        if view["status"] == "finished":
            raise ValueError(f"{run_id} has finished")
        if view["status"] == "running" and not force and not stale(view):
            raise RunBusy(f"{run_id} may still be running in another process (owner {view.get('owner') or 'unknown'}"
                          f", last event {view['updated_at']})")
        body: dict[str, Any] = {
            "by": by, "why": why or view.get("stop_reason") or ("stale" if view["status"] == "running" else None),
            "status": view["status"], "owner": owner(),
        }
        if concurrency is not None:
            body["concurrency"] = concurrency
        if model is not None:
            body["model"] = model
        if evolver_model is not None:
            body["evolver_model"] = evolver_model
        if deadline_unix is not None:
            body["deadline_unix"] = deadline_unix
        if holdout_verify_reserve_seconds is not None:
            body["holdout_verify_reserve_seconds"] = holdout_verify_reserve_seconds
        if auto_verify_on_finish is not None:
            body["auto_verify_on_finish"] = auto_verify_on_finish
        ledger.append(run_id, "evolve_resumed", body, after=events[-1].seq)
    return view


def run_durations(
    view: dict[str, Any],
    events: Sequence[Event],
    *,
    current_seconds: float | None = None,
) -> dict[str, float]:
    """Cumulative active execution seconds across resumed segments, plus end-to-end wall-clock seconds."""

    prior_active = 0.0
    seg_start: float | None = None
    last_active_ts: float | None = None
    for event in events:
        ts = datetime.fromisoformat(event.at).timestamp()
        if event.kind == "evolve_started":
            seg_start = ts
            last_active_ts = ts
            continue
        if event.kind == "evolve_resumed":
            if seg_start is not None and last_active_ts is not None:
                prior_active += max(0.0, last_active_ts - seg_start)
            seg_start = ts
            last_active_ts = ts
            continue
        if event.kind == "round_started" and seg_start is None:
            seg_start = ts
            last_active_ts = ts
            continue
        if seg_start is not None:
            last_active_ts = ts
        if event.kind in ("evolve_failed", "evolve_finished") and seg_start is not None:
            prior_active += max(0.0, ts - seg_start)
            seg_start = None

    if current_seconds is not None:
        active = round(prior_active + max(0.0, float(current_seconds)), 1)
    else:
        if seg_start is not None and last_active_ts is not None:
            prior_active += max(0.0, last_active_ts - seg_start)
        active = round(prior_active, 1)

    started_ts = datetime.fromisoformat(view["started_at"]).timestamp()
    end_ts = datetime.fromisoformat(events[-1].at).timestamp() if events else started_ts
    if current_seconds is not None and seg_start is not None:
        end_ts = max(end_ts, seg_start + max(0.0, float(current_seconds)))
    wall = round(max(active, end_ts - started_ts), 1)
    return {"seconds": active, "wall_seconds": wall}


def result_of(view: dict[str, Any], spent: dict[str, Any] | None = None) -> dict[str, Any]:
    """The body of ``evolve_finished`` without its timing: the final version and what the run spent."""

    raw_episodes = all_round_episodes(view)
    episodes = [
        item for item in raw_episodes
        if not item.get("reused") and item.get("status") != "pruned"
    ]
    agent_episodes = [item for item in episodes if not item.get("fast_track")]
    fast_evaluations = [item for item in episodes if item.get("fast_track")]
    evolvers = evolver_sessions(view)
    body = {
        "seed": view["seed"]["digest"], "final": view["incumbent"], "adoptions": len(view["adoptions"]),
        "rounds": sum(1 for round_ in view["rounds"] if round_["finished"]),
        "episodes": len(agent_episodes),
        "fast_evaluations": len(fast_evaluations),
        "tokens": sum(item.get("tokens") or 0 for item in [*episodes, *evolvers]),
        "metered_tokens": sum(item.get("metered_tokens") or 0 for item in [*episodes, *evolvers]),
    }
    if spent is not None:
        body.update({"tokens": spent["tokens"], "metered_tokens": spent["metered_tokens"],
                     "attempts": spent["episodes"]["attempts"] + spent["verification"]["attempts"], "spent": spent})
    return body


def spent_by(ledger: Ledger, view: dict[str, Any]) -> dict[str, Any]:
    """What one run spent (``fold.spending``)."""

    return spending(ledger, {view["run_id"]: view})[view["run_id"]]


def finish_run(ledger_path: Path, run_id: str, *, force: bool = False) -> dict[str, Any]:
    """End a stopped or failed run where it is, so it can be verified like a run that ran all its generations."""

    with Ledger(ledger_path) as ledger:
        events = ledger.events(run_id)
        if not events or events[0].kind != "evolve_started":
            raise KeyError(f"no evolution run {run_id}")
        view = fold(events)
        if view["status"] == "finished":
            raise ValueError(f"{run_id} has already finished")
        if view["status"] == "running" and not force and not stale(view):
            raise RunBusy(f"{run_id} may still be running in another process (owner {view.get('owner') or 'unknown'}"
                          "); stop it there first")
        finished = [round_["generation"] for round_ in view["rounds"] if round_["finished"]]
        if not finished:
            raise ValueError(f"{run_id} has no finished round: it has nothing to verify")
        body = {**result_of(view, spent_by(ledger, view)), **run_durations(view, events), "ended_early": True,
                "planned_generations": view["config"]["generations"], "last_generation": max(finished),
                "was": view["status"]}
        ledger.append(run_id, "evolve_finished", body, after=events[-1].seq)
    return body


__all__ = [
    "OUTAGE_RERUNS",
    "PROBE_EVERY",
    "PROBE_MAX_EVERY",
    "QUOTA_FLAP_WINDOW_SECONDS",
    "QUOTA_PROBE_MAX_EVERY",
    "RECOVERY_CONFIRM_DELAY",
    "RECOVERY_REQUIRED_PROBES",
    "SERVICE_RERUNS",
    "HostFailure",
    "ModelHealth",
    "RunBusy",
    "RunStopped",
    "ServiceDown",
    "ServiceGate",
    "claim_resume",
    "finish_run",
    "model_health",
    "model_key",
    "owner",
    "result_of",
    "run_durations",
    "run_models",
    "spent_by",
    "stale",
]
